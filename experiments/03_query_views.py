#!/usr/bin/env python3
"""Dev-only first-sentence query views; no changes to production ranking.

Run with the repo venv. Outputs raw per-query ranks, official scorer metrics,
leave-one-pool-out selection, and exact-pair-only Qwen coverage diagnostics.
"""
import argparse
import csv
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from embedding import CodeEncoder
from evaluate import score
from rank import bm25, group_indices, read_jsonl, sinkhorn, tokenize


def first_sentence(text):
    return re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0]


def eligible(text, sentence, threshold):
    total, short = len(text.split()), len(sentence.split())
    return total >= threshold and short >= 5 and total-short >= 10 and short <= .7*total


def ranks_for(order, gold):
    matches = order == gold[:, None]
    return np.where(matches.any(axis=1), matches.argmax(axis=1)+1, 0)


def metrics(ranks):
    return {"MRR@100": float(np.mean(np.divide(1., ranks, out=np.zeros(len(ranks)), where=ranks>0))),
            "Recall@1": float(np.mean(ranks == 1)), "Recall@10": float(np.mean((ranks>0)&(ranks<=10)))}


def replay(order, scores, raw, gold, extra=None):
    """Replay changed pipeline only where every requested Qwen pair was measured.

    Missing rows retain retrieval order solely for the explicitly partial replay;
    bounds describe all possible rerank outcomes for missing rows.
    """
    top = order[:, :5]
    logs = np.log(np.take_along_axis(scores, top, axis=1))
    gaps = logs[:, 0]-logs[:, 1]
    chosen = np.argsort(gaps, kind="stable")[:int(len(order)*.2)]
    chosen = chosen[gaps[chosen] <= 2.]
    known = {int(row): dict(zip(raw['order'][row,:5].tolist(), cross.tolist()))
             for row, cross in zip(raw['selected'], raw['cross'])}
    if extra is not None:
        for row,candidate,value in zip(extra['rows'],extra['candidates'],extra['cross']):
            known.setdefault(int(row),{})[int(candidate)]=float(value)
    result = order.copy()
    missing, missing_pairs = [], 0
    for row in chosen:
        measured = known.get(int(row), {})
        absent = [int(c) for c in top[row] if int(c) not in measured]
        if absent:
            missing.append(int(row)); missing_pairs += len(absent)
            continue
        values = logs[row] + .4*np.array([measured[int(c)] for c in top[row]])
        result[row,:5] = top[row,np.argsort(-values,kind='stable')]
    ranks = ranks_for(result,gold)
    rr = np.divide(1.,ranks,out=np.zeros(len(ranks)),where=ranks>0)
    low, high = rr.copy(),rr.copy()
    for row in missing:
        if gold[row] in top[row]: low[row],high[row]=.2,1.
    return result, {"selected_queries":len(chosen),"fully_measured_queries":len(chosen)-len(missing),
        "missing_queries":len(missing),"missing_pairs":missing_pairs,
        "partial_replay":metrics(ranks),"pipeline_mrr_bounds":[float(low.mean()),float(high.mean())]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('/tmp/golem-z1-query-views'))
    parser.add_argument('--encode-only',action='store_true')
    parser.add_argument('--complete-rerank',help='Measure missing Qwen pairs for one fixed setting, e.g. 60:0.1')
    args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    queries=read_jsonl(ROOT/'data/dev_queries.jsonl')
    candidates=read_jsonl(ROOT/'data/dev_candidates.jsonl')
    sentences=[first_sentence(q['query']) for q in queries]
    broad=np.array([i for i,q in enumerate(queries) if eligible(q['query'],sentences[i],25)])
    encoder=CodeEncoder(ROOT/'.golem-cache/models/coderank',ROOT/'.golem-cache/embeddings','mps',32)
    full=encoder.encode([q['query'] for q in queries],'dev-queries',query=True)
    code=encoder.encode([c['code'] for c in candidates],'dev-candidates')
    before=time.monotonic()
    view=encoder.encode([sentences[i] for i in broad],'experiment03-first-sentence',query=True)
    encode_seconds=time.monotonic()-before
    used_model=encoder.model is not None
    del encoder;gc.collect()
    if used_model:
        import torch
        torch.mps.empty_cache()
    print(f'GPU_RELEASED encode_seconds={encode_seconds:.3f} broad={len(broad)}',flush=True)
    if args.encode_only:return
    shortened=full.copy(); shortened[broad]=view
    answers={r['query_id']:r['candidate_id'] for r in csv.DictReader(open(ROOT/'data/dev_answers.csv'))}
    qpool=group_indices(queries);cpool=group_indices(candidates)
    weights=[0.,.1,.2,.3,.5,.75,1.]
    settings=[(25,0.)]+[(tier,w) for tier in [25,40,60] for w in weights[1:]]
    allr={f'{tier}:{w:g}':[] for tier,w in settings}; diagnostics={k:[] for k in allr}
    baseline_reranked=[]; completed_reranked=[];completed_orders=[];case_rows=[];reranker=None
    for pool, qi in sorted(qpool.items()):
        ci=cpool[pool]; qtexts=[queries[i]['query'] for i in qi]
        lexical=4*np.log1p(bm25([tokenize(t) for t in qtexts],[tokenize(candidates[i]['code'],code=True) for i in ci]))
        cosine=full[qi]@code[ci].T
        delta=shortened[qi]@code[ci].T-cosine
        cids=[candidates[i]['candidate_id'] for i in ci]
        gold=np.array([cids.index(answers[queries[i]['query_id']]) for i in qi])
        raw=np.load(f'/tmp/golem-z1-rerank-dev/pool-{pool}.npz')
        assert raw['query_ids'].tolist()==[queries[i]['query_id'] for i in qi]
        assert raw['candidate_ids'].tolist()==cids
        for tier,w in settings:
            key=f'{tier}:{w:g}'
            mask=np.array([eligible(queries[i]['query'],sentences[i],tier) for i in qi])
            scores=sinkhorn(3.2*(.1*lexical+.9*24*(cosine+w*delta*mask[:,None])))
            order=np.argsort(-scores,axis=1,kind='stable')[:,:100]
            ranks=ranks_for(order,gold);allr[key].append(ranks)
            extra=None
            if key==args.complete_rerank:
                cache=args.output_dir/f'qwen-extra-{key.replace(":","-")}-pool-{pool}.npz'
                if cache.exists():extra=np.load(cache)
                else:
                    logs=np.log(np.take_along_axis(scores,order[:,:5],axis=1))
                    gaps=logs[:,0]-logs[:,1]
                    selected=np.argsort(gaps,kind='stable')[:int(len(order)*.2)]
                    selected=selected[gaps[selected]<=2.]
                    known={int(row):set(raw['order'][row,:5].tolist()) for row in raw['selected']}
                    pairs=[(int(row),int(c)) for row in selected for c in order[row,:5]
                           if int(c) not in known.get(int(row),set())]
                    if pairs:
                        if reranker is None:
                            from reranker import CodeReranker
                            reranker=CodeReranker(ROOT/'.golem-cache/models/qwen-reranker','mps')
                        values=reranker.score_pairs([qtexts[row] for row,c in pairs],
                            [candidates[ci[c]]['code'] for row,c in pairs])
                    else:values=np.array([],dtype=np.float32)
                    extra={'rows':np.array([p[0] for p in pairs]),'candidates':np.array([p[1] for p in pairs]),'cross':values}
                    np.savez_compressed(cache,**extra)
                assert len(extra['rows'])==len(extra['cross'])
            replayed,diag=replay(order,scores,raw,gold,extra);diagnostics[key].append(diag)
            if key==args.complete_rerank:
                completed_reranked.append(ranks_for(replayed,gold))
                completed_orders.append((qi,cids,replayed))
            if w==0:
                assert np.array_equal(order,raw['order']), 'Baseline cache order differs'
                baseline_reranked.append(ranks_for(replayed,gold))
            print(json.dumps({'pool':pool,'setting':key,**metrics(ranks),'missing_pairs':diag['missing_pairs']}),flush=True)
    ranks={k:np.concatenate(v) for k,v in allr.items()}
    base=ranks['25:0']; baseline_pipeline=np.concatenate(baseline_reranked)
    pool_ids=np.array([q['pool'] for q in queries])
    folds=[];held=np.empty(len(queries),dtype=int)
    for pool in sorted(qpool):
        train=pool_ids!=pool;test=~train
        best=max(ranks,key=lambda k:metrics(ranks[k][train])['MRR@100'])
        held[test]=ranks[best][test]
        folds.append({'held_out_pool':pool,'chosen':best,'training':metrics(ranks[best][train]),
                      'held_out':metrics(ranks[best][test]),'baseline':metrics(base[test])})
    results={k:metrics(v) for k,v in ranks.items()}
    best=max(results,key=lambda k:results[k]['MRR@100'])
    best_view=max((k for k in results if k!='25:0'),key=lambda k:results[k]['MRR@100'])
    forced_held=np.empty(len(queries),dtype=int);forced_folds=[]
    for pool in sorted(qpool):
        train=pool_ids!=pool;test=~train
        chosen=max((k for k in ranks if k!='25:0'),key=lambda k:metrics(ranks[k][train])['MRR@100'])
        forced_held[test]=ranks[chosen][test]
        forced_folds.append({'held_out_pool':pool,'chosen':chosen,'held_out':metrics(ranks[chosen][test])})
    for i,(before,after) in enumerate(zip(base,ranks[best_view])):
        if before!=after:
            case_rows.append({'query_id':queries[i]['query_id'],'pool':queries[i]['pool'],
                'before':int(before),'after':int(after),'query':queries[i]['query'],'first_sentence':sentences[i],
                'view_applied':eligible(queries[i]['query'],sentences[i],int(best_view.split(':')[0]))})
    report={'eligibility':{'minimum_words':[25,40,60],'minimum_first_sentence_words':5,
        'minimum_remaining_words':10,'maximum_first_sentence_fraction':.7,
        'eligible_counts':{str(t):sum(eligible(q['query'],s,t) for q,s in zip(queries,sentences)) for t in [25,40,60]}},
        'encode_seconds':encode_seconds,'elapsed_seconds':time.monotonic()-start,
        'results':results,'per_pool':{k:[metrics(v) for v in rows] for k,rows in allr.items()},
        'baseline_pipeline':metrics(baseline_pipeline),'best_in_sample':best,'best_nonzero_view':best_view,
        'forced_view_leave_one_pool_out':forced_folds,'forced_view_cross_validated':metrics(forced_held),
        'leave_one_pool_out':folds,'cross_validated':metrics(held),'rerank_diagnostics':diagnostics,
        'cases_best_nonzero_view':case_rows}
    if completed_reranked:
        completed=np.concatenate(completed_reranked)
        report['completed_pipeline']={'setting':args.complete_rerank,**metrics(completed),
            'fresh_pairs':sum(len(np.load(p)['rows']) for p in args.output_dir.glob(f'qwen-extra-{args.complete_rerank.replace(":","-")}-pool-*.npz')),
            'changed_gold_ranks':int(np.sum(completed!=baseline_pipeline)),
            'improved_gold_ranks':int(np.sum((completed>0)&((baseline_pipeline==0)|(completed<baseline_pipeline)))),
            'worsened_gold_ranks':int(np.sum((baseline_pipeline>0)&((completed==0)|(completed>baseline_pipeline))))}
    saved=dict(ranks,held_out=held,baseline_pipeline=baseline_pipeline)
    if completed_reranked:saved['completed_pipeline']=completed
    np.savez_compressed(args.output_dir/'ranks.npz',**saved)
    with open(args.output_dir/'report.json','w') as f:json.dump(report,f,indent=2)
    # Validate baseline and CV ranking scores using the official scorer and all IDs.
    # A rank-only file suffices: evaluator permits omission of incorrect candidates.
    checked=[('baseline',base),('cross_validated',held)]
    if completed_reranked:checked.append(('completed_pipeline',completed))
    for label,rr in checked:
        path=args.output_dir/f'{label}-gold-ranks.csv'
        if label=='completed_pipeline':path=args.output_dir/'completed_pipeline.csv'
        with path.open('w') as f:
            writer=csv.writer(f);writer.writerow(['query_id','candidate_id','rank'])
            if label=='completed_pipeline':
                for qi,cids,order in completed_orders:
                    for qidx,row in zip(qi,order):
                        writer.writerows((queries[qidx]['query_id'],cids[c],r) for r,c in enumerate(row,start=1))
            else:
                for q,r in zip(queries,rr):
                    if r:writer.writerow([q['query_id'],answers[q['query_id']],int(r)])
        official=score(ROOT/'data/dev_answers.csv',path,ROOT/'data/dev_candidates.jsonl')
        assert abs(official['MRR@100']-metrics(rr)['MRR@100'])<1e-12
        print(label,official,flush=True)
    print('SAVED',args.output_dir/'report.json',flush=True)


if __name__=='__main__':main()
