#!/usr/bin/env python3
"""Budget-matched selection ablation; full-pool Sinkhorn, actual cached Qwen scores.

prepare reconstructs retrieval and requests; score fills missing pairs; report
uses leave-one-pool-out policy selection (four tune pools, one held-out pool).
All outputs default to /tmp/golem-z1-exp01; production files are untouched.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rank import bm25, group_indices, read_jsonl, sinkhorn, tokenize
from reranker import CodeReranker

POLICIES = ('baseline5', 'disagree5', 'adaptive', 'disagree_standard5', 'adaptive_standard')


def shortlist(order, semantic, lexical, row, k, inject=False):
    if not inject:
        return order[row, :k].tolist()
    leaders = [int(semantic[row]), int(lexical[row])]
    result = list(dict.fromkeys(leaders))
    if len(result) == k:
        return result
    for c in order[row]:
        if int(c) not in result:
            result.append(int(c))
        if len(result) == k:
            break
    return result


def policy_rows(name, order, gaps, semantic, lexical):
    n = len(order)
    gap_rank = np.empty(n, dtype=int)
    gap_rank[np.argsort(gaps, kind='stable')] = np.arange(n)
    # Retrieval-only signal, independent of relevance labels and Qwen outputs.
    priority = gap_rank - 0.25 * n * (semantic != lexical)
    prioritized = np.argsort(priority, kind='stable')
    if name in ('adaptive', 'adaptive_standard'):
        # First 30 prioritized queries get 10, next 100 get 5, next 100 get 2.
        sizes = [10] * 30 + [5] * 100 + [2] * 100
        return [(int(row), shortlist(order, semantic, lexical, row, k, name == 'adaptive'))
                for row, k in zip(prioritized, sizes)]
    k = int(name[-1]) if name[-2:] != '10' else 10
    selected = np.argsort(gaps, kind='stable') if name.startswith(('gap', 'baseline')) else prioritized
    selected = selected[:1000 // k]
    if name == 'baseline5':
        selected = selected[gaps[selected] <= 2.0]
    return [(int(row), shortlist(order, semantic, lexical, row, k, name == 'disagree5'))
            for row in selected]


def prepare(out):
    queries = read_jsonl(ROOT / 'data/dev_queries.jsonl')
    candidates = read_jsonl(ROOT / 'data/dev_candidates.jsonl')
    qp, cp = group_indices(queries), group_indices(candidates)
    qv = np.load(next((ROOT / '.golem-cache/embeddings').glob('dev-queries-*.npy')))
    cv = np.load(next((ROOT / '.golem-cache/embeddings').glob('dev-candidates-*.npy')))
    pairs = json.loads((out / 'pairs.json').read_text()) if (out / 'pairs.json').exists() else {}
    plans, retrieval = {}, {}
    for pool in sorted(qp):
        qi, ci = qp[pool], cp[pool]
        lexical = 4 * np.log1p(bm25([tokenize(queries[i]['query']) for i in qi],
                                   [tokenize(candidates[i]['code'], code=True) for i in ci]))
        cosine = qv[qi] @ cv[ci].T
        weights = sinkhorn(3.2 * (0.1 * lexical + 0.9 * 24 * cosine))
        order = np.argsort(-weights, axis=1, kind='stable')[:, :100]
        logs = np.log(np.maximum(weights, np.finfo(float).tiny))
        gaps = logs[np.arange(len(qi)), order[:, 0]] - logs[np.arange(len(qi)), order[:, 1]]
        old = np.load(f'/tmp/golem-z1-rerank-dev/pool-{pool}.npz')
        assert np.array_equal(order, old['order']), 'Retrieval differs from verified baseline'
        assert np.allclose(gaps, old['gaps'])
        for row, cross in zip(old['selected'], old['cross']):
            for c, value in zip(order[row, :5], cross):
                pairs[f'{pool}:{row}:{c}'] = float(value)
        plans[str(pool)] = {name: policy_rows(name, order, gaps, cosine.argmax(1), lexical.argmax(1))
                            for name in POLICIES}
        retrieval[str(pool)] = {'query_indices': qi, 'candidate_indices': ci}
        np.savez_compressed(out / f'retrieval-{pool}.npz', order=order, logs=logs,
                            gaps=gaps, semantic=cosine.argmax(1), lexical=lexical.argmax(1))
    (out / 'plans.json').write_text(json.dumps(plans))
    (out / 'indices.json').write_text(json.dumps(retrieval))
    (out / 'pairs.json').write_text(json.dumps(pairs))
    needed = {f'{p}:{r}:{c}' for p, policy in plans.items() for rows in policy.values()
              for r, cs in rows for c in cs}
    print(json.dumps({'requested_unique_pairs': len(needed), 'reused_pairs': len(needed & pairs.keys()),
                      'missing_pairs': len(needed - pairs.keys())}), flush=True)


def score_missing(out, device):
    plans = json.loads((out / 'plans.json').read_text())
    indices = json.loads((out / 'indices.json').read_text())
    pairs = json.loads((out / 'pairs.json').read_text())
    needed = sorted({f'{p}:{r}:{c}' for p, policy in plans.items() for rows in policy.values()
                     for r, cs in rows for c in cs} - pairs.keys(), key=lambda key: tuple(map(int, key.split(':'))))
    queries = read_jsonl(ROOT / 'data/dev_queries.jsonl')
    candidates = read_jsonl(ROOT / 'data/dev_candidates.jsonl')
    reranker = CodeReranker(ROOT / '.golem-cache/models/qwen-reranker', device)
    start = time.monotonic()
    for offset in range(0, len(needed), 128):
        batch = needed[offset:offset+128]
        ids = [tuple(map(int, key.split(':'))) for key in batch]
        scores = reranker.score_pairs(
            [queries[indices[str(p)]['query_indices'][r]]['query'] for p,r,c in ids],
            [candidates[indices[str(p)]['candidate_indices'][c]]['code'] for p,r,c in ids])
        pairs.update(zip(batch, map(float, scores)))
        temporary = out / 'pairs.tmp'
        temporary.write_text(json.dumps(pairs))
        temporary.replace(out / 'pairs.json')
        print(f'{min(offset+128,len(needed))}/{len(needed)} new pairs, {time.monotonic()-start:.1f}s', flush=True)
    (out / 'inference.json').write_text(json.dumps({'device':device,'new_pairs':len(needed),
        'elapsed_seconds':time.monotonic()-start,'model':'Qwen3-Reranker-0.6B local',
        'tokens':384,'batch_size':16},indent=2))


def metrics(order, gold):
    matches = order == gold[:, None]
    ranks = np.where(matches.any(1), matches.argmax(1)+1, 100000)
    return np.array([np.where(ranks<=100, 1/ranks, 0).mean(), (ranks==1).mean(), (ranks<=10).mean()])


def report(out):
    plans = json.loads((out / 'plans.json').read_text())
    pairs = json.loads((out / 'pairs.json').read_text())
    indices = json.loads((out / 'indices.json').read_text())
    queries = read_jsonl(ROOT / 'data/dev_queries.jsonl')
    candidates = read_jsonl(ROOT / 'data/dev_candidates.jsonl')
    with (ROOT / 'data/dev_answers.csv').open() as f:
        answers = {r['query_id']: r['candidate_id'] for r in csv.DictReader(f)}
    results = {name: [] for name in ('retrieval',) + POLICIES}
    predictions = {}
    costs = {name: [] for name in POLICIES}
    diagnostics = {name: [] for name in POLICIES}
    for p, policies in plans.items():
        data = np.load(out / f'retrieval-{p}.npz')
        original, logs = data['order'], data['logs']
        semantic, lexical, gaps = data['semantic'], data['lexical'], data['gaps']
        lookup = {candidates[i]['candidate_id']: j for j,i in enumerate(indices[p]['candidate_indices'])}
        gold = np.array([lookup[answers[queries[i]['query_id']]] for i in indices[p]['query_indices']])
        results['retrieval'].append(metrics(original,gold))
        for name, rows in policies.items():
            order = original.copy()
            for r, cs in rows:
                cross = np.array([pairs[f'{p}:{r}:{c}'] for c in cs])
                ranked = np.array(cs)[np.argsort(-(logs[r,cs]+0.4*cross),kind='stable')]
                # Candidate injection may draw a leader from below rank 100.
                rest = [int(c) for c in order[r] if c not in cs]
                order[r] = np.array(ranked.tolist()+rest)[:100]
                assert len(set(order[r])) == 100
            results[name].append(metrics(order,gold))
            predictions[p, name] = order
            costs[name].append(sum(len(cs) for _,cs in rows))
            diagnostics[name].append({'queries':len(rows),
                'shortlist_gold_hits':sum(int(gold[r] in cs) for r,cs in rows),
                'retrieval_leader_kept':sum(int(original[r,0] in cs) for r,cs in rows),
                'disagreements':sum(int(semantic[r]!=lexical[r]) for r,cs in rows),
                'mean_gap':float(np.mean([gaps[r] for r,cs in rows]))})
    arrays = {k:np.array(v) for k,v in results.items()}
    folds=[]
    for held in range(5):
        tune=[p for p in range(5) if p!=held]
        # Prespecified selection criterion: mean tuning MRR, ties use policy order.
        best=max(POLICIES,key=lambda name:arrays[name][tune,0].mean())
        folds.append({'held_pool':held,'selected':best,'tuning_mrr':float(arrays[best][tune,0].mean()),
                      'held_metrics':arrays[best][held].tolist(),'baseline_metrics':arrays['baseline5'][held].tolist(),
                      'pairs':costs[best][held]})
    result={'metrics_columns':['MRR@100','Recall@1','Recall@10'],
            'aggregate':{k:v.mean(0).tolist() for k,v in arrays.items()},
            'per_pool':{k:v.tolist() for k,v in arrays.items()},'pairs':costs,'folds':folds,
            'diagnostics':diagnostics,
            'heldout_aggregate':np.mean([f['held_metrics'] for f in folds],axis=0).tolist(),
            'heldout_pairs':sum(f['pairs'] for f in folds)}
    # Independent official validation of every policy and cross-fitted predictions.
    from evaluate import score
    official = {}
    for name in POLICIES + ('heldout',):
        path = out / f'{name}.csv'
        with path.open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('query_id','candidate_id','rank'))
            for held, p in enumerate(plans):
                chosen = folds[held]['selected'] if name == 'heldout' else name
                order = predictions[p, chosen]
                for local_row, global_row in enumerate(indices[p]['query_indices']):
                    writer.writerows((queries[global_row]['query_id'],
                        candidates[indices[p]['candidate_indices'][c]]['candidate_id'],rank)
                        for rank,c in enumerate(order[local_row],1))
        official[name] = score(ROOT/'data/dev_answers.csv',path,ROOT/'data/dev_candidates.jsonl')
        expected = result['heldout_aggregate'] if name == 'heldout' else result['aggregate'][name]
        assert np.allclose([official[name][key] for key in result['metrics_columns']],expected,atol=1e-12)
    result['official_scores'] = official
    assert np.allclose(result['aggregate']['baseline5'],[0.8998565472017249,0.868,0.9574],atol=1e-12)
    (out/'results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare','score','report'])
    parser.add_argument('--out',type=Path,default=Path('/tmp/golem-z1-exp01'))
    parser.add_argument('--device',choices=['cpu','mps'],default='mps')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.stage=='prepare': prepare(args.out)
    elif args.stage=='score': score_missing(args.out,args.device)
    else: report(args.out)

if __name__=='__main__': main()
