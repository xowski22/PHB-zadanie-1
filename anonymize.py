"""Anonymise training code the way dev/test code is anonymised (AdvTest style).

Rules, inferred from dev_candidates.jsonl:
  * the function's own name becomes `Func` as a plain substring everywhere: after a dot (`plt.show` ->
    `plt.Func`), inside other identifiers and inside strings;
  * parameters, assignment targets and `for` loop targets become arg_0, arg_1, ... numbered in order of first
    appearance; every token with that name is renamed (also `name=` keywords in calls), except after a dot;
  * `with ... as x`, `except ... as e`, lambda parameters and attributes keep their names.
Python 2 code that `ast` cannot parse falls back to a regex version of the same rules.

Usage:
    python anonymize.py data/train.jsonl.gz data/train_anon.jsonl.gz
"""
import ast
import gzip
import io
import json
import keyword
import re
import sys
import tokenize

NAME = re.compile(r"[A-Za-z_]\w*")


def _targets(node, out):
    if isinstance(node, ast.Name):
        out.append(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for e in node.elts:
            _targets(e, out)
    elif isinstance(node, ast.Starred):
        _targets(node.value, out)


def _names_ast(code):
    tree = ast.parse(code)
    fn = next(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
    a = fn.args
    names = [x.arg for x in a.posonlyargs + a.args]
    if a.vararg:
        names.append(a.vararg.arg)
    names += [x.arg for x in a.kwonlyargs]
    if a.kwarg:
        names.append(a.kwarg.arg)
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                _targets(t, names)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            _targets(node.target, names)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _targets(node.target, names)
    return fn.name, set(names)


def _names_regex(code):
    m = re.search(r"def\s+(\w+)\s*\((.*?)\)\s*:", code, re.S)
    if not m:
        return None, set()
    params = {p.split("=")[0].strip(" *") for p in m.group(2).split(",")}
    assigns = set(re.findall(r"^\s*(\w+)\s*=[^=]", code, re.M))
    loops = set(re.findall(r"^\s*for\s+(\w+)\s+in\b", code, re.M))
    return m.group(1), {n for n in params | assigns | loops if n and NAME.fullmatch(n)}


def _tokens(code):
    """Yield (start, end, text, preceded_by_dot) for NAME tokens; tokenize first, regex fallback."""
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
        lines = code.splitlines(keepends=True)
        offs = [0]
        for ln in lines:
            offs.append(offs[-1] + len(ln))
        prev = None
        for t in toks:
            if t.type == tokenize.NAME:
                s = offs[t.start[0] - 1] + t.start[1]
                yield s, s + len(t.string), t.string, prev == "."
            if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT):
                prev = t.string
    except (tokenize.TokenError, IndentationError, SyntaxError):
        # crude: skip string literals is not attempted here
        for m in NAME.finditer(code):
            yield m.start(), m.end(), m.group(), code[:m.start()].rstrip().endswith(".")


def anonymize(code):
    try:
        fname, local = _names_ast(code)
    except (SyntaxError, StopIteration, ValueError):
        fname, local = _names_regex(code)
    local -= set(keyword.kwlist) | {"Func"}
    local.discard(fname)
    mapping, out, last = {}, [], 0
    for s, e, text, after_dot in _tokens(code):
        if text in local and not after_dot:
            new = mapping.setdefault(text, f"arg_{len(mapping)}")
        else:
            continue
        out.append(code[last:s])
        out.append(new)
        last = e
    out.append(code[last:])
    code = "".join(out)
    # AdvTest replaces the function name as a plain substring everywhere: inside other identifiers
    # (`_handle_show_error` -> `_handle_Func_error`) and inside strings, too
    return code.replace(fname, "Func") if fname else code


def main():
    src, dst = sys.argv[1], sys.argv[2]
    n = 0
    with gzip.open(src, "rt", encoding="utf-8") as f, gzip.open(dst, "wt", encoding="utf-8") as g:
        for line in f:
            d = json.loads(line)
            d["code"] = anonymize(d["code"])
            g.write(json.dumps(d) + "\n")
            n += 1
    print(f"wrote {n} anonymised pairs to {dst}")


if __name__ == "__main__":
    main()
