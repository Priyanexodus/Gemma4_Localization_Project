"""Private terminal localization scoring; never expose gold or scores to policy input.

Inputs use Stage 1 edit-target schema and must be validated by the environment.
This module does not implement an environment or verify repository evidence.
"""
import math


def canonicalize(rows):
    """Deduplicate records and merge overlapping spans with identical identity."""
    unique = {}
    for row in rows:
        op = row['operation']
        if op not in {'replace', 'delete', 'insert', 'new_file', 'delete_file', 'rename'}:
            raise ValueError('unsupported operation')
        span = row.get('old_span')
        if op in {'replace', 'delete'}:
            if not isinstance(span, (list, tuple)) or len(span) != 2 or any(type(n) is not int for n in span) or not 1 <= span[0] <= span[1]:
                raise ValueError('invalid span')
        if op == 'insert' and (type(row.get('insertion_anchor')) is not int or row['insertion_anchor'] < 0):
            raise ValueError('invalid insertion anchor')
        old, new = row.get('old_path'), row.get('new_path')
        if (op == 'new_file' and not new) or (op != 'new_file' and not old) or (op == 'rename' and not new):
            raise ValueError('missing path')
        key = (op, old, new, row.get('symbol'), row.get('insertion_anchor'))
        unique.setdefault(key, set()).add(tuple(span) if span is not None else None)
    result = []
    for (op, old, new, symbol, anchor), spans in unique.items():
        if op in {'replace', 'delete'}:
            merged = []
            for start, end in sorted(spans):
                if merged and start <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], end)
                else:
                    merged.append([start, end])
        else:
            merged = [None]
        result.extend({'operation': op, 'old_path': old, 'new_path': new, 'symbol': symbol,
                       'old_span': span, 'insertion_anchor': anchor} for span in merged)
    return result


def similarity(p, g, tau=3.0):
    if tau <= 0:
        raise ValueError('tau must be positive')
    op = p['operation']
    if op != g['operation']:
        return 0.0
    if op == 'new_file':
        return float(p['new_path'] == g['new_path'])
    if p['old_path'] != g['old_path']:
        return 0.0
    if op in {'replace', 'delete'}:
        a, b = p['old_span']; c, d = g['old_span']
        intersection = max(0, min(b, d) - max(a, c) + 1)
        return intersection / ((b-a+1) + (d-c+1) - intersection)
    if op == 'insert':
        return math.exp(-abs(p['insertion_anchor']-g['insertion_anchor']) / tau)
    if op == 'rename':
        return float(p['new_path'] == g['new_path'])
    return 1.0


def maximum_assignment(matrix):
    """Maximum weight one-to-one assignment, rectangular Hungarian algorithm."""
    if not matrix or not matrix[0]:
        return 0.0
    n, m = len(matrix), len(matrix[0])
    if n > m:
        matrix = [list(col) for col in zip(*matrix)]; n, m = m, n
    u, v, p, way = [0.0]*(n+1), [0.0]*(m+1), [0]*(m+1), [0]*(m+1)
    for i in range(1, n+1):
        p[0] = i; j0 = 0; mins = [float('inf')]*(m+1); used = [False]*(m+1)
        while True:
            used[j0] = True; i0 = p[j0]; delta = float('inf'); j1 = 0
            for j in range(1, m+1):
                if not used[j]:
                    cur = -matrix[i0-1][j-1]-u[i0]-v[j]
                    if cur < mins[j]: mins[j], way[j] = cur, j0
                    if mins[j] < delta: delta, j1 = mins[j], j
            for j in range(m+1):
                if used[j]: u[p[j]] += delta; v[j] -= delta
                else: mins[j] -= delta
            j0 = j1
            if not p[j0]: break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if not j0: break
    return sum(matrix[p[j]-1][j-1] for j in range(1, m+1) if p[j])


def score(predictions, gold, tau=3.0, weights=(0.25, 0.30, 0.45)):
    p, g = canonicalize(predictions), canonicalize(gold)
    if not g: raise ValueError('unscorable task')
    if len(weights) != 3 or any(x < 0 for x in weights) or sum(weights) <= 0: raise ValueError('invalid weights')
    def file(r): return r['new_path'] if r['operation'] == 'new_file' else r['old_path']
    def f1(a, b): return 2*len(a & b)/(len(a)+len(b)) if a or b else 0.0
    files = f1({file(x) for x in p}, {file(x) for x in g})
    # Omit symbol scoring for files containing any unlabelled gold target.
    masked = {file(x) for x in g if not x['symbol']}
    gs = {(file(x),x['symbol']) for x in g if x['symbol'] and file(x) not in masked}
    ps = {(file(x),x['symbol']) for x in p if x['symbol'] and file(x) not in masked}
    symbols = f1(ps,gs) if gs else None
    edit = 2*maximum_assignment([[similarity(x,y,tau) for y in g] for x in p])/(len(p)+len(g)) if p else 0.0
    values = (files, symbols, edit)
    denom = sum(w for w,x in zip(weights,values) if x is not None)
    if not denom: raise ValueError('no applicable weighted component')
    return {'file_f1':files,'symbol_f1':symbols,'edit_f1':edit,
            'score':sum(w*x for w,x in zip(weights,values) if x is not None)/denom}
