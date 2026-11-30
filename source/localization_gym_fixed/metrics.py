"""Private issue metrics. Call after the final policy observation."""
from collections import Counter
from math import log2
from statistics import mean
from .private_scorer import canonicalize, similarity
from .env import adjacent


def level(predicted,gold):
    ranked=list(dict.fromkeys(predicted))
    overlap=len(set(ranked)&gold)
    denom=len(ranked)+len(gold)
    result=dict(tp=overlap,predicted=len(ranked),gold=len(gold),
                precision=overlap/len(ranked) if ranked else 0.,
                recall=overlap/len(gold) if gold else None,
                f1=2*overlap/denom if denom else None,
                exact=set(ranked)==gold)
    ranks=[i for i,x in enumerate(ranked,1) if x in gold]
    result["mrr"]=1/ranks[0] if ranks else 0.
    for k in (1,3,5):
        result[f"recall@{k}"]=sum(i<=k for i in ranks)/len(gold) if gold else None
        ideal=sum(1/log2(i+1) for i in range(1,min(k,len(gold))+1))
        result[f"ndcg@{k}"]=sum(1/log2(i+1) for i in ranks if i<=k)/ideal if ideal else None
    return result


def issue_metrics(env):
    if not env.gold:
        return {}
    pred=env.final or []
    gold=canonicalize(env.gold)
    path=lambda r:r["old_path"] or r["new_path"]
    files=level([path(r) for r in pred],{path(r) for r in gold})
    masked={path(r) for r in gold if not r.get("symbol")}
    def symbols(rows):
        return [(path(r),r["symbol"]) for r in rows if r["symbol"] and path(r) not in masked]
    symbols_metric=level(symbols(pred),set(symbols(gold)))
    seen={e.get("file") for e in env.ledger}
    source={(e["file"],e["line"]) for e in env.ledger if e["kind"]=="source"}
    targets=[]
    for g in gold:
        p=path(g)
        op=g["operation"]
        if op=="new_file":
            exposed=None
        elif op in ("delete_file","rename"):
            exposed=p in seen
        elif p not in seen:
            exposed=False
        else:
            if op=="insert":
                # Use only public snapshot size. Session can already be closed;
                # read validation caches any source lines actually delivered.
                lines=env.source_lengths.get(p)
                needed=adjacent(g["insertion_anchor"],lines) if lines is not None else None
            else:
                a,b=g["old_span"]
                needed=range(a,b+1)
            exposed=needed is not None and all((p,i) in source for i in needed)
        exact=any(similarity(r,g)==1 for r in pred)
        targets.append(dict(op=op,source_exposed=exposed,exact_committed=exact))
    eligible=[r for r in targets if r["source_exposed"] is not None]
    discovered=[r for r in eligible if r["source_exposed"]]
    converted=sum(r["exact_committed"] for r in discovered)
    return dict(files=files,symbols=symbols_metric,targets_detail=targets,
                discovered_targets=len(discovered),observable_targets=len(eligible),
                committed_after_discovery=converted,
                commitment_given_discovery=converted/len(discovered) if discovered else None,
                discovery_to_submission_gap=len(discovered)-converted)

