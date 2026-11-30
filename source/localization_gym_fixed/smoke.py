"""Six-action scripted control for the supplied fastapi_15745 assets."""
import argparse
import json
from pathlib import Path
from . import Dataset,SessionEnv
from .experiment import action
from .host import session
from .metrics import issue_metrics


def smoke(archive,output):
    env=SessionEnv(Dataset(archive),session)
    env.reset(options={"task_id":"fastapi_15745"})
    trace=[]
    def take(name,**args):
        request=action(name,**args)
        before=len(env.ledger)
        obs,reward,terminated,truncated,_=env.step(request)
        trace.append(dict(action=request,status=obs["last_action_status"],evidence=env.ledger[before:],
                          private_reward=reward,terminated=terminated,truncated=truncated))
        if obs["last_action_status"] not in ("ok","submitted"):
            raise RuntimeError(f"{name}: {obs['last_action_status']} {getattr(env,'private_error','')}")
    try:
        take("search_text",query="def include_router(",k=4)
        location=next(e for e in env.ledger if (e.get("symbol") or "").endswith("APIRouter.include_router"))
        take("search_similar_code",query=location["symbol"],k=3)
        take("get_code_neighbors",symbol_id=location["symbol"],max_nodes=3)
        take("get_code_subgraph",symbol_id=location["symbol"],depth=1,max_nodes=3)
        line=location["span"][0]
        take("read_file",file=location["file"],start_line=line,end_line=line+2)
        e=next(e for e in env.ledger if e["kind"]=="source" and e["line"]==line)
        take("submit_localization",locations=[dict(operation="replace",file=e["file"],symbol=e["symbol"],
              start_line=line,end_line=line,evidence_ids=[e["id"]])])
    finally:
        env.close()
        report=dict(task_id=env.task["task_id"],policy="scripted six-action wiring control",
                    base_commit=env.task["base_commit"],archive_commit=env.data.snapshot_commit(env.task["task_id"]),
                    status=env.status,steps=trace,terminal=env.diagnostics[-1]["quality"] if env.diagnostics else {},
                    metrics=issue_metrics(env),gold_targets=len(env.gold))
        Path(output).write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps({k:report[k] for k in ("task_id","policy","status","gold_targets","terminal")}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",default="dataset/localization_stage1_dataset.zip")
    p.add_argument("--output",default="fastapi_15745_smoke.json")
    a=p.parse_args()
    smoke(a.dataset,a.output)

