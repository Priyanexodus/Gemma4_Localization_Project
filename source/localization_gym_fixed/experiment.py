"""Host entry points for retrieval controls, teacher trajectories and model evaluation.

Fixed version — adds collect_teacher_examples() for offline SFT data collection
(decoupled from weight updates). The original warmup_episode() is preserved for
backward compatibility and single-episode debugging.
"""
import random
import re
import statistics
from pathlib import PurePosixPath

from .env import dump
from .training import collect,sft_update
from .metrics import issue_metrics


def action(name,**args):
    return {"tool":name,"arguments":args}


def query_for(task):
    words = re.findall(r"[A-Za-z_][A-Za-z_0-9.]+",task["problem_statement"])
    return next((w for w in words if "_" in w or "." in w),max(words,key=len,default="main"))[:256]


def baseline(env,tid,mode="combined"):
    obs,_ = env.reset(options={"task_id":tid})
    q = query_for(obs)
    names = {"lexical":["search_text"],"semantic":["search_similar_code"],
             "combined":["search_similar_code","search_text"]}[mode]
    for name in names:
        obs,_,_,_,_ = env.step(action(name,query=q,k=5))
        if env.done:
            return env.diagnostics
    targets = [e for e in obs["evidence"] if e.get("file")]
    if targets and not env.final_only():
        candidate = targets[0]
        file = candidate["file"]
        # Use only the path and a fixed public read, never private line coordinates.
        obs,_,_,_,_ = env.step(action("read_file",file=file,start_line=1,end_line=1))
    if not env.done:
        read = next((e for e in obs["evidence"] if e["kind"]=="source"),None)
        pred = [] if not read else [dict(operation="replace",file=read["file"],symbol=read["symbol"],
                 start_line=read["line"],end_line=read["line"],evidence_ids=[read["id"]])]
        env.step(action("submit_localization",locations=pred))
    return env.diagnostics


def collect_teacher_examples(env, policy, tid, seed):
    """Teacher uses private train targets to choose actions. Returns (examples, status).

    Each example is a (prompt_ids, action_ids) tuple suitable for sft_update.
    Only returns examples when the teacher episode reaches 'submitted' status.

    FIX: This decouples trajectory collection from weight updates.  The original
    warmup_episode() ran sft_update() inline after each episode, causing:
      - Intra-episode weight drift (later examples trained on a shifted model)
      - Single-pass learning (each example seen exactly once, in task order)
    By collecting all examples first, the caller can shuffle and replay them
    across multiple epochs.
    """
    if tid not in env.data.splits["train"] or not env.data.gold.get(tid):
        raise ValueError("SFT requires a labeled training issue")
    obs,_ = env.reset(options={"task_id":tid},seed=seed)
    rng = random.Random(seed)
    examples = []
    def take(a):
        nonlocal obs
        if env.done:
            return
        prompt = policy.prompt(obs)
        ids = policy.tok.encode(dump(a),add_special_tokens=False)+[policy.tok.eos_token_id]
        if len(ids)>env.limits.action or len(prompt)>env.limits.prompt:
            return
        obs,_,_,_,_ = env.step(a,generated_tokens=len(ids))
        if not env.diagnostics[-1]["invalid"]:
            examples.append((prompt,ids))
    targets = list(env.gold)
    rng.shuffle(targets)
    if seed%3==0:
        take(action("search_text",query=query_for(obs),k=3))
    preds = []
    visible_ids = lambda: {e["id"] for e in obs["evidence"]}
    for g in targets:
        if env.done or env.final_only():
            break
        p = g["old_path"] or g["new_path"]
        op = g["operation"]
        if g.get("symbol") and not preds and env.calls==0:
            take(action("search_similar_code",query=g["symbol"],k=3))
            if not env.done and not env.final_only() and seed%2:
                take(action("get_code_neighbors",symbol_id=g["symbol"],max_nodes=3))
            if not env.done and not env.final_only() and seed%5==0:
                take(action("get_code_subgraph",symbol_id=g["symbol"],depth=1,max_nodes=3))
        if env.done or env.final_only():
            break
        file = p
        if op in ("new_file","rename"):
            parent = PurePosixPath(g["new_path"]).parent
            file = next((s for s in sorted(env.repo.paths) if PurePosixPath(s).parent==parent),None)
            if not file:
                continue
        if op in ("replace","delete"):
            a,b = g["old_span"]
        elif op=="insert":
            anchor = g["insertion_anchor"]
            a,b = max(1,anchor),max(1,min(anchor+1,len(env.repo.source(p)[0])))
        else:
            a,b = 1,1
        if b-a+1>env.limits.lines:
            continue
        take(action("read_file",file=file,start_line=a,end_line=b))
        if env.done:
            break
        refs = [e["id"] for e in obs["evidence"] if e.get("file")==file and
                (op in ("new_file","rename","delete_file") or a<=e.get("line",-1)<=b)]
        if op=="rename" and not env.final_only():
            take(action("read_file",file=p,start_line=1,end_line=1))
            refs += [e["id"] for e in obs["evidence"] if e.get("file")==p]
        pred = dict(file=p,operation=op,evidence_ids=list(dict.fromkeys(refs)),symbol=g.get("symbol"))
        if g.get("old_span"):
            pred.update(start_line=a,end_line=b)
        if op=="insert":
            pred["insertion_anchor"]=g["insertion_anchor"]
        if op=="rename":
            pred["new_path"]=g["new_path"]
        proposal = [x for x in preds if set(x["evidence_ids"])<=visible_ids()]+[pred]
        try:
            env.predictions({"locations":proposal})
        except ValueError:
            continue
        preds=proposal
        if seed%2 or len(preds)>=3:
            break
    if not env.done:
        take(action("submit_localization",locations=[x for x in preds if set(x["evidence_ids"])<=visible_ids()]))
    if env.status!="submitted":
        return [],env.status
    return examples,env.status


def warmup_episode(env,policy,optimizer,tid,seed):
    """Original single-pass online SFT. Kept for backward compatibility and debugging.

    For production training, prefer collect_teacher_examples() + offline multi-epoch
    SFT via __main__.py to avoid single-pass and intra-episode drift issues.
    """
    if tid not in env.data.splits["train"] or not env.data.gold.get(tid):
        raise ValueError("SFT requires a labeled training issue")
    obs,_ = env.reset(options={"task_id":tid},seed=seed)
    rng = random.Random(seed)
    examples = []
    def take(a):
        nonlocal obs
        if env.done:
            return
        prompt = policy.prompt(obs)
        ids = policy.tok.encode(dump(a),add_special_tokens=False)+[policy.tok.eos_token_id]
        if len(ids)>env.limits.action or len(prompt)>env.limits.prompt:
            return
        obs,_,_,_,_ = env.step(a,generated_tokens=len(ids))
        if not env.diagnostics[-1]["invalid"]:
            examples.append((prompt,ids))
    targets = list(env.gold)
    rng.shuffle(targets)
    if seed%3==0:
        take(action("search_text",query=query_for(obs),k=3))
    preds = []
    visible_ids = lambda: {e["id"] for e in obs["evidence"]}
    for g in targets:
        if env.done or env.final_only():
            break
        p = g["old_path"] or g["new_path"]
        op = g["operation"]
        if g.get("symbol") and not preds and env.calls==0:
            take(action("search_similar_code",query=g["symbol"],k=3))
            if not env.done and not env.final_only() and seed%2:
                take(action("get_code_neighbors",symbol_id=g["symbol"],max_nodes=3))
            if not env.done and not env.final_only() and seed%5==0:
                take(action("get_code_subgraph",symbol_id=g["symbol"],depth=1,max_nodes=3))
        if env.done or env.final_only():
            break
        file = p
        if op in ("new_file","rename"):
            parent = PurePosixPath(g["new_path"]).parent
            file = next((s for s in sorted(env.repo.paths) if PurePosixPath(s).parent==parent),None)
            if not file:
                continue
        if op in ("replace","delete"):
            a,b = g["old_span"]
        elif op=="insert":
            anchor = g["insertion_anchor"]
            a,b = max(1,anchor),max(1,min(anchor+1,len(env.repo.source(p)[0])))
        else:
            a,b = 1,1
        if b-a+1>env.limits.lines:
            continue
        take(action("read_file",file=file,start_line=a,end_line=b))
        if env.done:
            break
        refs = [e["id"] for e in obs["evidence"] if e.get("file")==file and
                (op in ("new_file","rename","delete_file") or a<=e.get("line",-1)<=b)]
        if op=="rename" and not env.final_only():
            take(action("read_file",file=p,start_line=1,end_line=1))
            refs += [e["id"] for e in obs["evidence"] if e.get("file")==p]
        pred = dict(file=p,operation=op,evidence_ids=list(dict.fromkeys(refs)),symbol=g.get("symbol"))
        if g.get("old_span"):
            pred.update(start_line=a,end_line=b)
        if op=="insert":
            pred["insertion_anchor"]=g["insertion_anchor"]
        if op=="rename":
            pred["new_path"]=g["new_path"]
        proposal = [x for x in preds if set(x["evidence_ids"])<=visible_ids()]+[pred]
        try:
            env.predictions({"locations":proposal})
        except ValueError:
            continue
        preds=proposal
        if seed%2 or len(preds)>=3:
            break
    if not env.done:
        take(action("submit_localization",locations=[x for x in preds if set(x["evidence_ids"])<=visible_ids()]))
    if env.status!="submitted":
        return {"status":env.status,"examples":0}
    losses = [sft_update(policy,optimizer,p,a) for p,a in examples]
    return {"status":"submitted","examples":len(losses),"loss":statistics.mean(losses)}


def evaluate(make_env,ids,mode,policy=None,seed=42):
    for i,tid in enumerate(ids):
        env = make_env()
        try:
            if policy is None:
                baseline(env,tid,mode)
            else:
                steps = collect(env,policy,tid,seed+1000*i,mode)
            d = env.diagnostics
            last = d[-1]
            yield dict(task_id=tid,repo=env.task["repo"],status=env.status,actions=len(d),
                       invalid=sum(s["invalid"] for s in d),tool_tokens=env.retrieved,
                       generated_tokens=env.generated,discovery=env.phi,quality=last["quality"],
                       abstained=env.final==[],calls=env.calls,scorable=bool(env.gold),
                       latency=env.clock()-env.start,targets=len(env.gold),**issue_metrics(env),
                       prompt_tokens=sum(len(s["prompt_ids"]) for s in steps) if policy else None)
        finally:
            if hasattr(env,"close"):
                env.close()
