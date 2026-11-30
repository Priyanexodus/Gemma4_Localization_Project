"""Six-action localization gym. Only observations are sent to the policy."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import time
import zipfile
from dataclasses import dataclass, asdict
from pathlib import PurePosixPath

from .backend import InvalidAction, require, safe
from .private_scorer import score

SCHEMA = {
    "search_text":"query:string, k:int",
    "search_similar_code":"query:string (symbol preferred), k:int",
    "get_code_neighbors":"symbol_id:string, max_nodes:int, relation_type?:string",
    "get_code_subgraph":"symbol_id:string, max_nodes:int, depth:int, relation_types?:list[string]",
    "read_file":"file:path, start_line:int, end_line:int (inclusive, 1-based)",
    "submit_localization":"locations:list[{operation:replace|delete|insert|new_file|delete_file|rename, file:path, symbol?:qualified name, start_line?:int, end_line?:int, insertion_anchor?:int (after old line), new_path?:path, evidence_ids:list[string], confidence?:number, reason?:string}]"
}

@dataclass(frozen=True)
class Limits:
    calls:int = 6
    attempts:int = 8
    tool_tokens:int = 8000
    generation:int = 2000
    prompt:int = 10000
    action:int = 512
    response:int = 1500
    seconds:float = 120
    final_seconds:float = 8
    tool_seconds:float = 10
    depth:int = 2
    nodes:int = 20
    k:int = 10
    lines:int = 100
    locations:int = 12
    submitted_lines:int = 300


class Dataset:
    def __init__(self, archive, labeled=True):
        with zipfile.ZipFile(archive) as z:
            def table(name):
                rows = [json.loads(line) for line in z.read(name).splitlines()]
                indexed = {row["task_id"]:row for row in rows}
                if len(indexed) != len(rows):
                    raise ValueError("duplicate task")
                return indexed
            self.tasks = {tid:{k:r[k] for k in ("task_id","repo","base_commit","problem_statement")}
                          for tid,r in table("public/tasks.jsonl").items()}
            self.status = table("private/task_status.jsonl")
            self.gold = {}
            if labeled:
                for tid,r in table("private/labels.jsonl").items():
                    if any(self.tasks[tid][k] != r[k] for k in ("repo","base_commit")):
                        raise ValueError("label identity mismatch")
                    self.gold[tid] = r["edit_targets"]
            self.splits = {s:list(table("private/splits/"+s+".jsonl")) for s in ("train","validation","test")}

    def snapshot_commit(self, tid):
        identity = self.status[tid].get("identity") or ""
        if identity.startswith("task_named_archive_commit_differs:"):
            return identity.split(":")[1]
        return self.tasks[tid]["base_commit"]


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",",":"))


def integer(n, lo, hi):
    require(type(n) is int and lo <= n <= hi)
    return n


def string(s, length=256):
    require(type(s) is str and 0 < len(s) <= length and "\x00" not in s)
    return s


def fields(obj, required, optional=()):
    require(type(obj) is dict and set(required) <= obj.keys() <= set(required)|set(optional))


def adjacent(anchor, length):
    return {i for i in (anchor, anchor+1) if 1 <= i <= length}


class LocalizationEnv:
    def __init__(self, dataset, open_repository, *, limits=Limits(), count_tokens=None,
                 discovery_weight=.15, redundancy_penalty=.02, clock=time.monotonic, prompt_size=None):
        self.data, self.open_repository, self.limits = dataset, open_repository, limits
        self.count = count_tokens or (lambda s: len(s.encode("utf8")))  # CPU conservative byte budget
        self.prompt_size = prompt_size or (lambda obs:self.count(dump(obs)))
        self.alpha, self.repeat_penalty, self.clock = discovery_weight, redundancy_penalty, clock
        self.done = True

    def reset(self, *, seed=None, options):
        tid = options["task_id"]
        self.task = copy.deepcopy(self.data.tasks[tid])
        self.repo = self.open_repository(dict(self.task), self.data.snapshot_commit(tid))
        self.gold = self.data.gold.get(tid) or []
        self.ledger, self.seen, self.diagnostics = [], set(), []
        self.source_lengths = {}
        self.attempts = self.calls = self.generated = self.retrieved = 0
        self.phi, self.final = 0., None
        self.done, self.status = False, "ready"
        self.start = self.clock()
        return self.observe(), {}

    def final_only(self):
        l = self.limits
        return (self.calls >= l.calls or self.attempts >= l.attempts-1 or
                self.generated >= l.generation-l.action or self.retrieved >= l.tool_tokens or
                self.clock()-self.start >= l.seconds-l.final_seconds)

    def observe(self):
        l = self.limits
        obs = dict(self.task, schema=SCHEMA, allowed=["submit_localization"] if self.final_only() else list(SCHEMA),
                   remaining=dict(calls=max(0,l.calls-self.calls), attempts=max(0,l.attempts-self.attempts),
                                  generated_tokens=max(0,l.generation-self.generated),
                                  tool_tokens=max(0,l.tool_tokens-self.retrieved)),
                   last_action_status=self.status,evidence=[],omitted_evidence=len(self.ledger))
        if self.prompt_size(obs) > l.prompt:
            raise RuntimeError("issue and schema exceed prompt budget")
        for row in reversed(self.ledger):
            obs["evidence"].insert(0,row)
            obs["omitted_evidence"] -= 1
            if self.prompt_size(obs) > l.prompt:
                obs["evidence"].pop(0)
                obs["omitted_evidence"] += 1
                break
        return copy.deepcopy(obs)

    def validate(self, name, a):
        if name.startswith("search_"):
            fields(a,("query","k"))
            string(a["query"])
            integer(a["k"],1,self.limits.k)
        elif name == "read_file":
            fields(a,("file","start_line","end_line"))
            require(safe(a["file"]) in self.repo.paths)
            first = integer(a["start_line"],1,2**31)
            integer(a["end_line"],first,first+self.limits.lines-1)
        elif name.startswith("get_code"):
            sub = name == "get_code_subgraph"
            fields(a,("symbol_id","max_nodes","depth") if sub else ("symbol_id","max_nodes"),
                   ("relation_types",) if sub else ("relation_type",))
            string(a["symbol_id"])
            integer(a["max_nodes"],1,self.limits.nodes)
            if sub:
                integer(a["depth"],1,self.limits.depth)
                rels = a.get("relation_types",[])
                require(type(rels) is list and len(rels)<=3)
                for rel in rels:
                    string(rel,64)
            elif a.get("relation_type") is not None:
                string(a["relation_type"],64)

    def predictions(self, a):
        fields(a,("locations",))
        rows = a["locations"]
        require(type(rows) is list and len(rows)<=self.limits.locations)
        result, total = [], 0
        evidence = {e["id"]:e for e in self.ledger}
        for r in rows:
            fields(r,("operation","file","evidence_ids"),("start_line","end_line","symbol","new_path",
                   "insertion_anchor","reason","confidence"))
            op, file = r["operation"], safe(r["file"])
            require(op in ("replace","delete","insert","delete_file","new_file","rename"))
            ids = r["evidence_ids"]
            require(type(ids) is list and 0<len(ids)<=len(evidence) and
                    all(type(i) is str and i in evidence for i in ids))
            refs = [evidence[i] for i in ids]
            existing = file in self.repo.paths
            require(existing == (op!="new_file"))
            dst = r.get("new_path")
            if op=="rename":
                require(safe(dst) not in self.repo.paths)
            else:
                require(dst is None)
            def parent_seen(p):
                return any(e.get("file") and PurePosixPath(e["file"]).parent==PurePosixPath(p).parent for e in refs)
            if op in ("new_file","rename"):
                dest = dst or file
                require(parent_seen(dest) and not any(p.startswith(dest+"/") for p in self.repo.paths))
            same = [e for e in refs if e.get("file")==file]
            require(same or op=="new_file")
            sym, anchor = r.get("symbol"), r.get("insertion_anchor")
            a1, b = r.get("start_line"), r.get("end_line")
            span = None
            if op in ("replace","delete","insert"):
                lines, symbols = self.repo.source(file)
                if op=="insert":
                    require(a1 is None and b is None)
                    needed = adjacent(integer(anchor,0,len(lines)),len(lines))
                else:
                    require(anchor is None)
                    integer(a1,1,len(lines))
                    integer(b,a1,min(len(lines),a1+self.limits.submitted_lines-1))
                    span, needed = [a1,b], set(range(a1,b+1))
                require(needed <= {e["line"] for e in same if e["kind"]=="source"})
                require(sym is None or (needed and all(symbols[i-1]==sym for i in needed)))
                total += len(needed)
            else:
                require(sym is None and anchor is None and a1 is None and b is None)
            if "confidence" in r:
                require(type(r["confidence"]) in (float,int) and 0<=r["confidence"]<=1)
            if "reason" in r:
                string(r["reason"],512)
            result.append(dict(operation=op,old_path=file if existing else None,new_path=dst or file,
                               old_span=span,symbol=sym,insertion_anchor=anchor))
        require(total<=self.limits.submitted_lines)
        return result

    def discovery(self):
        files = {e.get("file") for e in self.ledger}
        symbols = {(e.get("file"),e.get("symbol")) for e in self.ledger}
        covered = {(e["file"],e["line"]) for e in self.ledger if e["kind"]=="source"}
        gf = {g["old_path"] or g["new_path"] for g in self.gold}
        gs = {(g["old_path"],g["symbol"]) for g in self.gold if g.get("symbol")}
        edit = []
        for g in self.gold:
            p, op = g["old_path"], g["operation"]
            if op=="new_file":
                continue
            if op in ("rename","delete_file"):
                edit.append(p in files)
            elif p not in files:
                edit.append(False)
            else:
                if op=="insert":
                    needed = adjacent(g["insertion_anchor"],len(self.repo.source(p)[0]))
                else:
                    a,b = g["old_span"]
                    needed = range(a,b+1)
                edit.append(all((p,i) in covered for i in needed))
        parts = [(.2,len(files & gf)/len(gf))]
        if gs:
            parts.append((.3,len(symbols & gs)/len(gs)))
        if edit:
            parts.append((.5,sum(edit)/len(edit)))
        return sum(w*v for w,v in parts)/sum(w for w,v in parts)

    def step(self, raw, *, generated_tokens=None):
        if self.done:
            raise RuntimeError("reset required")
        l, final_only = self.limits,self.final_only()
        n = self.count(raw if type(raw) is str else dump(raw)) if generated_tokens is None else generated_tokens
        integer(n,0,2**31)
        self.attempts += 1
        self.generated += n
        invalid = repeat = terminal = False
        tokens, quality, phi = 0,{},self.phi
        reason = None
        try:
            if self.generated>l.generation or self.clock()-self.start>=l.seconds:
                reason = "budget"
            else:
                require(n<=l.action)
                obj = json.loads(raw) if type(raw) is str else raw
                fields(obj,("tool","arguments"))
                name, a = obj["tool"],obj["arguments"]
                require(type(name) is str and name in SCHEMA)
                if name=="submit_localization":
                    self.final = self.predictions(a)
                    quality = score(self.final,self.gold) if self.gold else {}
                    terminal,reason = True,"submitted"
                else:
                    require(not final_only)
                    self.validate(name,a)
                    self.calls += 1
                    pool = ThreadPoolExecutor(max_workers=1)
                    try:
                        deadline = min(l.tool_seconds,l.seconds-l.final_seconds-(self.clock()-self.start))
                        rows = pool.submit(self.repo.execute,name,a).result(timeout=max(.001,deadline))
                    finally:
                        pool.shutdown(wait=False,cancel_futures=True)
                    if name=="read_file":
                        self.source_lengths[a["file"]]=len(self.repo.source(a["file"])[0])
                    delivered = []
                    cap = min(l.response,l.tool_tokens-self.retrieved)
                    # Only credit complete evidence records visible in the next observation.
                    for row in rows:
                        row = dict(row,id="e"+str(len(self.ledger)+len(delivered)+1))
                        if self.count(dump(delivered+[row]))>cap:
                            break
                        delivered.append(row)
                    self.ledger.extend(delivered)
                    self.status = "ok"
                    visible = {e["id"] for e in self.observe()["evidence"]}
                    if delivered:
                        del self.ledger[-len(delivered):]
                    delivered = [e for e in delivered if e["id"] in visible]
                    for i,e in enumerate(delivered,len(self.ledger)+1):
                        e["id"]="e"+str(i)
                    self.ledger.extend(delivered)
                    tokens = self.count(dump(delivered)) if delivered else 0
                    self.retrieved += tokens
                    key = dump(obj)
                    repeat = key in self.seen
                    self.seen.add(key)
                    if self.gold:
                        phi = self.discovery()
        except (InvalidAction,json.JSONDecodeError,RecursionError):
            invalid = True
            self.status = "invalid_action"
            if final_only or self.attempts>=l.attempts:
                reason = "budget"
        except Exception as exc:
            reason = "infrastructure"
            self.private_error = repr(exc)
        if self.clock()-self.start>=l.seconds and not terminal and reason is None:
            reason = "budget"
        if reason:
            self.status = reason
        self.done = bool(reason)
        delta = phi-self.phi
        self.phi = phi
        reward = (quality.get("score",0)+self.alpha*delta-.1*min(1,(tokens+n)/(l.generation+l.tool_tokens))
                  -self.repeat_penalty*repeat-.05*invalid) if self.gold and reason!="infrastructure" else 0.
        self.diagnostics.append(dict(quality=quality,discovery=phi,reward=reward,invalid=invalid,
                                     redundant=repeat,tool_tokens=tokens,generated_tokens=n,reason=reason))
        return self.observe(),reward,terminal,bool(reason and not terminal),{}

