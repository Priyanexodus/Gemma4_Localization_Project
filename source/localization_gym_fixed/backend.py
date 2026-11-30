"""Trusted host bridge. Pass fresh official bound callables for each episode."""
import json
import re
import subprocess
from pathlib import Path
from functools import lru_cache

from .labels import owners

OFFICIAL = ("read_file", "search_similar_code", "get_code_neighbors", "get_code_subgraph")


class InvalidAction(ValueError):
    pass


def require(ok):
    if not ok:
        raise InvalidAction("invalid action")


def safe(path):
    require(type(path) is str and len(path) <= 512 and
            all(p and not p.startswith(".") for p in path.split("/")) and
            not re.search(r'[\\:\x00-\x1f]', path))
    return path


class Repository:
    """Host mirror of the same snapshot mounted by the official harness."""
    def __init__(self, root, task, snapshot_commit, graph, embeddings, tools):
        self.root = Path(root).resolve(strict=True)
        self.repo_name = task["repo"]
        self.commit = self.git("rev-parse", "HEAD").decode().strip()
        if self.commit != snapshot_commit or not re.fullmatch("[a-f0-9]{40}", self.commit):
            raise RuntimeError("snapshot identity mismatch")
        # Kaggle names indexes by upstream base commit, and may repackage the
        # same snapshot with a different Git HEAD. Stage 1 recorded that HEAD.
        stem = task["repo"].split("/")[-1] + "_" + task["base_commit"]
        for path, suffix in ((graph, ".json"), (embeddings, ".npz")):
            if Path(path).name != stem + suffix or not Path(path).is_file():
                raise RuntimeError("missing or mismatched task index")
        self.tools = {name: getattr(tools[name], "func", tools[name]) for name in OFFICIAL}
        if not all(callable(fn) for fn in self.tools.values()):
            raise RuntimeError("unbound official tools")
        self.paths = set()
        for row in self.git("ls-tree", "-rz", self.commit).split(b"\0"):
            if row.startswith((b"100644 blob ", b"100755 blob ")):
                path = row.split(b"\t", 1)[1].decode("utf8", "surrogateescape")
                try:
                    self.paths.add(safe(path))
                except InvalidAction:
                    pass
        self.source = lru_cache(maxsize=16)(self._source)

    def git(self, *args, allow_empty=False):
        p = subprocess.run(["git", "--no-replace-objects", "-C", str(self.root), *args],
                           capture_output=True, timeout=12)
        if p.returncode and not (allow_empty and p.returncode == 1):
            raise RuntimeError("snapshot unavailable")
        return p.stdout

    def _source(self, file):
        require(safe(file) in self.paths)
        spec = self.commit + ":" + file
        require(int(self.git("cat-file", "-s", spec)) <= 2**21)
        try:
            raw = self.git("cat-file", "blob", spec).decode().replace("\r\n", "\n")
        except UnicodeError as exc:
            raise InvalidAction("unsupported text encoding") from exc
        require("\0" not in raw)
        lines = raw.split("\n")
        if lines[-1] == "":
            lines.pop()
        return lines, owners(file, raw, len(lines))

    def resolve_node(self, node):
        # Resolve unique full/suffix module names against tracked Python paths.
        if type(node) is not str or len(node) > 512:
            return {}
        node = node.removeprefix(self.repo_name+";")
        bits = node.split(".")
        for end in range(len(bits), 0, -1):
            mod = "/".join(bits[:end])
            suffixes = (mod + ".py", mod + "/__init__.py")
            matches = [p for p in self.paths if any(p == s or p.endswith("/"+s) for s in suffixes)]
            if len(matches) != 1:
                continue
            path = matches[0]
            matches = {s for s in self.source(path)[1] if s and (s == node or s.endswith("."+node))}
            if len(matches) == 1:
                symbol = matches.pop()
                rows = [i for i,s in enumerate(self.source(path)[1],1) if s==symbol]
                return {"file": path, "symbol": symbol,"span":[rows[0],rows[-1]]}
        return {}

    def official(self, name, **args):
        result = self.tools[name](**args)
        if isinstance(result, str):
            result = json.loads(result)
        if result.get("status") != "ok":
            if result.get("error_type") in {"ValidationError", "FileNotFoundError", "NodeNotFound"}:
                raise InvalidAction("rejected arguments")
            raise RuntimeError("official tool unavailable")
        return result

    def execute(self, name, a):
        if name == "search_text":
            # Fixed git argv, literal query, committed tracked files only.
            raw = self.git("grep", "-I", "-l", "-z", "-F", "-e", a["query"], self.commit,
                           "--", allow_empty=True)
            paths = (v.partition(b":")[2].decode("utf8", "replace") for v in raw.split(b"\0"))
            result = []
            for p in paths:
                if p not in self.paths:
                    continue
                try:
                    lines,symbols = self.source(p)
                except InvalidAction:
                    continue
                hit = next((i for i,s in enumerate(lines) if a["query"] in s),None)
                if hit is not None:
                    result.append({"kind":"candidate","file":p,"symbol":symbols[hit],"span":[hit+1,hit+1]})
                if len(result)==a["k"]:
                    break
            return result
        if name == "read_file":
            file, start, end = a["file"], a["start_line"], a["end_line"]
            lines, symbols = self.source(file)
            require(end <= len(lines) or (not lines and start == end == 1))
            r = self.official(name, filepath=file, start_line=start, end_line=end)
            data = r["content"].replace("\r\n","\n")
            stop = r["end_line"]
            expected = "\n".join(lines[start-1:stop])
            if (r["filepath"].removeprefix("/workspace/") != file or r["start_line"] != start
                    or not (start-1 <= stop <= end) or r["total_lines"] != len(lines)
                    or not (data == expected or (r.get("is_truncated") and expected.startswith(data)))):
                raise RuntimeError("harness source disagrees with pinned blob")
            # 0.2.11 can clip the final line by character without adjusting end_line.
            returned = data.split("\n") if stop >= start else []
            rows = [{"kind":"source","file":file,"line":i,"text":line,
                     "symbol":symbols[i-1]} for i,line in enumerate(returned,start)
                    if line == lines[i-1]]
            return rows or [{"kind":"path","file":file}]
        if name == "search_similar_code":
            r = self.official(name, **a)
            nodes = [x["node_name"] for x in r["results"][:a["k"]]]
            edges = []
        elif name == "get_code_neighbors":
            r = self.official(name, node=a["symbol_id"], edge_type=a.get("relation_type"),
                                    max_neighbors=a["max_nodes"])
            nodes, edges = r["neighbors"][:a["max_nodes"]], []
        else:
            cap = a["max_nodes"]
            nodes = [a["symbol_id"]]
            frontier = nodes[:]
            relations = a.get("relation_types") or [None]
            for _ in range(a["depth"]):
                following = []
                for node in frontier:
                    for relation in relations:
                        if len(nodes) >= cap:
                            break
                        out = self.official("get_code_neighbors", node=node, edge_type=relation,
                                                  max_neighbors=cap-len(nodes))
                        for neighbor in out["neighbors"]:
                            if neighbor not in nodes and len(nodes) < cap:
                                nodes.append(neighbor)
                                following.append(neighbor)
                frontier = following
            r = self.official(name, nodes=nodes)
            nodes = r["nodes"][:cap]
            edges = [{"kind":"edge", "from":e["from"], "to":e["to"], "type":e["type"]}
                     for e in r["edges"] if e["from"] in nodes and e["to"] in nodes
                     and (None in relations or e["type"] in relations)][:cap]
        return [{"kind":"candidate","node":n.removeprefix(self.repo_name+";"), **self.resolve_node(n)}
                for n in nodes] + edges

