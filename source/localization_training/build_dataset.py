"""Stage 1. Build an immutable CPU dataset bundle from the competition mount."""
import argparse
import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

from labels import Invalid, compile_change, parse_patch
from snapshots import digest_file, load_files, locate


VERSION = "localization-1.1"
SPLITS = ("train", "validation", "test")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def issue_excerpt(issue):
    # Only explicitly marked descriptions of the problem are carried over from
    # PR bodies. Headings or paragraphs describing the proposed fix end a section.
    lines = [s.strip() for s in issue.splitlines()]
    first = next(i for i,s in enumerate(lines) if s)
    kept = [lines[first]]
    active = False
    for s in lines[first+1:]:
        if re.match(r"^#{1,6}\s|^\*\*[^*]+\*\*:?$",s):
            heading = s.strip("#*: ").casefold()
            active = heading in {"problem","current behavior","expected behavior","actual behavior",
                                 "observed behavior","bug description","problem statement"}
            if active:
                kept += ["",s]
        elif active:
            if re.search(r"https?://|<!--|\x60\x60\x60|^diff --git|^@@|\b(?:this pr|pull request|proposed fix)\b",s,re.I):
                active = False
            else:
                kept.append(s)
    return "\n".join(kept).strip()


def public_record(task):
    tid, repo, commit, issue = (task[k] for k in ("instance_id","repo","base_commit","problem_statement"))
    if (not re.fullmatch(r"[\w-]+", tid) or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
            or any(s in {".",".."} for s in repo.split("/"))
            or not re.fullmatch(r"[a-f0-9]{40}", commit) or not issue.strip()):
        raise ValueError("Invalid task identity or empty issue")
    # These records include PR bodies, AI transcripts and post-fix descriptions.
    return dict(task_id=tid, repo=repo, base_commit=commit, problem_statement=issue_excerpt(issue))


def shingles(text):
    tokens = re.findall(r"\w+|[^\w\s]", text.casefold())
    return {tuple(tokens[i:i+5]) for i in range(len(tokens)-4)}


def leakage_signature(task):
    # The private patch is used only for grouping and never for the observation.
    patch = task.get("patch") or ""
    code = [" ".join(line[1:].split()) for line in patch.splitlines()
            if line.startswith(("+","-")) and not line.startswith(("+++ ","--- "))]
    issue = task["problem_statement"]
    prs = set(re.findall(r"github\.com/([\w.-]+/[\w.-]+/pull/\d+)\b", issue.casefold()))
    tid = task["instance_id"]
    if tid.rpartition("_")[2].isdigit():
        prs.add(task["repo"].casefold()+"/pull/"+tid.rpartition("_")[2])
    title = " ".join(issue.strip().splitlines()[0].casefold().split())
    return title, prs, shingles("\n".join(code)), digest("\n".join(code)) if code else None


def split_plan(tasks, validation_repo, test_repo):
    if validation_repo.casefold() == test_repo.casefold():
        raise ValueError("Validation and test repositories must differ")
    def assign(repo):
        if repo.casefold() == test_repo.casefold():
            return "test"
        return "validation" if repo.casefold() == validation_repo.casefold() else "train"
    proposed = [assign(t["repo"]) for t in tasks]
    signatures = [leakage_signature(t) for t in tasks]
    held_out = set()
    collisions = []
    for i, (title, prs, code, fingerprint) in enumerate(signatures):
        for j in range(i):
            if proposed[i] == proposed[j]:
                continue
            other_title, links, other_code, other_fp = signatures[j]
            if title == other_title or prs & links or (fingerprint and fingerprint == other_fp):
                reason = "shared_title_pr_or_patch"
            elif min(len(code), len(other_code)) >= 15 and len(code & other_code) >= 0.8*len(code | other_code):
                reason = "similar_changed_code"
            else:
                continue
            # Never move a held-out example into training. Withhold both endpoints.
            ids = [tasks[k]["instance_id"] for k in (i,j)]
            held_out.update(ids)
            collisions.append(dict(tasks=ids, reason=reason))
    return dict(zip((t["instance_id"] for t in tasks), proposed)), held_out, collisions


def jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True)+"\n")


def compile_cached(row, patch, changes, files, cache):
    identity = [VERSION, row["repo"], row["base_commit"], row["task_id"], digest(patch),
                sorted((name,digest(content)) for name,content in files.items())]
    key = digest(json.dumps(identity))
    entry = cache/(key+".json")
    if entry.exists():
        try:
            payload = json.loads(entry.read_bytes())
            if payload["checksum"] == digest(json.dumps(payload["targets"])) and payload["targets"]:
                return key, payload["targets"]
        except (KeyError, ValueError, TypeError):
            pass
    targets = [target for change in changes for target in compile_change(change, files)]
    if not targets:
        raise Invalid("no_scorable_targets")
    with tempfile.NamedTemporaryFile(mode="w", dir=cache, encoding="utf-8", delete=False) as f:
        json.dump(dict(targets=targets, checksum=digest(json.dumps(targets))), f)
    os.replace(f.name, entry)
    return key, targets


def is_test(path):
    parts = path.lower().split("/")
    return any(p in {"tests","test","testing"} for p in parts) or parts[-1].startswith("test_") or parts[-1].endswith("_test.py")


def build(root, output, cache, validation_repo="psf/requests", test_repo="Textualize/rich", progress=False):
    root, output, cache = map(lambda p: Path(p).resolve(), (root,output,cache))
    if output.exists():
        raise FileExistsError(f"Output already exists. Select a fresh output path: {output}")
    if output.is_relative_to(root) or cache.is_relative_to(root) or cache.is_relative_to(output):
        raise ValueError("Keep output and private cache outside the input tree, and cache outside output")
    tasks_path = root/"tasks.jsonl"
    tasks = [json.loads(s) for s in tasks_path.read_text(encoding="utf-8-sig").split("\n") if s.strip()]
    if not tasks:
        raise ValueError("Empty task registry")
    public = [public_record(task) for task in tasks]
    if len({r["task_id"] for r in public}) != len(tasks):
        raise ValueError("Duplicate task IDs")
    splits, blocked, collisions = split_plan(tasks, validation_repo, test_repo)
    pins_file = root/"snapshot_sha256.json"
    pins = json.loads(pins_file.read_bytes()) if pins_file.exists() else {}
    ops, reasons, index, labels = Counter(), Counter(), [], []
    parsed = test_only = 0
    eligible = {s: [] for s in SPLITS}
    cache.mkdir(parents=True, exist_ok=True)
    for task,row in zip(tasks,public):
        tid = row["task_id"]
        status = dict(task_id=tid, split=splits[tid])
        try:
            patch = task.get("patch")
            if not patch:
                raise Invalid("unlabeled")
            changes = parse_patch(patch)
            parsed += 1
            wanted = {p for c in changes for p in (c.old,c.new) if p}
            path = locate(root, row)
            files, method = load_files(path,row["base_commit"],wanted,pins.get(tid),tid)
            key, targets = compile_cached(row,patch,changes,files,cache)
            labels.append(dict(task_id=tid, base_commit=row["base_commit"], repo=row["repo"],
                               compiler=VERSION, cache_key=key, edit_targets=targets))
            ops.update(t["operation"] for t in targets)
            tests = all(is_test(t["old_path"] or t["new_path"]) for t in targets)
            test_only += tests
            status.update(identity=method, snapshot=path.relative_to(root).as_posix(), test_only=tests)
            if tid in blocked:
                raise Invalid("split_leakage_review")
            eligible[splits[tid]].append(tid)
            status["status"] = "eligible"
        except (Invalid, UnicodeError, tarfile.TarError, EOFError) as exc:
            reason = str(exc) if isinstance(exc,Invalid) else type(exc).__name__
            reasons[reason.split(":")[0]] += 1
            status.update(status="excluded",reason=reason)
        index.append(status)
        if progress and (len(index) % 10 == 0 or len(index) == len(tasks)):
            print(f"{len(index)}/{len(tasks)} accounted for; {len(labels)} verified label rows", flush=True)
    summary = dict(compiler=VERSION, input_sha256=digest_file(tasks_path), registered=len(tasks),
                   parsed_patches=parsed, verified_label_rows=len(labels), test_only=test_only,
                   identity_methods=dict(Counter(r.get("identity","").split(":")[0] for r in index if r.get("identity"))),
                   eligible={s:len(ids) for s,ids in eligible.items()}, excluded=dict(reasons),
                   operations=dict(ops), proposed_splits=dict(Counter(splits.values())),
                   title_only=sum("\n" not in row["problem_statement"] for row in public),
                   validation_repo=validation_repo, test_repo=test_repo, cross_split_flags=len(collisions))
    assert sum(summary["eligible"].values())+sum(reasons.values()) == len(tasks)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=output.parent, prefix=".dataset-"))
    try:
        for folder in ("public","private","private/splits"):
            (staging/folder).mkdir()
        jsonl(staging/"public/tasks.jsonl", public)
        jsonl(staging/"private/labels.jsonl", labels)
        jsonl(staging/"private/task_status.jsonl", index)
        jsonl(staging/"private/split_flags.jsonl", collisions)
        for s,ids in eligible.items():
            jsonl(staging/"private/splits"/(s+".jsonl"), ({"task_id":tid} for tid in ids))
        (staging/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--validation-repo", default="psf/requests")
    parser.add_argument("--test-repo", default="Textualize/rich")
    args = parser.parse_args()
    report = build(args.input, args.output, args.cache or args.output.parent/"private_label_cache",
                   args.validation_repo,args.test_repo,progress=True)
    print(json.dumps(report,indent=2))
