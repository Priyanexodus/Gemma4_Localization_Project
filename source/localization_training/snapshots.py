"""Read only the base blobs needed by the label compiler."""
import hashlib
import re
import subprocess
import tarfile
from pathlib import PurePosixPath

from labels import Invalid, safe_path


LIMIT = 32 * 1024 * 1024


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def decode(data):
    if len(data) > LIMIT or b"\0" in data:
        raise Invalid("binary_or_oversize_source")
    # Treat a UTF-8 BOM as an actual code point in diff context.
    return data.decode("utf-8").replace("\r\n", "\n")


def locate(root, row):
    repo_name = row["repo"].split("/")[-1]
    stems = [row["task_id"], repo_name+"_"+row["base_commit"], row["base_commit"]]
    for parent in (root/"snapshots", root):
        for stem in stems:
            for ext in ("", ".tgz", ".tar.gz", ".tar"):
                candidate = parent/(stem+ext)
                if candidate.exists():
                    return candidate
    raise Invalid("snapshot_missing")


def git_at(path, *args):
    return subprocess.run(["git", "--no-replace-objects", "-C", str(path), *args],
                          capture_output=True, check=False, timeout=60)


def checkout_files(path, sha, wanted):
    # Use committed blobs, including when the extracted worktree is dirty.
    if not (path/".git").exists():
        raise Invalid("snapshot_identity_unknown")
    head = git_at(path, "rev-parse", "--verify", "HEAD")
    if head.returncode:
        raise Invalid("snapshot_identity_unknown")
    if git_at(path, "cat-file", "-e", sha+"^{commit}").returncode:
        raise Invalid("snapshot_commit_mismatch: expected "+sha+"; HEAD "+head.stdout.decode().strip())
    listing = git_at(path, "ls-tree", "-r", "-z", sha)
    if listing.returncode:
        raise Invalid("unreadable_git_tree")
    blobs = {}
    for entry in listing.stdout.split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        name = name.decode("utf-8", "surrogateescape")
        if name in wanted:
            mode, kind, oid = meta.split()
            if kind != b"blob" or mode not in (b"100644", b"100755"):
                raise Invalid("unsupported_tree_entry")
            blob = git_at(path, "cat-file", "blob", oid.decode())
            if blob.returncode:
                raise Invalid("unreadable_git_blob")
            blobs[name] = decode(blob.stdout)
        elif any(p.startswith(name+"/") for p in wanted) and not meta.startswith(b"040000 "):
            raise Invalid("non_directory_path_component")
    return blobs, "git_commit_object"


def archive_files(path, sha, wanted, pin=None, task_id=None):
    content = {}
    refs = {}
    parents = {}
    seen_paths = set()
    with tarfile.open(path, "r|*") as archive:
        # Read only matching paths or Git identity metadata, never extract the tar.
        for member in archive:
            name = member.name.removeprefix("./").rstrip("/")
            if name in ("", "."):
                continue
            parts = PurePosixPath(name).parts
            if name.startswith("/") or ".." in parts or "\\" in name:
                raise Invalid("invalid_archive_path")
            top = parts[0]
            parents[top] = parents.get(top, True) and (len(parts)>1 or member.isdir())
            options = {name, "/".join(parts[1:])}
            relevant = options & wanted
            metadata = any(s in (".git/HEAD", ".git/packed-refs") or s.startswith(".git/refs/heads/")
                           for s in options)
            if any(p.startswith(s+"/") for p in wanted for s in options if s) and not member.isdir():
                # Apply only once the optional wrapper has been resolved.
                seen_paths.add(name)
            if relevant or metadata:
                if name in content or name in refs:
                    raise Invalid("duplicate_archive_path")
                if not member.isfile():
                    seen_paths.add(name)
                    continue
                if member.size > LIMIT:
                    raise Invalid("oversize_archive_member")
                stream = archive.extractfile(member)
                data = stream.read()
                if metadata:
                    refs[name] = data
                if relevant:
                    content[name] = data
        archive_commit = archive.pax_headers.get("comment")
    prefix = ""
    if len(parents) == 1 and next(iter(parents.values())):
        top = next(iter(parents))
        # A source tree may itself contain only one package at the root.
        if any(n.startswith(top+"/.git/") for n in refs) or (
                top in {path.name.split(".tar")[0].removesuffix(".tgz"), sha}
                and not (set(content) & wanted)):
            prefix = top+"/"
    def rel(n):
        return n[len(prefix):] if n.startswith(prefix) else None
    if any(rel(n) == p or p.startswith((rel(n) or "\0")+"/") for n in seen_paths for p in wanted):
        raise Invalid("unsupported_archive_entry")
    refs = {rel(n): b for n, b in refs.items()}
    identity = refs.get(".git/HEAD", b"").decode().strip()
    if identity.startswith("ref: "):
        ref = identity[5:]
        safe_path(ref)
        detached = refs.get(".git/"+ref, b"").decode().strip()
        if not detached:
            for line in refs.get(".git/packed-refs", b"").decode().splitlines():
                if line.endswith(" "+ref):
                    detached = line.split()[0]
                    break
        identity = detached
    claims = [s for s in (identity, archive_commit) if s and re.fullmatch("[a-fA-F0-9]{40}", s)]
    if any(s.lower() != sha for s in claims):
        # The official mount identifies snapshots by task ID. Its internal Git
        # commit can differ from the upstream base commit. Validate every patch
        # hunk against the supplied source before accepting labels.
        if not task_id or path.name not in {task_id+".tgz", task_id+".tar.gz", task_id+".tar"}:
            raise Invalid("snapshot_commit_mismatch: expected "+sha+"; archive "+",".join(claims))
        method = "task_named_archive_commit_differs:"+",".join(claims)
    elif claims:
        method = "archive_commit_metadata"
    elif pin and pin.get("base_commit") == sha and pin.get("sha256") == digest_file(path):
        method = "pinned_archive_digest"
    else:
        raise Invalid("snapshot_identity_unknown")
    return {rel(n): decode(b) for n,b in content.items() if rel(n) in wanted}, method


def load_files(path, sha, wanted, pin=None, task_id=None):
    if path.is_dir():
        return checkout_files(path, sha, wanted)
    return archive_files(path, sha, wanted, pin, task_id)
