"""Default Kaggle host for SWE-gemma 0.2.11. No repair container or shell capability."""
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from contextlib import contextmanager,ExitStack
from pathlib import Path
from .backend import Repository, safe


class BlobTransport:
    """Only transport method used by official workspace.read_file."""
    def __init__(self,root,commit):
        self.root,self.commit=root,commit

    def copy_from(self,container_id,source,destination):
        file=safe(Path(source).relative_to(Path("/workspace").resolve()).as_posix())
        spec=self.commit+":"+file
        # The gym already requires a tracked regular blob and bounds its size.
        with open(destination,"wb") as out:
            subprocess.run(["git","--no-replace-objects","-C",str(self.root),"cat-file","blob",spec],
                           stdout=out,stderr=subprocess.PIPE,check=True,timeout=10)


def unpack_git(archive,root,commit):
    """Materialize Git objects only. Never install hooks, config, links or working-tree files."""
    subprocess.run(["git","init","-q",str(root)],check=True)
    total=0
    with tarfile.open(archive,"r|*") as tar:
        for member in tar:
            path=member.name.removeprefix("./")
            match=re.fullmatch(r"(?:[^/]+/)?\.git/(objects/(?:[0-9a-f]{2}/[0-9a-f]{38}|pack/pack-[0-9a-f]{40}\.(?:idx|pack)))",path)
            if not match:
                continue
            total+=member.size
            if not member.isfile() or total>2**31:
                raise ValueError("invalid snapshot object archive")
            dest=root/".git"/match.group(1)
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open("xb") as out:
                shutil.copyfileobj(tar.extractfile(member),out)
    if not re.fullmatch("[a-f0-9]{40}",commit):
        raise ValueError("invalid pinned commit")
    subprocess.run(["git","-C",str(root),"cat-file","-e",commit+"^{commit}"],check=True)
    (root/".git"/"HEAD").write_text(commit+"\n",encoding="ascii")


@contextmanager
def session(task,commit):
    from swegemma.context import SwegemmaContext
    data=Path(os.environ["LOCALIZATION_ASSETS"]).resolve(strict=True)
    tid=safe(task["task_id"])
    if "/" in tid:
        raise ValueError("invalid task id")
    stem=task["repo"].split("/")[-1]+"_"+task["base_commit"]
    graph=data/"graphs"/(stem+".json")
    emb=data/"embeddings"/(stem+".npz")
    if not (graph.is_file() and emb.is_file()):
        raise FileNotFoundError(f"Missing commit-matched indexes for {tid}: {stem}")
    with ExitStack() as stack:
        root=data/"snapshots"/tid
        if not root.is_dir():
            archive=next((p for ext in (".tgz",".tar.gz",".tar") if
                          (p:=data/"snapshots"/(tid+ext)).is_file()),None)
            if archive is None:
                raise FileNotFoundError(f"Missing snapshot for {tid}")
            root=Path(stack.enter_context(tempfile.TemporaryDirectory()))/"snapshot"
            unpack_git(archive,root,commit)
        # Supplying exact file paths prevents graph loader fallback to another commit.
        ctx=SwegemmaContext(task=dict(task),repo=task["repo"],task_id=tid,
                            graph_dir=str(graph),embeddings_dir=str(emb),max_time_minutes=3,
                            max_tool_calls=512)
        ctx.docker=BlobTransport(root,commit)
        ctx.start_agent_session()
        stack.callback(ctx.stop_agent_session)
        yield Repository(root,task,commit,graph,emb,ctx.create_tools())

