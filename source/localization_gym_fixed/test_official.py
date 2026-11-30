"""Live wheel integration, on a generated repository with matching graph and embeddings."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from . import SessionEnv
from .experiment import action
from .host import session


class WheelIntegration(unittest.TestCase):
    def test_complete_episode(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            assets=Path(tmp)
            root=assets/"snapshots"/"fixture"
            root.mkdir(parents=True)
            subprocess.run(["git","init","-q",str(root)],check=True)
            (root/"demo.py").write_bytes(b"def second():\n    return 4\n\ndef first():\n    return second()\n")
            def git(*args):
                return subprocess.check_output(["git","-C",str(root),*args]).decode().strip()
            git("add","demo.py")
            git("-c","user.name=fixture","-c","user.email=fixture@example.org","commit","-qm","base")
            sha=git("rev-parse","HEAD")
            stem="demo_"+sha
            for d in ["graphs","embeddings"]:
                (assets/d).mkdir()
            nodes=["demo.first","demo.second"]
            graph=dict(directed=True,multigraph=True,graph={"repo_name":stem},
                       nodes=[dict(id=n,name=n,text=n) for n in nodes],
                       edges=[dict(source=nodes[0],target=nodes[1],type="calls",key=0)])
            (assets/"graphs"/(stem+".json")).write_text(json.dumps(graph))
            np.savez(assets/"embeddings"/(stem+".npz"),**{n:np.array([1.,i],dtype=np.float32) for i,n in enumerate(nodes)})
            task=dict(task_id="fixture",repo="org/demo",base_commit=sha,problem_statement="Inspect second.")
            gold=dict(operation="replace",old_path="demo.py",new_path="demo.py",old_span=[2,2],symbol=nodes[1])
            data=SimpleNamespace(tasks={"fixture":task},gold={"fixture":[gold]},snapshot_commit=lambda _:sha)
            with patch.dict(os.environ,LOCALIZATION_ASSETS=str(assets)):
                env=SessionEnv(data,session)
                env.reset(options={"task_id":"fixture"})
                for a in [action("search_text",query="second",k=2),
                          action("search_similar_code",query=nodes[0],k=1),
                          action("get_code_neighbors",symbol_id=nodes[0],max_nodes=2),
                          action("get_code_subgraph",symbol_id=nodes[0],depth=1,max_nodes=2),
                          action("read_file",file="demo.py",start_line=2,end_line=2)]:
                    o,_,_,_,_=env.step(a)
                    self.assertEqual(o["last_action_status"],"ok",getattr(env,"private_error",None))
                self.assertTrue(any(e["kind"]=="edge" for e in o["evidence"]))
                source=o["evidence"][-1]
                self.assertEqual(source["text"],"    return 4")
                _,_,terminated,truncated,_=env.step(action("submit_localization",locations=[
                    dict(operation="replace",file="demo.py",start_line=2,end_line=2,symbol=nodes[1],
                         evidence_ids=[source["id"]])]))
                self.assertTrue(terminated and not truncated)
                self.assertEqual(env.diagnostics[-1]["quality"]["score"],1.)

