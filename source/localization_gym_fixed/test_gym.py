"""Offline contract tests. Bound callables here are fixtures, never runtime fallbacks."""
from contextlib import contextmanager
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from . import Dataset, Limits, LocalizationEnv, SessionEnv
from .backend import Repository
from .experiment import action
from .training import advantages


class GymTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temp.name)
        cls.file="pkg/mod.py"
        cls.text="def hello():\n    return 1\n"
        (cls.root/"pkg").mkdir()
        (cls.root/cls.file).write_bytes(cls.text.encode())
        def git(*args):
            return subprocess.check_output(["git","-C",str(cls.root),*args]).decode().strip()
        git("init","-q")
        git("add","pkg/mod.py")
        git("-c","user.name=test","-c","user.email=test@example.org","commit","-qm","fixture")
        cls.sha=git("rev-parse","HEAD")
        cls.graph=cls.root/("demo_"+cls.sha+".json")
        cls.emb=cls.graph.with_suffix(".npz")
        cls.graph.write_text("{}")
        cls.emb.write_bytes(b"fixture")
        cls.task=dict(task_id="t",repo="demo/demo",base_commit=cls.sha,problem_statement="hello")
        cls.gold=dict(old_path=cls.file,new_path=cls.file,old_span=[2,2],operation="replace",
                      symbol="pkg.mod.hello",insertion_anchor=None)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.calls=[]
        def read(filepath,start_line,end_line):
            self.calls.append(("read",filepath))
            return json.dumps(dict(status="ok",filepath=filepath,start_line=start_line,end_line=end_line,
                             total_lines=2,content="\n".join(self.text.splitlines()[start_line-1:end_line])))
        def semantic(query,k):
            self.calls.append(("semantic",query))
            return {"status":"ok","results":[{"node_name":"pkg.mod.hello","code":"UNDELIVERED"}]}
        def neighbors(node,edge_type,max_neighbors):
            self.calls.append(("neighbors",node))
            return {"status":"ok","neighbors":["pkg.mod.hello"]}
        def subgraph(nodes):
            self.calls.append(("subgraph",nodes))
            return {"status":"ok","nodes":nodes,"edges":[]}
        self.tools=dict(read_file=read,search_similar_code=semantic,get_code_neighbors=neighbors,
                        get_code_subgraph=subgraph)
        self.data=SimpleNamespace(tasks={"t":self.task},gold={"t":[self.gold]},snapshot_commit=lambda _:self.sha)
        self.env=self.make()
        self.reset()

    def repo(self,t,c):
        return Repository(self.root,t,c,self.graph,self.emb,self.tools)

    def make(self,**opts):
        return LocalizationEnv(self.data,self.repo,**opts)

    def reset(self):
        self.env.reset(options={"task_id":"t"},seed=7)

    def read(self):
        return action("read_file",file=self.file,start_line=2,end_line=2)

    def submit(self,id,**change):
        row=dict(operation="replace",file=self.file,start_line=2,end_line=2,symbol="pkg.mod.hello",
                 evidence_ids=[id])
        row.update(change)
        return action("submit_localization",locations=[row])

    def test_official_flow_and_source(self):
        o,r,_,_,_=self.env.step(action("search_similar_code",query="hello",k=2))
        self.assertEqual(self.env.phi,.5)
        self.assertNotIn("UNDELIVERED",str(o))
        self.env.step(self.submit("e1"))
        self.assertFalse(self.env.done)
        o,r1,*_=self.env.step(self.read())
        self.assertEqual(self.env.phi,1.)
        _,r2,*_=self.env.step(self.read())
        self.assertLess(r2,r1)
        self.env.step(self.submit("e2"))
        self.assertEqual(self.env.diagnostics[-1]["quality"]["score"],1.)
        with self.assertRaises(RuntimeError):
            self.env.step(self.read())

    def test_lexical_and_graph(self):
        o,*_=self.env.step(action("search_text",query="hello",k=2))
        self.assertEqual(o["evidence"][0]["file"],self.file)
        self.env.step(action("get_code_neighbors",symbol_id="hello",max_nodes=2))
        self.env.step(action("get_code_subgraph",symbol_id="hello",max_nodes=2,depth=1))
        self.assertEqual([c[0] for c in self.calls],["neighbors","neighbors","subgraph"])

    def test_hidden_reward_and_independence(self):
        def replay():
            self.reset()
            return [self.env.step(a)[0] for a in [self.read(),action("submit_localization",locations=[])]]
        with_gold=replay()
        self.assertEqual(self.env.diagnostics[-1]["quality"]["score"],0.)
        self.data.gold={}
        self.assertEqual(with_gold,replay())
        self.assertTrue(all(s["reward"]==0 for s in self.env.diagnostics))
        other=self.make()
        other.reset(options={"task_id":"t"})
        self.assertFalse(other.ledger)
        self.assertTrue(self.env.ledger)

    def test_invalid_and_final_reserve(self):
        self.env=self.make(limits=Limits(calls=1))
        self.reset()
        for a in ("bad",action("run_command",command="ls"),action("read_file",file="../x",start_line=1,end_line=2),
                  action("get_code_subgraph",symbol_id="hello",depth=3,max_nodes=2),self.submit("bogus")):
            o,_,t,tr,_=self.env.step(a)
            self.assertEqual(o["last_action_status"],"invalid_action")
            self.assertFalse(t or tr)
        o,*_=self.env.step(self.read())
        self.assertEqual(o["allowed"],["submit_localization"])
        _,_,t,tr,_=self.env.step(self.submit("e1",symbol="wrong"))
        self.assertTrue(tr and not t)
        self.reset()
        self.env.step(self.read())
        _,_,t,tr,_=self.env.step(action("submit_localization",locations=[]))
        self.assertTrue(t and not tr)

    def test_corrupt_official_read_is_infra(self):
        self.tools["read_file"]=lambda **kw:dict(status="ok",content="other",filepath=self.file,
                                                  start_line=2,end_line=2,total_lines=2)
        self.reset()
        o,r,t,tr,_=self.env.step(self.read())
        self.assertTrue(tr and not t)
        self.assertEqual((o["last_action_status"],r),("infrastructure",0))

    def test_operations_and_budget(self):
        self.env.step(action("read_file",file=self.file,start_line=1,end_line=2))
        for op,extra in [("insert",{"insertion_anchor":0}),("insert",{"insertion_anchor":2}),
                         ("delete_file",{}),("rename",{"new_path":"pkg/other.py"}),
                         ("new_file",{"file":"pkg/new.py"})]:
            p=dict(operation=op,file=self.file,evidence_ids=["e1","e2"])
            p.update(extra)
            self.assertEqual(self.env.predictions({"locations":[p]})[0]["operation"],op)
        self.env.step(self.read(),generated_tokens=2001)
        self.assertEqual(self.env.status,"budget")

    def test_session_teardown(self):
        closed=[]
        @contextmanager
        def factory(t,c):
            try:
                yield self.repo(t,c)
            finally:
                closed.append(True)
        self.env=SessionEnv(self.data,factory)
        self.reset()
        self.env.step(action("submit_localization",locations=[]))
        self.assertEqual(closed,[True])

    def test_advantage_alignment(self):
        group=[[{"reward":v} for v in seq] for seq in [[1,1],[2],[0,0,0],[4,1]]]
        a,zero=advantages(group,"action")
        self.assertFalse(zero)
        self.assertEqual(list(map(len,a)),[2,1,3,2])
        self.assertNotEqual(a[0][0],a[0][1])
        self.assertEqual(advantages([[{"reward":1}]]*4)[0],[[0.]]*4)


if __name__=="__main__":
    unittest.main()

