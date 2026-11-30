"""Connect a fresh, already mounted official SWE-gemma session to one episode."""
from collections.abc import Mapping
from contextlib import contextmanager
from .backend import OFFICIAL, Repository
from .env import LocalizationEnv


def bound_tools(registry):
    if isinstance(registry,Mapping):
        return {n:registry[n] for n in OFFICIAL}
    if isinstance(registry,(tuple,list)):
        values = {getattr(t,"name",getattr(t,"__name__","")):t for t in registry}
        return {n:values[n] for n in OFFICIAL}
    for method in ("get","resolve","get_tool"):
        resolve = getattr(registry,method,None)
        if callable(resolve):
            return {n:resolve(n) for n in OFFICIAL}
    raise TypeError("Pass a mapping of the four official tools from the task-bound registry")


def from_context(context, task, snapshot_commit, checkout, graph, embeddings, registry=None):
    if registry is None:
        registry = context.create_tools()
    return Repository(checkout,task,snapshot_commit,graph,embeddings,bound_tools(registry))


class SessionEnv(LocalizationEnv):
    """session_factory(public_task, snapshot_commit) returns a context manager yielding Repository."""
    def __init__(self,dataset,session_factory,**options):
        self.session_factory,self.session = session_factory,None
        super().__init__(dataset,self.open,**options)

    def open(self,task,commit):
        self.session = self.session_factory(task,commit)
        return self.session.__enter__()

    def close(self):
        if self.session is not None:
            session,self.session = self.session,None
            session.__exit__(None,None,None)

    def reset(self,**kwargs):
        self.close()
        try:
            return super().reset(**kwargs)
        except BaseException:
            self.close()
            raise

    def step(self,*args,**kwargs):
        try:
            result = super().step(*args,**kwargs)
        except BaseException:
            self.close()
            raise
        if self.done:
            self.close()
        return result

