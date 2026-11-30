"""CPU tensor regression for the actual training loss, independent of model downloads."""
import unittest
from types import SimpleNamespace
from .training import Policy,grpo_update,sft_update


class OptimizerTest(unittest.TestCase):
    def test_action_mask_and_frozen_base(self):
        import torch
        class TinyPolicy(torch.nn.Module):
            device="cpu"
            def __init__(self):
                super().__init__()
                self.base=torch.nn.Embedding(7,5)
                self.base.requires_grad_(False)
                self.adapter=torch.nn.Linear(5,7,bias=False)
            def forward(self,input_ids,use_cache=False):
                return SimpleNamespace(logits=self.adapter(self.base(input_ids)))
        torch.manual_seed(8)
        model=TinyPolicy()
        base=model.base.weight.detach().clone()
        p=Policy(model,None)
        opt=torch.optim.AdamW(model.adapter.parameters(),lr=.01,weight_decay=0.)
        initial=model.adapter.weight.detach().clone()
        sft_update(p,opt,[1,2],[3,4])
        self.assertFalse(torch.equal(initial,model.adapter.weight))
        group=[]
        for ids,rewards in [([3,4],[.1,1]),([2],[0]),([3],[-.1]),([1],[.2,.4])]:
            trajectory=[]
            for reward in rewards:
                old=p.logprobs([1,2],ids).detach().tolist()
                self.assertEqual(len(old),len(ids))
                trajectory.append(dict(prompt_ids=[1,2],action_ids=ids,old_logprobs=old,reward=reward))
            group.append(trajectory)
        for mode in ("trajectory","action"):
            metrics=grpo_update(p,opt,group,mode)
            self.assertGreater(metrics["gradient_norm"],0)
        self.assertTrue(torch.equal(base,model.base.weight))
        self.assertIsNone(model.base.weight.grad)

