"""Fixed CLI entry point for the localization gym.

Changes from original:
  - SFT uses offline multi-epoch training with shuffled replay buffer
  - Cosine LR schedule + weight decay for SFT
  - KL regularization enabled by default for GRPO (--kl 0.01)
  - Temperature diversity flag for GRPO rollouts (--diverse-temps)
  - New --epochs and --weight-decay arguments
"""
import argparse
import importlib
import json
import random
from pathlib import Path

from . import Dataset, Limits, SessionEnv
from .experiment import evaluate, warmup_episode, collect_teacher_examples
from .training import load_policy, run_groups, sft_update


def run(args):
    dataset = Dataset(args.dataset)
    if args.stage=="audit":
        print(json.dumps(dict(public=len(dataset.tasks),labeled=len(dataset.gold),
            splits={s:len(v) for s,v in dataset.splits.items()},
            excluded=sorted(set(dataset.tasks)-set(dataset.gold))),indent=2))
        return
    if not args.session:
        raise SystemExit("--session MODULE:FACTORY must open a fresh official task session")
    module,name = args.session.split(":")
    factory = getattr(importlib.import_module(module),name)
    training = args.stage in ("sft","grpo","action")
    split = args.split or ("train" if training else "validation")
    if training and split!="train":
        raise SystemExit("training requires train split")
    ids = dataset.splits[split][:args.tasks]
    if args.task_id:
        if args.task_id not in dataset.splits[split]:
            raise SystemExit("requested task is outside the selected eligible split")
        ids = [args.task_id]
    model_stage = args.stage not in ("lexical","semantic","combined")
    policy = None
    if model_stage:
        if not args.model:
            raise SystemExit("--model requires a local E4B instruction checkpoint")
        if args.stage in ("grpo","action") and not args.adapter:
            raise SystemExit("--adapter requires an SFT checkpoint")
        import torch
        torch.manual_seed(args.seed)
        policy = load_policy(args.model,args.adapter)
    def make_env():
        counter = None if not policy else lambda s:len(policy.tok.encode(s,add_special_tokens=False))
        env = SessionEnv(dataset,factory,count_tokens=counter,limits=Limits(calls=args.calls),
                         discovery_weight=args.discovery,redundancy_penalty=args.redundancy,
                         prompt_size=(lambda obs:len(policy.prompt(obs))) if policy else None)
        return env
    if not args.output:
        raise SystemExit("--output must be a new experiment directory")
    output = Path(args.output)
    if training:
        # FIX: Use weight_decay for regularization (original hardcoded 0.)
        optimizer = torch.optim.AdamW([p for p in policy.model.parameters() if p.requires_grad],
                                      lr=args.learning_rate,weight_decay=args.weight_decay)
    if args.stage in ("grpo","action"):
        # FIX: Generate diverse temperatures to break zero-variance ties in GRPO
        temps = None
        if args.diverse_temps:
            base = [0.6, 0.8, 1.0, 1.0, 1.2, 1.4, 1.6, 2.0]
            temps = (base * ((args.group_size // len(base)) + 1))[:args.group_size]
        ref = load_policy(args.model,args.adapter) if args.kl else None
        if ref:
            ref.model.requires_grad_(False)
        run_groups(make_env,policy,optimizer,ids,output,group_size=args.group_size,
                         mode="action" if args.stage=="action" else "trajectory",seed=args.seed,
                         kl=args.kl,reference=ref,temperatures=temps)
        return
    output.mkdir(parents=True,exist_ok=False)
    with (output/"metrics.jsonl").open("w",encoding="utf8") as f:
        if args.stage=="sft":
            # === FIX: Offline multi-epoch SFT ===
            # Phase 1: Collect all teacher trajectories without updating weights.
            # This avoids (a) intra-episode drift and (b) single-pass forgetting.
            buffer = []
            for i,tid in enumerate(ids):
                env=make_env()
                try:
                    examples,status = collect_teacher_examples(env,policy,tid,args.seed+i)
                    buffer.extend(examples)
                    f.write(json.dumps(dict(task_id=tid,status=status,examples=len(examples)))+"\n")
                    f.flush()
                finally:
                    env.close()
            if not buffer:
                raise RuntimeError(f"No SFT examples collected from {len(ids)} tasks — "
                                   "check gold labels and environment connectivity")
            print(f"Collected {len(buffer)} SFT examples from {len(ids)} tasks")

            # Phase 2: Multi-epoch shuffled training with cosine LR.
            from torch.optim.lr_scheduler import CosineAnnealingLR
            total_steps = len(buffer) * args.epochs
            scheduler = CosineAnnealingLR(optimizer,T_max=total_steps)
            rng = random.Random(args.seed)
            for epoch in range(args.epochs):
                rng.shuffle(buffer)
                epoch_losses = []
                for prompt_ids,action_ids in buffer:
                    loss = sft_update(policy,optimizer,prompt_ids,action_ids)
                    scheduler.step()
                    epoch_losses.append(loss)
                mean_loss = sum(epoch_losses)/len(epoch_losses)
                f.write(json.dumps(dict(epoch=epoch+1,mean_loss=mean_loss,
                                        steps=len(epoch_losses)))+"\n")
                f.flush()
                print(f"Epoch {epoch+1}/{args.epochs}: mean_loss={mean_loss:.4f}")
            policy.model.save_pretrained(output/"adapter")
        else:
            for row in evaluate(make_env,ids,args.stage,policy,args.seed):
                f.write(json.dumps(row)+"\n")
                f.flush()


def main():
    parser=argparse.ArgumentParser(description="Read-only SWE-gemma localization gym (fixed)")
    parser.add_argument("stage",choices=("audit","lexical","semantic","combined","evaluate","sft","grpo","action"))
    parser.add_argument("--dataset",default="dataset/localization_stage1_dataset.zip")
    parser.add_argument("--session",default="localization_gym_fixed.host:session",
                        help="trusted host session factory as module:callable")
    parser.add_argument("--model")
    parser.add_argument("--adapter")
    parser.add_argument("--output")
    parser.add_argument("--split",choices=("train","validation","test"))
    parser.add_argument("--tasks",type=int)
    parser.add_argument("--task-id")
    parser.add_argument("--calls",type=int,default=6)
    parser.add_argument("--group-size",type=int,default=8)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--discovery",type=float,default=.15)
    parser.add_argument("--redundancy",type=float,default=.02)
    # FIX: Default KL to 0.01 (was 0.0, causing zero-variance groups to skip updates)
    parser.add_argument("--kl",type=float,default=0.01)
    parser.add_argument("--learning-rate",type=float,default=1e-5)
    # NEW: Multi-epoch SFT arguments
    parser.add_argument("--epochs",type=int,default=5,
                        help="number of SFT epochs over the replay buffer (default: 5)")
    # FIX: Default weight_decay to 0.01 (was 0.0, no regularization)
    parser.add_argument("--weight-decay",type=float,default=0.01)
    # NEW: Temperature diversity for GRPO
    parser.add_argument("--diverse-temps",action="store_true",
                        help="use diverse sampling temperatures across GRPO rollouts")
    args=parser.parse_args()
    run(args)


if __name__=="__main__":
    main()
