"""Sequential multi-turn SFT and GRPO. Torch/PEFT are optional CPU-gym dependencies.

Fixed version — see CHANGES.md for the full list of corrections:
  - Rich structured prompt with tool descriptions and few-shot examples
  - model.train()/model.eval() toggling around gradient updates
  - Temperature parameter for diverse GRPO rollouts
  - Single-GPU device_map (no fragile str.replace patches needed)
"""
import json
import math
import statistics
from pathlib import Path
from .env import dump


def advantages(group, mode="trajectory", cap=5.):
    if mode not in ("trajectory","action"):
        raise ValueError("unknown credit mode")
    returns = [sum(s["reward"] for s in trajectory) for trajectory in group]
    mu, sd = statistics.mean(returns), statistics.pstdev(returns)
    broadcast = [(r-mu)/(sd+1e-8) for r in returns]
    values = []
    tails = [[sum(s["reward"] for s in tr[t:]) for t in range(len(tr))] for tr in group]
    for i, tr in enumerate(group):
        adv = []
        for t in range(len(tr)):
            a = broadcast[i]
            if mode=="action":
                peers = [p[t] for j,p in enumerate(tails) if j!=i and len(p)>t]
                if len(peers)>=2 and statistics.pstdev(peers)>1e-8:
                    a = (tails[i][t]-statistics.mean(peers))/statistics.pstdev(peers)
            adv.append(min(cap,max(-cap,a)))
        values.append(adv)
    return values, sd<1e-8


def load_policy(checkpoint, adapter=None, nf4=True):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    # FIX: Keep torch_dtype (not dtype) and device_map={"":0} for single-GPU training.
    kwargs = {"local_files_only":True,"torch_dtype":torch.bfloat16,"device_map":{"":0}}
    if nf4:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
             bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
    model = AutoModelForImageTextToText.from_pretrained(checkpoint,**kwargs)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    if model.config.model_type!="gemma4":
        raise ValueError("expected Gemma 4 checkpoint")
    model.requires_grad_(False)
    if nf4:
        model = prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
    if adapter:
        model = PeftModel.from_pretrained(model,adapter,is_trainable=True)
    else:
        targets = [n for n,_ in model.named_modules() if ".language_model." in n and
                   n.endswith((".q_proj",".k_proj",".v_proj",".o_proj"))]
        if not targets:
            raise ValueError("Gemma language attention targets missing")
        model = get_peft_model(model,LoraConfig(r=16,lora_alpha=32,target_modules=targets,
                                lora_dropout=0.,bias="none",task_type="CAUSAL_LM"))
    if not any(p.requires_grad for p in model.parameters()) or any(
        p.requires_grad and "lora_" not in n for n,p in model.named_parameters()):
        raise RuntimeError("adapter isolation failed")
    # FIX: Start in eval mode; sft_update/grpo_update toggle to train() when needed.
    # With lora_dropout=0 the LoRA layers are identical in both modes, but the base
    # bitsandbytes Linear4bit layers need training=True for correct gradient flow.
    model.eval()
    return Policy(model,tokenizer)


class Policy:
    def __init__(self, model, tokenizer):
        self.model,self.tok = model,tokenizer

    def prompt(self, obs):
        # FIX: Rich structured prompt with tool descriptions, format examples, and strategy.
        # The original two-sentence prompt gave the model no information about valid output
        # format, available tool signatures, or the multi-step exploration workflow.
        tools_desc = json.dumps(
            [{"name": n, "parameters": obs["schema"][n]} for n in obs["allowed"]],
            indent=2
        )
        content = (
            "You are a code change localization agent. You explore a repository to "
            "find where edits should be applied for a given issue.\n\n"
            "AVAILABLE TOOLS:\n" + tools_desc + "\n\n"
            "RESPONSE FORMAT — return exactly one JSON object:\n"
            '{"tool": "<tool_name>", "arguments": {<key>: <value>, ...}}\n\n'
            "EXAMPLES:\n"
            '{"tool": "search_text", "arguments": {"query": "process_request", "k": 5}}\n'
            '{"tool": "read_file", "arguments": {"file": "src/main.py", "start_line": 10, "end_line": 25}}\n'
            '{"tool": "submit_localization", "arguments": {"locations": [{"operation": "replace", '
            '"file": "src/main.py", "start_line": 10, "end_line": 15, "evidence_ids": ["e1", "e2"]}]}}\n\n'
            "STRATEGY:\n"
            "1. Search for relevant code using search_text (literal) or search_similar_code (semantic).\n"
            "2. Read candidate source files with read_file to gather evidence.\n"
            "3. Submit localizations with evidence_ids referencing evidence from your reads.\n"
            "4. An empty locations list abstains.\n\n"
            "CURRENT OBSERVATION:\n" + dump(obs)
        )
        return self.tok.apply_chat_template([{"role":"user","content":content}],tokenize=True,
                                            add_generation_prompt=True,return_dict=False)

    def logprobs(self, prompt, action):
        import torch
        ids = torch.tensor([prompt+action],device=self.model.device)
        logits = self.model(input_ids=ids,use_cache=False).logits[0,len(prompt)-1:-1].float()
        return logits.log_softmax(-1).gather(1,ids[0,len(prompt):,None]).squeeze(1)

    def sample(self, prompt, limit, rng, temperature=1.0):
        # FIX: Accept temperature parameter for diverse GRPO rollouts.
        import torch
        from transformers import GenerationConfig
        eos = self.model.generation_config.eos_token_id
        config = GenerationConfig(max_new_tokens=limit,do_sample=True,temperature=temperature,top_k=0,top_p=1.,
                                  eos_token_id=eos,pad_token_id=self.tok.pad_token_id,
                                  return_dict_in_generate=True,output_scores=True,use_cache=True)
        # FIX: Use devices=[self.model.device] (single GPU) so manual_seed targets
        # the correct device. The multi-GPU patch seeded GPU 0 while sampling on GPU 3.
        with torch.no_grad(), torch.random.fork_rng(devices=[self.model.device]):
            torch.cuda.manual_seed(rng)
            ids = torch.tensor([prompt],device=self.model.device)
            result = self.model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=config)
            action = result.sequences[0,len(prompt):].tolist()
            old = [s[0].float().log_softmax(-1)[i].item() for s,i in zip(result.scores,action,strict=True)]
        return action,old


def collect(env, policy, tid, seed, version, temperature=1.0):
    # FIX: Accept temperature parameter, forwarded to policy.sample().
    obs,_ = env.reset(options={"task_id":tid},seed=seed)
    steps = []
    while not env.done:
        prompt = policy.prompt(obs)
        if len(prompt)>env.limits.prompt:
            raise RuntimeError("formatted prompt overflow")
        available = env.limits.generation-env.generated
        if not env.final_only():
            available -= env.limits.action
        action,old = policy.sample(prompt,min(env.limits.action,max(1,available)),seed+len(steps),
                                   temperature=temperature)
        raw = policy.tok.decode(action,skip_special_tokens=True)
        obs,reward,_,_,_ = env.step(raw,generated_tokens=len(action))
        steps.append(dict(task_id=tid,seed=seed,policy_version=version,prompt_ids=prompt,action_ids=action,
                          old_logprobs=old,reward=reward,action=raw,**{"metrics":env.diagnostics[-1]}))
    return steps


def sft_update(policy, optimizer, prompt_ids, action_ids):
    import torch
    # FIX: Toggle model.train() for correct gradient flow through bnb 4-bit layers,
    # then restore model.eval() for deterministic inference/sampling.
    policy.model.train()
    optimizer.zero_grad()
    loss = -policy.logprobs(prompt_ids,action_ids).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite SFT loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    policy.model.eval()
    return loss.item()


def grpo_update(policy, optimizer, group, mode="trajectory", clip=.2, kl=0., reference=None):
    import torch
    if kl and reference is None:
        raise ValueError("KL requires a frozen reference policy")
    # FIX: Toggle model.train() for correct gradient flow through bnb 4-bit layers.
    policy.model.train()
    adv, zero = advantages(group,mode)
    optimizer.zero_grad()
    for trajectory, credits in zip(group,adv,strict=True):
        count = sum(len(s["action_ids"]) for s in trajectory)
        for s,credit in zip(trajectory,credits,strict=True):
            current = policy.logprobs(s["prompt_ids"],s["action_ids"])
            old = torch.as_tensor(s["old_logprobs"],device=current.device)
            ratio = (current-old).exp()
            objective = torch.minimum(ratio*credit,ratio.clamp(1-clip,1+clip)*credit)
            if kl:
                with torch.no_grad():
                    ref = reference.logprobs(s["prompt_ids"],s["action_ids"])
                delta = ref-current
                objective = objective-kl*(delta.exp()-delta-1)
            (-objective.sum()/(count*len(group))).backward()
    norm = torch.nn.utils.clip_grad_norm_(policy.model.parameters(),1.,error_if_nonfinite=True)
    if not zero or mode=="action" or kl:
        optimizer.step()
    policy.model.eval()
    return dict(zero_variance=zero,gradient_norm=float(norm))


def run_groups(make_env, policy, optimizer, ids, output, *, group_size=8, mode="trajectory",
                     seed=42, kl=0., reference=None, temperatures=None):
    # FIX: Accept temperatures list for diverse GRPO rollouts.
    if group_size<2:
        raise ValueError("GRPO needs at least two independent rollouts")
    if temperatures is not None and len(temperatures)!=group_size:
        raise ValueError("temperatures list must match group_size")
    out = Path(output)
    out.mkdir(parents=True,exist_ok=False)
    version = 0
    with (out/"rollouts.private.jsonl").open("w",encoding="utf8") as f:
        for idx,tid in enumerate(ids):
            group = []
            for i in range(group_size):
                env = make_env()
                if tid not in env.data.splits["train"] or not env.data.gold.get(tid):
                    raise ValueError("RL requires labeled training task")
                temp = temperatures[i] if temperatures else 1.0
                try:
                    tr = collect(env,policy,tid,seed+(idx*group_size+i)*1000,version,
                                 temperature=temp)
                finally:
                    if hasattr(env,"close"):
                        env.close()
                group.append(tr)
                f.write(json.dumps(dict(group=idx,steps=tr))+"\n")
                f.flush()
            if any(t[-1]["metrics"]["reason"]=="infrastructure" for t in group):
                raise RuntimeError("infrastructure failure; incomplete group excluded")
            metrics = grpo_update(policy,optimizer,group,mode,kl=kl,reference=reference)
            f.write(json.dumps(dict(group=idx,update=metrics))+"\n")
            version += 1
            policy.model.save_pretrained(out/("adapter-"+str(version)))
