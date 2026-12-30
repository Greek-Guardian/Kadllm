"""Run the existing frozen GRPO reward/trainer with architecture-correct donor histories."""
from settings import *
import sys,types,importlib.util
import torch
from models import paths_forward
from transformers import DynamicCache
from common_endpoints import Alignment
from arch_helpers import branch_forward as transformer_tree
phase=PARENT/'phase1024';iterations=PARENT/'iterations'
sys.path[:0]=[str(iterations),str(phase),str(PARENT),str(PARENT/'phase512')]
from pathlib import Path
trainer=phase/'train.py'
assert sha(trainer)=='0f31e0db9ba84f86949e12948c6f55082170d26ca1b38a3df0fca08bf6448c3e'
s=trainer.read_text()
def replace_once(before,after):
 global s
 assert s.count(before)==1,before
 s=s.replace(before,after)
# Hybrid recurrent state cannot be cropped to an earlier BPE boundary.
replace_once('                ac.crop(k)','''                if self.A.config.model_type.startswith("qwen3_5"):
                    ac=DynamicCache(config=self.A.config)
                    k=0
                else:
                    ac.crop(k)''')
# A resume restores the original KL reference and loads only the trainable policy/optimizer.
replace_once('    if cfg.get("resume_optimizer"):', '''    resume=sorted(out.glob("step-*.pt"))
    last=0
    if resume:
        state=torch.load(resume[-1],map_location="cpu",weights_only=True)
        assert state["grpo"]["checkpoint"]==cfg["checkpoint"] and state["config"]==ck["config"]
        model.bridge.load_state_dict({k.removeprefix("linear."):v for k,v in state["bridge"].items()})
        opt.load_state_dict(state["optimizer"])
        last=state["step"]
        torch.cuda.set_rng_state(state["cuda_rng"][rank],dev)
    if cfg.get("resume_optimizer"):''')
replace_once('    with (out / f"rank-{rank}.jsonl").open("x", buffering=1) as log:', '''    path=out/f"rank-{rank}.jsonl"
    if path.exists():
        kept=[]
        for line in path.read_text().splitlines():
            try: row=json.loads(line)
            except json.JSONDecodeError: continue
            if row["step"]<=last:kept.append(line)
        temporary=path.with_suffix(".recover");temporary.write_text("".join(v+"\\n" for v in kept));temporary.replace(path)
    with path.open("a", buffering=1) as log:''')
replace_once('            for _ in range(cfg["group_size"]):','''            if step<=last:continue
            for _ in range(cfg["group_size"]):''')
replace_once('            log.write(json.dumps(record) + "\\n")','''            log.write(json.dumps(record) + "\\n")
            save_now=step==1 or step%cfg["save_every"]==0 or step==cfg["steps"]
            rng_states=[None for _ in range(world)] if save_now else None
            if save_now:
                dist.all_gather_object(rng_states,torch.cuda.get_rng_state(dev).cpu())''')
replace_once('                            grpo=cfg,','                            cuda_rng=rng_states,\n                            grpo=cfg,')
core=types.ModuleType('train');core.__file__=str(trainer);sys.modules['train']=core
exec(compile(s,str(trainer),'exec'),core.__dict__)
import train_round as adapter
class NativeAlignment(Alignment):
 def __init__(self,a,b):
  super().__init__(a,b)
  for tok,table in [(a,self.abytes),(b,self.bbytes)]:
   for word,i in tok.get_added_vocab().items():
    if i not in table and i not in tok.all_special_ids and tok.decode([i],clean_up_tokenization_spaces=False)==word:table[i]=word.encode()
core.Alignment=NativeAlignment
old_accelerate=core.accelerate
def validated_acceleration(al):
 return al.plan if 'qwen3.5' in str(al.a.name_or_path).lower() else old_accelerate(al)
core.accelerate=validated_acceleration
def native_paths(stack,plans):
 if not stack.config.model_type.startswith('qwen3_5'):return transformer_tree(stack,plans)
 from dataclasses import replace
 assert len(plans)==1
 return paths_forward(stack,[replace(p,at_b=range(len(p.ids))) for p in plans])[0].unsqueeze(0)
core.branch_forward=native_paths
if __name__=='__main__':core.main()
