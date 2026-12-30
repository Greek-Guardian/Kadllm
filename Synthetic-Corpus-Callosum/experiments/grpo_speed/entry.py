"""仅新任务启用，已有任务沿用保存点记录的采样方式。"""
import json
from pathlib import Path
import torch
from .guard import patch,checked_group
from .grouped import sample_group

def eligible(directory):
    directory=Path(directory)
    out=directory/'grpo'
    checkpoints=sorted(out.glob('step-*.pt'))
    if checkpoints:
        ck=torch.load(checkpoints[-1],map_location='meta',weights_only=True,mmap=True)
        # 保存点是恢复模式的唯一依据，避免读取上次崩溃时尚未持久化的降级状态。
        mode=ck.get('sampler_mode')
        if mode is not None:
            if mode not in ('group4-v3','serial'):
                raise ValueError(f'unknown sampler {mode}')
            return mode=='group4-v3'
        # 兼容旧保存点，只认同一步的日志。
        first=out/'rank-0.jsonl'
        if not first.exists():
            return False
        with first.open() as f:
            for line in f:
                event=json.loads(line)
                if event['step']==ck['step']:
                    return bool(event.get('grouped_sampling',False))
        return False
    return not (directory/'grpo_speed.disabled').exists()

@torch.no_grad()
def probe(m,ids,row,count):
    base=[m.sample(ids,row,8) for _ in range(count)]
    forced=sample_group(m,ids,row,8,count,[x[1] for x in base])
    for x,y in zip(base,forced):
        if x[1]!=y[1] or not torch.equal(x[2],y[2]):
            raise ValueError('mask or stop condition mismatch')
        if not (x[0].float()-y[0].float()).norm()<.01*x[0].float().norm():
            raise ValueError('donor features changed')
    if not torch.cat([(x[-1]-y[-1]).abs() for x,y in zip(base,forced)]).mean()<.08:
        raise ValueError('forced probability drift')

def guarded(m,ids,row,cfg,step):
    m.probe_sampling=True
    arch=(m.A.config.model_type,m.B.config.model_type)
    if cfg['group_size']!=4 or cfg['output']!='grpo' or arch not in {
        ('llama','qwen3_5_text'),('mimo','qwen3'),('qwen3','mimo'),
        ('llama','arcee'),('arcee','llama'),('granitemoehybrid','olmo3')
    }:
        m.serial_only=True
    return checked_group(m,ids,row,cfg,step)

def prepare(source):
    tag='                            grpo=cfg,'
    if source.count(tag)!=1:
        raise ValueError('checkpoint layout differs')
    source=source.replace(tag,tag+'\n                            sampler_mode="serial" if getattr(model,"serial_only",False) else "group4-v3",')
    return patch(source).replace('from grpo_speed.guard import checked_group','from grpo_speed.entry import guarded as checked_group')
