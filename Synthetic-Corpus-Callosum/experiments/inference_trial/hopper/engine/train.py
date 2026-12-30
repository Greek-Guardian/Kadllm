"""为真实 GRPO 接入 vLLM 完整受体，不允许失败后切换原后端。"""
from pathlib import Path
import sys,os,hashlib,json,torch
from client import Actor
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path[:0]=[str(root/'grid20'),str(root/'cycle_h200'),str(root)]
import gated
from grpo_speed import entry
from grpo_speed.grouped import sample_group

def main():
    actor=None
    cfg=gated.core.read_config()
    parent=torch.load(cfg['checkpoint'],map_location='meta',weights_only=True)
    assert cfg['group_size']==4 and cfg['output']=='grpo'
    assert parent['config']['models']==['Llama-3.2-3B','Qwen3.5-4B-Base']
    cut=int(parent['config']['cuts'][1])+1
    assert (here/f'r{cut}'/'model.safetensors').exists()
    assert 'grouped_sampling=' in gated.s
    desc={'cut':cut,'world':int(os.environ['WORLD_SIZE']),
        'sha256':{p:hashlib.sha256((here/p).read_bytes()).hexdigest() for p in ['train.py','actor.py','client.py']}}
    existing=sorted(Path('grpo').glob('step-*.pt'))
    if existing:
        previous=torch.load(existing[-1],map_location='meta',weights_only=True)
        assert previous['grpo']==cfg and len(previous['cuda_rng'])==desc['world']
        if 'vllm_engine' in previous:
            assert previous['vllm_engine']==desc
        else:
            old=json.loads(Path('vllm-switch.json').read_text())
            assert old['step']==previous['step'] and old['sha256']==hashlib.sha256(existing[-1].read_bytes()).hexdigest()
    elif Path('grpo').exists() and any(Path('grpo').iterdir()):
        raise RuntimeError('old or incomplete training output')
    @torch.no_grad()
    def engine(m,ids,row,cfg,step):
        nonlocal actor
        if actor is None:actor=Actor(m,cut)
        out=actor.run(sample_group,m,ids,row,cfg['limit'][row['task']],cfg['group_size'])
        old=torch.cat([v[-1] for v in out])
        if not torch.isfinite(old).all():raise ValueError('nonfinite rollout')
        if step==1 or step%64==0 or (existing and step==previous['step']+1):
            drift=(torch.cat([m.replay(v,m.bridge) for v in out])-old).abs().mean()
            if not float(drift)<.08:raise ValueError(f'logp replay {drift}')
            print('VLLM_ENGINE_REPLAY',step,float(drift),flush=True)
        return out
    import ast,runpy
    source=Path(os.environ['VLLM_ORIGINAL']).resolve()
    src=gated.s
    assert src.count('                            grpo=cfg,')==1
    src=src.replace('                            grpo=cfg,','                            grpo=cfg, vllm_engine=vllm_backend,')
    src=src.replace('                group_size=len(batch),','                group_size=len(batch), rollout_backend="vllm-engine",')
    gated.s=src
    gated.core.vllm_backend=desc
    if source.name=='factor_grpo.py':
        sys.path.insert(0,str(source.parent))
        runpy.run_path(str(source),run_name='vllm_factor_setup')
    else:
        assert source==root/'grid20/gated.py'
        fn=next(f for f in ast.parse(src).body if isinstance(f,ast.FunctionDef) and f.name=='main')
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(gated.trainer),'exec'),gated.core.__dict__)
    entry.guarded=engine
    gated.core.read_config=lambda:cfg
    try:gated.core.main()
    finally:
        if actor is not None:actor.close()
if __name__=='__main__':main()
