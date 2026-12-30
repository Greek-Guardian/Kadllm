"""只读断点，同步两卡 DP 真实批，与同机严格参考比较，独立输出。"""
from pathlib import Path
import copy,hashlib,json,os,sys,time
import torch
from torch import distributed as dist
from train import load,inputs,suffix,batches,chunked,should_validate,BRIDGE_STEPS
from objective import values
from spool import reader
from pipeline import pairs
from fused_head import projected

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def compare(a,b):
    return [k for k in a if not (torch.equal(a[k],b[k]) and torch.isfinite(b[k]).all().item())]

def run():
    way=sys.argv[1]
    assert way in ('mg','gm')
    rank=int(os.environ['LOCAL_RANK'])
    dev=torch.device('cuda',rank)
    torch.cuda.set_device(dev)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group('nccl')
    assert dist.get_world_size()==2
    work=Path(sys.argv[2])
    state=work/'latest.pt'
    s=torch.load(state,map_location='cpu',weights_only=True)
    cfg=s['config']
    assert cfg==json.loads(Path(way+'.json').read_text())
    assert cfg['batch']==256 and cfg['chunk']==16 and s['step']+2<=cfg['steps']
    assert sha('../formal/manifest.json')==cfg['corpus_sha']
    start=s['step']
    a,tmp=load(cfg['donor'])
    del tmp
    a.layers=a.layers[:cfg['i']]
    a.norm=torch.nn.Identity()
    a.to(torch.device('cuda',rank+2))
    b,head=load(cfg['reader'])
    b.to(dev)
    head.to(dev)
    cap=b.config.final_logit_softcapping
    mult=getattr(b.config,'output_multiplier',None)
    assert (way=='gm' and cap==20 and mult is not None) or (way=='mg' and cap==30 and mult is None)
    m=torch.nn.Linear(a.config.hidden_size,b.config.hidden_size,device=dev)
    opt=torch.optim.AdamW([dict(params=[m.weight]),dict(params=[m.bias])])
    live=len(sys.argv)>3 and sys.argv[3]=='--continue'
    if live:
        assert sha(Path(way)/'latest.pt')==sha(state)
        assert (work/f'input.{rank}.ok').read_text().strip()==str(start)
    def restore(st):
        m.load_state_dict(st['bridge'])
        opt.load_state_dict(copy.deepcopy(st['optimizer']))
        assert [g['weight_decay'] for g in opt.param_groups]==[.01,0.]
        assert all(int(v['step'])==st['step'] for v in opt.state.values())
    def trial(mode,rows,check_only=True):
        if check_only:restore(s)
        torch.use_deterministic_algorithms(mode!='legacy')
        torch.cuda.synchronize(dev)
        torch.cuda.synchronize(a.device)
        dist.barrier()
        t=time.monotonic()
        opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:g['lr']=cfg['lr']*min(1.,number/cfg['warmup'])
        n=torch.tensor(sum(len(r['valid']) for r in rows),device=dev)
        dist.all_reduce(n)
        total=torch.zeros((),device=dev)
        seq=pairs(a,b,rows) if mode.startswith('pipe') else (inputs(a,b,r,dev) for r in rows)
        for row,(x,y) in zip(rows,seq,strict=True):
            idx=torch.tensor(row['valid'],device=dev)
            with suffix(b,cfg['j']):
                z=b(inputs_embeds=m(x).to(y.dtype),use_cache=False).last_hidden_state
                if mode in ('pipe64','pipe64back16'):
                    total+=projected(head,z,y,idx,cap,16,n,mult,back16=mode.endswith('back16'))
                else:
                    total+=chunked(head,z,y,idx,cap,16,n,mult)
        dist.all_reduce(total)
        assert torch.isfinite(total)
        check={'total':total,'n':n}
        for k,p in m.named_parameters():
            dist.all_reduce(p.grad)
            if check_only:check[k+'.pre']=p.grad.clone()
        check['norm']=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize(dev)
        dt=torch.tensor(time.monotonic()-t,device=dev)
        dist.all_reduce(dt,op=dist.ReduceOp.MAX)
        if not check_only:return check,float(dt)
        for k,p in m.named_parameters():
            check[k+'.post']=p.grad
            check[k]=p
            for field,v in opt.state[p].items():check[k+'.'+field]=v
        return {k:v.detach().cpu().clone() for k,v in check.items()},float(dt)
    def stats(step,mode,chk,seconds):
        return dict(step=step,loss=float(chk['total']/chk['n']),n=int(chk['n']),grad=float(chk['norm']),peak=torch.cuda.max_memory_allocated(),method=mode,origin=start,duration=seconds,ts=time.time())
    @torch.no_grad()
    def validate():
        generator=batches(cfg,'val',rank,2,0)
        rows=[next(generator) for _ in range(cfg['eval_batch']//2)]
        n=torch.tensor(sum(len(r['valid']) for r in rows),device=dev)
        dist.all_reduce(n)
        total=torch.zeros((),device=dev)
        for row in rows:
            x,y=inputs(a,b,row,dev)
            idx=torch.tensor(row['valid'],device=dev)
            with suffix(b,cfg['j']):
                z=b(inputs_embeds=m(x).to(y.dtype),use_cache=False).last_hidden_state
                for j in idx.split(cfg['chunk']):
                    total+=values(head,z[0,j],y[0,j],cap,mult).sum()
        dist.all_reduce(total)
        assert torch.isfinite(total)
        return float(total/n),int(n)
    def snapshot():
        return dict(config=cfg,step=number,optimizer=opt.state_dict(),bridge=m.state_dict())
    def emit(r):
        if rank==0:
            with open(way+'.log','a') as file:
                print(json.dumps(r),file=file,flush=True)
            (work/f"used-{r['step']}").touch()
            old=work/f"{r['step']-32}.json"
            if old.exists():old.unlink()
    record=[]
    modes=['ref','pipe','pipe64','pipe64back16','legacy']
    metrics=[]
    for number in (start+1,start+2):
        rows=reader(work,way,number,rank)
        digest=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
        out={}
        order=['legacy_repeat']+modes if number==start+1 else list(reversed(modes))
        for key in order:
            mode='legacy' if key=='legacy_repeat' else key
            out[key]=trial(mode,rows)
            if rank==0:print('trial',number,key,out[key][1],flush=True)
            if mode=='ref':
                # 两次正式验证分别保存、重载参考优化器。通过后继续使用逐位相同的状态。
                torch.save(snapshot(),work/f'trial-{number}-{rank}.pt')
        runs={mode:dict(seconds=out[mode][1],mismatch=compare(out['ref'][0],out[mode][0])) for mode in modes}
        local=dict(step=number,rank=rank,data=digest,runs=runs)
        if number==start+1:
            local['legacy_repeat_diff']=compare(out['legacy_repeat'][0],out['legacy'][0])
        print(json.dumps(local),flush=True)
        gathered=[None]*2
        dist.all_gather_object(gathered,local)
        record.extend(gathered)
        s=torch.load(work/f'trial-{number}-{rank}.pt',map_location='cpu',weights_only=True)
        restore(s)
        reread={}
        for k,p in m.named_parameters():
            reread[k]=p.detach().cpu()
            for field,v in opt.state[p].items():reread[k+'.'+field]=v.cpu()
        assert not compare(reread,out['ref'][0])
        metrics.append({mode:stats(number,mode,*out[mode]) for mode in modes})
        del out
    elapsed={mode:sum(x['runs'][mode]['seconds'] for x in record if x['rank']==0) for mode in modes}
    eligible=[mode for mode in modes if mode.startswith('pipe') and all(not x['runs'][mode]['mismatch'] and not x['runs']['ref']['mismatch'] for x in record) and elapsed[mode]<min(elapsed['ref'],elapsed['legacy'])]
    mode=min(eligible,key=elapsed.get) if eligible else None
    if rank==0:
        result=dict(way=way,record=record,elapsed=elapsed,choice=mode,checkpoint=sha(state))
        (work/'report.json').write_text(json.dumps(result,indent=2))
        print('gate',mode,elapsed,flush=True)
    dist.barrier()
    if mode and live:
        assert sha(Path(way)/'latest.pt')==sha(state)
        assert not any(should_validate(j,cfg) for j in (start+1,start+2))
        torch.use_deterministic_algorithms(True)
        if rank==0:(work/'selected').write_text(mode)
        for d in metrics:emit(d[mode])
        for number in range(start+3,cfg['steps']+1):
            rows=reader(work,way,number,rank)
            info=stats(number,mode,*trial(mode,rows,False))
            if should_validate(number,cfg):
                info['val'],info['val_n']=validate()
                if rank==0:
                    target=Path(way)
                    torch.save(snapshot(),target/'tmp.pt')
                    if number in BRIDGE_STEPS:
                        torch.save(dict(config=cfg,step=number,bridge=m.state_dict()),target/'bridge.tmp')
                        (target/'bridge.tmp').replace(target/f'bridge-{number}.pt')
                    (target/'tmp.pt').replace(target/'latest.pt')
                    with (work/'checkpoints.jsonl').open('a') as f:
                        print(json.dumps(dict(step=number,sha=sha(target/'latest.pt'))),file=f,flush=True)
                dist.barrier()
            emit(info)
        if rank==0:(work/'complete').touch()
    dist.destroy_process_group()

if __name__=='__main__':run()
