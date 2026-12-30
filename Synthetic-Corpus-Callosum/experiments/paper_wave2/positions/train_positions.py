from pieces import diagnostics,piece_plan
import time,hashlib,json,os,sys,yaml
from pathlib import Path
from contextlib import nullcontext
import torch
import torch.distributed as dist
from common_endpoint_train import CommonPair,TRAIN
from relay_single_pass_train import SinglePassCorpus
from long_relay import raw
from objective import backward,values
from strata import strata
from select_pos import masks,choose

@torch.no_grad()
def evaluate(pair,rank,chunk,arm):
    rows=[]
    for j,row in enumerate(raw('val')):
        if j%8!=rank:continue
        ids=pair.article(row)
        seq=ids[0].tolist()
        plan=pair.aln.plan(seq)
        stable,valid=masks(seq,plan,pair.bt.eos_token_id)
        native=pair.b(ids,use_cache=False).last_hidden_state[0]
        relay=pair.hidden(pair.m(pair.aligned_plans([piece_plan(pair.aln,seq) if arm.startswith("P") else plan])))[0]
        v=torch.cat([values(pair.head,x,y) for x,y in zip(relay.split(chunk),native.split(chunk))]).double().cpu()
        assert torch.isfinite(v).all()
        other=sorted(set(valid)-set(stable))
        groups=dict(stable=stable,other=other,all=valid,tail=stable[-16:])
        groups.update(strata(pair.aln,seq,stable,valid))
        rows.append(dict(interventions=diagnostics(pair,ids,plan,stable,valid,groups,native),index=j,source=row['source'],groups={k:[v[ix].sum().item(),len(ix)] for k,ix in groups.items()}))
    parts=[None]*8
    dist.all_gather_object(parts,rows)
    rows=sorted(sum(parts,[]),key=lambda r:r['index'])
    assert [r['index'] for r in rows]==list(range(120))
    return rows

def main():
    conf=yaml.safe_load(Path(os.environ.get('POSITION_CONFIG','protocol.yaml')).read_text())
    assert Path('pieces.ok').exists()
    assert json.loads(Path('audit.json').read_text())['prefix_checks']==4096
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    assert dist.get_world_size()==8
    torch.manual_seed(811)
    pair=CommonPair('llama-qwen')
    corpus=SinglePassCorpus(pair)
    init=Path(conf.get('init_path','../results/d14-r8/init.pt'))
    assert hashlib.sha256(init.read_bytes()).hexdigest()==conf['init_sha']
    initial=torch.load(init,map_location='cpu',weights_only=True)
    assert initial['step']==0 and 'optimizer' not in initial
    assert initial['config']['training']==TRAIN and initial['config']['cuts']==(pair.i,pair.j)==(13,7)
    assert TRAIN['global_batch']==256 and TRAIN['microbatch']==8 and TRAIN['peak_lr']==TRAIN['final_lr']==3e-5
    bridge=torch.nn.parallel.DistributedDataParallel(pair.m,device_ids=[rank],broadcast_buffers=False)
    for stop in conf['milestones']:
      for arm in conf['arms']:
        out=Path(arm)
        out.mkdir(exist_ok=True)
        if (out/f'{stop}.done').exists():
            dist.barrier();continue
        opt=torch.optim.AdamW([dict(params=[pair.m.linear.weight],weight_decay=.01),dict(params=[pair.m.linear.bias],weight_decay=0.)],lr=3e-5,fused=True)
        ck=out/'latest.pt'
        if (out/'new.pt').exists() and (out/'new.pt').stat().st_size and rank==0:
            for m in conf['milestones']:
                if (out/f'{m}.done').exists() and (out/f'{m}.pt').read_bytes()==(out/'new.pt').read_bytes():
                    (out/'new.pt').replace(ck);break
        dist.barrier()
        st=torch.load(ck,map_location='cpu',weights_only=True) if ck.exists() else initial
        pair.m.load_state_dict(st['bridge'])
        if st['step']:
            assert st['arm']==arm and st['protocol']==conf
            opt.load_state_dict(st['optimizer'])
        assert [g['weight_decay'] for g in opt.param_groups]==[.01,0.]
        elapsed=st.get('seconds',0.)
        matched=st.get('matched',[])
        budget=None if arm=='A' or not conf.get('match_budget',True) else json.loads(Path(f'A/{stop}.done').read_text())['seconds']
        for step in range(st['step'],stop):
            dist.barrier();torch.cuda.synchronize()
            t=time.monotonic()
            for group in opt.param_groups:group['lr']=3e-5*min(1,(step+1)/16)
            idx=corpus.indices(step,rank,256)
            assert len(idx)==32
            batches=[];counts=[0,0,0,0]
            for i in range(0,32,8):
                keys=idx[i:i+8]
                plans=corpus.plans(keys)
                ix=[]
                for r,(key,p) in enumerate(zip(keys,plans)):
                    s,v=masks(corpus.data[key[0]][key[1]].tolist(),p,pair.bt.eos_token_id)
                    chosen=choose(arm[-1],s,v,key)
                    assert len(chosen)==len(set(chosen)) and len(s)>=16
                    counts[0]+=len(chosen);counts[1]+=len(set(chosen)-set(s))
                    counts[2]+=len(s);counts[3]+=len(v)
                    ix.extend(r*512+j for j in chosen)
                if arm.startswith("P"):
                    plans=[piece_plan(pair.aln,corpus.data[src][key]) for src,key in keys]
                batches.append((keys,plans,torch.tensor(ix,device='cuda')))
            ns=torch.tensor(counts,device='cuda')
            dist.all_reduce(ns)
            scale=8/ns[0].item()
            opt.zero_grad(set_to_none=True)
            total=torch.zeros((),device='cuda')
            for i,(keys,plans,ix) in enumerate(batches):
                with torch.no_grad():
                    x=pair.aligned_plans(plans)
                    y=pair.b(corpus.batch(keys,'cuda'),use_cache=False).last_hidden_state
                with bridge.no_sync() if i<3 else nullcontext():
                    total+=backward(pair.head,pair.hidden(bridge(x)),y,ix,scale,conf['chunk'])
            norm=torch.nn.utils.clip_grad_norm_(bridge.parameters(),1.,error_if_nonfinite=True)
            dist.all_reduce(total)
            assert torch.isfinite(total)
            opt.step()
            torch.cuda.synchronize()
            dt=torch.tensor(time.monotonic()-t,device='cuda')
            dist.all_reduce(dt,op=dist.ReduceOp.MAX)
            elapsed+=dt.item()
            n=step+1
            hit=budget is not None and elapsed>=budget and stop not in matched
            if hit:matched=matched+[stop]
            if rank==0:
                rec=dict(arm=arm,step=n,seconds=elapsed,dt=dt.item(),kl=(total/ns[0]).item(),counts=ns.tolist(),grad=norm.item(),peak=torch.cuda.max_memory_allocated())
                print(json.dumps(rec),flush=True)
                if n%conf.get('save_every',16)==0 or n==stop or hit:
                    torch.save(dict(bridge=pair.m.state_dict(),step=n,arm=arm,config=initial['config'],protocol=conf,optimizer=opt.state_dict(),seconds=elapsed,matched=matched),out/'new.pt')
                    if not hit and n!=stop:(out/'new.pt').replace(ck)
            if hit or n==stop:
                rows=evaluate(pair,rank,conf['chunk'],arm)
                if rank==0:
                    w=pair.m.linear.weight.detach()
                    sv=torch.linalg.svdvals(w).cpu().tolist()
                    for label in ([f'budget{stop}'] if hit else [])+([str(stop)] if n==stop else []):
                        path=out/(label+'.pt')
                        path.write_bytes((out/'new.pt').read_bytes())
                        result=dict(**rec,sha=hashlib.sha256(path.read_bytes()).hexdigest(),rows=rows,sv=sv,bias=pair.m.linear.bias.norm().item(),budget=budget)
                        (out/'pending.json').write_text(json.dumps(result))
                        (out/'pending.json').replace(out/(label+'.done'))
                    (out/'new.pt').replace(ck)
                dist.barrier()
        dist.barrier()
    dist.destroy_process_group()

if __name__=='__main__':main()
