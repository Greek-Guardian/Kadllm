"""在独立 vLLM 引擎内运行受体。调度器只收到固定通道标识，真正的词元决策留在训练进程。"""
import sys,os,json
for key in list(os.environ):
    if key.startswith(('TVM_','TILELANG_','FLASHINFER_')):os.environ.pop(key)
import torch
from pathlib import Path
from multiprocessing.connection import Client
from vllm import LLM,SamplingParams

def serve(path,cut):
    here=Path(__file__).resolve().parent
    kw={}
    kw['gdn_prefill_backend']='triton'
    llm=LLM(model=str(here/f'r{cut}'),dtype='bfloat16',enforce_eager=True,enable_prefix_caching=False,
            max_model_len=1536,max_num_seqs=4,max_num_batched_tokens=6144,
            disable_log_stats=True,gpu_memory_utilization=.14,async_scheduling=False,
            limit_mm_per_prompt={'video':0,'image':0},seed=991,**kw)
    channel=Client(path,'AF_UNIX')
    state={}
    def install(model):
        orig=model.forward
        compute=model.compute_logits
        emb=model.embed_input_ids
        def embedding(ids,*args,**kw):
            state['ids']=ids
            return emb(ids,*args,**kw)
        model.embed_input_ids=embedding
        def forward(input_ids,positions,intermediate_tensors=None,inputs_embeds=None,**kwargs):
            actual=input_ids if input_ids is not None else state.get('ids')
            x=state.pop('tensor')
            n=x.shape[1]
            expected=[i for i in range(11,15) for _ in range(n)]
            if actual is None or actual.flatten().tolist()!=expected:
                raise ValueError(('vllm scheduler lane mismatch',None if actual is None else actual.flatten()[:8],n))
            return orig(input_ids=None,positions=positions,intermediate_tensors=intermediate_tensors,
                        inputs_embeds=x.flatten(0,1).to(device=positions.device),**kwargs)
        def logits(*args,**kwargs):
            z=compute(*args,**kwargs).float()
            assert z.shape[0]==4 and z.dtype==torch.float32,z.shape
            channel.send_bytes(z.contiguous().cpu().numpy().reshape(-1))
            payload=channel.recv_bytes()
            z.fill_(-torch.inf)
            if payload:
                state['tensor']=unpack(payload)
                z[range(4),range(11,15)]=0
            else:
                z[:,55]=0
            return z
        model.forward=forward
        model.compute_logits=logits
        return type(model).__name__,len(model.language_model.model.layers)
    def unpack(payload):
        return torch.frombuffer(bytearray(payload),dtype=torch.bfloat16).reshape(4,-1,2560)
    print('FULL_ENGINE',llm.apply_model(install),flush=True)
    channel.send_bytes(b'READY')
    while True:
        payload=channel.recv_bytes()
        if not payload:break
        x=unpack(payload)
        n=x.shape[1]
        state['tensor']=x
        sp=SamplingParams(temperature=0,max_tokens=512,detokenize=False,stop_token_ids=[55])
        result=llm.generate([dict(prompt_token_ids=[i]*n) for i in range(11,15)],sp,use_tqdm=False)
        assert all(r.outputs[0].token_ids[-1]==55 for r in result)
        channel.send_bytes(b'END')
    channel.close()
if __name__=='__main__':serve(sys.argv[1],int(sys.argv[2]))
