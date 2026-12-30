from pathlib import Path
import os,subprocess,sys,tempfile,torch,time,socket as net
from multiprocessing.connection import Listener
from types import SimpleNamespace
class Actor:
    def __init__(self,m,cut):
        self.dev=m.dev
        self.config=m.B.config
        self.tmp=tempfile.TemporaryDirectory(prefix='hv')
        socket=self.tmp.name+'/rpc'
        here=Path(__file__).resolve().parent
        env={k:v for k,v in os.environ.items() if not k.startswith(('RANK','LOCAL_RANK','MASTER_','WORLD_SIZE','TORCHELASTIC_','PYTHONPATH','GROUP_RANK','LOCAL_WORLD_SIZE'))}
        env.update(VLLM_ENABLE_V1_MULTIPROCESSING='0',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',
                   VLLM_CACHE_ROOT=str(here/'cache-vllm'),TRITON_CACHE_DIR=str(here/'triton'),TORCHINDUCTOR_CACHE_DIR=str(here/'inductor'))
        env['CUDA_VISIBLE_DEVICES']=os.getenv('CUDA_VISIBLE_DEVICES',','.join(map(str,range(torch.cuda.device_count())))).split(',')[self.dev.index]
        if not (here/'env/lib/python3.12').exists():
            env['LD_LIBRARY_PATH']='/usr/local/cuda/compat:'+env.get('LD_LIBRARY_PATH','')
        self.width=m.head.weight.shape[0]
        with Listener(socket,'AF_UNIX') as listener:
            self.process=subprocess.Popen([str(here/'env/bin/python'),'-u',str(here/'actor.py'),socket,str(cut)],env=env)
            listener._listener._socket.settimeout(2)
            try:
                deadline=time.monotonic()+300
                while self.process.poll() is None and time.monotonic()<deadline:
                    try:self.conn=listener.accept();break
                    except net.timeout:continue
                else: raise RuntimeError('engine unavailable')
                assert self.conn.recv_bytes()==b'READY'
            except Exception:
                self.process.terminate()
                raise
    def __call__(self,*,inputs_embeds,**kw):
        x=inputs_embeds.contiguous().view(torch.uint8).cpu().numpy().reshape(-1)
        self.conn.send_bytes(x)
        if not self.conn.poll(240):raise TimeoutError('vllm step')
        z=torch.frombuffer(bytearray(self.conn.recv_bytes()),dtype=torch.float32).reshape(4,1,-1)
        assert z.shape[-1]==self.width,(z.shape,self.width)
        return SimpleNamespace(last_hidden_state=z.to(self.dev))
    def run(self,fn,m,*args,**kwargs):
        b,head=m.B,m.head
        try:
            m.B=self
            m.head=lambda x:x
            m.head.weight=head.weight
            result=fn(m,*args,**kwargs)
            self.conn.send_bytes(b'')
            assert self.conn.recv_bytes()==b'END'
            return result
        finally:
            m.B,m.head=b,head
    def close(self):
        self.conn.send_bytes(b'')
        self.conn.close()
        self.process.wait(timeout=30)
        self.tmp.cleanup()
