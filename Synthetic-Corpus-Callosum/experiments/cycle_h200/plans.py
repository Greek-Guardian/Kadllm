"""Store receiver rows and the project's byte-bound alignment payload atomically."""
from settings import *
import io,json,struct,sys,time,traceback,zipfile,functools
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from relay_plan_stream import pack,unpack
@functools.lru_cache(maxsize=3)
def block(path):
 with zipfile.ZipFile(path) as z:return [z.read(str(i)) for i in range(len(z.namelist()))]
def unpack_row(path,offset):
 blob=block(path)[offset];n=struct.unpack_from('<I',blob)[0];ids=np.frombuffer(blob[4:4+4*n],dtype='<i4').copy()
 index=int(path.stem)*32+offset
 return ids,unpack(blob[4+4*n:],[(index,0)],ids[None,:])[0]
def initialize(edge):
 global aln,bt
 from models import alignment
 aln=alignment(*edge);bt=aln.b
def make(row):
 index,text=row
 ids=bt.encode(text,add_special_tokens=False);assert len(ids)<=128 and bt.decode(ids,clean_up_tokenization_spaces=False)==text
 plan=aln.plan(ids);assert sum(int(j)<len(ids)-1 for _,j in plan.pairs)>=16,(index,len(plan.pairs))
 v=np.array(ids,dtype='<i4');return struct.pack('<I',len(v))+v.tobytes()+pack([(index,0)],v[None,:],[plan])
def main():
 edge=sys.argv[1];smoke='--smoke' in sys.argv
 file=ROOT/('smoke_texts.jsonl' if smoke else 'texts.jsonl')
 if smoke:
  count=sum(1 for _ in file.open()); identity=sha(file)
 else:
  count=64+STEPS*BATCH+128;identity=sha(ROOT/'cycledata.tar.sha256')+':'+sha(ROOT/'data.py')
 while not file.exists() and not file.with_suffix('.tmp').exists():time.sleep(.2)
 stream=(file if file.exists() else file.with_suffix('.tmp')).open()
 def next_row():
  while True:
   position=stream.tell();line=stream.readline()
   if line.endswith('\n'):return json.loads(line)['text']
   stream.seek(position);time.sleep(.1)
 directory=ROOT/('smoke-plans' if smoke else 'plans')/edge;directory.mkdir(parents=True,exist_ok=True)
 from models import tokenizer
 manifest=dict(edge=edge,models=[MODELS[k] for k in edge],text_identity=identity,tokenizers=[sha(PARENT/'models'/MODELS[k]/'tokenizer.json') for k in edge],alignment=sha(PARENT/'common_endpoints.py'),rows=count)
 if (directory/'manifest.json').exists():assert json.loads((directory/'manifest.json').read_text())==manifest
 atomic(directory/'manifest.json',manifest)
 # Restrict outstanding work to a block so a trainer can consume the first output immediately.
 with ProcessPoolExecutor(max_workers=8 if smoke else 20,initializer=initialize,initargs=(edge,)) as ex:
  for start in range(0,count,32):
   dst=directory/f'{start//32:05d}.bin'
   current=[next_row() for _ in range(min(32,count-start))]
   if dst.exists():continue
   tmp=dst.with_suffix('.tmp')
   with zipfile.ZipFile(tmp,'w') as z:
    for i,v in enumerate(ex.map(make,enumerate(current,start),chunksize=2)):z.writestr(str(i),v)
   tmp.replace(dst)
 atomic(directory/'DONE',manifest)
if __name__=='__main__':
 try:main()
 except BaseException:
  root=ROOT/('smoke-plans' if '--smoke' in sys.argv else 'plans')/sys.argv[1];root.mkdir(exist_ok=True,parents=True);(root/'FAILED').write_text(traceback.format_exc());raise
