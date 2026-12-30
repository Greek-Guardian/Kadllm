from pathlib import Path
from data import batches
from spool import reader
import json,sys,time,hashlib
way=sys.argv[1]
start=int(sys.argv[2])
rank=int(sys.argv[3])
work=Path('fast29_muse')/f'{way}-{start}'
cfg=json.loads(Path(way+'.json').read_text())
it=batches(cfg,'train',rank,2,start)
print('begin',way,start,rank,time.time(),flush=True)
for step in (start+1,start+2):
    ref=[next(it) for _ in range(128)]
    assert ref==reader(work,way,step,rank)
    print(step,hashlib.sha256(json.dumps(ref,sort_keys=True).encode()).hexdigest(),flush=True)
(work/f'input.{rank}.ok').write_text(f'{start}\n')
