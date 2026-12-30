"""正式训练原始顺序预取，每步包含两条 lane 的交错 256 窗。"""
import hashlib,json,os,sys,time
from pathlib import Path
from data import batches

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def reader(work,way,step,rank):
    f=work/f'{step}.json'
    for _ in range(1800):
        if f.exists():break
        time.sleep(1)
    raw=f.read_bytes()
    assert sha(raw)==f.with_suffix('.sha').read_text()
    record=json.loads(raw)
    assert record['step']==step and record['way']==way and len(record['rows'])==256
    return record['rows'][rank::2]

def write(way,step,work):
    cfg=json.loads(Path(way+'.json').read_text())
    assert cfg['corpus_sha']==sha(Path('../formal/manifest.json').read_bytes())
    print('start',time.time(),way,step,flush=True)
    it=batches(cfg,'train',0,1,step)
    for s in range(step+1,cfg['steps']+1):
        while s>step+16 and not (work/f'used-{s-16}').exists():
            if (work/'stop').exists():return
            time.sleep(3)
        rows=[next(it) for _ in range(256)]
        raw=json.dumps(dict(way=way,step=s,rows=rows),separators=(',',':')).encode()
        f=work/f'{s}.json'
        assert not f.exists()
        f.with_suffix('.sha').write_text(sha(raw))
        tmp=f.with_suffix('.tmp')
        tmp.write_bytes(raw)
        tmp.replace(f)
        print('ready',s,time.time(),sha(raw),flush=True)
if __name__=='__main__':write(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]))
