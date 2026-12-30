from pathlib import Path
import os,json,hashlib
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
MODELS={'L':'Llama-3.2-3B','Q':'Qwen3.5-4B-Base','S':'SmolLM3-3B-Base'}
CUT={'L':17,'Q':17,'S':19}
EDGES=('QL','LQ','LS','SL','QS','SQ')
STEPS=5000
BATCH=8
def atomic(path,data):
 path=Path(path);temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,ensure_ascii=False));temp.replace(path)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
