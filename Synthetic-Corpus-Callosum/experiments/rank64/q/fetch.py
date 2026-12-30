"""只下载两端实际需要的公开分片和 tokenizer，按审计记录验 SHA。"""
import hashlib,sys,shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
root=Path(sys.argv[1])
revs={'Qwen3-8B-Base':'49e3418fbbbca6ecbdf9608b4d22e5a407081db4','Qwen3-4B-Base':'906bfd4b4dc7f14ee4320094d8b41684abff8539'}
for row in Path(__file__).with_name('models.sha').read_text().splitlines():
 h,rel=row.split()
 name,f=rel.split('/')
 if name=='Qwen3-8B-Base' and f.startswith('model-') and not f.startswith('model-00001'):continue
 p=hf_hub_download('Qwen/'+name,f,revision=revs[name],local_dir=root/name,token=False)
 with open(p,'rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==h,rel
 print(rel,'OK')
