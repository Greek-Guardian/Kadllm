"""从供体第一个原始分片构造只含 embedding、0..3 块的 Qwen3Model。"""
from pathlib import Path
import hashlib,json,sys
from safetensors.torch import safe_open
from transformers import AutoConfig,Qwen3Model
import torch
def donor(root):
 root=Path(root)
 path=root/'model-00001-of-00005.safetensors'
 digest=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(8388608),b''):digest.update(chunk)
 assert digest.hexdigest()=='9983f1b9ef2f60e7c3730d9bc11ada914e6ec630639b5b020a89bd158cd0446b'
 cfg=AutoConfig.from_pretrained(root,local_files_only=True)
 assert cfg.hidden_size==4096 and cfg.num_hidden_layers==36
 cfg.num_hidden_layers=4
 cfg.layer_types=['full_attention']*4
 cfg._attn_implementation='sdpa'
 with torch.device('meta'):m=Qwen3Model(cfg)
 m.norm=torch.nn.Identity()
 with safe_open(path,framework='pt',device='cpu') as f:
  state={k:f.get_tensor('model.'+k).to(torch.bfloat16) for k in m.state_dict()}
 m.load_state_dict(state,strict=True,assign=True)
 return m.eval()
