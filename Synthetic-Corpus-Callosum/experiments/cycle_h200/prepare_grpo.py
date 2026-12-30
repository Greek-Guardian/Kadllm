from settings import *
from models import tokenizer
import collections,yaml
def main():
 toks={k:tokenizer(k) for k in 'LQS'}
 src=PARENT/'phase1024/train.jsonl';rows=[];counts=collections.Counter()
 augmented="Passage: Mira left her notebook in the green drawer.\nQuestion: Where did Mira leave her notebook?\nSolution: The passage says she left it in the green drawer.\n#### the green drawer\n\nPassage:"
 needed={'math500':1536,'squad':1536,'continue':1024}
 for line in src.open():
  r=json.loads(line);t=r['task'];s=r['prompt'];s=s.replace('Passage:',augmented,1) if t=='squad' and int(r['id'][:8],16)%2==0 else s
  if counts[t]>=needed[t]:continue
  if not all(0<len(v)<=768 and not set(v).intersection(tok.all_special_ids) for tok in toks.values() for v in [tok.encode(s,add_special_tokens=False)]):continue
  rows.append(r);counts[t]+=1
 assert counts==needed,(counts,needed)
 assert len({r['id'] for r in rows})==4096
 f=ROOT/'grpo-common.jsonl';tmp=f.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));tmp.replace(f)
 protocol=yaml.safe_load((PARENT/'iterations/round-003/full/recipe.yaml').read_text())
 protocol.update(train=str(f),model_dir=str(PARENT/'models'),expected_parent=5000,output='grpo',reference_checkpoint=None,resume_optimizer=False)
 for e in EDGES:
  work=ROOT/'runs'/e;work.mkdir(exist_ok=True,parents=True);recipe=dict(protocol,checkpoint=str(work/'kl-5000.pt'));(work/'grpo.yaml').write_text(yaml.safe_dump(recipe))
 atomic(ROOT/'grpo_manifest.json',dict(source=sha(src),selected=sha(f),counts=dict(counts),ids=[r['id'] for r in rows],source_recipe=sha(PARENT/'iterations/round-003/full/recipe.yaml'),protocol={k:v for k,v in protocol.items() if k not in ('checkpoint','output')}))
if __name__=='__main__':main()
