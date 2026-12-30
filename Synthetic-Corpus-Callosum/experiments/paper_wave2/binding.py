import json,random,itertools,hashlib
from pathlib import Path
names=['Alice Bob Clara David'.split(),'Mira Taro Hana Luis'.split(),'Iris Evan Noor Ravi'.split()]
types={'digit':list('12345678'),'pad':['00'+str(i) for i in range(1,9)],'repeat':[str(i)*3 for i in range(1,9)],'gap':[str(i)+'0'+str(i) for i in range(1,9)],'hundred':[str(i)+'00' for i in range(1,9)],'word':'one two three four five six seven eight'.split(),'zh':list('一二三四五六七八'),'color':'red blue green yellow pink purple white black'.split(),'object':'book apple spoon hat ball chair box cup'.split(),'nonce':'nax kivo lep tov rux zep pon fum'.split(),'symbol':list('@#$%&*+=')}
templates=[('{} holds {}.','What does {} hold?'),('{}: {}','Which value belongs to {}?'),('The value assigned to {} is {}.','What value was assigned to {}?')]
seen=set()
for j,(split,n) in enumerate([('train',512),('dev',64),('test',256)]):
 rng=random.Random(1402+j);rows=[]
 for k,values in types.items():
  if j==0 and k not in ['digit','pad','hundred']:continue
  for i in range(n):
   t,q=templates[j]
   people=rng.sample(names[j],4)
   while True:
    v=rng.sample(values,4);a,b=sorted(rng.sample(range(4),2));w=v.copy();w[a],w[b]=w[b],w[a]
    if all(tuple(zip(people,z)) not in seen for z in (v,w)):break
   for z in (v,w):seen.add(tuple(zip(people,z)))
   for world,z in enumerate((v,w)):
    context=' '.join(t.format(x,y) for x,y in zip(people,z))
    for query,pos in enumerate((a,b)):
     rows.append(dict(family=f'{split}-{k}-{i}',kind=k,world=world,query=query,context=context,question=q.format(people[pos]),answer=z[pos],foil=z[b if pos==a else a],positions=[a,b]))
 assert len(rows)==n*4*(3 if not j else len(types))
 p=Path(split+'.jsonl');p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
 print(split,len(rows),hashlib.sha256(p.read_bytes()).hexdigest())
