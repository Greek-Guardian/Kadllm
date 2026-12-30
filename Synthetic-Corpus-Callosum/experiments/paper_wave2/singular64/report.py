import csv,json
from pathlib import Path
root=Path(__file__).resolve().parent
d=json.loads((root/'results.json').read_text())
s=d['scores']
assert len(s)==44
with (root/'scores.csv').open('w',encoding='utf-8-sig') as f:
 w=csv.writer(f)
 w.writerow(['权重','样本','分母','严格正确数','去尾标点正确数','首词正确数','严格%','去尾标点%','首词%'])
 for name,rows in s.items():
  for (dataset,n),row in zip([('原集',896),('留出',3584),('留出两向皆对',1792)],rows):
   w.writerow([name,dataset,n,*row,*[round(x*100/n,2) for x in row]])
for k,v in s.items():
 print(k,*[round(x/35.84,2) for x in v[1]])
