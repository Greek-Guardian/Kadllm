import json,hashlib
from pathlib import Path
M=json.load(open('ql0856/manifest.json'))
assert M['config']['held']=='QL' and 'QL' not in M['config']['edges']
assert M['bridge']==hashlib.sha256(Path('ql0856/bridge.pt').read_bytes()).hexdigest()
A=json.load(open('inputs.json'))['squad']
assert len(A)==512
def prompt(i):
 n,q,g,s,passage=A[i]
 assert s.endswith('\nQuestion: '+q+'\nSolution:')
 return "Answer the question using the passage. Give only the exact answer span on one line.\n\nPassage: The kite was blue.\nQuestion: What color was the kite?\nAnswer: blue\n\nPassage: "+passage+'\nQuestion: '+q+'\nAnswer:'
