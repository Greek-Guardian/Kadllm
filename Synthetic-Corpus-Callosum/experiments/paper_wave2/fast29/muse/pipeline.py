import torch
from concurrent.futures import ThreadPoolExecutor

@torch.no_grad()
def donor(a,row):
    ids=torch.tensor([row['donor']],device=a.device)
    return a(input_ids=ids,use_cache=False).last_hidden_state[:,row['ends']]

def pairs(a,b,rows):
    # 独立供体线程，单窗口预取，传输前同步事件
    def produce(row):
        if a.device.type=='cpu':return donor(a,row),None
        with torch.cuda.device(a.device):
            x=donor(a,row)
            return x,torch.cuda.current_stream().record_event()
    with ThreadPoolExecutor(1) as pool:
        pending=pool.submit(produce,rows[0])
        for i,row in enumerate(rows):
            with torch.no_grad():
                y=b(input_ids=torch.tensor([row['reader']],device=b.device),use_cache=False).last_hidden_state
            x,evt=pending.result()
            if evt is not None:torch.cuda.current_stream(b.device).wait_event(evt)
            x=x.to(b.device,non_blocking=True).float()
            if i+1<len(rows):pending=pool.submit(produce,rows[i+1])
            yield x,y
