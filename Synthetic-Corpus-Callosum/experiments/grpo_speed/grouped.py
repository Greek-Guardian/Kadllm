"""Parallel same-prompt sampling with per-lane donor retokenization and rollback."""
import codecs
import torch
from transformers import DynamicCache
from scoring import ANSWER, NEXT, trim
from arch_helpers import branch_forward


def replace_tail(prev, nxt):
    k = 0
    while k < min(len(prev), len(nxt)) and prev[k] == nxt[k]:
        k += 1
    if k < len(prev):
        k = min(k, len(nxt) - 1)
    return k, nxt[k:]


@torch.no_grad()
def sample_group(m, ids, row, limit, size, forced=None):
    hybrid=m.A.config.model_type in ('granitemoehybrid','qwen3_5_text')
    if not hybrid and m.A.config.model_type not in ('llama','arcee','mimo','qwen3','olmo3') or m.A.config._attn_implementation != 'sdpa':
        raise ValueError('Requires supported donor with SDPA and explicit position IDs')
    dev = m.dev
    plan = m.align.plan(ids)
    prompt_forward=branch_forward
    if hybrid:
        from .hybrid import Hybrid
        from train import branch_forward as prompt_forward
    prompt = prompt_forward(m.A, [plan])[:, plan.at_b]
    window=getattr(m.A.config,'sliding_window',None)
    ac = DynamicCache(config=m.A.config)
    bc = DynamicCache(config=m.B.config)
    shared_b=getattr(getattr(m.B,'config',None),'model_type',None)=='granitemoehybrid'
    copies=1 if shared_b else size
    z = m.B(inputs_embeds=m.mapped(prompt, m.bridge).expand(copies,-1,-1).contiguous(),
            past_key_values=bc, use_cache=True).last_hidden_state[:, -1:]
    if shared_b:
        # Granite Mamba 预填充的中间张量随批量线性膨胀，单次计算后独立复制状态。
        bc.reorder_cache(torch.zeros(size,dtype=torch.long,device=dev))
        z=z.expand(size,-1,-1)
    raw = [b''.join(m.align.bbytes[t] for t in ids)] * size
    prev = [m.align.encode_prefix(raw[0])] * size
    if window and len(prev[0])>=window:
        raise ValueError('prompt exceeds donor window')
    last = m.A(torch.tensor(prev[:1] if hybrid else prev,device=dev), past_key_values=ac,
               use_cache=True).last_hidden_state[:, -1:]
    # Each logical prefix owns a list of indices into an append-only physical KV cache.
    if hybrid:
        # 混合层的长 prompt 只前向一次，按 batch 维复制卷积、SSM 和注意力状态。
        ac.reorder_cache(torch.zeros(size,dtype=torch.long,device=dev))
        last=last.expand(size,-1,-1)
        recurrent=Hybrid(m,prev,ac)
        del ac
    slots = [list(range(len(p))) for p in prev]
    occupied = len(prev[0])
    pending = [b''] * size
    eos = row['task'] != 'continue'
    active = [True]*size
    feats = [[prompt] for _ in range(size)]
    tokens = [[] for _ in range(size)]
    masks = [[] for _ in range(size)]
    sampled = [[] for _ in range(size)]
    lanes = torch.arange(size,device=dev)
    for n in range(limit):
        mask = torch.stack([m.mask(p,eos) for p in pending])
        logp = (m.head(z[:, -1]).float().div_(m.temp)
                .masked_fill_(~mask,-torch.inf).log_softmax(-1))
        if forced is None:
            drawn = torch.multinomial(logp.exp(),1).squeeze(1)
        else:
            drawn = torch.tensor([forced[i][n] if active[i] else 0 for i in range(size)],device=dev)
        lp = logp[lanes,drawn]
        pieces = [[] for _ in range(size)]
        for i,t in enumerate(drawn.tolist()):
            if not active[i]:
                continue
            tokens[i].append(t)
            masks[i].append(mask[i])
            sampled[i].append(lp[i])
            stop = t == m.bt.eos_token_id or n+1 == limit
            if not stop and eos and len(tokens[i])%8 == 0:
                text = m.bt.decode(tokens[i])
                _,mark = trim(text,ANSWER)
                stop = NEXT.search(text) or (mark and '\n' in text[mark.end():])
            if stop:
                active[i] = False
                continue
            added = m.align.bbytes[t]
            joined = pending[i]+added
            _,used = codecs.utf_8_decode(joined,'strict',False)
            pending[i] = joined[used:]
            raw[i] += added
            nxt = m.align.encode_prefix(raw[i])
            k,pieces[i] = replace_tail(prev[i],nxt)
            del slots[i][k:]
            prev[i] = nxt
        if not any(active):
            break
        width = max(map(len,pieces))
        if hybrid:
            last=recurrent.advance(prev,active,last)
        elif width:
            if window and occupied+width>=window:
                raise ValueError('physical cache reaches donor window')
            # Padding and invalidated BPE tails stay in storage but are invisible to attention.
            valid = torch.zeros(size,1,width,occupied+width,dtype=torch.bool)
            positions = []
            for i,part in enumerate(pieces):
                positions.append(list(range(len(slots[i]),len(slots[i])+width)))
                valid[i,0,:,slots[i]] = True
                for j in range(width):
                    valid[i,0,j,occupied:occupied+j+1] = True
                slots[i].extend(range(occupied,occupied+len(part)))
            new = m.A(torch.tensor([p+[0]*(width-len(p)) for p in pieces],device=dev),
                      position_ids=torch.tensor(positions,device=dev),
                      attention_mask=valid.to(dev),past_key_values=ac,use_cache=True).last_hidden_state
            occupied += width
            last = torch.cat([new[i:i+1,len(p)-1:len(p)] if p else last[i:i+1]
                              for i,p in enumerate(pieces)])
        for i in range(size):
            if active[i]:
                feats[i].append(last[i:i+1])
        z = m.B(inputs_embeds=m.mapped(last,m.bridge),past_key_values=bc,
                use_cache=True).last_hidden_state
    return [(torch.cat(feats[i],1),tokens[i],torch.stack(masks[i]),torch.stack(sampled[i]))
            for i in range(size)]
