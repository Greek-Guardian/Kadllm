import torch,json
import torch.nn.functional as F
TAIL=32
def emit(stage, **payload):
    print('RESULT', json.dumps(dict(stage=stage, **payload), ensure_ascii=False), flush=True)
def blocks(model, h, start, end, past=0, cache=None, collect=()):
    size = h.shape[1]
    pos = torch.arange(past, past + size, device=h.device)[None]
    rot = model.model.rotary_emb(h, pos)
    mask = None
    if past and size > 1:
        key = torch.arange(past + size, device=h.device)
        mask = h.new_zeros((1, 1, size, past + size))
        mask.masked_fill_(key > pos[0, :, None], torch.finfo(h.dtype).min)
    states = {}
    for i in range(start, end):
        h = model.model.layers[i](h, attention_mask=mask, position_ids=pos, position_embeddings=rot, past_key_values=cache)
        if i in collect:
            states[i] = h
    return (h, states)
def logits(model, h):
    return model.lm_head(model.model.norm(h)).float()
def lower(model, ids, cut, past=0, cache=None):
    return blocks(model, model.model.embed_tokens(ids), 0, cut + 1, past, cache)[0]
def split_logits(b, mapped, cut, window=TAIL):
    h, _ = blocks(b, mapped, cut + 1, len(b.model.layers))
    return logits(b, h[:, -window:])
def kl(student, target):
    return F.kl_div(student.log_softmax(-1), target.log_softmax(-1), log_target=True, reduction='sum') / (target.shape[0] * target.shape[1])
