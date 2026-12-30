"""Factor the A tokenizer at verified ASCII word/space boundaries."""

import bisect, re


def accelerate(align):
    original_plan = align.plan
    original_encode = align.encode_prefix

    def plan(ids):
        if align.b.eos_token_id in ids:
            return original_plan(ids)
        data = b"".join(align.bbytes[v] for v in ids)
        aa = original_encode(data)
        offsets = {0: 0}
        pos = 0
        for i, t in enumerate(aa):
            pos += len(align.abytes[t])
            offsets[pos] = i + 1
        # The Llama-3 split regex ends an alphabetic run before an ASCII
        # space followed by an ASCII letter. BPE cannot merge across it.
        cuts = [0]
        for m in re.finditer(rb"(?<=[a-zA-Z]) (?=[a-zA-Z])", data):
            k = m.start()
            if k - cuts[-1] >= 160 and k in offsets:
                cuts.append(k)

        def encode(prefix):
            n = len(prefix)
            k = cuts[bisect.bisect_right(cuts, n - 2) - 1] if n >= 2 else 0
            return aa[: offsets[k]] + original_encode(prefix[k:])

        align.encode_prefix = encode
        try:
            return original_plan(ids)
        finally:
            align.encode_prefix = original_encode

    return plan
