def lossless(al, raw):
    try:
        return al.encode_prefix(raw)
    except UnicodeDecodeError:
        pass
    # Re-render each invalid UTF-8 span via the donor ByteLevel alphabet.
    # A later prefix is encoded again in full so incomplete sequences can join.
    ids=[]
    rest=raw
    while rest:
        try:
            text=rest.decode('utf-8', 'strict')
        except UnicodeDecodeError as exc:
            ids.extend(al.a.encode(rest[:exc.start].decode('utf-8'),add_special_tokens=False))
            bad=rest[exc.start:exc.end]
            if not bad: raise
            spelling=''.join(al.char[x] for x in bad)
            ids.extend(t.id for t in al.a.backend_tokenizer.model.tokenize(spelling))
            rest=rest[exc.end:]
        else:
            ids.extend(al.a.encode(text,add_special_tokens=False))
            break
    if b''.join(al.abytes[i] for i in ids)!=raw:
        raise ValueError("Donor byte reconstruction mismatch")
    if b"\xa0" in raw and len(raw)==630:print("BYTE_ROUNDTRIP",len(raw),raw[-1],ids[-1],flush=True)
    return ids
