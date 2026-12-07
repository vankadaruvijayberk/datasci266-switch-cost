from collections import defaultdict


def word_char_spans(tokens, text):
    spans, cur = [], 0
    for tok in tokens:
        idx = text.find(tok, cur)
        if idx < 0:
            return None
        spans.append((idx, idx + len(tok)))
        cur = idx + len(tok)
    return spans


def align(tokenizer, tokens, langids, text=None):
    text = text if text is not None else " ".join(tokens)
    spans = word_char_spans(tokens, text)
    if spans is not None:
        enc = tokenizer(text, add_special_tokens=False,
                        return_offsets_mapping=True)
        ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        word_of = []
        for (s, e) in offsets:
            if e <= s:
                word_of.append(None)
                continue
            w = None
            for wi, (ws, we) in enumerate(spans):
                if s < we and ws < e:
                    w = wi
                    break
            word_of.append(w)
        covered = {w for w in word_of if w is not None}
        if len(covered) == len(tokens):
            sub_lang = [langids[w] if w is not None else "PUNCT" for w in word_of]
            w2s = defaultdict(list)
            for si, w in enumerate(word_of):
                if w is not None:
                    w2s[w].append(si)
            return {"strategy": "offsets", "input_ids": ids,
                    "sub_lang": sub_lang, "word_to_subword": dict(w2s),
                    "n_sub": len(ids)}

    ids, sub_lang, w2s, cur = [], [], {}, 0
    for wi, (tok, lid) in enumerate(zip(tokens, langids)):
        piece = tokenizer(((" " if wi else "") + tok), add_special_tokens=False)
        pid = piece["input_ids"]
        if not pid:
            pid = tokenizer(tok, add_special_tokens=False)["input_ids"] or []
        ids.extend(pid)
        sub_lang.extend([lid] * len(pid))
        w2s[wi] = list(range(cur, cur + len(pid)))
        cur += len(pid)
    return {"strategy": "per_word", "input_ids": ids, "sub_lang": sub_lang,
            "word_to_subword": w2s, "n_sub": len(ids)}


def anchor_subword(alignment, anchor_word_index):
    subs = alignment["word_to_subword"].get(anchor_word_index)
    return subs[0] if subs else None


def fertility(tokenizer, records, langs):
    acc = {l: [0, 0] for l in langs}
    for r in records:
        a = align(tokenizer, r["tokens"], r["langids"], r.get("text"))
        for wi, lid in enumerate(r["langids"]):
            if lid in acc:
                acc[lid][0] += len(a["word_to_subword"].get(wi, []))
                acc[lid][1] += 1
    return {l: (v[0] / v[1] if v[1] else None) for l, v in acc.items()}
