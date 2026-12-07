from collections import Counter

from .align import align


def token_counts(tokenizer, records, lang, min_count=1):
    c = Counter()
    for r in records:
        a = align(tokenizer, r["tokens"], r["langids"], r.get("text"))
        for sid, lid in zip(a["input_ids"], a["sub_lang"]):
            if lid == lang:
                c[sid] += 1
    return Counter({k: v for k, v in c.items() if v >= min_count})


def build_masks(tokenizer, mono_records, lang_a, lang_b, min_count=2):
    ca = token_counts(tokenizer, mono_records, lang_a, min_count)
    cb = token_counts(tokenizer, mono_records, lang_b, min_count)
    sa, sb = set(ca), set(cb)
    shared = sa & sb
    return {
        "lang_a": lang_a,
        "lang_b": lang_b,
        "mask_a": sorted(sa - shared),
        "mask_b": sorted(sb - shared),
        "shared": sorted(shared),
        "counts_a": ca,
        "counts_b": cb,
    }


def coverage(tokenizer, cs_records, masks):
    ma, mb, sh = set(masks["mask_a"]), set(masks["mask_b"]), set(masks["shared"])
    tot = in_a = in_b = in_sh = oov = 0
    for r in cs_records:
        a = align(tokenizer, r["tokens"], r["langids"], r.get("text"))
        for sid in a["input_ids"]:
            tot += 1
            if sid in ma:
                in_a += 1
            elif sid in mb:
                in_b += 1
            elif sid in sh:
                in_sh += 1
            else:
                oov += 1
    n = max(1, tot)
    return {"n_subwords": tot, "frac_mask_a": in_a / n, "frac_mask_b": in_b / n,
            "frac_shared": in_sh / n, "frac_unmasked": oov / n,
            "frac_contrastive": (in_a + in_b) / n}


def build_reference_mask(tokenizer, ref_records, ref_lang, exclude_records,
                         exclude_langs, min_count=2):
    ref = token_counts(tokenizer, ref_records, ref_lang, min_count)
    banned = set()
    for lang in exclude_langs:
        banned |= set(token_counts(tokenizer, exclude_records, lang, 1))
    mask = sorted(set(ref) - banned)
    return {"lang": ref_lang, "mask": mask, "counts": ref,
            "n_before_exclusion": len(ref), "n_excluded": len(ref) - len(mask)}


def frequency_matched_decoy(tokenizer, reference_mask, vocab_size=None,
                            forbidden=(), seed=0, n_bins=20):
    import random
    rng = random.Random(seed)
    V = vocab_size or len(tokenizer)
    banned = set(reference_mask) | set(forbidden)
    by_bin = {}
    for t in reference_mask:
        by_bin.setdefault(int(n_bins * t / max(1, V)), []).append(t)
    decoy = []
    for b, toks in by_bin.items():
        lo, hi = int(b * V / n_bins), int((b + 1) * V / n_bins)
        want = len(toks)
        target_lens = sorted(len(tokenizer.decode([t])) for t in toks)
        pool = [t for t in range(lo, hi) if t not in banned]
        rng.shuffle(pool)
        picked, li = [], 0
        for t in pool:
            if len(picked) >= want:
                break
            if abs(len(tokenizer.decode([t])) - target_lens[min(li, len(target_lens) - 1)]) <= 2:
                picked.append(t)
                li += 1
        decoy.extend(picked)
    return sorted(set(decoy))
