import random

from . import metrics


def eligible_switch_positions(rec, flank=2):
    langids = rec["langids"]
    la, lb = rec["lang_a"], rec["lang_b"]
    clean_idx = [i for i, l in enumerate(langids) if l in (la, lb)]
    pos_in_clean = {i: k for k, i in enumerate(clean_idx)}
    n = len(clean_idx)
    out = []
    for p in rec["switch_positions"]:
        k = pos_in_clean.get(p)
        if k is None:
            continue
        if k >= flank and (n - k) >= flank:
            out.append(p)
    return out


def select_probe_items(records, min_clean=6, max_amb_ratio=0.25, flank=2,
                       require_switch=True):
    out = []
    for r in records:
        if r["class"] != "cs":
            continue
        if r["n_clean"] < min_clean:
            continue
        if r["n_other"] > 0:
            continue
        if r["n_tokens"] and (r["n_amb"] / r["n_tokens"]) > max_amb_ratio:
            continue
        anchors = eligible_switch_positions(r, flank=flank)
        if require_switch and not anchors:
            continue
        rec = dict(r)
        rec["anchors"] = anchors
        rec["n_anchors"] = len(anchors)
        out.append(rec)
    return out


def select_mono_controls(records, min_clean=6, max_amb_ratio=0.25):
    out = []
    for r in records:
        if not r["class"].startswith("mono_"):
            continue
        if r["n_clean"] < min_clean:
            continue
        if r["n_other"] > 0:
            continue
        if r["n_tokens"] and (r["n_amb"] / r["n_tokens"]) > max_amb_ratio:
            continue
        out.append(dict(r))
    return out


def match_mono_to_cs(cs_items, mono_items, tol=2, seed=0):
    rng = random.Random(seed)
    buckets = {}
    for m in mono_items:
        buckets.setdefault(m["n_clean"], []).append(m)
    for v in buckets.values():
        rng.shuffle(v)
    used, pairs = set(), []
    for c in cs_items:
        target = c["n_clean"]
        cand = None
        for d in range(tol + 1):
            for n in (target - d, target + d):
                for m in buckets.get(n, []):
                    if m["uid"] not in used:
                        cand = m
                        break
                if cand:
                    break
            if cand:
                break
        if cand:
            used.add(cand["uid"])
            pairs.append((c["uid"], cand["uid"], c["n_clean"], cand["n_clean"]))
    return pairs


def token_shuffle(rec, seed=0):
    rng = random.Random(f"{rec['uid']}:tok:{seed}")
    idx = list(range(len(rec["tokens"])))
    rng.shuffle(idx)
    return {
        "control": "token_shuffle",
        "tokens": [rec["tokens"][i] for i in idx],
        "langids": [rec["langids"][i] for i in idx],
    }


def _blocks(rec):
    toks, lids = rec["tokens"], rec["langids"]
    la, lb = rec["lang_a"], rec["lang_b"]
    tail = []
    n = len(toks)
    while n > 0 and lids[n - 1] == "PUNCT":
        tail.insert(0, (toks[n - 1], lids[n - 1]))
        n -= 1
    blocks, cur, cur_lang = [], [], None
    for i in range(n):
        key = lids[i] if lids[i] in (la, lb) else cur_lang
        if cur and key != cur_lang:
            blocks.append((cur_lang, cur))
            cur = []
        cur.append((toks[i], lids[i]))
        cur_lang = key
    if cur:
        blocks.append((cur_lang, cur))
    return blocks, tail


def _emit(blocks, tail):
    toks = [t for _, b in blocks for t, _ in b] + [t for t, _ in tail]
    lids = [l for _, b in blocks for _, l in b] + [l for _, l in tail]
    return toks, lids


def block_permute(rec, seed=0):
    rng = random.Random(f"{rec['uid']}:blk:{seed}")
    blocks, tail = _blocks(rec)
    if len(blocks) > 1:
        original = list(blocks)
        for _ in range(20):
            rng.shuffle(blocks)
            if blocks != original:
                break
        else:
            blocks = list(reversed(original))
    toks, lids = _emit(blocks, tail)
    return {"control": "block_permute", "tokens": toks, "langids": lids}


def within_block_shuffle(rec, seed=0):
    rng = random.Random(f"{rec['uid']}:wblk:{seed}")
    blocks, tail = _blocks(rec)
    out = []
    for lang, b in blocks:
        if len(b) > 1:
            original = list(b)
            bb = list(b)
            for _ in range(20):
                rng.shuffle(bb)
                if bb != original:
                    break
            out.append((lang, bb))
        else:
            out.append((lang, b))
    toks, lids = _emit(out, tail)
    return {"control": "within_block_shuffle", "tokens": toks, "langids": lids}


def constrained_block_permute(rec, seed=0):
    rng = random.Random(f"{rec['uid']}:cblk:{seed}")
    blocks, tail = _blocks(rec)
    if len(blocks) < 3:
        return None
    la, lb = rec["lang_a"], rec["lang_b"]
    base_sw = metrics.n_switches(rec["langids"], la, lb)
    first, last = blocks[0][0], blocks[-1][0]
    original = list(blocks)
    for _ in range(200):
        cand = list(blocks)
        rng.shuffle(cand)
        if cand == original:
            continue
        if cand[0][0] != first or cand[-1][0] != last:
            continue
        toks, lids = _emit(cand, tail)
        if metrics.n_switches(lids, la, lb) != base_sw:
            continue
        return {"control": "constrained_block_permute", "tokens": toks,
                "langids": lids}
    return None


def add_controls(rec, seed=0):
    out = dict(rec)
    la, lb = rec["lang_a"], rec["lang_b"]
    ctrls = {}
    for fn in (token_shuffle, block_permute, within_block_shuffle,
               constrained_block_permute):
        c = fn(rec, seed=seed)
        if c is None:
            continue
        name = c.pop("control")
        c["n_switches"] = metrics.n_switches(c["langids"], la, lb)
        c["switch_positions"] = metrics.switch_positions(c["langids"], la, lb)
        c["text"] = " ".join(c["tokens"])
        ctrls[name] = c
    out["controls"] = ctrls
    out["has_constrained_permute"] = "constrained_block_permute" in ctrls
    return out
