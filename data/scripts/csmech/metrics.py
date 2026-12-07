from collections import Counter


def clean_seq(langids, la, lb):
    return [l for l in langids if l in (la, lb)]


def n_switches(langids, la, lb):
    c = clean_seq(langids, la, lb)
    return sum(1 for i in range(1, len(c)) if c[i] != c[i - 1])


def switch_positions(langids, la, lb):
    out, prev = [], None
    for i, l in enumerate(langids):
        if l not in (la, lb):
            continue
        if prev is not None and l != prev:
            out.append(i)
        prev = l
    return out


def switch_density(langids, la, lb):
    c = clean_seq(langids, la, lb)
    if len(c) < 2:
        return 0.0
    return n_switches(langids, la, lb) / (len(c) - 1)


def cmi(langids, la, lb):
    c = clean_seq(langids, la, lb)
    if not c:
        return 0.0
    counts = Counter(c)
    return 100.0 * (1.0 - max(counts.values()) / len(c))


def m_index(langids, la, lb):
    c = clean_seq(langids, la, lb)
    if not c:
        return 0.0
    k = 2
    p = [v / len(c) for v in Counter(c).values()]
    s = sum(x * x for x in p)
    if s == 0 or k == 1:
        return 0.0
    return (1 - s) / ((k - 1) * s)


def lang_profile(langids, la, lb):
    c = clean_seq(langids, la, lb)
    n = len(c) or 1
    counts = Counter(c)
    return {la: counts.get(la, 0) / n, lb: counts.get(lb, 0) / n, "n_clean": len(c)}


def utterance_class(langids, la, lb):
    c = set(clean_seq(langids, la, lb))
    if la in c and lb in c:
        return "cs"
    if la in c:
        return f"mono_{la}"
    if lb in c:
        return f"mono_{lb}"
    return "empty"
