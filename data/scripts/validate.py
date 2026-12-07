#!/usr/bin/env python3
"""Check the built datasets."""
import glob
import json
import os
import sys
from collections import Counter

FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def check_probe_file(path):
    recs = load(path)
    name = os.path.basename(path)
    check(len(recs) > 0, f"{name}: empty")
    for r in recs:
        la, lb = r["lang_a"], r["lang_b"]
        check(len(r["tokens"]) == len(r["langids"]),
              f"{name}:{r['uid']}: token/langid length mismatch")
        check(r["text"].strip() != "", f"{name}:{r['uid']}: empty text")
        check(r["n_other"] == 0, f"{name}:{r['uid']}: third-language token present")
        clean = [(i, l) for i, l in enumerate(r["langids"]) if l in (la, lb)]
        pos = {i: k for k, (i, l) in enumerate(clean)}
        for a in r["anchors"]:
            check(a in pos, f"{name}:{r['uid']}: anchor {a} not a clean token")
            if a in pos:
                k = pos[a]
                check(k >= 1 and clean[k][1] != clean[k - 1][1],
                      f"{name}:{r['uid']}: anchor {a} is not a language change")
                check(k >= 2 and (len(clean) - k) >= 2,
                      f"{name}:{r['uid']}: anchor {a} lacks 2-token flanks")
        check(r["class"] == "cs", f"{name}:{r['uid']}: not code-switched")
        check(0.0 < r["cmi"] <= 100.0, f"{name}:{r['uid']}: cmi out of range")
        for cname, c in r.get("controls", {}).items():
            check(Counter(c["tokens"]) == Counter(r["tokens"]),
                  f"{name}:{r['uid']}: control {cname} changed token multiset")
            check(len(c["tokens"]) == len(c["langids"]),
                  f"{name}:{r['uid']}: control {cname} length mismatch")
        check(c_is_nonidentity(r), f"{name}:{r['uid']}: block_permute is identity")
    return len(recs)


def c_is_nonidentity(r):
    bp = r.get("controls", {}).get("block_permute")
    if not bp:
        return True
    if len({l for l in r["langids"] if l in (r["lang_a"], r["lang_b"])}) < 2:
        return True
    return bp["tokens"] != r["tokens"]


def check_matches(path, cs_path, mono_path):
    cs = {r["uid"] for r in load(cs_path)}
    mono = {r["uid"] for r in load(mono_path)}
    seen = set()
    with open(path, encoding="utf-8") as fh:
        next(fh)
        n = 0
        for line in fh:
            if not line.strip():
                continue
            a, b, c, d = line.strip().split(",")
            n += 1
            check(a in cs, f"{os.path.basename(path)}: cs uid {a} not in cs file")
            check(b in mono, f"{os.path.basename(path)}: mono uid {b} missing")
            check(b not in seen, f"{os.path.basename(path)}: mono uid {b} reused")
            seen.add(b)
            check(abs(int(c) - int(d)) <= 2,
                  f"{os.path.basename(path)}: length gap >2 for {a}")
    return n


def check_pingpong(path):
    recs = load(path)
    for r in recs:
        check(len(r["options"]) == 5, f"{r['uid']}: not 5 options")
        check("usable_mcq" in r, f"{r['uid']}: missing usable_mcq flag")
        if r.get("usable_mcq"):
            check(len(set(r["options"])) == 5, f"{r['uid']}: duplicate options")
        check(not (r.get("usable_mcq") and r.get("gold_duplicated")),
              f"{r['uid']}: usable item has duplicated gold")
        check(0 <= r["gold_index"] < 5, f"{r['uid']}: bad gold index")
        check(r["n_turns_total"] == len(r["turns"]), f"{r['uid']}: turn count mismatch")
        ladder = r["context_ladder"]
        check("full" in ladder, f"{r['uid']}: no full context")
        prev = -1
        for k in ["2", "4", "8", "16", "32", "full"]:
            if k in ladder:
                check(ladder[k]["n_turns"] >= prev,
                      f"{r['uid']}: ladder not monotonic at {k}")
                prev = ladder[k]["n_turns"]
        check(ladder["full"]["n_turns"] == r["n_turns_total"],
              f"{r['uid']}: full ladder != total turns")
        check(r["question"].strip() != "", f"{r['uid']}: empty question")
    gold = Counter(r["gold_letter"] for r in recs)
    if recs:
        check(max(gold.values()) / len(recs) < 0.45,
              f"{os.path.basename(path)}: gold letter imbalance {dict(gold)}")
    return len(recs)


def check_parallel(path):
    recs = load(path)
    for r in recs:
        check(r["mono_en"].strip() != "" and r["cs_hinglish"].strip() != "",
              f"{r['uid']}: empty side")
    return len(recs)


def main(out):
    counts = {}
    for p in sorted(glob.glob(f"{out}/bangor/*_cs.jsonl")) + \
             sorted(glob.glob(f"{out}/lince/lid_cs.jsonl")):
        counts[os.path.relpath(p, out)] = check_probe_file(p)
    for p in sorted(glob.glob(f"{out}/bangor/*_matches.csv")):
        corpus = os.path.basename(p).replace("_matches.csv", "")
        counts[os.path.relpath(p, out)] = check_matches(
            p, f"{out}/bangor/{corpus}_cs.jsonl", f"{out}/bangor/{corpus}_mono.jsonl")
    for p in sorted(glob.glob(f"{out}/pingpong/*.jsonl")):
        counts[os.path.relpath(p, out)] = check_pingpong(p)
    counts["lince/parallel"] = check_parallel(
        f"{out}/lince/parallel_en_hinglish.jsonl")

    print("checked:")
    for k, v in counts.items():
        print(f"  {k:48s} {v:6d}")
    print(f"\nTOTAL FAILURES: {len(FAIL)}")
    for f in FAIL[:25]:
        print("  FAIL", f)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
