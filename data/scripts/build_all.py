#!/usr/bin/env python3
"""Build the datasets. Usage: python build_all.py <raw_root> <out_dir>"""
import json
import os
import statistics as st
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from csmech import bangor, codemixqa, lince, pingpong
from csmech import select as S


def write_jsonl(path, records):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(records)


def describe(nums):
    nums = list(nums)
    if not nums:
        return {}
    return {"n": len(nums), "mean": round(st.mean(nums), 3),
            "median": st.median(nums),
            "min": min(nums), "max": max(nums)}


def main(root, out):
    stats = {}

    for corpus in bangor.PAIRS:
        utts = bangor.build_utterances(root, corpus)
        cs = S.select_probe_items(utts)
        cs = [S.add_controls(r) for r in cs]
        mono = S.select_mono_controls(utts)
        matches = S.match_mono_to_cs(cs, mono)
        mono_used = {m[1] for m in matches}
        mono_sel = [m for m in mono if m["uid"] in mono_used]

        write_jsonl(f"{out}/bangor/{corpus}_cs.jsonl", cs)
        write_jsonl(f"{out}/bangor/{corpus}_mono.jsonl", mono_sel)
        write_jsonl(f"{out}/bangor/{corpus}_mono_pool.jsonl",
                    [{k: v for k, v in m.items() if k != "context"}
                     for m in mono])
        os.makedirs(f"{out}/bangor", exist_ok=True)
        with open(f"{out}/bangor/{corpus}_matches.csv", "w", encoding="utf-8") as fh:
            fh.write("cs_uid,mono_uid,cs_n_clean,mono_n_clean\n")
            for a, b, c, d in matches:
                fh.write(f"{a},{b},{c},{d}\n")

        stats[f"bangor/{corpus}"] = {
            "pair": bangor.PAIRS[corpus][0] + "-" + bangor.PAIRS[corpus][1],
            "utterances_total": len(utts),
            "class_counts": dict(Counter(u["class"] for u in utts)),
            "cs_probe_items": len(cs),
            "mono_matched": len(mono_sel),
            "n_clean": describe(r["n_clean"] for r in cs),
            "n_switches": describe(r["n_switches"] for r in cs),
            "n_anchors": describe(r["n_anchors"] for r in cs),
            "switch_density": describe(round(r["switch_density"], 4) for r in cs),
            "cmi": describe(round(r["cmi"], 2) for r in cs),
            "amb_rate": round(sum(r["n_amb"] for r in cs)
                              / max(1, sum(r["n_tokens"] for r in cs)), 4),
            "context_turns": describe(r["n_context_turns"] for r in cs),
        }

    par = lince.build_parallel(root)
    write_jsonl(f"{out}/lince/parallel_en_hinglish.jsonl", par)
    lid = lince.build_lid(root)
    lid_cs = S.select_probe_items(lid, min_clean=6)
    lid_cs = [S.add_controls(r) for r in lid_cs]
    write_jsonl(f"{out}/lince/lid_cs.jsonl", lid_cs)
    stats["lince/parallel"] = {
        "pairs": len(par),
        "n_tok_en": describe(r["n_tok_en"] for r in par),
        "n_tok_cs": describe(r["n_tok_cs"] for r in par),
    }
    stats["lince/lid"] = {
        "sentences_total": len(lid),
        "cs_probe_items": len(lid_cs),
        "n_clean": describe(r["n_clean"] for r in lid_cs),
        "n_switches": describe(r["n_switches"] for r in lid_cs),
        "n_anchors": describe(r["n_anchors"] for r in lid_cs),
        "cmi": describe(round(r["cmi"], 2) for r in lid_cs),
    }

    pp_tot = 0
    for pair in pingpong.PAIR_DIRS:
        items = pingpong.build_items(root, pair, "test")
        if not items:
            continue
        pp_tot += write_jsonl(f"{out}/pingpong/{pair}.jsonl", items)
        stats[f"pingpong/{pair}"] = {
            "items": len(items),
            "dialogues": len({i.get("dialogue_id") or i["uid"] for i in items}),
            "n_turns_total": describe(i["n_turns_total"] for i in items),
            "gold_balance": dict(Counter(i["gold_letter"] for i in items)),
            "full_ctx_chars": describe(
                i["context_ladder"]["full"]["n_chars"] for i in items),
        }
    stats["pingpong/_total_items"] = pp_tot

    syn = codemixqa.build(root, languages=["Hindi", "Spanish", "Indonesian"],
                          per_cell=250)
    write_jsonl(f"{out}/codemixqa/synthetic.jsonl", syn)
    stats["codemixqa"] = {
        "items": len(syn),
        "cells": {f"{k[0]}/{k[1]}": v for k, v in
                  Counter((s["language"], s["method"]) for s in syn).items()},
    }

    os.makedirs(out, exist_ok=True)
    with open(f"{out}/stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False)[:5000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
