import glob
import hashlib
import os
import random
import re

import pandas as pd

TURN_RE = re.compile(r"^#(\d+)\s+([^:]{1,24}):\s*(.*)$")
CONTEXT_LADDER = [2, 4, 8, 16, 32, None]

PAIR_DIRS = {
    "hi-en": "answerable (hi-en)",
    "ar-dz-fr": "ar-dz-fr/answerable",
    "ha-en": "ha-en/answerable",
    "id-en": "id-en/answerable",
    "jv-id-en": "jv-id-en/answerable",
    "su-id-en": "su-id-en/answerable",
}


def parse_dialog(dialog):
    turns = []
    for line in str(dialog).splitlines():
        line = line.rstrip()
        if not line.strip():
            continue
        m = TURN_RE.match(line.strip())
        if m:
            turns.append({"n": int(m.group(1)),
                          "speaker": m.group(2).strip(),
                          "text": m.group(3).strip()})
        elif turns:
            turns[-1]["text"] = (turns[-1]["text"] + " " + line.strip()).strip()
    return turns


def render_context(turns, k):
    sel = turns if k is None else turns[-k:]
    return "\n".join(f"{t['speaker']}: {t['text']}" for t in sel), len(sel)


def build_items(root, pair, split="test", seed=0):
    sub = PAIR_DIRS[pair]
    paths = glob.glob(os.path.join(root, "raw_pingpong", sub,
                                   f"{split}-*.csv"))
    if not paths:
        return []
    df = pd.read_csv(paths[0])
    rng = random.Random(f"{pair}:{split}:{seed}")
    out = []
    for i, row in df.iterrows():
        turns = parse_dialog(row["dialog"])
        if not turns:
            continue
        opts = [str(row["chosen"])] + [str(row[f"rejected{j}"]) for j in range(1, 5)]
        order = list(range(5))
        rng.shuffle(order)
        shuffled = [opts[j] for j in order]
        gold = order.index(0)
        n_unique = len(set(shuffled))
        gold_text = shuffled[gold]
        gold_dup = shuffled.count(gold_text) > 1
        item = {
            "uid": f"pingpong/{pair}/{split}/{row.get('id', i)}",
            "n_unique_options": n_unique,
            "gold_duplicated": gold_dup,
            "usable_mcq": (n_unique == 5),
            "source": "pingpong",
            "pair": pair,
            "split": split,
            "topic": row.get("topic"),
            "lang_tag": row.get("lang"),
            "qtype": row.get("type"),
            "dialogue_id": (str(row["dialogue_id"])
                            if row.get("dialogue_id") is not None
                            and str(row.get("dialogue_id")) != "nan"
                            else "h" + hashlib.md5(
                                str(row["dialog"]).encode()).hexdigest()[:12]),
            "dialogue_id_source": ("provided"
                                   if row.get("dialogue_id") is not None
                                   and str(row.get("dialogue_id")) != "nan"
                                   else "derived_hash"),
            "question": str(row["question"]),
            "options": shuffled,
            "gold_index": gold,
            "gold_letter": "ABCDE"[gold],
            "n_turns_total": len(turns),
            "turns": turns,
            "context_ladder": {},
        }
        for k in CONTEXT_LADDER:
            ctx, n = render_context(turns, k)
            item["context_ladder"][str(k) if k else "full"] = {
                "n_turns": n,
                "n_chars": len(ctx),
                "context": ctx,
            }
        out.append(item)
    return out
