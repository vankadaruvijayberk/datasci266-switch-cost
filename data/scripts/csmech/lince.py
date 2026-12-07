import glob
import os

import pandas as pd

from . import metrics

LID_MAP = {"lang1": "eng", "lang2": "hin", "ne": "AMB", "ambiguous": "AMB",
           "mixed": "AMB", "fw": "OTHER", "other": "SYMBOL", "unk": "OTHER"}


def build_parallel(root, max_items=None):
    paths = glob.glob(os.path.join(root, "raw_hf_mt", "data", "train-*.parquet"))
    if not paths:
        return []
    df = pd.read_parquet(paths[0])
    out = []
    for i, row in df.iterrows():
        en, hi = str(row["english"]).strip(), str(row["hinglish"]).strip()
        if not en or not hi:
            continue
        out.append({
            "uid": f"lince-mt/{i}",
            "source": "lince_mt",
            "pair": "eng-hin",
            "mono_en": en,
            "cs_hinglish": hi,
            "n_tok_en": len(en.split()),
            "n_tok_cs": len(hi.split()),
        })
        if max_items and len(out) >= max_items:
            break
    return out


def build_lid(root):
    paths = glob.glob(os.path.join(root, "raw_hf", "data", "train-*.parquet"))
    if not paths:
        return []
    df = pd.read_parquet(paths[0])
    la, lb = "eng", "hin"
    out = []
    for i, row in df.iterrows():
        toks = [str(t) for t in list(row["sentence"])]
        raw = [str(t) for t in list(row["labels"])]
        lids = [LID_MAP.get(r, "OTHER") for r in raw]
        prof = metrics.lang_profile(lids, la, lb)
        out.append({
            "uid": f"lince-lid/{i}",
            "source": "lince_lid",
            "pair": "eng-hin",
            "lang_a": la,
            "lang_b": lb,
            "text": " ".join(toks),
            "tokens": toks,
            "langids": lids,
            "raw_labels": raw,
            "n_tokens": len(toks),
            "n_clean": prof["n_clean"],
            "n_amb": sum(1 for l in lids if l == "AMB"),
            "n_other": sum(1 for l in lids if l == "OTHER"),
            "frac_a": prof[la],
            "frac_b": prof[lb],
            "n_switches": metrics.n_switches(lids, la, lb),
            "switch_positions": metrics.switch_positions(lids, la, lb),
            "switch_density": metrics.switch_density(lids, la, lb),
            "cmi": metrics.cmi(lids, la, lb),
            "m_index": metrics.m_index(lids, la, lb),
            "class": metrics.utterance_class(lids, la, lb),
            "context": [],
            "n_context_turns": 0,
        })
    return out
