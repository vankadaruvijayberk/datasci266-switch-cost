import glob
import os

import pandas as pd


def build(root, languages=None, methods=None, per_cell=200, seed=0):
    paths = glob.glob(os.path.join(root, "raw_codemixqa", "data", "test-*.parquet"))
    if not paths:
        return []
    df = pd.read_parquet(paths[0])
    if languages:
        df = df[df["language"].isin(languages)]
    if methods:
        df = df[df["method"].isin(methods)]
    out = []
    for (lang, method), g in df.groupby(["language", "method"]):
        g = g.sample(n=min(per_cell, len(g)), random_state=seed)
        for i, row in g.iterrows():
            out.append({
                "uid": f"codemixqa/{lang}/{method}/{row['original_index']}",
                "source": "codemixqa",
                "pair": f"eng-{lang}",
                "language": lang,
                "method": method,
                "question": str(row["problem"]),
                "answer": str(row["answer"]),
                "topic": row.get("topic"),
                "answer_type": row.get("answer_type"),
            })
    return out
