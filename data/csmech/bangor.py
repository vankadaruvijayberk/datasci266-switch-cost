import csv
import glob
import os
import re
from collections import defaultdict

from . import metrics

csv.field_size_limit(10 ** 9)

PAIRS = {
    "miami": ("eng", "spa"),
    "siarad": ("cym", "eng"),
    "patagonia": ("cym", "spa"),
}

PUNCT_LANGID = "999"
_PUNCT_ONLY = re.compile(r"^[^\w]+$", re.UNICODE)


def normalise_langid(raw, la, lb):
    lid = (raw or "").strip()
    if lid == PUNCT_LANGID:
        return "PUNCT"
    if lid == "":
        return "OTHER"
    if "&" in lid or "+" in lid:
        return "AMB"
    if lid == la:
        return la
    if lid == lb:
        return lb
    return "OTHER"


def _detokenise(tokens):
    out = ""
    for t in tokens:
        if not t:
            continue
        if _PUNCT_ONLY.match(t) and out:
            out += t
        else:
            out += (" " if out else "") + t
    return out


def read_corpus_rows(root, corpus):
    pattern = os.path.join(root, "extract", corpus, corpus, "*_cgwords.tsv")
    for path in sorted(glob.glob(pattern)):
        fname = os.path.basename(path).replace("_cgwords.tsv", "")
        with open(path, "rb") as fh:
            raw = fh.read()
        text = raw.replace(b"\x00", b"").decode("utf-8", errors="replace")
        lines = text.splitlines()
        if not lines:
            continue
        header = lines[0].split("\t")
        if "surface" not in header or "langid" not in header:
            continue
        reader = csv.DictReader(lines[1:], fieldnames=header, delimiter="\t")
        for d in reader:
            d["_file"] = d.get("filename") or fname
            yield d


def build_utterances(root, corpus, context_turns=20):
    la, lb = PAIRS[corpus]
    by_file = defaultdict(lambda: defaultdict(list))
    for d in read_corpus_rows(root, corpus):
        loc = (d.get("location") or "").strip()
        uid = (d.get("utterance_id") or "").strip()
        if not loc.isdigit() or not uid.isdigit():
            continue
        by_file[d["_file"]][int(uid)].append(d)

    out = []
    for fname in sorted(by_file):
        utt_ids = sorted(by_file[fname])
        history = []
        for uid in utt_ids:
            rows = sorted(by_file[fname][uid], key=lambda r: int(r["location"]))
            tokens = [(r.get("surface") or "").strip() for r in rows]
            langids = [normalise_langid(r.get("langid"), la, lb) for r in rows]
            keep = [i for i, t in enumerate(tokens) if t != ""]
            tokens = [tokens[i] for i in keep]
            langids = [langids[i] for i in keep]
            if not tokens:
                continue
            speakers = [(r.get("speaker") or "").strip() for r in rows]
            speaker = speakers[0] if speakers else ""
            text = _detokenise(tokens)

            prof = metrics.lang_profile(langids, la, lb)
            rec = {
                "uid": f"{corpus}/{fname}/{uid}",
                "corpus": corpus,
                "pair": f"{la}-{lb}",
                "lang_a": la,
                "lang_b": lb,
                "file": fname,
                "utterance_id": uid,
                "speaker": speaker,
                "text": text,
                "tokens": tokens,
                "langids": langids,
                "n_tokens": len(tokens),
                "n_clean": prof["n_clean"],
                "n_amb": sum(1 for l in langids if l == "AMB"),
                "n_other": sum(1 for l in langids if l == "OTHER"),
                "frac_a": prof[la],
                "frac_b": prof[lb],
                "n_switches": metrics.n_switches(langids, la, lb),
                "switch_positions": metrics.switch_positions(langids, la, lb),
                "switch_density": metrics.switch_density(langids, la, lb),
                "cmi": metrics.cmi(langids, la, lb),
                "m_index": metrics.m_index(langids, la, lb),
                "class": metrics.utterance_class(langids, la, lb),
                "context": list(history[-context_turns:]),
                "n_context_turns": min(len(history), context_turns),
            }
            ctx_lang = [l for h in rec["context"] for l in h["langids"]]
            cprof = metrics.lang_profile(ctx_lang, la, lb)
            rec["context_frac_a"] = cprof[la]
            rec["context_frac_b"] = cprof[lb]
            rec["context_n_clean"] = cprof["n_clean"]
            out.append(rec)
            history.append({"speaker": speaker, "text": text, "langids": langids})
    return out
