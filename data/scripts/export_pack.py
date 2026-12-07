import collections, csv, glob, hashlib, json, os, sys, tarfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
csv.field_size_limit(10 ** 9)
from csmech import bangor, lince, pingpong, metrics
from csmech import select as S
from csmech.chat import load_corpus

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)


def pos_of(auto):
    a = (auto or "").strip()
    if not a:
        return "NONE"
    if "[or]" in a:
        return "AMBIG"
    if a == "name":
        return "NAME"
    if a in ("unk", "unknown"):
        return "UNK"
    parts = a.split(".")
    return parts[1] if len(parts) > 1 else "BARE"


def side_table(corpus):
    by_file = collections.defaultdict(lambda: collections.defaultdict(list))
    for d in bangor.read_corpus_rows(ROOT, corpus):
        loc, uid = (d.get("location") or "").strip(), (d.get("utterance_id") or "").strip()
        if loc.isdigit() and uid.isdigit():
            by_file[d["_file"]][int(uid)].append(d)
    chat = collections.defaultdict(list)
    for r in load_corpus(ROOT, corpus):
        chat[r["file"]].append(r)
    table = {}
    for fn, utts in by_file.items():
        ids = sorted(utts)
        clist = chat.get(fn, [])
        file_ok = len(clist) == len(ids)
        for k, uid in enumerate(ids):
            rows = sorted(utts[uid], key=lambda r: int(r["location"]))
            rows = [r for r in rows if (r.get("surface") or "").strip() != ""]
            pos = [pos_of(r.get("auto")) for r in rows]
            nonpunct = [i for i, r in enumerate(rows)
                        if (r.get("langid") or "").strip() != "999"]
            human = {"aligned": False}
            if file_ok:
                c = clist[k]
                aligned = len(nonpunct) == len(c["words"])
                human = {"aligned": aligned, "dur_ms": c["dur_ms"],
                         "n_words": len(c["words"]),
                         "n_pauses": c["n_pauses"], "n_retraces": c["n_retraces"]}
                if aligned:
                    def tok(k):
                        return nonpunct[k] if k < len(nonpunct) else len(rows)
                    human["pause_tok"] = [[tok(p), m] for p, m in c["pauses"]]
                    human["retrace_tok"] = [[tok(p), t] for p, t in c["retraces"]]
            table[f"{corpus}/{fn}/{uid}"] = {"pos": pos, "human": human}
    return table


def dump(name, recs):
    p = os.path.join(OUT, name)
    with open(p, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(recs)


manifest = {"files": {}, "notes": []}
KEEP = ["uid", "corpus", "pair", "lang_a", "lang_b", "file", "speaker", "text",
        "tokens", "langids", "n_tokens", "n_clean", "n_amb", "frac_a", "frac_b",
        "n_switches", "switch_positions", "switch_density", "cmi", "class"]

for corpus in bangor.PAIRS:
    utts = bangor.build_utterances(ROOT, corpus, context_turns=0)
    side = side_table(corpus)
    missing = 0
    for u in utts:
        s = side.get(u["uid"])
        if s is None or len(s["pos"]) != len(u["tokens"]):
            missing += 1
            u["pos"] = ["NONE"] * len(u["tokens"]); u["human"] = {"aligned": False}
        else:
            u["pos"], u["human"] = s["pos"], s["human"]
    cs = [S.add_controls(r) for r in S.select_probe_items(utts)]
    cs_out = []
    for r in cs:
        o = {k: r[k] for k in KEEP}
        o.update(pos=r["pos"], human=r["human"], anchors=r["anchors"],
                 controls={k: {"tokens": v["tokens"], "langids": v["langids"],
                               "switch_positions": v["switch_positions"]}
                           for k, v in r["controls"].items()})
        cs_out.append(o)
    cs_all = [dict({k: u[k] for k in KEEP}, pos=u["pos"], human=u["human"])
              for u in utts if u["class"] == "cs" and u["n_other"] == 0 and u["n_clean"] >= 4]
    mono = [dict({k: u[k] for k in KEEP}, pos=u["pos"], human=u["human"])
            for u in utts if u["class"].startswith("mono_") and u["n_other"] == 0
            and u["n_clean"] >= 4]
    n1 = dump(f"bangor_{corpus}_cs.jsonl", cs_out)
    n2 = dump(f"bangor_{corpus}_cs_all.jsonl", cs_all)
    n3 = dump(f"bangor_{corpus}_mono.jsonl", mono)
    al = sum(1 for r in cs_out if r["human"].get("aligned"))
    manifest["files"][f"bangor_{corpus}"] = {
        "cs_probe": n1, "cs_all": n2, "mono": n3, "pos_or_human_missing": missing,
        "cs_probe_human_aligned": al,
        "cs_probe_with_timing": sum(1 for r in cs_out if r["human"].get("dur_ms")),
        "n_files": len({r["file"] for r in cs_out})}

lid = lince.build_lid(ROOT)
lid_cs = [S.add_controls(r) for r in S.select_probe_items(lid, min_clean=6)]
out = []
for r in lid_cs:
    o = {k: r.get(k) for k in KEEP}
    o.update(corpus="lince", file=r["uid"], speaker="", pos=["NONE"] * len(r["tokens"]),
             human={"aligned": False}, anchors=r["anchors"],
             controls={k: {"tokens": v["tokens"], "langids": v["langids"],
                           "switch_positions": v["switch_positions"]}
                       for k, v in r["controls"].items()})
    out.append(o)
n1 = dump("lince_cs.jsonl", out)
lmono = [dict({k: r.get(k) for k in KEEP}, corpus="lince", file=r["uid"], speaker="",
              pos=["NONE"] * len(r["tokens"]), human={"aligned": False})
         for r in lid if r["class"].startswith("mono_") and r["n_other"] == 0 and r["n_clean"] >= 4]
n2 = dump("lince_mono.jsonl", lmono)
par = lince.build_parallel(ROOT)
seen, par_out, dropped_same, dropped_dup = set(), [], 0, 0
for r in par:
    en, cs_ = r["mono_en"].strip(), r["cs_hinglish"].strip()
    if en.lower() == cs_.lower():
        dropped_same += 1; continue
    if en.lower() in seen:
        dropped_dup += 1; continue
    seen.add(en.lower()); par_out.append(r)
n3 = dump("lince_parallel.jsonl", par_out)
manifest["files"]["lince"] = {"cs_probe": n1, "mono": n2, "parallel": n3,
                              "parallel_dropped_identical": dropped_same,
                              "parallel_dropped_duplicate_english": dropped_dup}

for pair in ["hi-en", "id-en"]:
    items = pingpong.build_items(ROOT, pair, "test")
    slim = [{k: it[k] for k in ["uid", "pair", "topic", "dialogue_id", "question",
                                 "options", "gold_index", "gold_letter", "usable_mcq",
                                 "gold_duplicated", "n_turns_total", "turns"]} for it in items]
    manifest["files"][f"pingpong_{pair}"] = {
        "items": dump(f"pingpong_{pair}.jsonl", slim),
        "usable": sum(1 for s in slim if s["usable_mcq"]),
        "dialogues": len({s["dialogue_id"] for s in slim})}

json.dump(manifest, open(os.path.join(OUT, "MANIFEST.json"), "w"), indent=2)
tar = os.path.join(os.path.dirname(OUT.rstrip("/")), "cs_mech_pack_v1.tar.gz")
with tarfile.open(tar, "w:gz") as t:
    for p in sorted(glob.glob(os.path.join(OUT, "*"))):
        t.add(p, arcname="pack/" + os.path.basename(p))
h = hashlib.sha256(open(tar, "rb").read()).hexdigest()
print(json.dumps(manifest, indent=1))
print("TAR", tar, os.path.getsize(tar), "bytes sha256", h)
