import glob
import os
import re

TIME_RE = re.compile("\x15(\\d+)_(\\d+)\x15")
LANGMARK_RE = re.compile(r"@[a-z]:[A-Za-z&+]+|@[a-z]\b")
PAUSE_PAREN_RE = re.compile(r"\((\.{1,3})\)")
RETRACE_RE = re.compile(r"\[/{1,3}\]")
UTT_CODE_RE = re.compile(r'^(\+"|\+\.\.\.|\+//\.|\+/\.|\+\+|\+<|\+,|\+\^|\+"/\.'
                         r'|<|>|xxx|www|yyy|0)$')
BRACKET_SPAN_RE = re.compile(r"\[[^\]]*\]")
AMP_EVENT_RE = re.compile(r"^&[=+*]?[A-Za-z:_\-]*$")
PUNCT_ONLY_RE = re.compile(r"^[.,?!;:\"'()\-]+$")


def _strip_spans(body):
    body = RETRACE_RE.sub(lambda m: " \x01RETRACE%d\x01 " % len(
        m.group(0).strip("[]")), body)
    body = BRACKET_SPAN_RE.sub(" ", body)
    return body


def parse_utterance(body):
    body = _strip_spans(body)
    words, pauses, retraces = [], [], []
    for raw in body.split():
        tok = raw
        m = re.fullmatch(r"\x01RETRACE(\d)\x01", tok)
        if m:
            retraces.append((len(words), int(m.group(1))))
            continue
        if tok and set(tok) == {"#"}:
            pauses.append((len(words), len(tok)))
            continue
        p = PAUSE_PAREN_RE.fullmatch(tok)
        if p:
            pauses.append((len(words), len(p.group(1))))
            continue
        if UTT_CODE_RE.match(tok) or AMP_EVENT_RE.match(tok):
            continue
        clean = LANGMARK_RE.sub("", tok)
        if PAUSE_PAREN_RE.search(clean):
            for m in PAUSE_PAREN_RE.finditer(clean):
                pauses.append((len(words), len(m.group(1))))
            clean = PAUSE_PAREN_RE.sub("", clean)
        clean = clean.strip("<>").strip()
        if not clean or PUNCT_ONLY_RE.match(clean):
            continue
        words.append(clean)
    return words, pauses, retraces


def parse_file(path):
    fname = os.path.basename(path).replace(".cha", "")
    out = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.startswith("*"):
            i += 1
            continue
        buf = line
        j = i + 1
        while j < len(lines) and lines[j].startswith("\t"):
            buf += " " + lines[j].strip()
            j += 1
        m = re.match(r"\*([^:]+):\s*(.*)$", buf)
        if not m:
            i = j
            continue
        speaker, body = m.group(1).strip(), m.group(2)
        tm = TIME_RE.search(body)
        start_ms = int(tm.group(1)) if tm else None
        end_ms = int(tm.group(2)) if tm else None
        body_nt = TIME_RE.sub(" ", body)
        words, pauses, retraces = parse_utterance(body_nt)
        out.append({
            "file": fname, "speaker": speaker,
            "start_ms": start_ms, "end_ms": end_ms,
            "dur_ms": (end_ms - start_ms) if (start_ms is not None
                                              and end_ms is not None) else None,
            "n_words": len(words), "words": words,
            "pauses": pauses, "n_pauses": len(pauses),
            "retraces": retraces, "n_retraces": len(retraces),
            "raw": body_nt,
        })
        i = j
    return out


def load_corpus(root, corpus):
    recs = []
    for p in sorted(glob.glob(os.path.join(root, "extract", f"{corpus}_chats",
                                           corpus, "*.cha"))):
        recs.extend(parse_file(p))
    return recs
