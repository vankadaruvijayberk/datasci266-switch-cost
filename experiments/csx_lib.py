# %% [lib: setup]
import os, sys, json, time, math, glob, hashlib, random, shutil, tarfile, traceback, collections, datetime, re
import numpy as np, pandas as pd

T_START = time.time()
def log(*a):
    print(f"[{time.time() - T_START:8.1f}s]", *a, flush=True)

ROOT = os.environ.get('CSM_ROOT', '/content/drive/MyDrive/cs-mech')
WORK = os.environ.get('CSM_WORK', '/content' if os.path.isdir('/content') else '/tmp/csm_work')
os.makedirs(WORK, exist_ok=True)
PACK_SHA256 = '398ac8f8d626d1636198ccf04b286f7dcae1a6f0737ad26e0f1f6fb69a79bfd1'
CTX_SHA256 = '4255368e99fd72fe5109db963c8d06be6efa3aac732ac1524fb15cdfdc329bb9'

MODELS = {
    'qwen05b':    dict(name='Qwen/Qwen2.5-0.5B',          variant='base',     family='qwen',  owner='validation'),
    'qwen15b':    dict(name='Qwen/Qwen2.5-1.5B',          variant='base',     family='qwen',  owner='luan'),
    'qwen15b_it': dict(name='Qwen/Qwen2.5-1.5B-Instruct', variant='instruct', family='qwen',  owner='luan'),
    'gemma2b':    dict(name='google/gemma-2-2b',          variant='base',     family='gemma', owner='vijay'),
    'gemma2b_it': dict(name='google/gemma-2-2b-it',       variant='instruct', family='gemma', owner='vijay'),
    'qwen3b_it':  dict(name='Qwen/Qwen2.5-3B-Instruct',   variant='instruct', family='qwen',  owner='luan',  min_vram_gb=20),
    'qwen7b':     dict(name='Qwen/Qwen2.5-7B',            variant='base',     family='qwen',  owner='luan',  min_vram_gb=38),
    'qwen7b_it':  dict(name='Qwen/Qwen2.5-7B-Instruct',   variant='instruct', family='qwen',  owner='luan',  min_vram_gb=38),
    'gemma9b':    dict(name='google/gemma-2-9b',          variant='base',     family='gemma', owner='vijay', min_vram_gb=44),
    'gemma9b_it': dict(name='google/gemma-2-9b-it',       variant='instruct', family='gemma', owner='vijay', min_vram_gb=44),
}
for _t in ('qwen15b', 'gemma2b', 'qwen7b', 'gemma9b'):
    MODELS[_t + '_rand'] = dict(MODELS[_t], variant='random_init', random_init=True)
PAIRS = {'miami': ('eng', 'spa'), 'siarad': ('cym', 'eng'), 'patagonia': ('cym', 'spa'), 'lince': ('eng', 'hin')}
ALL_LANGS = ['eng', 'spa', 'cym', 'hin']

def ensure_pack():
    dst = f'{WORK}/csm_data'
    if os.path.exists(f'{dst}/pack/MANIFEST.json'):
        return f'{dst}/pack'
    os.makedirs(dst, exist_ok=True)
    tgz = f'{dst}/pack.tar.gz'
    parts = sorted(glob.glob(f'{ROOT}/data/cs_mech_pack_v1.tar.gz.part*'))
    whole = f'{ROOT}/data/cs_mech_pack_v1.tar.gz'
    if parts:
        with open(tgz, 'wb') as out:
            for p in parts:
                out.write(open(p, 'rb').read())
    elif os.path.exists(whole):
        shutil.copy(whole, tgz)
    else:
        raise FileNotFoundError(f'data pack not found under {ROOT}/data')
    sha = hashlib.sha256(open(tgz, 'rb').read()).hexdigest()
    print('CHECK pack sha256', 'OK' if sha == PACK_SHA256 else f'MISMATCH got {sha}')
    if sha != PACK_SHA256:
        raise RuntimeError('data pack checksum mismatch (a part is missing or still syncing)')
    with tarfile.open(tgz) as t:
        t.extractall(dst)
    return f'{dst}/pack'

def ensure_ctx(pack):
    if os.path.exists(f'{pack}/CTX_MANIFEST.json'):
        return True
    src = f'{ROOT}/data/cs_mech_ctx_v1.tar.gz'
    if not os.path.exists(src):
        print('CHECK context add-on pack: not found, the conversation-context stage will be skipped')
        return False
    raw = open(src, 'rb').read()
    sha = hashlib.sha256(raw).hexdigest()
    print('CHECK context pack sha256', 'OK' if sha == CTX_SHA256 else f'MISMATCH got {sha}')
    if sha != CTX_SHA256:
        raise RuntimeError('context pack checksum mismatch')
    tgz = f'{os.path.dirname(pack)}/ctx.tar.gz'
    open(tgz, 'wb').write(raw)
    with tarfile.open(tgz) as t:
        t.extractall(os.path.dirname(pack))
    return True

def read_jsonl(path, limit=None):
    out = []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
                if limit and len(out) >= limit:
                    break
    return out

def stable_hash(s):
    return int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16)

def fold_of(file_key, n_folds=2):
    return stable_hash(file_key) % n_folds

# %% [lib: text and alignment]
_PUNCT_ONLY = re.compile(r"^[^\w]+$", re.UNICODE)

def detok(tokens):
    out = ''
    for t in tokens:
        if not t:
            continue
        if _PUNCT_ONLY.match(t) and out:
            out += t
        else:
            out += (' ' if out else '') + t
    return out

def align_offsets(tokens, text, offsets, required=None):
    spans, cur = [], 0
    for t in tokens:
        i = text.find(t, cur)
        if i < 0:
            return None
        spans.append((i, i + len(t)))
        cur = i + len(t)
    w2s = [[] for _ in tokens]
    wi = 0
    for si, (s, e) in enumerate(offsets):
        if e <= s:
            continue
        while wi < len(spans) and spans[wi][1] <= s:
            wi += 1
        if wi < len(spans) and spans[wi][0] < e:
            w2s[wi].append(si)
    for i, x in enumerate(w2s):
        if len(x) == 0 and (required is None or required[i]):
            return None
    return w2s

def encode_items(tok, token_lists, bos_id, required_lists=None):
    texts = [detok(t) for t in token_lists]
    out = []
    B = 512
    for b in range(0, len(texts), B):
        enc = tok(texts[b:b + B], add_special_tokens=False, return_offsets_mapping=True)
        for k, tokens in enumerate(token_lists[b:b + B]):
            ids, offs = enc['input_ids'][k], enc['offset_mapping'][k]
            w2s = align_offsets(tokens, texts[b + k], offs, required_lists[b + k] if required_lists else None)
            strategy = 'offsets'
            if w2s is None:
                ids, w2s, strategy = [], [], 'per_word'
                for i, t in enumerate(tokens):
                    attach = bool(_PUNCT_ONLY.match(t)) and i > 0
                    piece = tok(t if (i == 0 or attach) else ' ' + t, add_special_tokens=False)['input_ids']
                    if not piece:
                        piece = tok(t, add_special_tokens=False)['input_ids'] or [bos_id]
                    w2s.append(list(range(len(ids), len(ids) + len(piece))))
                    ids.extend(piece)
            out.append({'ids': [bos_id] + list(ids), 'w2s': [[s + 1 for s in ws] for ws in w2s], 'strategy': strategy})
    return out

def switch_feats(langids, la, lb):
    n = len(langids)
    clean = [i for i, l in enumerate(langids) if l in (la, lb)]
    is_sw, since, tonext, next_idx = [0] * n, [-1] * n, [-1] * n, [-1] * n
    prev, cnt = None, -1
    for i in clean:
        l = langids[i]
        if prev is not None and l != prev:
            cnt = 0
            is_sw[i] = 1
        elif cnt >= 0:
            cnt += 1
        since[i] = cnt
        prev = l
    d = -1
    for k in range(len(clean) - 1, -1, -1):
        i = clean[k]
        if k + 1 < len(clean):
            next_idx[i] = clean[k + 1]
            if is_sw[clean[k + 1]]:
                d = 1
            elif d > 0:
                d += 1
        tonext[i] = d
    return is_sw, since, tonext, next_idx

# %% [lib: model]
def load_model(tag, stub):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
    spec = MODELS[tag]
    name = spec['name']
    token = os.environ.get('HF_TOKEN') or None
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if stub:
        try:
            tok = AutoTokenizer.from_pretrained(name, token=token)
            cfg = AutoConfig.from_pretrained(name, token=token)
        except Exception as e:
            print('stub: falling back to the open Qwen config/tokenizer:', type(e).__name__)
            tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B')
            cfg = AutoConfig.from_pretrained('Qwen/Qwen2.5-1.5B')
        for k, v in dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16).items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg)
    else:
        need = spec.get('min_vram_gb')
        if need and dev == 'cuda' and globals().get('DTYPE', 'float32') == 'float32':
            have = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            if have < need:
                raise RuntimeError(f'{tag} needs a GPU with at least {need} GB at float32; this one has {have:.0f} GB. '
                                   f'Switch the Colab runtime to an A100 with 80 GB.')
        tok = AutoTokenizer.from_pretrained(name, token=token)
        want = globals().get('DTYPE', 'float32')
        dt = torch.float32 if (dev == 'cpu' or want == 'float32') else torch.bfloat16
        if spec.get('random_init'):
            cfg = AutoConfig.from_pretrained(name, token=token)
            torch.manual_seed(0)
            try:
                with torch.device(dev):
                    model = AutoModelForCausalLM.from_config(cfg)
            except Exception:
                model = AutoModelForCausalLM.from_config(cfg)
            model = model.to(dt)
        else:
            try:
                model = AutoModelForCausalLM.from_pretrained(name, token=token, dtype=dt)
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(name, token=token, torch_dtype=dt)
    model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    eot = tok.convert_tokens_to_ids('<|endoftext|>') if '<|endoftext|>' in tok.get_vocab() else None
    bos = tok.bos_token_id if tok.bos_token_id is not None else (eot if eot is not None else tok.eos_token_id)
    pad = tok.pad_token_id if tok.pad_token_id is not None else bos
    M = {'tag': tag, 'spec': spec, 'tok': tok, 'model': model, 'dev': dev, 'bos': bos, 'pad': pad, 'dtype': str(next(model.parameters()).dtype),
         'layers': model.model.layers, 'norm': model.model.norm, 'head': model.get_output_embeddings(),
         'softcap': getattr(model.config, 'final_logit_softcapping', None),
         'L': len(model.model.layers), 'D': model.config.hidden_size, 'V': model.get_output_embeddings().weight.shape[0]}
    return M

class Tap:
    def __init__(self, M):
        self.buf = [None] * (M['L'] + 1)
        self.handles = [M['layers'][0].register_forward_pre_hook(self._pre, with_kwargs=True)]
        for i, layer in enumerate(M['layers']):
            self.handles.append(layer.register_forward_hook(self._post(i + 1)))
    def _pre(self, mod, args, kwargs):
        x = args[0] if args else kwargs.get('hidden_states')
        self.buf[0] = x.detach()
    def _post(self, i):
        def f(mod, inp, out):
            self.buf[i] = (out[0] if isinstance(out, (tuple, list)) else out).detach()
        return f
    def close(self):
        for h in self.handles:
            h.remove()

def lens_logits(M, h):
    import torch
    lg = M['head'](M['norm'](h)).float()
    if M['softcap']:
        lg = torch.tanh(lg / M['softcap']) * M['softcap']
    return lg

def batches_by_budget(lengths, max_tokens=6000, max_items=48):
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    cur, mx = [], 0
    for i in order:
        m = max(mx, lengths[i])
        if cur and (m * (len(cur) + 1) > max_tokens or len(cur) >= max_items):
            yield cur
            cur, m = [], lengths[i]
        cur.append(i)
        mx = m
    if cur:
        yield cur

# %% [lib: masks]
FRA_WORDS = ("je tu il elle nous vous ils elles le la les un une des du de et ou mais donc car que qui quoi dont où "
             "ne pas plus moins très bien mal aussi encore toujours jamais déjà alors puis ensuite parce quand comme "
             "avec sans pour dans sur sous chez entre vers depuis pendant avant après être avoir faire dire aller voir "
             "savoir pouvoir vouloir venir falloir devoir prendre trouver donner parler aimer passer mettre croire "
             "suis es est sommes êtes sont ai as avons avez ont fait dit vais va allons allez vont peux peut veux veut "
             "oui non merci bonjour bonsoir salut maison temps jour nuit année homme femme enfant chose monde vie "
             "main yeux fois heure moment pays ville travail argent ami famille mère père frère soeur petit grand "
             "bon mauvais nouveau vieux jeune beau autre même tout tous toute toutes rien quelque chaque beaucoup "
             "peu trop assez ici là maintenant aujourd'hui demain hier peut-être vraiment seulement cette ces mon "
             "ton son notre votre leur mes tes ses").split()
DEU_WORDS = ("ich du er sie es wir ihr der die das ein eine einen einem einer und oder aber denn weil dass wenn als "
             "wie was wer wo warum nicht kein keine mehr weniger sehr gut schlecht auch noch immer nie schon dann "
             "danach mit ohne für in auf unter bei zwischen nach seit während vor sein haben machen sagen gehen sehen "
             "wissen können wollen kommen müssen sollen nehmen finden geben sprechen lieben bleiben glauben bin bist "
             "ist sind seid habe hast hat habt gemacht gesagt gehe geht kann kannst will willst ja nein danke hallo "
             "guten morgen abend haus zeit tag nacht jahr mann frau kind ding welt leben hand augen mal stunde "
             "moment land stadt arbeit geld freund familie mutter vater bruder schwester klein groß neu alt jung "
             "schön andere gleich alles alle nichts etwas jeder viel wenig zu genug hier dort jetzt heute morgen "
             "gestern vielleicht wirklich nur diese dieser dieses mein dein unser euer meine deine seine ihre").split()

def lang_counts(prepared, items, langs, keep=None):
    c = {l: collections.Counter() for l in langs}
    for i, (enc, it) in enumerate(zip(prepared, items)):
        if keep is not None and not keep[i]:
            continue
        for wi, lid in enumerate(it['langids']):
            if lid in c and enc['w2s'][wi] and enc['w2s'][wi][0] != 1:
                c[lid][enc['ids'][enc['w2s'][wi][0]]] += 1
    return c

def space_marked(tok, ids):
    if not len(ids):
        return float('nan')
    pieces = tok.convert_ids_to_tokens(list(ids))
    return sum(1 for p in pieces if p and p[0] in ('\u0120', '\u2581', ' ')) / len(pieces)

def balanced_pair_masks(prep_a, items_a, prep_b, items_b, la, lb, seed=0, min_count=2):
    full_a = lang_counts(prep_a, items_a, [la])[la]
    full_b = lang_counts(prep_b, items_b, [lb])[lb]
    ta, tb = sum(full_a.values()), sum(full_b.values())
    rng = random.Random(seed)
    def downsample(prep, items, lang, target):
        idx = list(range(len(items)))
        rng.shuffle(idx)
        c, tot = collections.Counter(), 0
        for i in idx:
            if tot >= target:
                break
            for wi, lid in enumerate(items[i]['langids']):
                if lid == lang and prep[i]['w2s'][wi] and prep[i]['w2s'][wi][0] != 1:
                    c[prep[i]['ids'][prep[i]['w2s'][wi][0]]] += 1
                    tot += 1
        return c
    target = min(ta, tb)
    ca = full_a if ta <= target else downsample(prep_a, items_a, la, target)
    cb = full_b if tb <= target else downsample(prep_b, items_b, lb, target)
    ma = [t for t, n in ca.most_common() if n >= min_count and full_b.get(t, 0) == 0]
    mb = [t for t, n in cb.most_common() if n >= min_count and full_a.get(t, 0) == 0]
    k = min(len(ma), len(mb))
    info = {'pool_tokens_a': ta, 'pool_tokens_b': tb, 'balanced_to': target, 'size_a_before': len(ma),
            'size_b_before': len(mb), 'size_matched': k, 'shared_types': len(set(full_a) & set(full_b))}
    return ma[:k], mb[:k], info

def kmatched_masks(tok, global_counts, k_cap=300, min_count=2):
    langs = [l for l in global_counts if l != 'hin']
    uniq = {}
    for l in langs:
        others = set()
        for o in global_counts:
            if o != l:
                others |= set(global_counts[o])
        uniq[l] = [t for t, n in global_counts[l].most_common() if n >= min_count and t not in others]
    attested = set()
    for l in global_counts:
        attested |= set(global_counts[l])
    def list_mask(words):
        ids = []
        for w in words:
            p = tok(' ' + w, add_special_tokens=False)['input_ids']
            if p and p[0] not in attested and p[0] not in ids:
                ids.append(p[0])
        return ids
    fra, deu = list_mask(FRA_WORDS), list_mask(DEU_WORDS)
    both = set(fra) & set(deu)
    uniq['fra'] = [t for t in fra if t not in both]
    uniq['deu'] = [t for t in deu if t not in both]
    k = min(k_cap, min(len(v) for v in uniq.values()))
    return {l: v[:k] for l, v in uniq.items()}, {'k': k, 'available': {l: len(v) for l, v in uniq.items()}}

# %% [lib: statistics]
def cluster_boot(values, clusters, stat=np.mean, n=1000, seed=0):
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    ok = ~np.isnan(values)
    values, clusters = values[ok], clusters[ok]
    if len(values) == 0:
        return (float('nan'),) * 3 + (0,)
    keys, inv = np.unique(clusters, return_inverse=True)
    groups = [values[inv == i] for i in range(len(keys))]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        draws.append(stat(np.concatenate([groups[i] for i in pick])))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(stat(values)), float(lo), float(hi), len(keys)

def boot_stat(fn, clusters, n=500, seed=0):
    clusters = np.asarray(clusters)
    keys, inv = np.unique(clusters, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(keys))]
    point = fn(np.arange(len(clusters)))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        rows = np.concatenate([idx[i] for i in rng.integers(0, len(keys), len(keys))])
        try:
            v = fn(rows)
            if np.isfinite(v):
                draws.append(v)
        except Exception:
            pass
    if not draws:
        return (float(point), float('nan'), float('nan'), len(keys))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi), len(keys)

def cluster_boot_diff(a, ca, b, cb, n=1000, seed=0):
    a, b, ca, cb = np.asarray(a, float), np.asarray(b, float), np.asarray(ca), np.asarray(cb)
    oa, ob = ~np.isnan(a), ~np.isnan(b)
    a, ca, b, cb = a[oa], ca[oa], b[ob], cb[ob]
    keys = np.unique(np.concatenate([ca, cb]))
    if len(a) == 0 or len(b) == 0:
        return (float('nan'),) * 3 + (len(keys),)
    ga = {k: a[ca == k] for k in keys}
    gb = {k: b[cb == k] for k in keys}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        pick = keys[rng.integers(0, len(keys), len(keys))]
        xa = np.concatenate([ga[k] for k in pick])
        xb = np.concatenate([gb[k] for k in pick])
        if len(xa) and len(xb):
            draws.append(xa.mean() - xb.mean())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(a.mean() - b.mean()), float(lo), float(hi), len(keys)

def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return beta, 1.0 - float((resid ** 2).sum()) / ss_tot if ss_tot > 0 else float('nan')

def cluster_boot_ols(X, y, clusters, coef, n=1000, seed=0):
    X, y, clusters = np.asarray(X, float), np.asarray(y, float), np.asarray(clusters)
    keys, inv = np.unique(clusters, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(keys))]
    point = ols(X, y)[0][coef]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        rows = np.concatenate([idx[i] for i in rng.integers(0, len(keys), len(keys))])
        try:
            draws.append(ols(X[rows], y[rows])[0][coef])
        except Exception:
            pass
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi), len(keys)

def fmt_ci(t, digits=3):
    return f"{t[0]:.{digits}f} [{t[1]:.{digits}f}, {t[2]:.{digits}f}]"

def _cluster_mats(vals, cells, clus, n_cells):
    keys, inv = np.unique(clus, return_inverse=True)
    S, N = np.zeros((len(keys), n_cells)), np.zeros((len(keys), n_cells))
    np.add.at(S, (inv, cells), vals)
    np.add.at(N, (inv, cells), 1.0)
    return S, N

def resid_boot(v, cell, clu, mv, mcell, mclu, n_cells, n=1000, seed=0, min_ref=20):
    v, mv = np.asarray(v, float), np.asarray(mv, float)
    cell, mcell, clu, mclu = np.asarray(cell), np.asarray(mcell), np.asarray(clu), np.asarray(mclu)
    ok, mok = np.isfinite(v), np.isfinite(mv)
    if ok.sum() == 0 or mok.sum() == 0:
        return (float('nan'),) * 3 + (0, 0, 0)
    S, N = _cluster_mats(v[ok], cell[ok], clu[ok], n_cells)
    MS, MN = _cluster_mats(mv[mok], mcell[mok], mclu[mok], n_cells)
    valid = MN.sum(0) >= min_ref
    def est(w, mw):
        mn = mw @ MN
        use = valid & (mn > 0)
        ref = (mw @ MS) / np.maximum(mn, 1e-9)
        num, den = ((w @ S) - (w @ N) * ref)[use].sum(), (w @ N)[use].sum()
        return num / den if den > 0 else float('nan')
    point = est(np.ones(len(S)), np.ones(len(MS)))
    rng = np.random.default_rng(seed)
    draws = [est(rng.multinomial(len(S), np.ones(len(S)) / len(S)).astype(float),
                 rng.multinomial(len(MS), np.ones(len(MS)) / len(MS)).astype(float)) for _ in range(n)]
    draws = [d for d in draws if np.isfinite(d)]
    if not draws:
        return (float('nan'),) * 3 + (0, len(S), int(MN[:, valid].sum()))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi), int(N[:, valid].sum()), len(S), int(MN[:, valid].sum())

def ratio_boot(num, den, clu, n=1000, seed=0):
    num, den, clu = np.asarray(num, float), np.asarray(den, float), np.asarray(clu)
    ok = np.isfinite(num) & np.isfinite(den)
    if ok.sum() == 0 or den[ok].sum() <= 0:
        return (float('nan'),) * 3 + (0,)
    keys, inv = np.unique(clu[ok], return_inverse=True)
    A, B = np.bincount(inv, weights=num[ok]), np.bincount(inv, weights=den[ok])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        w = rng.multinomial(len(keys), np.ones(len(keys)) / len(keys))
        if (w @ B) > 0:
            draws.append((w @ A) / (w @ B))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(A.sum() / B.sum()), float(lo), float(hi), len(keys)

def kish(clu):
    _, c = np.unique(np.asarray(clu), return_counts=True)
    return float(c.sum() ** 2 / (c ** 2).sum()) if len(c) else 0.0
