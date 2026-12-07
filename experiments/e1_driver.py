# %% [E1: passes]
import torch
import pyarrow as pa, pyarrow.parquet as pq

CODE_VERSION = 'e1-v4'
LAYER_COLS = ['pnA', 'pnB', 'probe', 'cosdev', 'langshift', 'langshift_null']
KM_LANGS = ['eng', 'spa', 'cym', 'fra', 'deu']
MIN_TYPE_OCC = 5
MAX_TYPES = 4000

def km_layers(L):
    return sorted(set([int(round(f * L)) for f in (0.25, 0.5, 0.75)] + [L - 1, L]))

def run_lengths(lids, la, lb):
    clean = [i for i, l in enumerate(lids) if l in (la, lb)]
    out = [0] * len(lids)
    j = 0
    while j < len(clean):
        k = j
        while k + 1 < len(clean) and lids[clean[k + 1]] == lids[clean[j]]:
            k += 1
        for m in range(j, k + 1):
            out[clean[m]] = k - j + 1
        j = k + 1
    return out
CHUNK = 250
LENS_CHUNK = 256
OUTLIER_K = 5.0

def enc_items(M, items):
    req = [[l not in ('PUNCT', 'SYMBOL') for l in it['langids']] for it in items]
    return encode_items(M['tok'], [it['tokens'] for it in items], M['bos'], req)

def word_table(items, encs, la, lb, fit_count=None):
    rows = []
    for si, (it, enc) in enumerate(zip(items, encs)):
        off = int(it.get('_ctx', 0))
        lids, toks, w2s = it['langids'][off:], it['tokens'][off:], enc['w2s'][off:]
        is_sw, since, tonext, next_idx = switch_feats(lids, la, lb)
        rl = run_lengths(lids, la, lb)
        pos = it.get('pos') or ['NONE'] * len(lids)
        hum = it.get('human') or {}
        pauses = {p for p, _ in hum.get('pause_tok', [])} if hum.get('aligned') else None
        aux = bool(it.get('_aux'))
        for wi, lid in enumerate(lids):
            if lid not in (la, lb) or not w2s[wi]:
                continue
            nx = next_idx[wi]
            w = toks[wi].lower()
            rows.append({'si': si, 'wi': wi, 'lang': lid, 'word': w, 'pos': pos[wi], 'n_chars': len(w),
                         'is_sw': is_sw[wi], 'since': since[wi], 'tonext': tonext[wi], 'run_len': rl[wi],
                         'next_lang': lids[nx] if nx >= 0 else '', 'next_pos': pos[nx] if nx >= 0 else '',
                         'next_adjacent': int(nx == wi + 1),
                         'pause_before': (-1 if pauses is None else int(wi in pauses)),
                         'first': int(w2s[wi][0] == 1),
                         'fit_count': int((fit_count or {}).get((lid, w), 0)),
                         'aux': aux, 'subs': w2s[wi]})
    return rows

@torch.no_grad()
def run_pass(M, items, encs, la, lb, mode, state, calib=None, errors=None):
    dev, L, tap = M['dev'], M['L'], state['tap']
    words = word_table(items, encs, la, lb, state.get('fit_count'))
    by_seq = collections.defaultdict(list)
    for k, w in enumerate(words):
        by_seq[w['si']].append(k)
    n = len(words)
    KL = km_layers(L)
    nan1 = lambda: np.full(n, np.nan, dtype=np.float32)
    out = {'surprisal': nan1(), 'surp_first': nan1(), 'surp_excess': nan1(), 'type_n': np.zeros(n, dtype=np.int32),
           'ent_final': nan1(), 'outlier': np.zeros(n, dtype=bool)}
    if mode == 'measure':
        for c in LAYER_COLS:
            out[c] = np.full((n, L + 1), np.nan, dtype=np.float32)
        for l_ in KM_LANGS:
            out['km_' + l_] = np.full((n, len(KL)), np.nan, dtype=np.float32)
    pooled = [None] * len(items)
    lengths = [len(e['ids']) for e in encs]

    def mass(pr, ids):
        return pr.index_select(1, ids).sum(1).cpu().numpy() if ids.numel() else None

    def process(batch):
        T = max(lengths[i] for i in batch)
        ids = torch.full((len(batch), T), M['pad'], dtype=torch.long)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        for r, i in enumerate(batch):
            ids[r, :lengths[i]] = torch.tensor(encs[i]['ids'])
            att[r, :lengths[i]] = 1
        ids, att = ids.to(dev), att.to(dev)
        logits = M['model'](input_ids=ids, attention_mask=att, use_cache=False).logits
        sel = []
        for r, i in enumerate(batch):
            n_i = lengths[i]
            tok_s = np.zeros(n_i, dtype=np.float32)
            if mode != 'pooled' and n_i > 1:
                lp = torch.log_softmax(logits[r, :n_i].float(), dim=-1)
                tok_s[1:] = (-lp[torch.arange(n_i - 1, device=dev), ids[r, 1:n_i]] / math.log(2)).cpu().numpy()
            for k in by_seq.get(i, []):
                subs = words[k]['subs']
                sel.append((k, r, subs[-1], float(tok_s[subs].sum()), float(tok_s[subs[0]])))
        del logits
        if not sel:
            return None
        karr = np.array([x[0] for x in sel])
        svals = np.array([x[3] for x in sel], dtype=np.float32)
        N = len(sel)
        is_b = torch.tensor([words[k]['lang'] == lb for k in karr], device=dev)
        first = torch.tensor([bool(words[k]['first']) for k in karr], device=dev)
        tidx = torch.tensor([state['type_index'].get((words[k]['lang'], words[k]['word']), -1) for k in karr], device=dev)
        cov = tidx >= 0
        if 'type_ok' in state:
            cov = cov & state['type_ok'][tidx.clamp(min=0)]
        cov_np = cov.cpu().numpy()
        res = {'k': karr, 'batch': batch, 'surp_first': np.array([x[4] for x in sel], dtype=np.float32)}
        if mode in ('measure', 'surprisal'):
            ex = np.full(N, np.nan, dtype=np.float32)
            tn = np.zeros(N, dtype=np.int32)
            if cov.any():
                base = (state['type_surp'] / state['type_n'].clamp(min=1))[tidx[cov]].cpu().numpy()
                ex[cov_np] = svals[cov_np] - base
                tn[cov_np] = state['type_n'][tidx[cov]].cpu().numpy().astype(np.int32)
            res['surprisal'], res['surp_excess'], res['type_n'] = svals, ex, tn
            if mode == 'surprisal':
                return res
        bi = torch.tensor([x[1] for x in sel], device=dev)
        pi = torch.tensor([x[2] for x in sel], device=dev)
        H = torch.stack([tap.buf[l][bi, pi] for l in range(L + 1)]).float()
        norms = H.norm(dim=-1)
        med = norms.median(dim=1).values
        outl = (norms[1:] > OUTLIER_K * med[1:, None]).any(0) | first
        res['outlier'] = outl.cpu().numpy()
        if mode == 'fit':
            keep = ~outl
            nl = torch.tensor(karr % 2 == 1, device=dev)
            tk = keep & cov
            own = keep & ~torch.tensor([bool(words[k]['aux']) for k in karr], device=dev)
            res['fit'] = {'s': [H[:, own & ~is_b].sum(1), H[:, own & is_b].sum(1)],
                          'n': [int((own & ~is_b).sum()), int((own & is_b).sum())],
                          'z': [H[:, own & ~nl].sum(1), H[:, own & nl].sum(1)],
                          'm': [int((own & ~nl).sum()), int((own & nl).sum())],
                          'tix': tidx[tk], 'th': H[:, tk].permute(1, 0, 2), 'ts': torch.tensor(svals, device=dev)[tk],
                          'n_out': int(outl.sum()), 'n_all': N}
            return res
        if mode == 'pooled':
            res['pool'] = {}
            for r in range(len(batch)):
                rows = (bi == r) & ~outl
                if rows.any():
                    res['pool'][batch[r]] = H[:, rows].mean(1).to(torch.float16).cpu()
            return res
        arr = {c: np.full((N, L + 1), np.nan, dtype=np.float32) for c in LAYER_COLS}
        for l_ in KM_LANGS:
            arr['km_' + l_] = np.full((N, len(KL)), np.nan, dtype=np.float32)
        ent_final = np.full(N, np.nan, dtype=np.float32)
        d, dn, mid = state['d'], state['dn'], state['mid']
        arr['probe'] = ((((H - mid[:, None]) * d[:, None]).sum(-1)) / dn[:, None]).T.cpu().numpy()
        if cov.any():
            C = state['cent'][tidx[cov]].permute(1, 0, 2)
            Hc = H[:, cov]
            cs = torch.nn.functional.cosine_similarity(Hc - mid[:, None], C - mid[:, None], dim=-1)
            sign = torch.where(is_b[cov], -1.0, 1.0)[None]
            arr['cosdev'][cov_np] = (1.0 - cs).T.cpu().numpy()
            arr['langshift'][cov_np] = ((((Hc - C) * d[:, None]).sum(-1) / dn[:, None]) * sign).T.cpu().numpy()
            arr['langshift_null'][cov_np] = ((((Hc - C) * state['d0'][:, None]).sum(-1) / (state['dn0'].sqrt() * dn.sqrt())[:, None]) * sign).T.cpu().numpy()
        del H
        cal = None
        if calib is not None:
            cs_ = slice(0, min(N, LENS_CHUNK))
            lp_f = torch.log_softmax(lens_logits(M, tap.buf[L][bi[cs_], pi[cs_]]), dim=-1)
            top_f = lp_f.argmax(-1)
            cal = {'kl': [0.0] * (L + 1), 'top1': [0.0] * (L + 1), 'ent': [0.0] * (L + 1), 'n': int(lp_f.shape[0])}
        for l in range(L + 1):
            for c0 in range(0, N, LENS_CHUNK):
                sl = slice(c0, c0 + LENS_CHUNK)
                lp = torch.log_softmax(lens_logits(M, tap.buf[l][bi[sl], pi[sl]]), dim=-1)
                pr = lp.exp()
                for name, ids_ in (('pnA', state['mask_a']), ('pnB', state['mask_b'])):
                    v = mass(pr, ids_)
                    if v is not None:
                        arr[name][sl, l] = v
                if l in KL:
                    for kl in KM_LANGS:
                        v = mass(pr, state['km'][kl])
                        if v is not None:
                            arr['km_' + kl][sl, KL.index(l)] = v
                if l == L:
                    ent_final[sl] = (-(pr * lp).sum(-1) / math.log(2)).cpu().numpy()
                if cal is not None and c0 == 0:
                    cal['kl'][l] = float((lp_f.exp() * (lp_f - lp)).sum(-1).sum())
                    cal['top1'][l] = float((lp.argmax(-1) == top_f).float().sum())
                    cal['ent'][l] = float(-(pr * lp).sum(-1).sum())
                del lp, pr
        res['arr'], res['cal'], res['ent_final'] = arr, cal, ent_final
        return res

    def commit(res):
        if res is None:
            return
        k = res['k']
        if 'outlier' in res:
            out['outlier'][k] = res['outlier']
        out['surp_first'][k] = res['surp_first']
        if 'surprisal' in res:
            out['surprisal'][k], out['surp_excess'][k], out['type_n'][k] = res['surprisal'], res['surp_excess'], res['type_n']
        if 'ent_final' in res:
            out['ent_final'][k] = res['ent_final']
        if 'fit' in res:
            f = res['fit']
            for j in (0, 1):
                state['lang_sum'][j] += f['s'][j]; state['lang_n'][j] += f['n'][j]
                state['null_sum'][j] += f['z'][j]; state['null_n'][j] += f['m'][j]
            if f['tix'].numel():
                state['type_sum'].index_add_(0, f['tix'], f['th'])
                state['type_n'].index_add_(0, f['tix'], torch.ones(f['tix'].numel(), device=dev))
                state['type_surp'].index_add_(0, f['tix'], f['ts'])
            state['n_outlier'] += f['n_out']; state['n_fit_rows'] += f['n_all']
        if 'pool' in res:
            for i, v in res['pool'].items():
                pooled[i] = v
        if 'arr' in res:
            for c, a in res['arr'].items():
                out[c][k] = a
            if res['cal'] is not None and calib is not None:
                for key in ('kl', 'top1', 'ent'):
                    for l in range(L + 1):
                        calib[key][l] += res['cal'][key][l]
                calib['n'] += res['cal']['n']

    n_failed = 0
    budget = max(600, min(4000, int(1.0e9 / (4 * M['V']))))
    for batch in batches_by_budget(lengths, max_tokens=budget, max_items=48):
        try:
            commit(process(batch))
        except Exception as e:
            state['n_fallback'] = state.get('n_fallback', 0) + 1
            state['fallback_error'] = repr(e)[:200]
            if dev == 'cuda':
                torch.cuda.empty_cache()
            for i in batch:
                try:
                    commit(process([i]))
                except Exception as e2:
                    n_failed += 1
                    if errors is not None:
                        errors.append({'uid': items[i].get('uid'), 'error': repr(e2)[:300]})
    if items and n_failed > max(2, 0.01 * len(items)):
        raise RuntimeError(f'{n_failed} of {len(items)} items failed in mode {mode}; last error: {errors[-1] if errors else None}')
    return words, out, pooled

def finish_fit(state):
    def direction(sums, ns):
        mu0, mu1 = sums[0] / max(1, ns[0]), sums[1] / max(1, ns[1])
        d = mu1 - mu0
        return d, (d ** 2).sum(-1).clamp(min=1e-8), (mu0 + mu1) / 2
    state['d'], state['dn'], state['mid'] = direction(state['lang_sum'], state['lang_n'])
    d0, _, _ = direction(state['null_sum'], state['null_n'])
    state['cos_raw'] = (d0 * state['d']).sum(-1) / ((d0 ** 2).sum(-1).clamp(min=1e-8).sqrt() * state['dn'].sqrt())
    d0 = d0 - ((d0 * state['d']).sum(-1, keepdim=True) / state['dn'].unsqueeze(-1)) * state['d']
    state['d0'], state['dn0'] = d0, (d0 ** 2).sum(-1).clamp(min=1e-8)
    state['cent'] = state['type_sum'] / state['type_n'].clamp(min=1).view(-1, 1, 1)
    state['type_ok'] = state['type_n'] >= MIN_TYPE_OCC
    del state['type_sum']

SCALAR_COLS = ['wi', 'word', 'n_chars', 'lang', 'pos', 'is_sw', 'since', 'tonext', 'run_len', 'next_lang', 'next_pos', 'next_adjacent',
               'pause_before', 'first', 'fit_count']

def write_shard(path, items, words, arrs, meta, L):
    cols = {'uid': [items[w['si']]['uid'] for w in words], 'file': [str(items[w['si']].get('file', '')) for w in words],
            'speaker': [str(items[w['si']].get('speaker', '')) for w in words]}
    for c in SCALAR_COLS:
        cols[c] = [w[c] for w in words]
    cols['n_sub'] = [len(w['subs']) for w in words]
    for c in ('surprisal', 'surp_first', 'surp_excess', 'type_n', 'ent_final', 'outlier'):
        cols[c] = arrs[c]
    for k, v in meta.items():
        cols[k] = [v] * len(words)
    for k in ('_ctx_n', '_ctx_frac_other'):
        if items and k in items[0]:
            cols[k[1:]] = [items[w['si']].get(k) for w in words]
    arrays = {k: pa.array(v) for k, v in cols.items()}
    for c, a in arrs.items():
        if getattr(a, 'ndim', 1) == 2:
            arrays[c] = pa.FixedSizeListArray.from_arrays(pa.array(a.ravel().astype(np.float32)), a.shape[1])
    tmp = path + '.tmp'
    pq.write_table(pa.table(arrays), tmp, compression='zstd')
    os.replace(tmp, path)

def sample_cs(items, n, seed):
    if len(items) <= n:
        return list(items)
    rng = random.Random(seed)
    buckets = collections.defaultdict(list)
    for it in items:
        buckets[(min(it['n_switches'], 4), min(it['n_clean'] // 5, 5))].append(it)
    for v in buckets.values():
        rng.shuffle(v)
    out, keys = [], sorted(buckets)
    while len(out) < n:
        moved = False
        for k in keys:
            if buckets[k] and len(out) < n:
                out.append(buckets[k].pop()); moved = True
        if not moved:
            break
    return out

def control_item(it, cond):
    if cond == 'natural':
        return it
    c = (it.get('controls') or {}).get(cond)
    if c is None:
        return None
    toks, lids = list(c['tokens']), list(c['langids'])
    if cond == 'token_shuffle':
        tail = []
        for t, l in zip(reversed(it['tokens']), reversed(it['langids'])):
            if l not in ('PUNCT', 'SYMBOL'):
                break
            tail.insert(0, (t, l))
        for t, l in tail:
            for j in range(len(toks) - 1, -1, -1):
                if toks[j] == t and lids[j] == l:
                    del toks[j]; del lids[j]
                    break
        toks += [t for t, _ in tail]; lids += [l for _, l in tail]
    pos = None
    if it.get('pos'):
        bank = collections.defaultdict(list)
        for t, l, p_ in zip(it['tokens'], it['langids'], it['pos']):
            bank[(t, l)].append(p_)
        pos = [(bank[(t, l)].pop(0) if bank[(t, l)] else 'NONE') for t, l in zip(toks, lids)]
    o = dict(it)
    o.update(tokens=toks, langids=lids, pos=pos, human=None)
    return o

def with_context(it, turns, k):
    use = [t['t'] for t in turns[-k:]] if k > 0 else []
    o = dict(it)
    if use:
        o.update(tokens=[' '.join(use)] + list(it['tokens']), langids=['CTX'] + list(it['langids']), _ctx=1)
    o['_ctx_n'] = len(use)
    return o

# %% [E1: one slice]
def run_slice(M, slice_name, pack, out_dir, limits, conds, seed, n_folds, gfit, report):
    la, lb = PAIRS[slice_name]
    L, dev = M['L'], M['dev']
    prefix = 'lince' if slice_name == 'lince' else f'bangor_{slice_name}'
    cs = sample_cs(read_jsonl(f'{pack}/{prefix}_cs.jsonl'), limits['N_CS'], seed)
    mono = read_jsonl(f'{pack}/{prefix}_mono.jsonl')
    rng = random.Random(seed)
    by_lang = {la: [], lb: []}
    for m in mono:
        lang = m['class'].replace('mono_', '')
        if lang in by_lang:
            by_lang[lang].append(m)
    for l in by_lang:
        rng.shuffle(by_lang[l])
    aux_pool = {la: [], lb: []}
    if slice_name != 'lince' and limits.get('N_AUX', 0) > 0:
        for other, pair in PAIRS.items():
            if other in (slice_name, 'lince'):
                continue
            for m in read_jsonl(f'{pack}/bangor_{other}_mono.jsonl'):
                lang = m['class'].replace('mono_', '')
                if lang in aux_pool and lang in pair:
                    aux_pool[lang].append(m)
        for l in aux_pool:
            rng.shuffle(aux_pool[l])
            aux_pool[l] = [dict(m, _aux=True) for m in aux_pool[l][:limits['N_AUX']]]
    aux_items = aux_pool[la] + aux_pool[lb]
    enc_aux = enc_items(M, aux_items) if aux_items else []
    ctx_turns, mono_by_uid = {}, {}
    if slice_name != 'lince' and CTX_K and os.path.exists(f'{pack}/bangor_{slice_name}_ctx.jsonl'):
        ctx_turns = {r['uid']: r for r in read_jsonl(f'{pack}/bangor_{slice_name}_ctx.jsonl')}
        mono_by_uid = {m['uid']: m for m in mono if m['uid'] in ctx_turns and m['class'].replace('mono_', '') in (la, lb)}
    xa = {}
    if slice_name != 'lince':
        cs_all = [u for u in read_jsonl(f'{pack}/{prefix}_cs_all.jsonl') if (u.get('human') or {}).get('dur_ms')]
        mono_t = [u for u in mono if (u.get('human') or {}).get('dur_ms') and u['class'].replace('mono_', '') in (la, lb)]
        rng.shuffle(cs_all); rng.shuffle(mono_t)
        xa = {'xa_cs': cs_all[:limits['N_XA']], 'xa_mono': mono_t[:limits['N_XA']]}
    report.update(alignment=collections.Counter(), folds={}, n_cs={}, errors=[], seconds={}, batch_fallbacks=0, fallback_error='')
    errors = report['errors']
    def clock(name, t):
        report['seconds'][name] = round(report['seconds'].get(name, 0) + time.time() - t, 1)

    for fold in range(n_folds):
        F = f'f{fold}'
        infold = lambda it: fold_of(it['file'], n_folds) == fold
        fit_items = [m for l in (la, lb) for m in [x for x in by_lang[l] if not infold(x)][:limits['N_MONO_FIT']]]
        ev_items = [m for l in (la, lb) for m in [x for x in by_lang[l] if infold(x)][:limits['N_MONO_EVAL']]]
        cs_f = [it for it in cs if infold(it)]
        t0 = time.time()
        enc_fit, enc_ev, enc_cs = enc_items(M, fit_items), enc_items(M, ev_items), enc_items(M, cs_f)
        report['alignment'].update(e['strategy'] for e in enc_fit + enc_ev + enc_cs)
        is_a = [m['class'] == f'mono_{la}' for m in fit_items]
        fa = [(e, m) for e, m, a in zip(enc_fit, fit_items, is_a) if a]
        fb = [(e, m) for e, m, a in zip(enc_fit, fit_items, is_a) if not a]
        ma, mb, minfo = balanced_pair_masks([e for e, _ in fa], [m for _, m in fa], [e for e, _ in fb], [m for _, m in fb], la, lb, seed)
        fit_count = collections.Counter()
        for it in fit_items + aux_items:
            for t, lid in zip(it['tokens'], it['langids']):
                if lid in (la, lb):
                    fit_count[(lid, t.lower())] += 1
        need = collections.Counter()
        for it in cs_f + ev_items + [u for v in xa.values() for u in v if infold(u)]:
            for t, lid in zip(it['tokens'], it['langids']):
                if lid in (la, lb):
                    need[(lid, t.lower())] += 1
        types = [k for k, _ in need.most_common() if fit_count.get(k, 0) >= MIN_TYPE_OCC][:MAX_TYPES]
        nT = max(1, len(types))
        state = {'tap': gfit['tap'], 'mask_a': torch.tensor(ma, dtype=torch.long, device=dev),
                 'mask_b': torch.tensor(mb, dtype=torch.long, device=dev),
                 'km': {l: torch.tensor(v, dtype=torch.long, device=dev) for l, v in gfit['km'][fold].items()},
                 'type_index': {k: i for i, k in enumerate(types)}, 'fit_count': fit_count,
                 'lang_sum': [torch.zeros(L + 1, M['D'], device=dev) for _ in (0, 1)], 'lang_n': [0, 0],
                 'null_sum': [torch.zeros(L + 1, M['D'], device=dev) for _ in (0, 1)], 'null_n': [0, 0],
                 'type_sum': torch.zeros(nT, L + 1, M['D'], device=dev), 'type_n': torch.zeros(nT, device=dev),
                 'type_surp': torch.zeros(nT, device=dev), 'n_outlier': 0, 'n_fit_rows': 0}
        fp = hashlib.sha256(json.dumps({'code': CODE_VERSION, 'ctx_k': CTX_K, 'n_aux': len(aux_items),
                                        'limits': limits, 'seed': seed, 'conds': conds, 'folds': n_folds, 'pack': PACK_SHA256,
                                        'model': M['spec']['name'], 'variant': M['spec']['variant'], 'dtype': M['dtype'],
                                        'ma': ma, 'mb': mb, 'km': gfit['km'][fold], 'types': types,
                                        'cs': [it['uid'] for it in cs_f], 'ev': [it['uid'] for it in ev_items]},
                                       sort_keys=True).encode()).hexdigest()
        fp_path = f'{out_dir}/fingerprint_{slice_name}_{F}.json'
        if os.path.exists(fp_path):
            old = json.load(open(fp_path))['sha256']
            if old != fp:
                raise RuntimeError(f'refusing to resume {slice_name} {F}: settings, data, masks or precision differ from the run that wrote '
                                   f'the existing shards. Use a new OUT_TAG.')
        else:
            json.dump({'sha256': fp, 'dtype': M['dtype'], 'limits': limits, 'seed': seed}, open(fp_path, 'w'))
        run_pass(M, fit_items + aux_items, enc_fit + enc_aux, la, lb, 'fit', state, errors=errors)
        finish_fit(state)
        minfo['space_marked'] = [round(space_marked(M['tok'], ma), 3), round(space_marked(M['tok'], mb), 3)]
        dir_path = f'{out_dir}/dirs_{slice_name}_{F}.npz'
        if not os.path.exists(dir_path):
            np.savez_compressed(dir_path + '.tmp.npz', d=state['d'].cpu().numpy().astype(np.float32), mid=state['mid'].cpu().numpy().astype(np.float32),
                                d0=state['d0'].cpu().numpy().astype(np.float32), cos_raw=state['cos_raw'].cpu().numpy().astype(np.float32),
                                lang_n=np.array(state['lang_n']), langs=np.array([la, lb]))
            os.replace(dir_path + '.tmp.npz', dir_path)
        report['folds'][F] = {'masks': minfo, 'n_fit_utts': len(fit_items), 'n_aux_utts': len(aux_items), 'n_eval_utts': len(ev_items),
                              'n_cs': len(cs_f), 'n_types': len(types), 'n_types_usable': int(state['type_ok'].sum()),
                              'lang_rows': state['lang_n'],
                              'outlier_rows_excluded_from_fit': f"{state['n_outlier']} of {state['n_fit_rows']}"}
        clock('fit', t0)
        log(slice_name, F, 'fit done', report['folds'][F])

        def do_stage(stage, cond, items, encs, mode='measure', with_calib=False, extra=None):
            for c0 in range(0, len(items), CHUNK):
                path = f'{out_dir}/words_{slice_name}_{stage}_{cond}_{F}_{c0 // CHUNK:04d}.parquet'
                if os.path.exists(path):
                    continue
                calib = {'kl': [0.0] * (L + 1), 'top1': [0.0] * (L + 1), 'ent': [0.0] * (L + 1), 'n': 0} if with_calib else None
                sub_i, sub_e = items[c0:c0 + CHUNK], encs[c0:c0 + CHUNK]
                words, arrs, _ = run_pass(M, sub_i, sub_e, la, lb, mode, state, calib, errors)
                if calib is not None:
                    json.dump(calib, open(path.replace('words_', 'calibsum_').replace('.parquet', '.json'), 'w'))
                write_shard(path, sub_i, words, arrs, dict({'slice': slice_name, 'stage': stage, 'cond': cond, 'fold': fold}, **(extra or {})), L)

        t1 = time.time()
        do_stage('mono', 'natural', ev_items, enc_ev, with_calib=True)
        clock('mono', t1)
        t2 = time.time()
        cond_sets = {}
        for cond in conds:
            pairs = [(control_item(it, cond), it) for it in cs_f]
            c_items = [c for c, _ in pairs if c is not None]
            c_encs = enc_cs if cond == 'natural' else enc_items(M, c_items)
            cond_sets[cond] = (c_items, c_encs)
            do_stage('cs', cond, c_items, c_encs)
            report['n_cs'][cond] = report['n_cs'].get(cond, 0) + len(c_items)
        clock('cs', t2)

        t3 = time.time()
        pool_path = f'{out_dir}/pooled_{slice_name}_{F}.parquet'
        cosf = torch.nn.functional.cosine_similarity
        if not os.path.exists(pool_path) and cs_f:
            _, _, pn = run_pass(M, cs_f, enc_cs, la, lb, 'pooled', state, errors=errors)
            nat = {it['uid']: v for it, v in zip(cs_f, pn) if v is not None}
            mid = state['mid'].cpu().float()
            recs = []
            for cond in conds:
                if cond == 'natural':
                    continue
                c_items, c_encs = cond_sets[cond]
                _, _, pc = run_pass(M, c_items, c_encs, la, lb, 'pooled', state, errors=errors)
                ok = [(it, v) for it, v in zip(c_items, pc) if v is not None and it['uid'] in nat]
                for j, (it, v) in enumerate(ok):
                    a = nat[it['uid']].float() - mid
                    other = ok[(j + 1) % len(ok)][1]
                    recs.append({'uid': it['uid'], 'file': str(it['file']), 'cond': cond, 'n_switches': it['n_switches'],
                                 'sim': cosf(a, v.float() - mid, dim=-1).numpy().astype(np.float32).tolist(),
                                 'sim_mismatched': cosf(a, other.float() - mid, dim=-1).numpy().astype(np.float32).tolist()})
            pd.DataFrame(recs).to_parquet(pool_path)
        if slice_name == 'lince' and fold == 0 and not os.path.exists(f'{out_dir}/parallel_lince.parquet'):
            par = read_jsonl(f'{pack}/lince_parallel.jsonl')
            random.Random(seed).shuffle(par)
            par = par[:limits['N_CS']]
            def as_items(key):
                return [{'uid': p['uid'], 'file': p['uid'], 'tokens': p[key].split(), 'langids': [la] * len(p[key].split())} for p in par]
            ie, ic = as_items('mono_en'), as_items('cs_hinglish')
            _, _, pe = run_pass(M, ie, enc_items(M, ie), la, lb, 'pooled', state, errors=errors)
            _, _, pc = run_pass(M, ic, enc_items(M, ic), la, lb, 'pooled', state, errors=errors)
            mid = state['mid'].cpu().float()
            ok = [(p, a, b) for p, a, b in zip(par, pe, pc) if a is not None and b is not None]
            recs = [{'uid': p['uid'], 'n_tok_en': p['n_tok_en'], 'n_tok_cs': p['n_tok_cs'],
                     'sim': cosf(a.float() - mid, b.float() - mid, dim=-1).numpy().astype(np.float32).tolist(),
                     'sim_mismatched': cosf(a.float() - mid, ok[(j + 1) % len(ok)][2].float() - mid, dim=-1).numpy().astype(np.float32).tolist()}
                    for j, (p, a, b) in enumerate(ok)]
            pd.DataFrame(recs).to_parquet(f'{out_dir}/parallel_lince.parquet')
        clock('pooled', t3)

        t4 = time.time()
        for stage, its_all in xa.items():
            its = [u for u in its_all if infold(u)]
            do_stage(stage, 'natural', its, enc_items(M, its), mode='surprisal')
            meta = [{'uid': u['uid'], 'file': u['file'], 'speaker': u.get('speaker', ''), 'cls': u['class'], 'n_clean': u['n_clean'],
                     'n_amb': u.get('n_amb', 0), 'frac_b': u.get('frac_b'), 'n_switches': u['n_switches'], 'dur_ms': u['human'].get('dur_ms'),
                     'aligned': bool(u['human'].get('aligned')), 'n_words': u['human'].get('n_words'),
                     'n_pauses': u['human'].get('n_pauses'), 'n_retraces': u['human'].get('n_retraces')} for u in its]
            pd.DataFrame(meta).to_parquet(f'{out_dir}/utts_{slice_name}_{stage}_{F}.parquet')
        if slice_name != 'lince' and cs_f:
            pd.DataFrame([{'uid': u['uid'], 'file': u['file'], 'speaker': u.get('speaker', ''), 'cls': u['class'], 'n_clean': u['n_clean'],
                           'n_amb': u.get('n_amb', 0), 'frac_b': u.get('frac_b'), 'n_switches': u['n_switches'],
                           'dur_ms': (u.get('human') or {}).get('dur_ms'), 'aligned': bool((u.get('human') or {}).get('aligned')),
                           'n_words': (u.get('human') or {}).get('n_words'), 'n_pauses': (u.get('human') or {}).get('n_pauses'),
                           'n_retraces': (u.get('human') or {}).get('n_retraces')} for u in cs_f]).to_parquet(f'{out_dir}/utts_{slice_name}_cs_{F}.parquet')
        clock('human_stage', t4)

        t5 = time.time()
        if ctx_turns:
            def frac_other(u, rec):
                fa, fb_ = rec.get('ctx_frac_a'), rec.get('ctx_frac_b')
                return None if fa is None or fb_ is None else float(min(fa, fb_))
            c_cs = [u for u in cs_f if u['uid'] in ctx_turns and ctx_turns[u['uid']]['turns']]
            c_mo = [u for u in mono_by_uid.values() if infold(u) and ctx_turns[u['uid']]['turns']]
            random.Random(seed + fold).shuffle(c_mo)
            c_mo = c_mo[:limits.get('N_CTX', 1500)]
            for k in [0] + list(CTX_K):
                for stage, its in (('ctx_cs', c_cs), ('ctx_mono', c_mo)):
                    wrapped = [dict(with_context(u, ctx_turns[u['uid']]['turns'], k), _ctx_frac_other=frac_other(u, ctx_turns[u['uid']])) for u in its]
                    do_stage(stage, f'k{k}', wrapped, enc_items(M, wrapped), mode='surprisal', extra={'ctx_k': k})
            report['n_ctx'] = {'cs': report.get('n_ctx', {}).get('cs', 0) + len(c_cs), 'mono': report.get('n_ctx', {}).get('mono', 0) + len(c_mo)}
        clock('context_stage', t5)
        report['batch_fallbacks'] += state.get('n_fallback', 0)
        report['fallback_error'] = state.get('fallback_error', report['fallback_error'])
        del state
        if dev == 'cuda':
            torch.cuda.empty_cache()
    report['alignment'] = dict(report['alignment'])
    report['n_errors'] = len(errors)
    report['errors'] = errors[:20]

# %% [E1: summary]
def load_words(out_dir, slice_name, stage, cond='natural'):
    fs = sorted(glob.glob(f'{out_dir}/words_{slice_name}_{stage}_{cond}_f*_*.parquet'))
    if not fs:
        return None
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return df[df['first'] == 0].reset_index(drop=True)

def col2d(df, c, drop_outliers=False):
    a = np.stack(df[c].values).astype(np.float64)
    if drop_outliers:
        a[df.outlier.values] = np.nan
    return a

N_CELLS = 16
POS_EDGES = [0, 1, 2, 3, 4, 6, 9]
def cells_of(df, lb):
    return (df.lang == lb).values.astype(int) * 8 + np.searchsorted(POS_EDGES, df.wi.values, side='left')

def boot_coefs(X, y, clusters, n=300, seed=0):
    X, y, clusters = np.asarray(X, float), np.asarray(y, float), np.asarray(clusters)
    keys, inv = np.unique(clusters, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(keys))]
    beta = ols(X, y)[0]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        rows = np.concatenate([idx[i] for i in rng.integers(0, len(keys), len(keys))])
        try:
            draws.append(ols(X[rows], y[rows])[0])
        except Exception:
            pass
    lo, hi = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    return beta, lo, hi, len(keys)

def cv_gain(X0, X1, y, clusters, k=5):
    clusters = np.asarray(clusters)
    f = np.array([stable_hash(c) % k for c in clusters])
    e0, e1 = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for j in range(k):
        te, tr = f == j, f != j
        if te.sum() == 0 or tr.sum() < X1.shape[1] + 10:
            continue
        e0[te] = (y[te] - X0[te] @ ols(X0[tr], y[tr])[0]) ** 2
        e1[te] = (y[te] - X1[te] @ ols(X1[tr], y[tr])[0]) ** 2
    ok = np.isfinite(e0) & np.isfinite(e1)
    e0, e1, cl = e0[ok], e1[ok], clusters[ok]
    if len(e0) < 30:
        return (float('nan'),) * 3 + (0,)
    return boot_stat(lambda r: 1.0 - e1[r].sum() / e0[r].sum(), cl)

def summarize_slice(slice_name, out_dir, L, rep, lines):
    la, lb = PAIRS[slice_name]
    fr = {f: int(round(f * L)) for f in (0.25, 0.5, 0.75, 1.0)}
    mid = fr[0.5]
    KL = km_layers(L)
    P = lines.append
    P(f'\n=== {slice_name} ({la}-{lb}) ===')
    al = rep.get('alignment') or {}
    fb = al.get('per_word', 0) / max(1, sum(al.values()))
    P(f"errors caught: {rep.get('n_errors')}   batches redone item by item: {rep.get('batch_fallbacks')} {rep.get('fallback_error') or ''}")
    P(f"seconds: {rep.get('seconds')}   items per condition: {rep.get('n_cs')}   context-stage items: {rep.get('n_ctx')}")
    for F, v in (rep.get('folds') or {}).items():
        P(f'  fold {F}: {v}')
    mono, nat = load_words(out_dir, slice_name, 'mono'), load_words(out_dir, slice_name, 'cs', 'natural')
    if mono is None or nat is None or len(mono) == 0 or len(nat) == 0:
        P('no rows to summarise'); return
    mf, nf = mono.file.values, nat.file.values
    P(f'conversations: code-switched {nat.file.nunique()} (effective {kish(nf):.1f}), monolingual baseline {mono.file.nunique()} '
      f'(effective {kish(mf):.1f}); speakers in code-switched rows: {(nat.file + "/" + nat.speaker).nunique()}')
    if slice_name == 'lince':
        P('NOTE: LinCE items are single tweets, so "conversation" = one tweet and intervals are item-level. The romanised-Hindi')
        P('  monolingual pool is small; treat LinCE word-level baselines as weak and rely on the parallel-similarity stage.')
    P('GATES')
    P(f"  [{'PASS' if fb <= 0.02 else 'NOTE'}] alignment: {fb:.1%} of items needed the word-by-word fallback tokenisation")
    bits = {}
    for l in (la, lb):
        m = mono[mono.lang == l]
        if len(m):
            bits[l] = m.surprisal.mean()
            P(f'  {l}: subwords/word {m.n_sub.mean():.2f}   bits/word {bits[l]:.2f}   words {len(m)}   conversations {m.file.nunique()} (effective {kish(m.file.values):.1f})')
    if len(bits) == 2:
        r = max(bits.values()) / max(1e-9, min(bits.values()))
        P(f"  [{'PASS' if r <= 2.5 else 'FAIL'}] competence: bits/word ratio between the two languages = {r:.2f} (gate: at most 2.5)")
    cal = None
    fs = glob.glob(f'{out_dir}/calibsum_{slice_name}_mono_natural_*.json')
    if fs:
        tot = {'kl': np.zeros(L + 1), 'top1': np.zeros(L + 1), 'n': 0}
        for f in fs:
            c = json.load(open(f))
            tot['kl'] += np.array(c['kl']); tot['top1'] += np.array(c['top1']); tot['n'] += c['n']
        if tot['n']:
            cal = {'kl': tot['kl'] / tot['n'], 'top1': tot['top1'] / tot['n']}
    A, B = col2d(mono, 'pnA'), col2d(mono, 'pnB')
    den = A + B
    madj_all = (mono.next_adjacent == 1).values
    own_share, kept_share = {}, {}
    for li, l in enumerate((la, lb)):
        rows = (mono.lang == l).values & madj_all
        own = A if li == 0 else B
        own_share[l], kept_share[l] = np.full(L + 1, np.nan), np.zeros(L + 1)
        for ly in range(L + 1):
            k = rows & (den[:, ly] >= 0.01)
            kept_share[l][ly] = k.sum() / max(1, rows.sum())
            if k.sum():
                own_share[l][ly] = own[k, ly].sum() / max(1e-12, den[k, ly].sum())
    head_ok = all(own_share[l][L] >= 0.8 for l in (la, lb))
    P(f"  [{'PASS' if head_ok else 'FAIL'}] mask headroom: at the final layer the pair masks put at least 0.8 of their probability on the "
      f"word's own language on held-out monolingual text ({la} {own_share[la][L]:.3f}, {lb} {own_share[lb][L]:.3f})")
    lens_ok, run_ok = {}, True
    for ly in range(L, -1, -1):
        run_ok = run_ok and all(own_share[l][ly] >= 0.8 and kept_share[l][ly] >= 0.5 for l in (la, lb))
        lens_ok[ly] = bool(run_ok)
    lens_layers = [ly for ly in range(L + 1) if lens_ok[ly]]
    first_lens = min(lens_layers) if lens_layers else None
    fid = f" (at layer {first_lens}: KL to the output {cal['kl'][first_lens]:.2f} nats, top-1 agreement {cal['top1'][first_lens]:.2f})" if (cal and lens_layers) else ''
    P(f"  [{'PASS' if lens_ok[L] else 'FAIL'}] logit lens valid for switch contrasts at layers "
      f"{(str(first_lens) + ' to ' + str(max(lens_layers))) if lens_layers else 'none'} ({len(lens_layers)} of {L + 1}){fid}. "
      f"Lens contrasts at other layers are reported as undefined, not as zero.")
    pr = col2d(mono, 'probe', True)
    acc = {}
    for li, l in enumerate((la, lb)):
        rows = (mono.lang == l).values
        acc[l] = np.nanmean(np.where(np.isnan(pr[rows]), np.nan, (pr[rows] > 0) == (li == 1)), axis=0) if rows.any() else np.full(L + 1, np.nan)
    probe_ok = {ly: bool(min(acc[la][ly], acc[lb][ly]) >= 0.9) for ly in range(L + 1)}
    P('  language-direction probe accuracy on held-out monolingual words, per language (a failure in one language must not hide):')
    P('    ' + '  '.join(f'{int(f * 100)}%: {la} {acc[la][ly]:.3f} {lb} {acc[lb][ly]:.3f}' for f, ly in fr.items()) + '   (baseline: 0.5)')
    ok_layers = [ly for ly in range(L + 1) if probe_ok[ly]]
    P(f"  [{'PASS' if probe_ok[mid] else 'FAIL'}] probe at 50% depth is at least 0.9 for both languages; layers passing: "
      f"{(str(min(ok_layers)) + ' to ' + str(max(ok_layers))) if ok_layers else 'none'} ({len(ok_layers)} of {L + 1})")
    P(f'  massive-norm outlier rows excluded from representation measures: monolingual {mono.outlier.mean():.3f}, code-switched {nat.outlier.mean():.3f}')
    rep['lens_valid_layers'], rep['probe_ok_layers'] = lens_layers, ok_layers
    show_layers = sorted(set(int(round(x)) for x in np.linspace(0, L, 9)))
    P('LATENT LANGUAGE BY DEPTH on monolingual text (compare Wendler et al. 2024, who read English out of the middle layers')
    P('  for non-English input). Share of pair-mask probability on the word\'s own language [rows above the mass floor];')
    P('  lens fidelity = KL to the output distribution in nats / top-1 agreement with the output. Baseline: 0.5 = no preference.')
    for ly in show_layers:
        fd = f"   fidelity {cal['kl'][ly]:.2f} / {cal['top1'][ly]:.2f}" if cal else ''
        P(f'    layer {ly:2d} ({ly / L:4.0%}): ' + '   '.join(f'{l} {own_share[l][ly]:.3f} [{kept_share[l][ly]:.2f}]' for l in (la, lb)) + fd
          + ('' if lens_ok[ly] else '   (outside the lens-valid range)'))
    cm, cn = cells_of(mono, lb), cells_of(nat, lb)
    GROUPS = (('switched-into word', lambda d: d.since == 0), ('1 after', lambda d: d.since == 1), ('2 after', lambda d: d.since == 2),
              ('3+ after', lambda d: d.since >= 3), ('before any switch', lambda d: d.since == -1))
    def rb(v, sel, mv, df=nat, cc=cn):
        return resid_boot(v[sel], cc[sel], df.file.values[sel], mv, cm, mf, N_CELLS)
    def line(label, t, digits, extra=''):
        return f'      {label:22s} {fmt_ci(t, digits)}   rows {t[3]}, conversations {t[4]}, baseline rows {t[5]}{extra}'
    P('CORE: natural code-switched items. Unless stated, a value is a residual from the held-out monolingual mean of the')
    P('  same word language and the same position in the utterance (so 0 = the monolingual baseline). Both samples are')
    P('  resampled by conversation.')
    sw, ns = nat[nat.is_sw == 1], nat[nat.is_sw == 0]
    P(f'  raw surprisal bits/word: switched-into {sw.surprisal.mean():.2f}   other code-switched words {ns.surprisal.mean():.2f}   monolingual {mono.surprisal.mean():.2f}')
    P('  SWITCH COST A (same-word baseline): surprisal minus the same word\'s mean surprisal in monolingual FIT text, bits.')
    P('    Only word types with at least 5 usable occurrences in FIT text are covered; coverage is printed per row.')
    ex, mex = nat.surp_excess.values.astype(float), mono.surp_excess.values.astype(float)
    P(f'    held-out monolingual words, same measure (the reference level): {la} {np.nanmean(mex[(mono.lang == la).values]):+.2f}  {lb} {np.nanmean(mex[(mono.lang == lb).values]):+.2f}')
    for label, f in GROUPS:
        sel = f(nat).values
        P(line(label, rb(ex, sel, mex), 2, f', coverage {np.isfinite(ex[sel]).mean() if sel.any() else float("nan"):.2f}'))
    for l in (la, lb):
        sel = ((nat.since == 0) & (nat.lang == l)).values
        P(line(f'switched into {l}', rb(ex, sel, mex), 2, f', coverage {np.isfinite(ex[sel]).mean() if sel.any() else float("nan"):.2f}'))
    both = pd.concat([mono.assign(_cs=0), nat.assign(_cs=1)], ignore_index=True)
    yb = both.surprisal.values.astype(float)
    okb = np.isfinite(yb)
    pb = np.searchsorted(POS_EDGES, both.wi.values, side='left')
    base_cols = [np.ones(len(both)), (both.lang == lb).values.astype(float)] + [(pb == j).astype(float) for j in range(2, 8)] + \
                [both.n_chars.values.astype(float), both.n_sub.values.astype(float), np.log1p(both.fit_count.values.astype(float)),
                 (both.fit_count.values == 0).astype(float), both.fold.values.astype(float), both._cs.values.astype(float)]
    nb_ = len(base_cols)
    csr = both._cs.values == 1
    since_b = both.since.values
    def fit_terms(terms, names, title):
        X = np.column_stack(base_cols + [t.astype(float) for t in terms])
        beta, lo, hi, nk = boot_coefs(X[okb], yb[okb], both.file.values[okb])
        P(f'    {title}')
        for j, nm in enumerate(names):
            nr = int(terms[j][okb].sum())
            P(f'      {nm:34s} ' + (f'{beta[nb_ + j]:+.2f} [{lo[nb_ + j]:+.2f}, {hi[nb_ + j]:+.2f}] bits   rows {nr}' if nr >= 5 else f'no rows ({nr})'))
        return beta, lo, hi
    P('  SWITCH COST B (full coverage, including rare nouns): regression of raw surprisal on word language, position bin,')
    P('    length in characters and subwords, log frequency in FIT text (plus a never-seen flag), fold, and whether the item is code-switched. The')
    P('    reference level is a word of a code-switched utterance before any switch; rows = held-out monolingual plus')
    P(f'    code-switched words ({int(okb.sum())} rows). Baseline for every coefficient: 0.')
    after = [csr & (since_b == 0), csr & (since_b == 1), csr & (since_b == 2), csr & (since_b >= 3)]
    b_, lo_, hi_ = fit_terms(after, ['switched-into word', '1 after', '2 after', '3+ after'], 'by distance from the switch:')
    P(f'      (code-switched utterance before any switch, against monolingual: {b_[nb_ - 1]:+.2f} [{lo_[nb_ - 1]:+.2f}, {hi_[nb_ - 1]:+.2f}])')
    s0 = csr & (since_b == 0)
    rlb = both.run_len.values
    fit_terms([s0 & (rlb == 1), s0 & (rlb >= 2) & (rlb <= 3), s0 & (rlb >= 4)] + after[1:],
              ['into a 1-word insertion', 'into a run of 2 to 3 words', 'into a run of 4+ words'],
              'switched-into word by the length of the stretch it opens (insertion against alternation):')
    for l in (la, lb):
        fit_terms([s0 & (both.lang == l).values] + [s0 & (both.lang != l).values] + after[1:], [f'switched into {l}'], f'direction, into {l}:')
    if 'N' in set(both.pos):
        isn = both.pos.isin(['N', 'NAME']).values
        fn_ = both.pos.isin(['DET', 'CONJ', 'PREP', 'PRON']).values
        fit_terms([s0 & isn, s0 & fn_, s0 & ~isn & ~fn_] + after[1:], ['switched-into noun or name', 'switched-into function word', 'switched-into other'],
                  'by part of speech of the switched-into word:')
    P('  WITHIN-ITEM CONTROLS. A shuffle makes every word harder, so each condition is compared with its own non-switch')
    P('    words (before any switch, or 3+ after one). All three controls still contain language changes: they test')
    P('    whether cost depends on WHERE the switch falls, not whether a switch costs anything (for that, see the')
    P('    monolingual baseline above and the random-init model).')
    cond_frames = {'natural': nat}
    for cond in ('token_shuffle', 'within_block_shuffle', 'constrained_block_permute'):
        c = load_words(out_dir, slice_name, 'cs', cond)
        if c is not None and len(c):
            cond_frames[cond] = c
    for cond, c in cond_frames.items():
        v = c.surprisal.values.astype(float)
        s_, n_ = (c.since == 0).values, ((c.since == -1) | (c.since >= 3)).values
        if s_.sum() < 5 or n_.sum() < 5:
            continue
        t = boot_stat(lambda r: np.nanmean(v[r][s_[r]]) - np.nanmean(v[r][n_[r]]), c.file.values)
        P(f'      {cond:26s} switched-into {np.nanmean(v[s_]):5.2f}   non-switch {np.nanmean(v[n_]):5.2f}   difference {fmt_ci(t, 2)} bits'
          f'   switched-into rows {int(s_.sum())}, items {c.uid.nunique()} of {nat.uid.nunique()}')
    nA, nB = col2d(nat, 'pnA'), col2d(nat, 'pnB')
    nden = nA + nB
    oth = np.where((nat.lang == la).values[:, None], nB, nA)
    moth = np.where((mono.lang == la).values[:, None], B, A)
    adj, madj = (nat.next_adjacent == 1).values, (madj_all & (mono.next_lang != '').values)
    P('  NEXT-TOKEN LANGUAGE (logit lens): share of pair-mask probability on the OTHER language, ratio of sums over rows')
    P('    with at least 0.01 mask mass, restricted to rows whose next token is the next word. [share of rows kept]')
    P('    Rows are split by whether the utterance has ALREADY switched, because once both languages have appeared the')
    P('    other language is likely for reasons that have nothing to do with anticipating a particular switch.')
    pre, post = (nat.since == -1).values, (nat.since >= 0).values
    swn, nsw = (nat.tonext == 1).values, ((nat.tonext != 1) & (nat.next_lang != '')).values
    show = dict(fr)
    if first_lens is not None and first_lens not in show.values():
        show[first_lens / L] = first_lens
    for label, sel, o_, d_, f_ in (('before the FIRST switch', adj & swn & pre, oth, nden, nf),
                                   ('no switch next, none so far', adj & nsw & pre, oth, nden, nf),
                                   ('before a LATER switch', adj & swn & post, oth, nden, nf),
                                   ('no switch next, after one', adj & nsw & post, oth, nden, nf),
                                   ('monolingual text (baseline)', madj, moth, den, mf)):
        parts = []
        for f, ly in sorted(show.items()):
            if not lens_ok[ly]:
                parts.append(f'{int(round(f * 100))}%: undefined'); continue
            k = sel & (d_[:, ly] >= 0.01)
            parts.append(f'{int(round(f * 100))}%: {fmt_ci(ratio_boot(o_[k, ly], d_[k, ly], f_[k]), 3)} [{k.sum() / max(1, sel.sum()):.2f}]')
        P(f'      {label:28s} ' + '   '.join(parts) + f'   (n={int(sel.sum())})')
    if lens_ok[L]:
        for l in (la, lb):
            k = adj & swn & pre & (nat.lang == l).values & (nden[:, L] >= 0.01)
            k0 = adj & nsw & pre & (nat.lang == l).values & (nden[:, L] >= 0.01)
            if k.sum() >= 20 and k0.sum() >= 20:
                P(f'      first switch out of {l}, final layer: {fmt_ci(ratio_boot(oth[k, L], nden[k, L], nf[k]), 3)} against '
                  f'{fmt_ci(ratio_boot(oth[k0, L], nden[k0, L], nf[k0]), 3)} when no switch follows   (n={int(k.sum())} / {int(k0.sum())})')
    if 'DET' in set(mono.next_pos) and lens_ok[L]:
        P('  CONSTRAINT TEST on monolingual text, final layer, per language: other-language share when the next word is a')
        P('    determiner (speakers almost never switch there) against a conjunction (speakers often do). The entropy column')
        P('    is the model\'s next-token entropy in bits, so a difference in share can be set against predictability.')
        for l in (la, lb):
            for tagp in ('DET', 'CONJ', 'N', 'V'):
                k = madj & (mono.lang == l).values & (mono.next_pos == tagp).values & (den[:, L] >= 0.01)
                if k.sum() >= 20:
                    P(f'      {l} before {tagp:5s} {fmt_ci(ratio_boot(moth[k, L], den[k, L], mf[k]), 4)}   entropy {np.nanmean(mono.ent_final.values[k]):.2f}   (n={int(k.sum())})')
    elif 'DET' in set(mono.next_pos):
        P('  CONSTRAINT TEST: undefined, the lens gate fails at the final layer.')
    P('  WORD VS ITS MONOLINGUAL SELF: each word against the mean residual of the same word in monolingual FIT text.')
    for name, col, digits, need_probe in (('carry-over along the language direction, toward the other language (1.0 = the full gap between the two language means; baseline 0)', 'langshift', 3, True),
                                          ('same, along a direction fitted on arbitrary labels (null: expect about 0)', 'langshift_null', 3, False),
                                          ('cosine distance from the word\'s monolingual centroid (baseline: held-out monolingual words)', 'cosdev', 4, False)):
        X, MX = col2d(nat, col, True), col2d(mono, col, True)
        P(f'    {name}, at 50% depth (layer {mid}):')
        if need_probe and not probe_ok[mid]:
            P('      UNDEFINED at this depth: the language-direction probe gate failed here.')
        else:
            for label, f in GROUPS:
                P(line(label, rb(X[:, mid], f(nat).values, MX[:, mid]), digits))
        sel0 = (nat.since == 0).values
        P('      switched-into word by depth: ' + '   '.join(
            f'{int(f * 100)}%: ' + ('undefined' if (need_probe and not probe_ok[ly]) else fmt_ci(rb(X[:, ly], sel0, MX[:, ly]), digits)) for f, ly in fr.items()))
        if not (need_probe and not probe_ok[mid]):
            P('      switched-into word minus the non-switch words of the SAME condition (a shuffle moves every word, so each')
            P('      condition is its own baseline):')
            for cond, c in cond_frames.items():
                v = col2d(c, col, True)[:, mid]
                s_, n_ = (c.since == 0).values, ((c.since == -1) | (c.since >= 3)).values
                if np.isfinite(v[s_]).sum() >= 5 and np.isfinite(v[n_]).sum() >= 5:
                    t = boot_stat(lambda r: np.nanmean(v[r][s_[r]]) - np.nanmean(v[r][n_[r]]), c.file.values)
                    P(f'        {cond:26s} {fmt_ci(t, digits)}   switched-into rows {int(np.isfinite(v[s_]).sum())}')
    if probe_ok[mid]:
        sg_n, sg_m = np.where((nat.lang == la).values, 1.0, -1.0), np.where((mono.lang == la).values, 1.0, -1.0)
        PX, PM = col2d(nat, 'probe', True) * sg_n[:, None], pr * sg_m[:, None]
        P(f'    position along the language direction, toward the other language, against monolingual words of the same language')
        P(f'    and position (full coverage, no word-type baseline needed), at 50% depth (layer {mid}):')
        for label, f in GROUPS:
            P(line(label, rb(PX[:, mid], f(nat).values, PM[:, mid]), 3))
    P('  EQUAL-SIZE LANGUAGE MASKS (decoy check): mean next-token probability on each mask by the language of the current')
    P('    word. Levels are not comparable across masks; read each row as code-switched against monolingual (baseline x1.00).')
    P('    Shown at 50% and 75% depth as well as at the output, because the latent-English question (Wendler et al. 2024)')
    P('    is about the middle layers: does a mask for a language that is NOT in the input (English in Welsh-Spanish,')
    P('    or the French and German decoys anywhere) gain probability there? Depths outside the lens-valid range are tagged.')
    km_cols = [(fr[0.5], '50%'), (fr[0.75], '75%'), (L, 'final')]
    P('    depths: ' + ', '.join(f"{nm} = layer {ly}{'' if lens_ok[ly] else ' (outside the lens-valid range)'}" for ly, nm in km_cols))
    for wl in (la, lb):
        rn, rm = (nat.lang == wl).values, (mono.lang == wl).values
        for kl in KM_LANGS:
            cn_, cm_ = col2d(nat, 'km_' + kl), col2d(mono, 'km_' + kl)
            if np.isfinite(cn_[rn]).any() and np.isfinite(cm_[rm]).any():
                parts = []
                for ly, nm in km_cols:
                    a, b = np.nanmean(cn_[rn, KL.index(ly)]), np.nanmean(cm_[rm, KL.index(ly)])
                    parts.append(f'{nm} CS {a:.5f} vs mono {b:.5f} (x{a / max(b, 1e-12):.2f})')
                P(f"      after a {wl} word, {kl} ({'in pair' if kl in (la, lb) else 'absent '}): " + '   '.join(parts))
    fs = glob.glob(f'{out_dir}/pooled_{slice_name}_f*.parquet')
    if fs:
        pl = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        if len(pl):
            P('  WHOLE-SEQUENCE SIMILARITY (the unit of analysis in the closest prior work): mean-pooled, centred cosine between')
            P('    each natural item and its own control, with a mismatched item\'s control as the baseline, by depth:')
            for cond, g in pl.groupby('cond'):
                S, S0 = np.stack(g.sim.values), np.stack(g.sim_mismatched.values)
                P(f'      {cond:26s} ' + '   '.join(f'{int(f * 100)}%: {np.nanmean(S[:, ly]):.3f} (baseline {np.nanmean(S0[:, ly]):.3f})' for f, ly in fr.items()) + f'   n={len(g)}')
    if slice_name == 'lince' and os.path.exists(f'{out_dir}/parallel_lince.parquet'):
        pl = pd.read_parquet(f'{out_dir}/parallel_lince.parquet')
        if len(pl):
            S, S0 = np.stack(pl.sim.values), np.stack(pl.sim_mismatched.values)
            P(f'  PARALLEL SIMILARITY: code-switched Hinglish against its human-written English version (n={len(pl)} pairs), by depth:')
            P('      matched pair / mismatched pair (baseline): ' + '   '.join(f'{int(f * 100)}%: {np.nanmean(S[:, ly]):.3f} / {np.nanmean(S0[:, ly]):.3f}' for f, ly in fr.items()))
            gap = np.nanmean(S - S0, axis=0)
            P(f'      matched minus mismatched peaks at layer {int(np.nanargmax(gap))} of {L} ({np.nanargmax(gap) / L:.0%} depth), gap {np.nanmax(gap):.3f}')
    ks = sorted({int(os.path.basename(f).split('_k')[1].split('_')[0]) for f in glob.glob(f'{out_dir}/words_{slice_name}_ctx_cs_k*_f*_*.parquet')})
    if ks:
        P('CONVERSATION CONTEXT: the same utterances with the k most recent turns of their own conversation in front.')
        P('  Switch cost = surprisal of the switched-into word minus the monolingual mean of the same language and position,')
        P('  where the monolingual partners are given the SAME amount of their own conversation (so a general benefit of')
        P('  context cancels). Rows whose conversation has fewer than k earlier turns are left out.')
        for k in ks:
            c, m = load_words(out_dir, slice_name, 'ctx_cs', f'k{k}'), load_words(out_dir, slice_name, 'ctx_mono', f'k{k}')
            if c is None or m is None or not len(c) or not len(m):
                continue
            c, m = c[(c.ctx_n == k) & (c.wi > 0)].reset_index(drop=True), m[(m.ctx_n == k) & (m.wi > 0)].reset_index(drop=True)
            if not len(c) or not len(m):
                continue
            cv, mv_ = c.surprisal.values.astype(float), m.surprisal.values.astype(float)
            cc, mc = cells_of(c, lb), cells_of(m, lb)
            parts = []
            for label, f in (('switched-into', lambda d: d.since == 0), (f'into {la}', lambda d: (d.since == 0) & (d.lang == la)),
                             (f'into {lb}', lambda d: (d.since == 0) & (d.lang == lb)), ('1 after', lambda d: d.since == 1),
                             ('before any switch', lambda d: d.since == -1)):
                sel = f(c).values
                t = resid_boot(cv[sel], cc[sel], c.file.values[sel], mv_, mc, m.file.values, N_CELLS)
                parts.append(f'{label} {fmt_ci(t, 2)} (rows {t[3]})')
            refn = ', '.join(f'{l} {int((m.lang == l).sum())}' for l in (la, lb))
            P(f'    k={k:2d}: ' + '   '.join(parts) + f'   | monolingual bits/word {np.nanmean(mv_):.2f}   items {c.uid.nunique()} / {m.uid.nunique()}   reference words: {refn}')
        P('  NOTE: the monolingual partners are length-matched to the code-switched items, not language-balanced, so the rows')
        P('    above lean on the majority language of the corpus; the paired version below does not need partners.')
        c0 = load_words(out_dir, slice_name, 'ctx_cs', 'k0')
        if c0 is not None and len(c0):
            P('  PAIRED VERSION: the same word with k turns of context against no context. "benefit" = surprisal at k=0 minus')
            P('    surprisal at k, in bits. Context helps early words far more than late ones and helps the two languages')
            P('    differently, so the comparison is a regression of benefit on "is the switched-into word" with word language')
            P('    and position-in-utterance dummies. Coefficient baseline: 0 = context helps a switched-into word as much as')
            P('    any other word of the same language at the same position. Negative = it helps LESS.')
            for k in [x for x in ks if x > 0]:
                c = load_words(out_dir, slice_name, 'ctx_cs', f'k{k}')
                if c is None or not len(c):
                    continue
                ja = c[(c.ctx_n == k) & (c.wi > 0)].merge(c0[['uid', 'wi', 'surprisal']], on=['uid', 'wi'], suffixes=('', '_k0')).reset_index(drop=True)
                ja['drop'] = ja.surprisal_k0 - ja.surprisal
                ja = ja[np.isfinite(ja['drop'])].reset_index(drop=True)
                if (ja.since == 0).sum() < 30 or (ja.since != 0).sum() < 30:
                    continue
                pbin = np.searchsorted(POS_EDGES, ja.wi.values, side='left')
                def adj(d, pb, with_lang=True):
                    X = np.column_stack([np.ones(len(d)), (d.since == 0).values.astype(float)] + ([(d.lang == lb).values.astype(float)] if with_lang else [])
                                        + [(pb == q).astype(float) for q in range(2, 8)])
                    b_, lo_, hi_, _ = boot_coefs(X, d['drop'].values, d.file.values)
                    return f'{b_[1]:+.2f} [{lo_[1]:+.2f}, {hi_[1]:+.2f}]'
                parts = [f'all {adj(ja, pbin)} (switched-into n={int((ja.since == 0).sum())}, mean benefit {ja["drop"][ja.since == 0].mean():.2f}; other words {ja["drop"][ja.since != 0].mean():.2f})']
                for l in (la, lb):
                    ml = (ja.lang == l).values
                    if ((ja.since == 0).values & ml).sum() >= 20 and ((ja.since != 0).values & ml).sum() >= 20:
                        parts.append(f'into {l} {adj(ja[ml], pbin[ml], False)} (n={int(((ja.since == 0).values & ml).sum())})')
                P(f'    k={k:2d}: ' + '   '.join(parts))
                if k == max(ks) and 'ctx_frac_other' in ja.columns:
                    j = ja[ja.since == 0]
                    mixed = j.ctx_frac_other.fillna(0) >= 0.1
                    if mixed.sum() > 20 and (~mixed).sum() > 20:
                        P(f'           raw benefit at switched-into words when the context itself mixes both languages (at least 10% in the minority language): {fmt_ci(cluster_boot(j["drop"][mixed].values, j.file[mixed].values), 2)} (n={int(mixed.sum())})')
                        P(f'           raw benefit at switched-into words when the context is in one language: {fmt_ci(cluster_boot(j["drop"][~mixed].values, j.file[~mixed].values), 2)} (n={int((~mixed).sum())})')
    def utts(stage):
        fs = glob.glob(f'{out_dir}/utts_{slice_name}_{stage}_f*.parquet')
        return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else None
    z = lambda s: ((s - np.nanmean(s)) / (np.nanstd(s) + 1e-9))
    def per_utt(w, extra_cols=()):
        g = w.groupby('uid').agg(mchars=('n_chars', 'mean')).reset_index()
        s_ = w[w.is_sw == 1].groupby('uid').agg(s_sw=('surprisal', 'mean'), sw_chars=('n_chars', 'mean'), sw_sub=('n_sub', 'mean'),
                                              sw_logf=('fit_count', lambda v: float(np.mean(np.log1p(v)))), **{k: (k, 'mean') for k in extra_cols}).reset_index()
        o_ = w[w.is_sw == 0].groupby('uid').surprisal.mean().rename('s_other').reset_index()
        return g.merge(s_, on='uid', how='left').merge(o_, on='uid', how='left')
    def design(u):
        return np.column_stack([np.ones(len(u)), u.n_switches.values, np.log(u.n_words.values), u.mchars.values, u.frac_b.fillna(0.5).values,
                                u.n_pauses.fillna(0).values, u.n_retraces.fillna(0).values, u.sw_chars.values, u.sw_sub.values, u.sw_logf.values])
    xc, uc = load_words(out_dir, slice_name, 'xa_cs'), utts('xa_cs')
    if xc is not None and uc is not None and len(xc):
        u = uc.merge(per_utt(xc), on='uid')
        u = u[(u.dur_ms > 0) & (u.n_words >= 4) & np.isfinite(u.s_sw) & np.isfinite(u.s_other)].copy()
        P(f'HUMAN ALIGNMENT: code-switched utterances with timing (n={len(u)}, conversations={u.file.nunique()})')
        if len(u) > 60 and u.file.nunique() > 5:
            y = np.log(u.dur_ms / u.n_words).values
            X0 = design(u)
            X1 = np.column_stack([X0, z(u.s_sw.values), z(u.s_other.values)])
            P('  outcome: log(ms per word). Baseline model (no language model in it): switch count, utterance length, mean')
            P('  characters per word, language mix, pause count, repair count, and for the switched-into words their length in')
            P('  characters and subwords and their log frequency. Model terms: mean surprisal of switched-into words, and of the')
            P('  other words. Every coefficient is set against 0; the out-of-sample gain is set against the baseline model.')
            b0 = boot_coefs(X0, y, u.file.values)
            b1 = boot_coefs(X1, y, u.file.values)
            n0 = X0.shape[1]
            P(f'    baseline model, per extra switch: {b0[0][1]:+.4f} [{b0[1][1]:+.4f}, {b0[2][1]:+.4f}]   in-sample R2 {ols(X0, y)[1]:.4f}')
            P(f'    per 1 SD of model surprisal at switched-into words: {b1[0][n0]:+.4f} [{b1[1][n0]:+.4f}, {b1[2][n0]:+.4f}]')
            P(f'    per 1 SD of model surprisal at the other words:     {b1[0][n0 + 1]:+.4f} [{b1[1][n0 + 1]:+.4f}, {b1[2][n0 + 1]:+.4f}]')
            P(f'    switch-specific? slope at switched-into words minus slope at other words: '
              f'{fmt_ci(boot_stat(lambda r: (lambda b: b[n0] - b[n0 + 1])(ols(X1[r], y[r])[0]), u.file.values), 4)}')
            P(f'    per extra switch once model surprisal is in: {b1[0][1]:+.4f} [{b1[1][1]:+.4f}, {b1[2][1]:+.4f}]')
            P(f'    out-of-sample gain from the two model terms (share of held-out squared error removed; 0 = no gain): {fmt_ci(cv_gain(X0, X1, y, u.file.values), 4)}')
        w = xc[xc.pause_before >= 0]
        if len(w) > 100 and w.pause_before.sum() > 10:
            for label, sel in (('at switched-into words', w.is_sw == 1), ('at other words', w.is_sw == 0)):
                s = w[sel]
                a, b = s[s.pause_before == 1], s[s.pause_before == 0]
                if len(a) > 5 and len(b) > 5:
                    P(f'    model surprisal of words the speaker paused before, minus words with no pause, {label}: '
                      f'{fmt_ci(cluster_boot_diff(a.surprisal, a.file, b.surprisal, b.file), 2)} bits (paused n={len(a)}; baseline 0)')
    ucs = utts('cs')
    if ucs is not None and len(ucs) and probe_ok[mid]:
        nat2 = nat.copy()
        nat2['ls_mid'] = col2d(nat, 'langshift', True)[:, mid]
        nat2['cd_mid'] = col2d(nat, 'cosdev', True)[:, mid]
        u = ucs.merge(per_utt(nat2, ('ls_mid', 'cd_mid')), on='uid')
        u = u[(u.dur_ms > 0) & (u.n_words >= 4) & np.isfinite(u.s_sw) & np.isfinite(u.s_other) & np.isfinite(u.ls_mid) & np.isfinite(u.cd_mid)].copy()
        if len(u) > 80 and u.file.nunique() > 5:
            y = np.log(u.dur_ms / u.n_words).values
            X1 = np.column_stack([design(u), z(u.s_sw.values), z(u.s_other.values)])
            X2 = np.column_stack([X1, z(u.ls_mid.values), z(u.cd_mid.values)])
            b2 = boot_coefs(X2, y, u.file.values)
            n1 = X1.shape[1]
            P(f'  INTERNAL MEASURES against human cost (fully measured items with timing, n={len(u)}, conversations={u.file.nunique()}):')
            P('    added on top of the baseline model AND model surprisal, at 50% depth, at the switched-into words:')
            P(f'    per 1 SD of carry-over along the language direction: {b2[0][n1]:+.4f} [{b2[1][n1]:+.4f}, {b2[2][n1]:+.4f}]')
            P(f'    per 1 SD of distance from the monolingual centroid:  {b2[0][n1 + 1]:+.4f} [{b2[1][n1 + 1]:+.4f}, {b2[2][n1 + 1]:+.4f}]')
            P(f'    out-of-sample gain from the two internal terms over surprisal (0 = no gain): {fmt_ci(cv_gain(X1, X2, y, u.file.values), 4)}')
            P('    (these cover only switched-into words with a word-type baseline, so single-noun insertions are under-represented)')
    xm, um = load_words(out_dir, slice_name, 'xa_mono'), utts('xa_mono')
    if xm is not None and um is not None and len(xm):
        g = xm.groupby('uid').agg(mchars=('n_chars', 'mean'), s_all=('surprisal', 'mean')).reset_index()
        u = um.merge(g, on='uid')
        u = u[(u.dur_ms > 0) & (u.n_words >= 4) & np.isfinite(u.s_all)].copy()
        if len(u) > 60 and u.file.nunique() > 5:
            y = np.log(u.dur_ms / u.n_words).values
            X0 = np.column_stack([np.ones(len(u)), np.log(u.n_words.values), u.mchars.values, u.frac_b.fillna(0.5).values, u.n_pauses.fillna(0).values, u.n_retraces.fillna(0).values])
            X1 = np.column_stack([X0, z(u.s_all.values)])
            P(f'  reference point, NOT a control: the same regression on monolingual utterances (n={len(u)}). Surprisal is expected to')
            P(f'    predict duration here too: per 1 SD of mean model surprisal {fmt_ci(cluster_boot_ols(X1, y, u.file.values, 6), 4)};'
              f'  out-of-sample gain {fmt_ci(cv_gain(X0, X1, y, u.file.values), 4)}')

# %% [E1: main]
if STUB:
    LIMITS = {'N_CS': 40, 'N_MONO_FIT': 120, 'N_MONO_EVAL': 40, 'N_XA': 240, 'N_AUX': 60, 'N_CTX': 30}
status, fail = 'done', ''
try:
    import transformers
    pack = ensure_pack()
    log('pack ready:', list(json.load(open(f'{pack}/MANIFEST.json'))['files'].keys()))
    if CTX_K:
        ensure_ctx(pack)
    try:
        du = shutil.disk_usage(ROOT)
        print(f'CHECK free space under project root: {du.free / 1e9:.1f} GB free of {du.total / 1e9:.1f} GB')
    except Exception as e:
        print('disk usage unavailable', e)
    for tag in TAGS:
        t_tag = time.time()
        out_dir = f'{ROOT}/results/E1_core/{OUT_TAG}/{tag}' + ('_stub' if STUB else '')
        os.makedirs(out_dir, exist_ok=True)
        open(f'{out_dir}/_write_test', 'w').write(str(time.time()))
        M = load_model(tag, STUB)
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
        log('model', M['spec']['name'], M['spec']['variant'], 'layers', M['L'], 'd', M['D'], 'vocab', M['V'], 'dtype', M['dtype'], 'softcap', M['softcap'], 'on', gpu)
        tap = Tap(M)
        probe_txt = ['well she was telling me about this thing .', 'pero bueno no sé qué decirte .', 'mae hi yn mynd i r ysgol .']
        worst = 0.0
        for ids in M['tok'](probe_txt, add_special_tokens=False)['input_ids']:
            x = torch.tensor([[M['bos']] + ids], device=M['dev'])
            lg = M['model'](input_ids=x, use_cache=False).logits[0].float()
            worst = max(worst, float((lens_logits(M, tap.buf[M['L']][0]) - lg).abs().max()))
        plumb_ok = worst < 0.1
        print(f"CHECK lens plumbing [{'PASS' if plumb_ok else 'FAIL'}]: max |lens(last layer) - model logits| = {worst:.4f} (gate: below 0.1)")

        gcounts = [{l: collections.Counter() for l in ALL_LANGS} for _ in range(FOLDS)]
        for sl, (la, lb) in PAIRS.items():
            prefix = 'lince' if sl == 'lince' else f'bangor_{sl}'
            pool = read_jsonl(f'{pack}/{prefix}_mono.jsonl')
            random.Random(SEED).shuffle(pool)
            pool = pool[:(600 if STUB else 16000)]
            enc = enc_items(M, pool)
            for f in range(FOLDS):
                c = lang_counts(enc, pool, [la, lb], keep=[fold_of(m['file'], FOLDS) != f for m in pool])
                for l in (la, lb):
                    gcounts[f][l].update(c[l])
        km, kinfo = [], []
        for f in range(FOLDS):
            a, b = kmatched_masks(M['tok'], gcounts[f])
            b['space_marked'] = {l: round(space_marked(M['tok'], v), 3) for l, v in a.items()}
            km.append(a); kinfo.append(b)
        log('equal-size masks', kinfo)
        global_fit = {'tap': tap, 'km': km}

        reports = {}
        for sl in SLICES:
            rep = {}
            try:
                run_slice(M, sl, pack, out_dir, LIMITS, CONDS, SEED, FOLDS, global_fit, rep)
            except Exception as e:
                rep['slice_error'] = repr(e)[:400]
                traceback.print_exc()
            reports[sl] = rep
            log('slice done', sl, rep.get('seconds'), 'errors', rep.get('n_errors'), rep.get('slice_error', ''))

        lines = [f'E1 core report for {tag} ({M["spec"]["name"]}, {M["spec"]["variant"]}), analysis owner: {M["spec"]["owner"]}',
                 f'stub={STUB}  limits={LIMITS}  conds={CONDS}  folds={FOLDS}  seed={SEED}  out_tag={OUT_TAG}',
                 f'gpu={gpu}  dtype={M["dtype"]}  torch={torch.__version__}  transformers={transformers.__version__}  layers={M["L"]}  d_model={M["D"]}',
                 f"[{'PASS' if plumb_ok else 'FAIL'}] lens plumbing max diff {worst:.4f}; final-logit softcap applied at every layer: {bool(M['softcap'])}",
                 f'equal-size masks per fold: {kinfo}',
                 'Input is raw transcript text with a BOS token; instruction-tuned variants get no chat template, so base and',
                 'instruct weights are compared on identical input. The word right after BOS is never analysed.',
                 'Design: 2-fold cross-fitting by conversation. Masks and the language direction are fitted on the other fold of',
                 'the same corpus. Word-type centroids and word-type surprisal are fitted on the other fold PLUS monolingual',
                 'utterances borrowed from the other BangorTalk corpora (same language, never evaluated here), because the smaller',
                 'language of a pair has too few monolingual utterances of its own. No measured item is in any fitted quantity.',
                 'Depth is a share of layers (50% = the middle layer). Intervals are 95% conversation-clustered bootstraps.',
                 '',
                 'PRIMARY METRICS, each printed next to its baseline:',
                 '  1. switch cost: extra surprisal (bits) at the switched-into word. Baseline: the same language and position in',
                 '     monolingual speech (0), the same model with random weights, and the within-item controls.',
                 '  2. where it lives: carry-over along the language direction by depth and by distance from the switch.',
                 '     Baseline: 0 on monolingual words, and a direction fitted on arbitrary labels.',
                 '  3. human alignment: does model surprisal at switched-into words predict how slowly people said the',
                 '     utterance, beyond a baseline regression with no language model in it. Baseline: out-of-sample gain of 0.',
                 'WHAT EARLIER ATTEMPTS TAUGHT (kept here so the write-up can cite it):',
                 '  - first design read the logit lens at every layer; validation showed it is only faithful near the output, so',
                 '    lens contrasts are now gated per layer and a lens-free measure (the language direction) carries the depth claim;',
                 '  - first language direction was 1% accurate on English at mid layers: a few massive-norm tokens next to BOS',
                 '    dominated the means. They are now excluded and counted;',
                 '  - first switch-cost number compared switched words with all monolingual words; utterance position and word',
                 '    rarity explained part of it. Baselines are now matched on language and position, and on the word itself;',
                 '  - the pooled next-token contrast looked like anticipation of a switch; split by whether the utterance had',
                 '    already switched, it is reported separately for the first switch and for later ones;',
                 '  - the arbitrary-label "null" direction was not null: it overlapped the language direction (cosine about 0.2),',
                 '    because any difference of means picks up the largest axis of variation. It is now made orthogonal to it.',
                 'COMPARISON TARGETS in the literature: latent language by depth (Wendler et al. 2024); whole-sequence similarity of',
                 '  code-switched and monolingual input (the anchoring paper, on synthetic data).',
                 '  Cited numbers are not printed here; they are set beside these rows in the cross-model table.']
        for sl in SLICES:
            if reports[sl].get('slice_error'):
                lines.append(f"\n=== {sl} === SLICE FAILED: {reports[sl]['slice_error']}")
                status, fail = 'failed', f'slice {sl} failed'
                continue
            try:
                summarize_slice(sl, out_dir, M['L'], reports[sl], lines)
            except Exception as e:
                lines.append(f'\n=== {sl} === summary failed: {e!r}')
                traceback.print_exc()
        files = sorted(os.listdir(out_dir))
        mb = sum(os.path.getsize(os.path.join(out_dir, f)) for f in files) / 1e6
        lines.append(f'\ntotal seconds for this model: {time.time() - t_tag:.0f}   output folder: {len(files)} files, {mb:.1f} MB')
        rep_path = f'{out_dir}/report_E1_{tag}.txt'
        if status != 'done' and os.path.exists(rep_path):
            rep_path = f'{out_dir}/failed_rerun_{int(time.time())}_E1_{tag}.txt'
        open(rep_path, 'w').write('\n'.join(lines) + '\n')
        print('\n'.join(lines))
        cfg = {'experiment': 'E1_core', 'code': CODE_VERSION, 'tag': tag, 'model': M['spec'], 'stub': STUB, 'limits': LIMITS, 'conds': CONDS,
               'slices': SLICES, 'folds': FOLDS, 'seed': SEED, 'out_tag': OUT_TAG, 'ctx_k': CTX_K, 'km_layers': km_layers(M['L'])}
        run = dict(cfg, config_hash=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8], owner=M['spec']['owner'],
                   finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), gpu=gpu, dtype=M['dtype'],
                   runtime_s=round(time.time() - t_tag), torch=torch.__version__, transformers=transformers.__version__,
                   lens_type='logit', lens_plumbing_max_diff=worst, softcap_applied_intermediate=bool(M['softcap']),
                   kmatched=kinfo, slices_report=reports, pack_sha256=PACK_SHA256, output_mb=round(mb, 1))
        json.dump(run, open(f'{out_dir}/run.json', 'w'), indent=1, default=str)
        with open(f'{ROOT}/results/runs.jsonl', 'a') as fh:
            fh.write(json.dumps({k: v for k, v in run.items() if k != 'slices_report'}, default=str) + '\n')
        notes = [f'# E1 core outputs for {tag}', '', f'Folder: results/E1_core/{OUT_TAG}/{tag}', '',
                 f'- `report_E1_{tag}.txt`: plain-language summary, gates first',
                 '- `run.json`: ledger entry (config hash, owner, versions, dtype, per-slice timings and counts)',
                 '- `words_<slice>_<stage>_<cond>_f<fold>_NNNN.parquet`: one row per word. Stages: mono (held-out monolingual), cs (code-switched and controls), xa_cs / xa_mono (timed utterances, surprisal only).',
                 '  Per-layer columns are fixed-size lists of length layers+1: pnA, pnB (pair masks), probe, cosdev, langshift, langshift_null.',
                 '  km_<lang> (equal-size masks) are stored at the five layers listed as km_layers in run.json.',
                 '  Scalars: surprisal (whole word), surp_first (first subword), surp_excess and type_n (same-word baseline and the fit rows behind it), ent_final (next-token entropy, bits), run_len, fit_count, pos.',
                 '- `words_<slice>_ctx_cs_k<K>_*` / `ctx_mono_k<K>_*`: the same utterances with K preceding turns of conversation in front (surprisal only)',
                 '- `dirs_<slice>_f<fold>.npz`: the fitted language direction d, its midpoint and the null direction d0, per layer',
                 '- `utts_<slice>_xa_*_f<fold>.parquet`: utterance-level human data (duration, pauses, repairs)',
                 '- `pooled_<slice>_f<fold>.parquet`: whole-sequence similarity, natural item vs each control, by layer',
                 '- `parallel_lince.parquet`: whole-sequence similarity, Hinglish vs human-written English, by layer',
                 '- `calibsum_*.json`: logit-lens calibration sums per shard; `fingerprint_*.json`: resume guard', '',
                 'Bundle globs: `words_*.parquet`, `utts_*.parquet`, `pooled_*.parquet`, `parallel_*.parquet`, `dirs_*.npz`, `calibsum_*.json`, `run.json`, `report_*.txt`', '',
                 f'{len(files)} files, {mb:.1f} MB']
        open(f'{out_dir}/NOTES.md', 'w').write('\n'.join(notes) + '\n')
        tap.close()
        del M, tap, global_fit
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
except Exception as e:
    status, fail = 'failed', repr(e)[:200]
    traceback.print_exc()
print('RUNNER_STATUS:', status, fail)
if status != 'done':
    raise RuntimeError('E1 failed: ' + fail)
