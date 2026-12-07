# %% [E3: intervene]
import torch
import pyarrow as pa, pyarrow.parquet as pq

E3_CODE = 'e3-v5'
DOSES = {'flip': -1.0, 'ablate': 0.0, 'half': 0.5, 'push': 2.0}
E3_TOKENS, E3_ITEMS = 16000, 384

def set_tf32(on):
    torch.backends.cuda.matmul.allow_tf32 = bool(on)
    torch.backends.cudnn.allow_tf32 = bool(on)

def e3_layers(L):
    return sorted({max(1, int(round(f * L))) for f in LAYER_FRACS})

class Steer:
    def __init__(self):
        self.cfg, self.handle = None, None
    def attach(self, module):
        self.detach()
        self.handle = module.register_forward_hook(self.fn)
    def detach(self):
        if self.handle is not None:
            self.handle.remove(); self.handle = None
    def fn(self, mod, inp, out):
        if self.cfg is None:
            return None
        x = out[0] if isinstance(out, (tuple, list)) else out
        read, mid, write, scale, mask = self.cfg
        c = ((x.float() - mid) * read).sum(-1)
        x2 = x - ((scale * c * mask).unsqueeze(-1) * write).to(x.dtype)
        return ((x2,) + tuple(out[1:])) if isinstance(out, (tuple, list)) else x2

def pick_targets(items, encs, la, lb, kind, rng, ref_positions=None):
    out = []
    for si, (it, enc) in enumerate(zip(items, encs)):
        lids = it['langids']
        clean = [i for i, l in enumerate(lids) if l in (la, lb) and enc['w2s'][i]]
        if len(clean) < 3:
            continue
        if kind == 'cs':
            is_sw, _, _, _ = switch_feats(lids, la, lb)
            sw = [i for i in clean if is_sw[i]]
            if not sw:
                continue
            t = sw[0]
            k = clean.index(t)
        else:
            if not ref_positions:
                continue
            k = None
            for _ in range(8):
                d = rng.choice(ref_positions)
                if d <= len(clean) - 1:
                    k = d; break
            if k is None:
                continue
            t = clean[k]
        s0 = enc['w2s'][t][0]
        first_word = next((ws for ws in enc['w2s'] if ws), [1])
        lo = first_word[-1] + 1
        if s0 - lo < 2:
            continue
        out.append({'si': si, 'wi': t, 'k': k, 'lang': lids[t], 'prev_lang': lids[clean[k - 1]],
                    'pos': (it.get('pos') or ['NONE'] * len(lids))[t], 'word': it['tokens'][t].lower(),
                    'subs': enc['w2s'][t], 'all': list(range(lo, s0)), 'last': [s0 - 1], 'earlier': list(range(lo, s0 - 1))})
    return out

@torch.no_grad()
def target_surprisal(M, ids, att, tg_rows):
    hs = M['model'].model(input_ids=ids, attention_mask=att, use_cache=False)[0]
    rr = torch.tensor([r for r, t in tg_rows for _ in t['subs']], device=M['dev'])
    pp = torch.tensor([s - 1 for _, t in tg_rows for s in t['subs']], device=M['dev'])
    lg = M['head'](hs[rr, pp]).float()
    if M['softcap']:
        lg = torch.tanh(lg / M['softcap']) * M['softcap']
    lp = torch.log_softmax(lg, dim=-1)
    tok = ids[rr, pp + 1]
    s = (-lp[torch.arange(len(rr), device=M['dev']), tok] / math.log(2)).cpu().numpy()
    whole, first, j = [], [], 0
    for _, t in tg_rows:
        n = len(t['subs'])
        whole.append(float(s[j:j + n].sum())); first.append(float(s[j])); j += n
    return np.array(whole, dtype=np.float32), np.array(first, dtype=np.float32)

@torch.no_grad()
def run_e3(M, items, encs, targets, dirs, layers, steer, kind, meta):
    dev = M['dev']
    lengths = [len(encs[t['si']]['ids']) for t in targets]
    d_all = torch.tensor(dirs['d'], device=dev).float()
    mid_all = torch.tensor(dirs['mid'], device=dev).float()
    d0_all = torch.tensor(dirs['d0'], device=dev).float()
    unit = lambda v: v / v.norm().clamp(min=1e-8)
    recs = []
    for batch in batches_by_budget(lengths, max_tokens=E3_TOKENS, max_items=E3_ITEMS):
        T = max(lengths[i] for i in batch)
        ids = torch.full((len(batch), T), M['pad'], dtype=torch.long)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        masks = {s: torch.zeros((len(batch), T)) for s in ('all', 'last', 'earlier')}
        for r, i in enumerate(batch):
            t = targets[i]
            x = encs[t['si']]['ids']
            ids[r, :len(x)] = torch.tensor(x); att[r, :len(x)] = 1
            for s in masks:
                masks[s][r, t[s]] = 1.0
        ids, att = ids.to(dev), att.to(dev)
        masks = {s: m.to(dev) for s, m in masks.items()}
        tg_rows = [(r, targets[i]) for r, i in enumerate(batch)]
        steer.cfg = None
        steer.detach()
        clean_w, clean_f = target_surprisal(M, ids, att, tg_rows)
        for ly in layers:
            steer.attach(M['layers'][ly - 1])
            dh, mid = unit(d_all[ly]), mid_all[ly]
            d0h = unit(d0_all[ly] - (d0_all[ly] @ dh) * dh)
            runs = [('real', dose, 'all') for dose in DOSES] + [('real', dose, 'earlier') for dose in DOSES] + [('real', 'flip', 'last')] \
                 + [('null', dose, 'all') for dose in DOSES] + [('null', 'flip', 'earlier')]
            for dname, dose, scope in runs:
                steer.cfg = (dh, mid, dh if dname == 'real' else d0h, 1.0 - DOSES[dose], masks[scope])
                w, f = target_surprisal(M, ids, att, tg_rows)
                for r, i in enumerate(batch):
                    t = targets[i]
                    it = items[t['si']]
                    recs.append(dict(meta, uid=it['uid'], file=str(it.get('file', '')), kind=kind, wi=t['wi'], k=t['k'], lang=t['lang'],
                                     prev_lang=t['prev_lang'], pos=t['pos'], word=t['word'], n_moved=len(t[scope]), layer=ly, direction=dname,
                                     dose=dose, m=DOSES[dose], scope=scope, clean=float(clean_w[r]), steered=float(w[r]),
                                     clean_first=float(clean_f[r]), steered_first=float(f[r])))
            steer.cfg = None
        steer.detach()
    return recs

def summarize_e3(df, L, lines, slice_name, ok_layers):
    P = lines.append
    la, lb = PAIRS[slice_name]
    P(f'\n=== {slice_name} ({la}-{lb}) ===')
    df = df.assign(delta=df.steered - df.clean)
    cs, mo = df[df.kind == 'cs'], df[df.kind == 'mono']
    sel = lambda d, dn, dose, sc: d[(d.direction == dn) & (d.dose == dose) & (d.scope == sc)]
    first_layer = df.layer.min()
    c1, m1 = sel(cs[cs.layer == first_layer], 'real', 'flip', 'all'), sel(mo[mo.layer == first_layer], 'real', 'flip', 'all')
    if not len(c1) or not len(m1):
        P('no rows'); return
    layers = sorted(int(x) for x in df.layer.unique())
    bad = [ly for ly in layers if ok_layers is not None and ly not in ok_layers]
    P(f'targets: {len(c1)} first switches in {c1.file.nunique()} conversations; {len(m1)} position-matched monolingual words in {m1.file.nunique()} conversations')
    P('  switch targets by context language -> target language: ' + ', '.join(f'{a}->{b} {n}' for (a, b), n in c1.groupby(['prev_lang', 'lang']).size().items())
      + '   monolingual targets: ' + ', '.join(f'{l} {int((m1.lang == l).sum())}' for l in (la, lb)))
    if bad:
        P(f'  layers where E1\'s language-direction gate failed (shown, but the direction is not trustworthy there): {bad}')
    def lang_matched(cv, ck, cl_):
        def f(r):
            num = den = 0.0
            for l in (la, lb):
                a, b = (ck[r] == 1) & (cl_[r] == l), (ck[r] == 0) & (cl_[r] == l)
                if a.sum() and b.sum():
                    num += a.sum() * (cv[r][a].mean() - cv[r][b].mean()); den += a.sum()
            return num / den if den else float('nan')
        return f
    cm = pd.concat([c1.assign(_cs=1), m1.assign(_cs=0)], ignore_index=True)
    cost = boot_stat(lang_matched(cm.clean.values, cm._cs.values, cm.lang.values), cm.file.values)
    P(f'untouched model: surprisal of the switched-into word {c1.clean.mean():.2f} bits; switch cost against monolingual words of the same language '
      f'and position {fmt_ci(cost, 2)} bits')
    ctx_share = {l: float((c1.prev_lang == l).mean()) for l in (la, lb)}
    def mono_weighted(g):
        v, lg_ = g.delta.values, g.lang.values
        def f(r):
            tot = wsum = 0.0
            for l in (la, lb):
                k = lg_[r] == l
                if k.sum() and ctx_share[l] > 0:
                    tot += ctx_share[l] * v[r][k].mean(); wsum += ctx_share[l]
            return tot / wsum if wsum else float('nan')
        return boot_stat(f, g.file.values, n=300)
    def cell(g, mono):
        if not len(g):
            return None
        return mono_weighted(g) if mono else cluster_boot(g.delta.values, g.file.values, n=300)
    def table(title, kind_df, mono, dose, scope, with_null=True):
        P(f'  {title}')
        for ly in layers:
            g = sel(kind_df[kind_df.layer == ly], 'real', dose, scope)
            t = cell(g, mono)
            if t is None:
                continue
            txt = f'      L{ly:<2d} ({ly / L:4.0%})  real {t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]'
            g0 = sel(kind_df[kind_df.layer == ly], 'null', dose, scope)
            if with_null and len(g0):
                t0 = cell(g0, mono)
                j = g.merge(g0[['uid', 'delta']], on='uid', suffixes=('', '_null'))
                dd = cluster_boot((j.delta - j.delta_null).values, j.file.values, n=300)
                txt += f'   null {t0[0]:+.2f} [{t0[1]:+.2f}, {t0[2]:+.2f}]   real minus null {dd[0]:+.2f} [{dd[1]:+.2f}, {dd[2]:+.2f}]'
            P(txt + ('   (direction gate failed)' if ly in bad else ''))
    P('Change in surprisal of the target word, bits (baseline 0 = no effect; negative = the word got easier).')
    table('SWITCH, context flipped, all tokens before the target (prediction: negative):', cs, False, 'flip', 'all')
    table('SWITCH, context flipped, only the EARLIER tokens (attention path; exactly 0 at the last layer):', cs, False, 'flip', 'earlier')
    table('SWITCH, context flipped, only the token right before the target (direct path):', cs, False, 'flip', 'last', with_null=False)
    table('NO SWITCH (monolingual, reweighted to the switch contexts\' language mix), context flipped, all tokens (prediction: positive):', mo, True, 'flip', 'all')
    table('NO SWITCH, context flipped, only the earlier tokens:', mo, True, 'flip', 'earlier')
    cand = [ly for ly in layers if ly < L and ly not in bad] or [ly for ly in layers if ly < L]
    ge = sel(cs, 'real', 'flip', 'earlier')
    folds = sorted(ge.fold.unique())
    pick = {}
    for f in folds:
        other = ge[ge.fold != f] if len(folds) > 1 else ge
        pick[int(f)] = min(cand, key=lambda ly: other[other.layer == ly].delta.mean()) if len(other) and cand else None
    P(f'DOSE-RESPONSE at the layer with the largest attention-path reduction, chosen on the OTHER fold (fold -> layer: {pick}).')
    P('  m = the multiplier on the context\'s language coordinate: 2 pushes it further into its own language, 0.5 moves it half')
    P('  way to the midpoint, 0 sets it to the midpoint, -1 flips it. A language variable predicts a monotone, sign-changing row.')
    def held_out(d, dn, dose, scope):
        parts = [sel(d[(d.fold == f) & (d.layer == ly)], dn, dose, scope) for f, ly in pick.items() if ly is not None]
        return pd.concat(parts, ignore_index=True) if parts else d.iloc[:0]
    for label, kd, mono, scope in (('SWITCH, all tokens', cs, False, 'all'), ('SWITCH, earlier tokens only', cs, False, 'earlier'),
                                   ('NO SWITCH, all tokens', mo, True, 'all'), ('NO SWITCH, earlier tokens only', mo, True, 'earlier')):
        parts = []
        for dose in sorted(DOSES, key=lambda k: -DOSES[k]):
            t = cell(held_out(kd, 'real', dose, scope), mono)
            if t is not None:
                parts.append(f'm={DOSES[dose]:g}: {t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]')
        P(f'    {label:30s} ' + '   '.join(parts))
        if scope == 'all':
            parts = []
            for dose in sorted(DOSES, key=lambda k: -DOSES[k]):
                t = cell(held_out(kd, 'null', dose, scope), mono)
                if t is not None:
                    parts.append(f'm={DOSES[dose]:g}: {t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]')
            P(f'    {"  same doses, null direction":30s} ' + '   '.join(parts))
    gb = held_out(cs, 'real', 'flip', 'earlier')
    if len(gb) and cost[0] > 0.5:
        j = pd.concat([gb.assign(_cs=1), m1.assign(_cs=0, delta=0.0)], ignore_index=True)
        cf = lang_matched(j.clean.values, j._cs.values, j.lang.values)
        dv, ck = j.delta.values, j._cs.values
        share = boot_stat(lambda r: -dv[r][ck[r] == 1].mean() / cf(r) if cf(r) > 0 else float('nan'), j.file.values, n=300)
        P(f'  share of the switch cost removed by flipping the earlier tokens at the held-out layer: {fmt_ci(share, 2)} '
          f'(a ratio of two effects, not a mediation estimate)')
        for l in (la, lb):
            gl = gb[gb.lang == l]
            if len(gl) >= 20:
                P(f'    switched into {l}: {fmt_ci(cluster_boot(gl.delta.values, gl.file.values, n=300), 2)} bits (n={len(gl)})')

# %% [E3: main]
if STUB:
    N_CS, N_MONO = 60, 80
status, fail = 'done', ''
try:
    import transformers
    pack = ensure_pack()
    for tag in TAGS:
        t_tag = time.time()
        sfx = '_stub' if STUB else ''
        out_dir = f'{ROOT}/results/E3_intervene/{OUT_TAG}/{tag}{sfx}'
        e1_dir = f'{ROOT}/results/E1_core/{E1_TAG}/{tag}{sfx}'
        os.makedirs(out_dir, exist_ok=True)
        M = load_model(tag, STUB)
        L = M['L']
        layers = e3_layers(L)
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
        steer = Steer()
        fp = hashlib.sha256(json.dumps({'code': E3_CODE, 'tf32': bool(TF32), 'layers': layers, 'n_cs': N_CS, 'n_mono': N_MONO, 'seed': SEED, 'e1': E1_TAG, 'slices': SLICES,
                                        'model': M['spec']['name'], 'variant': M['spec']['variant'], 'dtype': M['dtype'], 'pack': PACK_SHA256}, sort_keys=True).encode()).hexdigest()
        fp_path = f'{out_dir}/fingerprint_E3.json'
        if os.path.exists(fp_path) and json.load(open(fp_path))['sha256'] != fp:
            raise RuntimeError('refusing to resume E3: code, settings or precision differ from the run that wrote this folder. Use a new OUT_TAG.')
        json.dump({'sha256': fp}, open(fp_path, 'w'))
        e1_ok = {}
        try:
            e1_run = json.load(open(f'{e1_dir}/run.json'))
            e1_ok = {sl: r.get('probe_ok_layers') for sl, r in (e1_run.get('slices_report') or {}).items()}
        except Exception as e:
            print('CHECK E1 run.json not readable, layers are not gated on the E1 probe:', repr(e)[:120])
        x = torch.tensor([[M['bos']] + M['tok']('well she was telling me about this thing .', add_special_tokens=False)['input_ids']], device=M['dev'])
        tg = [(0, {'subs': [4, 5]})]
        set_tf32(False)
        a32, _ = target_surprisal(M, x, torch.ones_like(x), tg)
        set_tf32(TF32)
        a, _ = target_surprisal(M, x, torch.ones_like(x), tg)
        print(f'CHECK precision: TF32 is {"on" if TF32 else "off"}; surprisal of the probe words {float(a[0]):.4f} bits against {float(a32[0]):.4f} in plain float32')
        lp = torch.log_softmax(M['model'](input_ids=x, use_cache=False).logits[0].float(), -1)
        b = float(-(lp[3, x[0, 4]] + lp[4, x[0, 5]]) / math.log(2))
        u = torch.ones(M['D'], device=M['dev']) / M['D'] ** 0.5
        steer.attach(M['layers'][layers[0] - 1])
        steer.cfg = (u, torch.zeros(M['D'], device=M['dev']), u, 0.0, torch.ones_like(x).float())
        c, _ = target_surprisal(M, x, torch.ones_like(x), tg)
        steer.cfg = (u, torch.zeros(M['D'], device=M['dev']), u, 2.0, torch.ones_like(x).float())
        d_, _ = target_surprisal(M, x, torch.ones_like(x), tg)
        steer.cfg = None; steer.detach()
        ok = abs(float(a[0]) - b) < 0.05 and abs(float(c[0]) - float(a[0])) < 0.05 and abs(float(d_[0]) - float(a[0])) > 1e-4
        print(f"CHECK intervention plumbing [{'PASS' if ok else 'FAIL'}]: surprisal {float(a[0]):.3f} vs model {b:.3f}; hook that changes nothing {float(c[0]):.3f}; hook that flips {float(d_[0]):.3f} (must differ)")
        if not ok:
            raise RuntimeError('intervention plumbing check failed')
        lines = [f'E3 intervention report for {tag} ({M["spec"]["name"]}, {M["spec"]["variant"]}), analysis owner: {M["spec"]["owner"]}',
                 f'stub={STUB}  layers={layers} of {L}  n_cs={N_CS}  n_mono={N_MONO}  seed={SEED}  directions from E1 tag {E1_TAG}  gpu={gpu}  dtype={M["dtype"]}  tf32={bool(TF32)}  code={E3_CODE}',
                 'Metric: change in surprisal (bits) of the switched-into word when the context\'s coordinate along the language',
                 'direction is moved at one layer. Baseline in the same row: the same move written along a direction fitted on',
                 'arbitrary labels and made orthogonal to the language direction ("null"), and their difference. Further baselines:',
                 'the same move on monolingual utterances (where a flip should CREATE a cost), and the random-init model (own job).',
                 'Directions were fitted on the other fold\'s conversations. Intervals are 95% conversation-clustered bootstraps.',
                 'What the first attempt taught: the first null direction overlapped the language direction (cosine about 0.2), so it',
                 'was a weak real intervention; and masks built from unambiguous words missed the token that actually predicts the',
                 'target whenever punctuation or an ambiguous word came in between. The null is now orthogonal and scopes are by position.',
                 'What this does and does not show: a move along one direction that separates the two languages changes how the next',
                 'word is predicted. The direction is a difference of means, so it also carries whatever else differs between the',
                 'languages at that layer (word identity, word length); the sign-changing dose-response and the null are the',
                 'evidence that the effect is about the language coordinate and not about moving the residual far.']
        for sl in SLICES:
            la, lb = PAIRS[sl]
            prefix = 'lince' if sl == 'lince' else f'bangor_{sl}'
            path = f'{out_dir}/steer_{sl}.parquet'
            try:
                if not os.path.exists(path):
                    cs_all = read_jsonl(f'{pack}/{prefix}_cs.jsonl')
                    mono_all = [m for m in read_jsonl(f'{pack}/{prefix}_mono.jsonl') if m['class'].replace('mono_', '') in (la, lb)]
                    rng = random.Random(SEED)
                    rng.shuffle(cs_all); rng.shuffle(mono_all)
                    cs_all = cs_all[:N_CS]
                    recs = []
                    for fold in range(FOLDS):
                        dpath = f'{e1_dir}/dirs_{sl}_f{fold}.npz'
                        if not os.path.exists(dpath):
                            raise FileNotFoundError(f'{dpath} not found: run E1 for {tag} with OUT_TAG={E1_TAG} first')
                        dirs = dict(np.load(dpath))
                        cs_f = [it for it in cs_all if fold_of(it['file'], FOLDS) == fold]
                        mo_f = []
                        for l in (la, lb):
                            mo_f += [it for it in mono_all if fold_of(it['file'], FOLDS) == fold and it['class'] == f'mono_{l}'][:N_MONO // FOLDS]
                        req = lambda its: [[l not in ('PUNCT', 'SYMBOL') for l in it['langids']] for it in its]
                        enc_c = encode_items(M['tok'], [it['tokens'] for it in cs_f], M['bos'], req(cs_f))
                        enc_m = encode_items(M['tok'], [it['tokens'] for it in mo_f], M['bos'], req(mo_f))
                        tc = pick_targets(cs_f, enc_c, la, lb, 'cs', rng)
                        tm = pick_targets(mo_f, enc_m, la, lb, 'mono', rng, [t['k'] for t in tc])
                        recs += run_e3(M, cs_f, enc_c, tc, dirs, layers, steer, 'cs', {'slice': sl, 'fold': fold})
                        recs += run_e3(M, mo_f, enc_m, tm, dirs, layers, steer, 'mono', {'slice': sl, 'fold': fold})
                        log(sl, f'f{fold}', 'targets', len(tc), 'cs,', len(tm), 'mono', f'{time.time() - t_tag:.0f}s')
                    pd.DataFrame(recs).to_parquet(path + '.tmp'); os.replace(path + '.tmp', path)
                summarize_e3(pd.read_parquet(path), L, lines, sl, e1_ok.get(sl))
            except Exception as e:
                lines.append(f'\n=== {sl} === FAILED: {e!r}')
                status, fail = 'failed', f'slice {sl} failed'
                traceback.print_exc()
        lines.append(f'\ntotal seconds: {time.time() - t_tag:.0f}')
        open(f'{out_dir}/report_E3_{tag}.txt', 'w').write('\n'.join(lines) + '\n')
        print('\n'.join(lines))
        cfg = {'experiment': 'E3_intervene', 'code': E3_CODE, 'tag': tag, 'model': M['spec'], 'stub': STUB, 'layers': layers, 'n_cs': N_CS,
               'n_mono': N_MONO, 'slices': SLICES, 'seed': SEED, 'e1_tag': E1_TAG, 'out_tag': OUT_TAG, 'doses': DOSES, 'tf32': bool(TF32)}
        run = dict(cfg, config_hash=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8], owner=M['spec']['owner'],
                   finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), gpu=gpu, dtype=M['dtype'],
                   runtime_s=round(time.time() - t_tag), torch=torch.__version__, transformers=transformers.__version__)
        json.dump(run, open(f'{out_dir}/run.json', 'w'), indent=1, default=str)
        with open(f'{ROOT}/results/runs.jsonl', 'a') as fh:
            fh.write(json.dumps(run, default=str) + '\n')
        open(f'{out_dir}/NOTES.md', 'w').write('\n'.join([
            f'# E3 intervention outputs for {tag}', '', f'Folder: results/E3_intervene/{OUT_TAG}/{tag}', '',
            f'- `report_E3_{tag}.txt`: change in switched-into-word surprisal by layer, dose and scope, with the null in the same row',
            '- `steer_<slice>.parquet`: one row per target word x layer x direction x dose x scope: clean and steered surprisal',
            '- `run.json`: ledger entry', '', 'Bundle globs: `steer_*.parquet`, `run.json`, `report_*.txt`']) + '\n')
        del M
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
except Exception as e:
    status, fail = 'failed', repr(e)[:200]
    traceback.print_exc()
print('RUNNER_STATUS:', status, fail)
if status != 'done':
    raise RuntimeError('E3 failed: ' + fail)
