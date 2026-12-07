# %% [E4: relocation control]
import torch

E4_CODE = 'e4-v1'

def body_and_tail(toks, lids):
    n = len(toks)
    while n > 0 and lids[n - 1] in ('PUNCT', 'SYMBOL'):
        n -= 1
    return n

def cs_block_sizes(it, la, lb):
    lids = it['langids']
    n = body_and_tail(it['tokens'], lids)
    sizes, cur = [], None
    for i in range(n):
        key = lids[i] if lids[i] in (la, lb) else cur
        if sizes and key == cur:
            sizes[-1] += 1
        else:
            sizes.append(1)
        cur = key
    return sizes

def pseudo_item(it, template, rng):
    toks, lids = it['tokens'], it['langids']
    n = body_and_tail(toks, lids)
    m = sum(template)
    cuts, acc = [], 0
    for s in template[:-1]:
        acc += s
        cuts.append(int(round(acc * n / m)))
    bounds = [0] + cuts + [n]
    if len(set(bounds)) != len(bounds) or len(bounds) < 4:
        return None
    blocks = []
    for b in range(len(bounds) - 1):
        lab = 'PQ'[b % 2]
        blocks.append((lab, [(toks[i], lab if lids[i] not in ('PUNCT', 'SYMBOL') else lids[i]) for i in range(bounds[b], bounds[b + 1])]))
    tail = [(toks[i], lids[i]) for i in range(n, len(toks))]
    emit = lambda bl: ([t for _, b in bl for t, _ in b] + [t for t, _ in tail], [l for _, b in bl for _, l in b] + [l for _, l in tail])
    original = list(blocks)
    for _ in range(200):
        cand = list(blocks)
        rng.shuffle(cand)
        if cand == original or cand[0][0] != original[0][0] or cand[-1][0] != original[-1][0]:
            continue
        if any(cand[j][0] == cand[j + 1][0] for j in range(len(cand) - 1)):
            continue
        return emit(original), emit(cand)
    return None

@torch.no_grad()
def word_surprisals(M, encs):
    out = [[None] * len(e['w2s']) for e in encs]
    lengths = [len(e['ids']) for e in encs]
    for batch in batches_by_budget(lengths, max_tokens=12000, max_items=256):
        T = max(lengths[i] for i in batch)
        ids = torch.full((len(batch), T), M['pad'], dtype=torch.long)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        for r, i in enumerate(batch):
            ids[r, :lengths[i]] = torch.tensor(encs[i]['ids']); att[r, :lengths[i]] = 1
        ids, att = ids.to(M['dev']), att.to(M['dev'])
        hs = M['model'].model(input_ids=ids, attention_mask=att, use_cache=False)[0]
        pos = [(r, s) for r, i in enumerate(batch) for s in range(1, lengths[i])]
        surp = {}
        for c in range(0, len(pos), 1024):
            rr = torch.tensor([p[0] for p in pos[c:c + 1024]], device=M['dev'])
            ss = torch.tensor([p[1] for p in pos[c:c + 1024]], device=M['dev'])
            lg = M['head'](hs[rr, ss - 1]).float()
            if M['softcap']:
                lg = torch.tanh(lg / M['softcap']) * M['softcap']
            lp = torch.log_softmax(lg, dim=-1)
            v = (-lp[torch.arange(len(rr), device=M['dev']), ids[rr, ss]] / math.log(2)).cpu().numpy()
            for (r, s), x in zip(pos[c:c + 1024], v):
                surp[(r, s)] = float(x)
        for r, i in enumerate(batch):
            for w, subs in enumerate(encs[i]['w2s']):
                if subs and subs[0] > 1:
                    out[i][w] = sum(surp[(r, s)] for s in subs)
    return out

def gap_table(df):
    rows = []
    for (uid, cond), g in df.groupby(['uid', 'cond']):
        a, b = g[g.since == 0], g[(g.since == -1) | (g.since >= 3)]
        if len(a) and len(b):
            rows.append(dict(uid=uid, cond=cond, file=g.file.iloc[0], gap=a.surprisal.mean() - b.surprisal.mean(), gap_resid=a.resid.mean() - b.resid.mean()))
    return pd.DataFrame(rows)

def paired_diff(gt, c_nat, c_ctl, col):
    p = gt.pivot_table(index=['uid', 'file'], columns='cond', values=col).dropna(subset=[c_nat, c_ctl]).reset_index()
    return (p[c_ctl] - p[c_nat]).values, p.file.values

# %% [E4: main]
if STUB:
    N_MONO_PER_LANG = 60
status, fail = 'done', ''
try:
    import transformers
    pack = ensure_pack()
    for tag in TAGS:
        t_tag = time.time()
        sfx = '_stub' if STUB else ''
        out_dir = f'{ROOT}/results/E4_relocation/{OUT_TAG}/{tag}{sfx}'
        e1_dir = f'{ROOT}/results/E1_core/{E1_TAG}/{tag}{sfx}'
        os.makedirs(out_dir, exist_ok=True)
        M = load_model(tag, STUB)
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
        torch.backends.cuda.matmul.allow_tf32 = bool(TF32)
        lines = [f'E4 relocation-control report for {tag} ({M["spec"]["name"]}, {M["spec"]["variant"]}), analysis owner: {M["spec"]["owner"]}',
                 f'stub={STUB}  n_mono_per_lang={N_MONO_PER_LANG}  seed={SEED}  E1 tag {E1_TAG}  gpu={gpu}  tf32={bool(TF32)}  code={E4_CODE}',
                 'Metric, per item: surprisal at switched-into words minus surprisal at non-switch words (before any switch, or 3+',
                 'after one), reordered minus natural, in bits. CODE-SWITCHED rows come from E1 (same model). MONOLINGUAL rows apply',
                 'the same reordering to monolingual utterances cut into pseudo-blocks with block sizes copied from code-switched',
                 'utterances of the same corpus. Baseline for each row: 0. DIFFERENCE = code-switched minus monolingual: what',
                 'moving a real switch costs beyond what breaking word order costs. "length-adjusted" uses the residual of surprisal',
                 'after a regression on subword and character counts fitted on all rows of the corpus. Intervals: 95%, by conversation.']
        for sl in SLICES:
            la, lb = PAIRS[sl]
            prefix = 'lince' if sl == 'lince' else f'bangor_{sl}'
            path = f'{out_dir}/pseudo_{sl}.parquet'
            try:
                if not os.path.exists(path):
                    cs_all = read_jsonl(f'{pack}/{prefix}_cs.jsonl')
                    templates = [s for s in (cs_block_sizes(it, la, lb) for it in cs_all if (it.get('controls') or {}).get('constrained_block_permute')) if len(s) >= 3]
                    mono_all = [m for m in read_jsonl(f'{pack}/{prefix}_mono.jsonl') if m['class'].replace('mono_', '') in (la, lb)]
                    rng = random.Random(SEED)
                    rng.shuffle(mono_all)
                    metas, toklists, lidlists = [], [], []
                    count = collections.Counter()
                    for it in mono_all:
                        l = it['class'].replace('mono_', '')
                        if count[l] >= N_MONO_PER_LANG:
                            continue
                        n = body_and_tail(it['tokens'], it['langids'])
                        fits = [t for t in templates if sum(t) <= 2 * n and len(t) <= n]
                        if n < 4 or not fits:
                            continue
                        pi = pseudo_item(it, rng.choice(fits), rng)
                        if pi is None:
                            continue
                        count[l] += 1
                        for cond, (tk, ld) in (('natural', pi[0]), ('pseudo_permute', pi[1])):
                            metas.append(dict(uid=it['uid'], file=str(it.get('file', '')), lang=l, cond=cond)); toklists.append(tk); lidlists.append(ld)
                    encs = encode_items(M['tok'], toklists, M['bos'], [[l not in ('PUNCT', 'SYMBOL') for l in ld] for ld in lidlists])
                    surps = word_surprisals(M, encs)
                    recs = []
                    for mt, tk, ld, enc, sp in zip(metas, toklists, lidlists, encs, surps):
                        is_sw, since, _, _ = switch_feats(ld, 'P', 'Q')
                        for w in range(len(tk)):
                            if ld[w] in ('P', 'Q') and sp[w] is not None:
                                recs.append(dict(mt, slice=sl, wi=w, word=tk[w].lower(), is_sw=is_sw[w], since=since[w], surprisal=sp[w],
                                                 n_sub=len(enc['w2s'][w]), n_chars=len(tk[w])))
                    pd.DataFrame(recs).to_parquet(path + '.tmp'); os.replace(path + '.tmp', path)
                    log(sl, 'pseudo items', dict(count), f'{time.time() - t_tag:.0f}s')
                mono = pd.read_parquet(path)
                fs = sorted(glob.glob(f'{e1_dir}/words_{sl}_cs_natural_f*_*.parquet') + glob.glob(f'{e1_dir}/words_{sl}_cs_constrained_block_permute_f*_*.parquet'))
                cols = ['uid', 'file', 'cond', 'wi', 'since', 'surprisal', 'n_sub', 'n_chars', 'first']
                cs = pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True) if fs else pd.DataFrame(columns=cols)
                cs = cs[(cs['first'] == 0) & np.isfinite(cs.surprisal.astype(float))]
                both = pd.concat([mono.assign(src='mono'), cs.assign(src='cs')], ignore_index=True)
                X = np.column_stack([np.ones(len(both)), both.n_sub.values.astype(float), both.n_chars.values.astype(float)])
                beta = ols(X, both.surprisal.values.astype(float))[0]
                both['resid'] = both.surprisal.values.astype(float) - X @ beta
                lines.append(f'\n=== {sl} ({la}-{lb}) ===   bits per extra subword in this corpus: {beta[1]:+.2f}')
                gm, gc = gap_table(both[both.src == 'mono']), gap_table(both[both.src == 'cs'])
                for col, name in (('gap', 'raw'), ('gap_resid', 'length-adjusted')):
                    dm, fm = paired_diff(gm, 'natural', 'pseudo_permute', col)
                    tm_ = cluster_boot(dm, fm, n=500)
                    txt = f'  {name:15s} MONOLINGUAL permuted minus natural {tm_[0]:+.2f} [{tm_[1]:+.2f}, {tm_[2]:+.2f}] (items {len(dm)})'
                    if len(gc):
                        dc, fc = paired_diff(gc, 'natural', 'constrained_block_permute', col)
                        tc_ = cluster_boot(dc, fc, n=500)
                        dd = cluster_boot_diff(dc, fc, dm, fm, n=500)
                        txt += f'   CODE-SWITCHED relocated minus natural {tc_[0]:+.2f} [{tc_[1]:+.2f}, {tc_[2]:+.2f}] (items {len(dc)})   DIFFERENCE {dd[0]:+.2f} [{dd[1]:+.2f}, {dd[2]:+.2f}]'
                    else:
                        txt += '   (no E1 code-switched rows found for this model)'
                    lines.append(txt)
                nat = gm[gm.cond == 'natural']
                lines.append(f'  check: in NATURAL monolingual text the pseudo switched-into words differ from other words by {nat.gap.mean():+.2f} bits raw, '
                             f'{nat.gap_resid.mean():+.2f} length-adjusted (no switch there, so this should be near 0)')
            except Exception as e:
                lines.append(f'\n=== {sl} === FAILED: {e!r}')
                status, fail = 'failed', f'slice {sl} failed'
                traceback.print_exc()
        lines.append(f'\ntotal seconds: {time.time() - t_tag:.0f}')
        open(f'{out_dir}/report_E4_{tag}.txt', 'w').write('\n'.join(lines) + '\n')
        print('\n'.join(lines))
        run = {'experiment': 'E4_relocation', 'code': E4_CODE, 'tag': tag, 'model': M['spec'], 'stub': STUB, 'n_mono_per_lang': N_MONO_PER_LANG, 'slices': SLICES, 'seed': SEED,
               'e1_tag': E1_TAG, 'out_tag': OUT_TAG, 'tf32': bool(TF32), 'owner': M['spec']['owner'], 'gpu': gpu, 'runtime_s': round(time.time() - t_tag),
               'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'torch': torch.__version__, 'transformers': transformers.__version__}
        json.dump(run, open(f'{out_dir}/run.json', 'w'), indent=1, default=str)
        open(f'{out_dir}/NOTES.md', 'w').write('\n'.join([
            f'# E4 relocation-control outputs for {tag}', '', f'Folder: results/E4_relocation/{OUT_TAG}/{tag}', '',
            f'- `report_E4_{tag}.txt`: reordered minus natural for code-switched and for monolingual pseudo-blocks, and their difference',
            '- `pseudo_<slice>.parquet`: one row per word of the monolingual natural and pseudo-permuted utterances', '- `run.json`: settings', '',
            'Bundle globs: `pseudo_*.parquet`, `run.json`, `report_*.txt`']) + '\n')
        del M
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
except Exception as e:
    status, fail = 'failed', repr(e)[:200]
    traceback.print_exc()
print('RUNNER_STATUS:', status, fail)
if status != 'done':
    raise RuntimeError('E4 failed: ' + fail)
