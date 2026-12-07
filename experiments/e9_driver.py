# %% [E9: analysis]
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pyarrow.parquet as pq

E9_CODE = 'e9-v4'
ORDER = ['gemma2b', 'gemma2b_it', 'gemma2b_rand', 'qwen15b', 'qwen15b_it', 'qwen15b_rand']
SHORT = {'gemma2b': 'Gemma base', 'gemma2b_it': 'Gemma instruct', 'gemma2b_rand': 'Gemma random init',
         'qwen15b': 'Qwen base', 'qwen15b_it': 'Qwen instruct', 'qwen15b_rand': 'Qwen random init'}
COLOR = {'gemma2b': '#0072B2', 'gemma2b_it': '#56B4E9', 'gemma2b_rand': '#999999',
         'qwen15b': '#D55E00', 'qwen15b_it': '#E69F00', 'qwen15b_rand': '#555555'}
WCOLS = ['uid', 'file', 'wi', 'lang', 'pos', 'is_sw', 'since', 'run_len', 'first', 'fit_count', 'n_chars', 'n_sub', 'surprisal', 'fold', 'ctx_n', 'tonext']
POS_EDGES = [0, 1, 2, 3, 4, 6, 9]
PP_TABLE5 = {'Qwen2.5-3B-Instruct': {'id-en': 5.86, 'jv-id-en': 19.00, 'su-id-en': 87.10, 'ha-en': 43.93, 'ar-dz-fr': 22.22},
             'Qwen2.5-7B-Instruct': {'id-en': 4.64, 'jv-id-en': 24.65, 'su-id-en': 90.90, 'ha-en': 32.83, 'ar-dz-fr': 40.40},
             'Gemma2-9B-Instruct':  {'id-en': 11.92, 'jv-id-en': 43.63, 'su-id-en': 91.31, 'ha-en': 82.83, 'ar-dz-fr': 52.52},
             'Gemma3-4B-Instruct':  {'id-en': 23.43, 'jv-id-en': 36.76, 'su-id-en': 89.50, 'ha-en': 71.21, 'ar-dz-fr': 36.36}}

SUF = '_stub' if STUB else ''
def mdir(exp, out_tag, tag):
    return f'{ROOT}/results/{exp}/{out_tag}/{tag}{SUF}'

def words(tag, sl, stage, cond='natural'):
    fs = sorted(glob.glob(f"{mdir('E1_core', E1_TAG, tag)}/words_{sl}_{stage}_{cond}_f*_*.parquet"))
    if not fs:
        return None
    have = set(pq.read_schema(fs[0]).names)
    df = pd.concat([pd.read_parquet(f, columns=[c for c in WCOLS if c in have]) for f in fs], ignore_index=True)
    return df[df['first'] == 0].reset_index(drop=True)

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

def cost_by_distance(mono, nat, lb):
    both = pd.concat([mono.assign(_cs=0), nat.assign(_cs=1)], ignore_index=True)
    y = both.surprisal.values.astype(float)
    ok = np.isfinite(y)
    pb = np.searchsorted(POS_EDGES, both.wi.values, side='left')
    base = [np.ones(len(both)), (both.lang == lb).values.astype(float)] + [(pb == j).astype(float) for j in range(2, 8)] + \
           [both.n_chars.values.astype(float), both.n_sub.values.astype(float), np.log1p(both.fit_count.values.astype(float)),
            (both.fit_count.values == 0).astype(float), both.fold.values.astype(float), both._cs.values.astype(float)]
    cs, s = both._cs.values == 1, both.since.values
    terms = [cs & (s == 0), cs & (s == 1), cs & (s == 2), cs & (s >= 3)]
    X = np.column_stack(base + [t.astype(float) for t in terms])
    beta, lo, hi, nk = boot_coefs(X[ok], y[ok], both.file.values[ok])
    nb = len(base)
    return [(float(beta[nb + j]), float(lo[nb + j]), float(hi[nb + j]), int(terms[j][ok].sum())) for j in range(4)], nk

def cost_robust(mono, nat, lb):
    both = pd.concat([mono.assign(_cs=0), nat.assign(_cs=1)], ignore_index=True)
    y = both.surprisal.values.astype(float)
    ok = np.isfinite(y)
    pb = np.searchsorted(POS_EDGES, both.wi.values, side='left')
    base = [np.ones(len(both)), (both.lang == lb).values.astype(float)] + [(pb == j).astype(float) for j in range(2, 8)] + \
           [both.n_chars.values.astype(float), both.n_sub.values.astype(float), np.log1p(both.fit_count.values.astype(float)),
            (both.fit_count.values == 0).astype(float), both.fold.values.astype(float), both._cs.values.astype(float)]
    cs, s = both._cs.values == 1, both.since.values
    after = [cs & (s == 0), cs & (s == 1), cs & (s == 2), cs & (s >= 3)]
    nb, out = len(base), {}
    if 'tonext' in both.columns:
        one = cs & (s == -1) & (both.tonext.values == 1)
        X = np.column_stack(base + [t.astype(float) for t in after + [one]])
        beta, lo, hi, _ = boot_coefs(X[ok], y[ok], both.file.values[ok], n=200)
        out['before_any'] = (float(beta[nb - 1]), float(lo[nb - 1]), float(hi[nb - 1]), int((cs & (s == -1) & ~one)[ok].sum()))
        out['one_before'] = (float(beta[nb + 4]), float(lo[nb + 4]), float(hi[nb + 4]), int(one[ok].sum()))
    isn = both.pos.isin(['N', 'NAME']).values.astype(float)
    fn_ = both.pos.isin(['DET', 'CONJ', 'PREP', 'PRON']).values.astype(float)
    if isn.sum() > 20:
        X = np.column_stack(base + [isn, fn_] + [t.astype(float) for t in after])
        beta, lo, hi, _ = boot_coefs(X[ok], y[ok], both.file.values[ok], n=200)
        out['switch_with_pos'] = (float(beta[nb + 2]), float(lo[nb + 2]), float(hi[nb + 2]), int(after[0][ok].sum()))
    return out

def item_gap(df):
    v = df.assign(_s=(df.since == 0), _n=((df.since == -1) | (df.since >= 3)))
    a = v[v._s].groupby('uid').surprisal.mean()
    b = v[v._n].groupby('uid').surprisal.mean()
    g = pd.concat([a.rename('sw'), b.rename('ns')], axis=1).dropna()
    g['gap'] = g.sw - g.ns
    return g.join(v.groupby('uid').file.first())

status, fail = 'done', ''
try:
    out_dir = f'{ROOT}/results/E9_analysis/{OUT_TAG}' + SUF
    os.makedirs(out_dir, exist_ok=True)
    lines, skipped = [], []
    def P(s=''):
        print(s); lines.append(s)
    def save(rows, name):
        df = pd.DataFrame(rows)
        df.to_csv(f'{out_dir}/{name}.csv', index=False)
        return df
    def owner(tag):
        return MODELS[tag]['owner']
    P(f'REPORT E9 cross-model analysis | code {E9_CODE} | E1 {E1_TAG} | E3 {E3_TAG} | E2 {E2_TAGS} | {datetime.datetime.now(datetime.timezone.utc).isoformat()}')
    P('Intervals are 95% bootstrap intervals over conversations (dialogues for E2). bits = bits of surprisal per word.')
    tags = [t for t in ORDER if t in TAGS]
    e1_tags = [t for t in tags if os.path.exists(f"{mdir('E1_core', E1_TAG, t)}/run.json")]
    skipped += [f'E1 {t}' for t in tags if t not in e1_tags]
    e1_run = {t: json.load(open(f"{mdir('E1_core', E1_TAG, t)}/run.json")) for t in e1_tags}

    P('\nA. SWITCH COST (E1). Extra surprisal in bits against held-out monolingual speech of the same language and position,')
    P('   with word length and frequency controlled. Baseline: 0 = a switched-into word costs what any word costs.')
    P('   The random-init row of each family is the second baseline: what an untrained network gives on the same words.')
    rows_a = []
    for sl in SLICES:
        la, lb = PAIRS[sl]
        P(f'  {sl} ({la}-{lb})')
        for t in e1_tags:
            mono, nat = words(t, sl, 'mono'), words(t, sl, 'cs')
            if mono is None or nat is None:
                skipped.append(f'E1 {t} {sl}'); continue
            est, nk = cost_by_distance(mono, nat, lb)
            for j, name in enumerate(['switched-into word', '1 after', '2 after', '3+ after']):
                rows_a.append(dict(corpus=sl, model=t, owner=owner(t), family=MODELS[t]['family'], variant=MODELS[t]['variant'], distance=name,
                                   cost_bits=est[j][0], lo=est[j][1], hi=est[j][2], rows=est[j][3], conversations=nk))
            P(f'    {SHORT[t]:18s} owner {owner(t):6s} switched-into {est[0][0]:+6.2f} [{est[0][1]:+.2f}, {est[0][2]:+.2f}]   1 after {est[1][0]:+.2f}   '
              f'2 after {est[2][0]:+.2f}   3+ after {est[3][0]:+.2f}   rows {est[0][3]}, conversations {nk}')
    ta = save(rows_a, 'table_A_switch_cost')
    P('   Robustness (separate regressions, so the table above stays as in the E1 reports). "before any switch" = words of a')
    P('   code-switched utterance before its first switch, against monolingual; "1 before" = the extra cost of the word right')
    P('   before the first switch on top of that; "with part of speech" = the switched-into cost once noun and function-word')
    P('   dummies are in the regression. Baseline: 0.')
    rows_a2, rows_0 = [], []
    for sl in SLICES:
        la, lb = PAIRS[sl]
        for t in e1_tags:
            mono, nat = words(t, sl, 'mono'), words(t, sl, 'cs')
            if mono is None or nat is None:
                continue
            r = cost_robust(mono, nat, lb)
            row = dict(corpus=sl, model=t, owner=owner(t))
            txt = f'    {sl:10s} {SHORT[t]:18s}'
            for k, name in (('before_any', 'before any switch'), ('one_before', '1 before'), ('switch_with_pos', 'switched-into, with part of speech')):
                if k in r:
                    row.update({k: r[k][0], k + '_lo': r[k][1], k + '_hi': r[k][2], k + '_rows': r[k][3]})
                    txt += f'   {name} {r[k][0]:+.2f} [{r[k][1]:+.2f}, {r[k][2]:+.2f}]'
            rows_a2.append(row); P(txt)
            if MODELS[t]['variant'] == 'base':
                sw = nat[nat.since == 0]
                rows_0.append(dict(corpus=sl, pair=f'{la}-{lb}', tokenizer=MODELS[t]['family'], cs_utterances=nat.uid.nunique(), conversations=nat.file.nunique(),
                                   cs_words=len(nat), switched_into=len(sw), into_a=int((sw.lang == la).sum()), into_b=int((sw.lang == lb).sum()),
                                   one_word_insertions=float((sw.run_len == 1).mean()), mono_utterances=mono.uid.nunique(), mono_words=len(mono),
                                   subwords_per_word_cs=float(nat.n_sub.mean()), subwords_per_word_mono=float(mono.n_sub.mean()),
                                   subwords_per_switched_into=float(sw.n_sub.mean())))
    save(rows_a2, 'table_A_robustness')
    P('   DATA (code-switched evaluation items; subwords per word depend on the tokenizer):')
    for r in rows_0:
        P(f"    {r['corpus']:10s} {r['tokenizer']:6s} utterances {r['cs_utterances']}, conversations {r['conversations']}, switched-into words {r['switched_into']} "
          f"(into {r['pair'].split('-')[0]} {r['into_a']}, into {r['pair'].split('-')[1]} {r['into_b']}), one-word insertions {r['one_word_insertions']:.2f}, "
          f"subwords per word {r['subwords_per_word_cs']:.2f} (switched-into {r['subwords_per_switched_into']:.2f}, monolingual {r['subwords_per_word_mono']:.2f}), "
          f"monolingual utterances {r['mono_utterances']}")
    save(rows_0, 'table_0_data')
    if len(ta):
        sw = ta[ta.distance == 'switched-into word']
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        ms = [t for t in ORDER if t in set(sw.model)]
        for i, t in enumerate(ms):
            d = sw[sw.model == t].set_index('corpus').reindex(SLICES)
            x = np.arange(len(SLICES)) + (i - (len(ms) - 1) / 2) * 0.13
            ax.bar(x, d.cost_bits, 0.12, color=COLOR[t], label=SHORT[t], yerr=[d.cost_bits - d.lo, d.hi - d.cost_bits], error_kw=dict(lw=0.8, capsize=1.5))
        ax.axhline(0, color='black', lw=0.8)
        ax.set_xticks(np.arange(len(SLICES))); ax.set_xticklabels([f'{s}\n({PAIRS[s][0]}-{PAIRS[s][1]})' for s in SLICES])
        ax.set_ylabel('Switch cost (bits)'); ax.set_title('Extra surprisal at the switched-into word', fontsize=10)
        ax.legend(fontsize=7, ncol=2, frameon=False)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        fig.tight_layout(); fig.savefig(f'{out_dir}/fig_A_switch_cost.png', dpi=220); plt.close(fig)
        fig, axes = plt.subplots(1, len(SLICES), figsize=(7.2, 2.4), sharey=True)
        for ax, sl in zip(np.atleast_1d(axes), SLICES):
            for t in ms:
                d = ta[(ta.corpus == sl) & (ta.model == t)]
                if len(d):
                    ax.errorbar(range(4), d.cost_bits, yerr=[d.cost_bits - d.lo, d.hi - d.cost_bits], color=COLOR[t], marker='o', ms=3, lw=1, capsize=1.5, label=SHORT[t])
            ax.axhline(0, color='black', lw=0.8); ax.set_title(sl, fontsize=9)
            ax.set_xticks(range(4)); ax.set_xticklabels(['0', '1', '2', '3+']); ax.set_xlabel('Words after the switch', fontsize=8)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
        np.atleast_1d(axes)[0].set_ylabel('Switch cost (bits)'); np.atleast_1d(axes)[-1].legend(fontsize=6, frameon=False)
        fig.tight_layout(); fig.savefig(f'{out_dir}/fig_A_cost_by_distance.png', dpi=220); plt.close(fig)

    P('\nB. SAME ITEMS, NATURAL AGAINST CONTROLS (E1). Per item: surprisal of its switched-into words minus surprisal of its')
    P('   non-switch words (before any switch, or 3+ after one). Only items that exist in both conditions; the row is the')
    P('   paired difference control minus natural. Baseline: 0 = the switch costs the same wherever it falls.')
    rows_b, item_diff = [], {}
    for sl in SLICES:
        for t in e1_tags:
            nat = words(t, sl, 'cs')
            if nat is None:
                continue
            gn = item_gap(nat)
            for cond in ('constrained_block_permute', 'within_block_shuffle', 'token_shuffle'):
                c = words(t, sl, 'cs', cond)
                if c is None or not len(c):
                    continue
                j = gn.join(item_gap(c)[['gap']].rename(columns={'gap': 'gap_c'}), how='inner')
                if len(j) < 20:
                    continue
                d = cluster_boot((j.gap_c - j.gap).values, j.file.values)
                item_diff[(sl, cond, t)] = j.assign(d=j.gap_c - j.gap)[['d', 'file']]
                rows_b.append(dict(corpus=sl, model=t, owner=owner(t), control=cond, items=len(j), natural_gap=j.gap.mean(), control_gap=j.gap_c.mean(),
                                   diff=d[0], lo=d[1], hi=d[2]))
                P(f'    {sl:10s} {SHORT[t]:18s} {cond:26s} natural {j.gap.mean():+6.2f}   control {j.gap_c.mean():+6.2f}   control minus natural {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]   items {len(j)}')
    save(rows_b, 'table_B_relocated')
    P('   The gap above is not controlled for word length, and the random-init rows are not 0: in a control the words that')
    P('   end up at the switch are a different mix of short and long words. So the same paired difference is taken again')
    P('   MINUS the random-init model of the same family on the same items (an untrained network only sees length and')
    P('   tokenisation). Baseline: 0 = a relocated switch costs the trained model no more than word length explains.')
    rows_b2 = []
    for (sl, cond, t), dt in item_diff.items():
        rnd = next((r for r in e1_tags if MODELS[r]['family'] == MODELS[t]['family'] and MODELS[r]['variant'] not in ('base', 'instruct')), None)
        if rnd is None or rnd == t or (sl, cond, rnd) not in item_diff:
            continue
        j = dt.join(item_diff[(sl, cond, rnd)][['d']].rename(columns={'d': 'd_rand'}), how='inner')
        if len(j) < 20:
            continue
        d = cluster_boot((j.d - j.d_rand).values, j.file.values)
        rows_b2.append(dict(corpus=sl, model=t, owner=owner(t), control=cond, items=len(j), trained=j.d.mean(), random_init=j.d_rand.mean(), diff=d[0], lo=d[1], hi=d[2]))
        P(f'    {sl:10s} {SHORT[t]:18s} {cond:26s} trained {j.d.mean():+6.2f}   random init {j.d_rand.mean():+6.2f}   trained minus random init {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]   items {len(j)}')
    save(rows_b2, 'table_B_relocated_vs_random')
    P('   Subtracting the random-init model over-corrects when a trained model pays less per extra subword than an untrained')
    P('   one, so the two tables above bracket the answer. The direct version: one regression per corpus, model and control')
    P('   over the words of both conditions (items present in both; switched-into words and non-switch words only), surprisal')
    P('   on condition, length in subwords and characters, position bin, word language, "is a switched-into word", and the')
    P('   interaction. The row is the interaction: extra cost of a switched-into word in the control. Baseline: 0.')
    rows_b3 = []
    for sl in SLICES:
        la, lb = PAIRS[sl]
        for t in e1_tags:
            nat = words(t, sl, 'cs')
            if nat is None:
                continue
            for cond in ('constrained_block_permute', 'within_block_shuffle', 'token_shuffle'):
                c = words(t, sl, 'cs', cond)
                if c is None or not len(c):
                    continue
                both = pd.concat([nat[nat.uid.isin(set(c.uid))].assign(_c=0), c[c.uid.isin(set(nat.uid))].assign(_c=1)], ignore_index=True)
                both = both[((both.since == 0) | (both.since == -1) | (both.since >= 3)) & np.isfinite(both.surprisal.values.astype(float))].reset_index(drop=True)
                sw_, cc = (both.since == 0).values.astype(float), both._c.values.astype(float)
                if len(both) < 200 or (sw_ * cc).sum() < 20:
                    continue
                pb = np.searchsorted(POS_EDGES, both.wi.values, side='left')
                X = np.column_stack([np.ones(len(both)), cc, both.n_sub.values.astype(float), both.n_chars.values.astype(float), (both.lang == lb).values.astype(float)]
                                    + [(pb == j).astype(float) for j in range(2, 8)] + [sw_, sw_ * cc])
                beta, lo, hi, nk = boot_coefs(X, both.surprisal.values.astype(float), both.file.values, n=200)
                rows_b3.append(dict(corpus=sl, model=t, owner=owner(t), control=cond, items=both.uid.nunique(), switch_cost_natural=beta[-2], extra_in_control=beta[-1],
                                    lo=lo[-1], hi=hi[-1], bits_per_subword=beta[2], conversations=nk))
                P(f'    {sl:10s} {SHORT[t]:18s} {cond:26s} switched-into word, natural {beta[-2]:+6.2f}   extra in the control {beta[-1]:+.2f} [{lo[-1]:+.2f}, {hi[-1]:+.2f}]   '
                  f'bits per subword {beta[2]:+.2f}   items {both.uid.nunique()}')
    save(rows_b3, 'table_B_relocated_regression')

    P('\nC. BASE AGAINST INSTRUCT ON IDENTICAL WORDS (E1). Same utterances, same words; instruct minus base surprisal in bits.')
    P('   "extra at switch" = the change at switched-into words minus the change at all other words. Baseline: 0.')
    rows_c = []
    for fam in ('gemma', 'qwen'):
        b = next((t for t in e1_tags if MODELS[t]['family'] == fam and MODELS[t]['variant'] == 'base'), None)
        i = next((t for t in e1_tags if MODELS[t]['family'] == fam and MODELS[t]['variant'] == 'instruct'), None)
        if not b or not i:
            skipped.append(f'base vs instruct {fam}'); continue
        for sl in SLICES:
            wb, wi_ = words(b, sl, 'cs'), words(i, sl, 'cs')
            if wb is None or wi_ is None:
                continue
            j = wb.merge(wi_[['uid', 'wi', 'surprisal']], on=['uid', 'wi'], suffixes=('', '_it')).dropna(subset=['surprisal', 'surprisal_it']).reset_index(drop=True)
            dv, s0 = (j.surprisal_it - j.surprisal).values, (j.since == 0).values
            at = cluster_boot(dv[s0], j.file.values[s0]); ot = cluster_boot(dv[~s0], j.file.values[~s0])
            ex = boot_stat(lambda r: dv[r][s0[r]].mean() - dv[r][~s0[r]].mean(), j.file.values)
            rows_c.append(dict(corpus=sl, family=fam, owner=owner(b), words=len(j), at_switch=at[0], other_words=ot[0], extra_at_switch=ex[0], lo=ex[1], hi=ex[2]))
            P(f'    {sl:10s} {fam:6s} owner {owner(b):6s} at switched-into words {at[0]:+.2f} [{at[1]:+.2f}, {at[2]:+.2f}]   other words {ot[0]:+.2f} [{ot[1]:+.2f}, {ot[2]:+.2f}]   '
              f'extra at switch {ex[0]:+.2f} [{ex[1]:+.2f}, {ex[2]:+.2f}]   words {len(j)}')
    save(rows_c, 'table_C_base_vs_instruct')

    P('\nD. CONVERSATION CONTEXT (E1). The same word with k earlier turns of its own conversation in front, against k = 0.')
    P('   benefit = surprisal at k = 0 minus surprisal at k, bits. "extra at switch" = benefit at switched-into words minus')
    P('   benefit at other words of the same utterances. Baseline: 0 = context helps a switched-into word like any other word.')
    rows_d = []
    for sl in SLICES:
        for t in e1_tags:
            c0 = words(t, sl, 'ctx_cs', 'k0')
            if c0 is None:
                continue
            ks = sorted({int(os.path.basename(f).split('_k')[1].split('_')[0]) for f in glob.glob(f"{mdir('E1_core', E1_TAG, t)}/words_{sl}_ctx_cs_k*_f*_*.parquet")})
            for k in [k for k in ks if k > 0]:
                c = words(t, sl, 'ctx_cs', f'k{k}')
                if c is None:
                    continue
                j = c[(c.ctx_n == k) & (c.wi > 0)].merge(c0[['uid', 'wi', 'surprisal']], on=['uid', 'wi'], suffixes=('', '_k0')).dropna(subset=['surprisal', 'surprisal_k0']).reset_index(drop=True)
                if len(j) < 50 or (j.is_sw == 1).sum() < 20:
                    continue
                bv, s0 = (j.surprisal_k0 - j.surprisal).values, (j.is_sw == 1).values
                ex = boot_stat(lambda r: bv[r][s0[r]].mean() - bv[r][~s0[r]].mean(), j.file.values)
                rows_d.append(dict(corpus=sl, model=t, owner=owner(t), k=k, items=j.uid.nunique(), surprisal_switch_k0=j.surprisal_k0.values[s0].mean(),
                                   surprisal_switch_k=j.surprisal.values[s0].mean(), benefit_switch=bv[s0].mean(), benefit_other=bv[~s0].mean(),
                                   extra_at_switch=ex[0], lo=ex[1], hi=ex[2]))
                P(f'    {sl:10s} {SHORT[t]:18s} k={k:2d}  switched-into word {j.surprisal_k0.values[s0].mean():5.2f} -> {j.surprisal.values[s0].mean():5.2f} bits   '
                  f'benefit {bv[s0].mean():+.2f} (other words {bv[~s0].mean():+.2f})   extra at switch {ex[0]:+.2f} [{ex[1]:+.2f}, {ex[2]:+.2f}]   items {j.uid.nunique()}')
    td = save(rows_d, 'table_D_context')
    if len(td):
        sls = [s for s in SLICES if s in set(td.corpus)]
        fig, axes = plt.subplots(1, len(sls), figsize=(1.8 * len(sls) + 0.6, 2.4), sharey=True)
        for ax, sl in zip(np.atleast_1d(axes), sls):
            for t in [t for t in ORDER if t in set(td.model)]:
                d = td[(td.corpus == sl) & (td.model == t)].sort_values('k')
                if len(d):
                    ax.errorbar(range(len(d)), d.extra_at_switch, yerr=[d.extra_at_switch - d.lo, d.hi - d.extra_at_switch], color=COLOR[t], marker='o', ms=3, lw=1, capsize=1.5, label=SHORT[t])
                    ax.set_xticks(range(len(d))); ax.set_xticklabels(d.k.astype(str))
            ax.axhline(0, color='black', lw=0.8); ax.set_title(sl, fontsize=9); ax.set_xlabel('Earlier turns shown', fontsize=8)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
        np.atleast_1d(axes)[0].set_ylabel('Extra benefit at the\nswitched-into word (bits)', fontsize=8); np.atleast_1d(axes)[-1].legend(fontsize=6, frameon=False)
        fig.tight_layout(); fig.savefig(f'{out_dir}/fig_D_context.png', dpi=220); plt.close(fig)

    P('\nE. INTERVENTION (E3). The context\'s coordinate along the language direction is flipped at one layer before the switch;')
    P('   the number is the change in surprisal of the switched-into word, bits (negative = the switch got cheaper). The layer')
    P('   is chosen on the other fold. Baselines in the same row: the arbitrary-label (null) direction, and the random-init model.')
    P('   "share" = minus the change divided by the E1 switch cost of table A (a ratio of two effects on overlapping items,')
    P('   not a mediation estimate). "earlier tokens" moves every context token except the one right before the target, so')
    P('   its effect can only reach the target through attention.')
    rows_e, dose_rows = [], []
    costA = {(r.corpus, r.model): r.cost_bits for r in ta[ta.distance == 'switched-into word'].itertuples()} if len(ta) else {}
    for sl in SLICES:
        for t in tags:
            path = f"{mdir('E3_intervene', E3_TAG, t)}/steer_{sl}.parquet"
            if not os.path.exists(path):
                skipped.append(f'E3 {t} {sl}'); continue
            s = pd.read_parquet(path)
            s = s[s.kind == 'cs'].assign(delta=lambda d: d.steered - d.clean)
            okl = set((e1_run.get(t, {}).get('slices_report', {}).get(sl, {}) or {}).get('probe_ok_layers', []) or [])
            layers = sorted(s.layer.unique())
            cand = [l for l in layers if l < max(layers) and (not okl or l in okl)] or [l for l in layers if l < max(layers)] or layers
            def held(scope, dose='flip', direction='real', by='all'):
                parts = []
                for f in sorted(s.fold.unique()):
                    o = s[(s.fold != f) & (s.direction == 'real') & (s.dose == 'flip') & (s.scope == by)]
                    if not len(o):
                        o = s[(s.direction == 'real') & (s.dose == 'flip') & (s.scope == by)]
                    ly = min(cand, key=lambda l: o[o.layer == l].delta.mean())
                    parts.append(s[(s.fold == f) & (s.layer == ly) & (s.direction == direction) & (s.dose == dose) & (s.scope == scope)])
                return pd.concat(parts, ignore_index=True)
            a, n0, e = held('all'), held('all', direction='null'), held('earlier', by='earlier')
            ta_, tn, te = (cluster_boot(x.delta.values, x.file.values, n=500) for x in (a, n0, e))
            c = costA.get((sl, t), float('nan'))
            pick = [int(l) for l in sorted(a.layer.unique())]
            rows_e.append(dict(corpus=sl, model=t, owner=owner(t), layers_picked=str(pick), targets=a.uid.nunique(), flip_all=ta_[0], lo=ta_[1], hi=ta_[2], null_all=tn[0],
                               flip_earlier=te[0], lo_earlier=te[1], hi_earlier=te[2], e1_cost=c,
                               share_all=-ta_[0] / c if c > 0.5 else float('nan'), share_earlier=-te[0] / c if c > 0.5 else float('nan')))
            P(f'    {sl:10s} {SHORT[t]:18s} owner {owner(t):6s} flip all {ta_[0]:+6.2f} [{ta_[1]:+.2f}, {ta_[2]:+.2f}]   null direction {tn[0]:+.2f}   '
              f'earlier tokens only {te[0]:+.2f} [{te[1]:+.2f}, {te[2]:+.2f}]   E1 cost {c:+.2f}   share all {(-ta_[0] / c if c > 0.5 else float("nan")):.2f}   '
              f'share earlier {(-te[0] / c if c > 0.5 else float("nan")):.2f}   layers {pick}   targets {a.uid.nunique()}')
            for dose in sorted(s.dose.unique(), key=lambda d: -s[s.dose == d].m.iloc[0]):
                x = held('all', dose=dose)
                if len(x):
                    tt = cluster_boot(x.delta.values, x.file.values, n=300)
                    dose_rows.append(dict(corpus=sl, model=t, owner=owner(t), m=float(x.m.iloc[0]), change=tt[0], lo=tt[1], hi=tt[2]))
    te_ = save(rows_e, 'table_E_intervention'); tdose = save(dose_rows, 'table_E_dose')
    rows_l = []
    for sl in SLICES:
        for t in tags:
            path = f"{mdir('E3_intervene', E3_TAG, t)}/steer_{sl}.parquet"
            if not os.path.exists(path):
                continue
            s = pd.read_parquet(path, columns=['kind', 'file', 'layer', 'direction', 'dose', 'scope', 'clean', 'steered'])
            s = s[(s.kind == 'cs') & (s.dose == 'flip')].assign(delta=lambda d: d.steered - d.clean)
            nl = int(s.layer.max())
            for (ly, sc, dn), g in s.groupby(['layer', 'scope', 'direction']):
                b = cluster_boot(g.delta.values, g.file.values, n=300)
                rows_l.append(dict(corpus=sl, model=t, owner=owner(t), layer=int(ly), depth=round(100 * ly / nl), scope=sc, direction=dn, change=b[0], lo=b[1], hi=b[2], targets=len(g)))
    tl = save(rows_l, 'table_E_layers')
    if len(tl):
        P('   BY LAYER (flip, real direction; no layer selected). all = every context token; earlier = all but the final position; last = final position only.')
        for (sl, t), g in tl[tl.direction == 'real'].groupby(['corpus', 'model'], sort=False):
            for sc in ('all', 'earlier', 'last'):
                d = g[g.scope == sc].sort_values('layer')
                P(f'    {sl:10s} {SHORT[t]:18s} {sc:8s} ' + '  '.join(f'{int(r.depth)}%: {r.change:+.2f}' for r in d.itertuples()))
    if len(tdose):
        sls = [s_ for s_ in SLICES if s_ in set(tdose.corpus)]
        fig, axes = plt.subplots(1, len(sls), figsize=(1.8 * len(sls) + 0.6, 2.4), sharey=True)
        for ax, sl in zip(np.atleast_1d(axes), sls):
            for t in [t for t in ORDER if t in set(tdose.model)]:
                d = tdose[(tdose.corpus == sl) & (tdose.model == t)].sort_values('m')
                if len(d):
                    ax.errorbar(d.m, d.change, yerr=[d.change - d.lo, d.hi - d.change], color=COLOR[t], marker='o', ms=3, lw=1, capsize=1.5, label=SHORT[t])
            ax.axhline(0, color='black', lw=0.8); ax.axvline(1, color='black', lw=0.5, ls=':'); ax.set_title(sl, fontsize=9)
            ax.set_xlabel('Multiplier on the context\'s\nlanguage coordinate', fontsize=8)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
        np.atleast_1d(axes)[0].set_ylabel('Change in surprisal of the\nswitched-into word (bits)', fontsize=8); np.atleast_1d(axes)[-1].legend(fontsize=6, frameon=False)
        fig.tight_layout(); fig.savefig(f'{out_dir}/fig_E_dose.png', dpi=220); plt.close(fig)

    P('\nF. QUESTION ANSWERING OVER CODE-SWITCHED DIALOGUE (E2, PingPong). Accuracy over all five option orders. Baselines in the')
    P('   same row: NO CONTEXT (question and options only; absorbs answer leaks such as option length) and WRONG DIALOGUE.')
    P('   "gain" = full dialogue minus no context, paired by question. Chance is 0.20.')
    rows_f = []
    for et in E2_TAGS:
        for t in tags:
            d = mdir('E2_behaviour', et, t)
            fs = sorted(glob.glob(f'{d}/mcq_*_rot*.parquet'))
            if not fs:
                skipped.append(f'E2 {et} {t}'); continue
            m = pd.concat([pd.read_parquet(f, columns=['uid', 'dialogue_id', 'pair', 'correct', 'cell', 'label_mass']) for f in fs], ignore_index=True)
            for pair in sorted(m.pair.unique()):
                mp = m[m.pair == pair]
                q = {c: g.groupby('uid').agg(c=('correct', 'mean'), d=('dialogue_id', 'first')) for c, g in mp.groupby('cell')}
                row = dict(pair=pair, model=t, owner=owner(t), e2_tag=et, questions=mp.uid.nunique())
                for c in ('k0', 'k8', 'k32', 'kfull', 'wrong_dialogue'):
                    if c in q:
                        b = cluster_boot(q[c].c.values, q[c].d.values, n=500)
                        row.update({c: b[0], c + '_lo': b[1], c + '_hi': b[2]})
                if 'k0' in q and 'kfull' in q:
                    common = q['k0'].index.intersection(q['kfull'].index)
                    g = cluster_boot((q['kfull'].c[common] - q['k0'].c[common]).values, q['kfull'].d[common].values, n=500)
                    row.update(gain=g[0], gain_lo=g[1], gain_hi=g[2])
                row['label_mass_full'] = float(mp[mp.cell == 'kfull'].label_mass.mean()) if 'kfull' in q else float('nan')
                rows_f.append(row)
                P(f"    {pair:9s} {SHORT[t]:18s} owner {owner(t):6s} no context {row.get('k0', float('nan')):.3f}   8 turns {row.get('k8', float('nan')):.3f}   32 turns {row.get('k32', float('nan')):.3f}   "
                  f"full {row.get('kfull', float('nan')):.3f}   wrong dialogue {row.get('wrong_dialogue', float('nan')):.3f}   gain {row.get('gain', float('nan')):+.3f} "
                  f"[{row.get('gain_lo', float('nan')):+.3f}, {row.get('gain_hi', float('nan')):+.3f}]   questions {row['questions']}")
    tf_ = save(rows_f, 'table_F_behaviour')
    P('   Published accuracy on the same benchmark (PingPong paper, Table 5; larger instruct models, no baseline reported):')
    for name, v in PP_TABLE5.items():
        P(f'    {name:22s} ' + '   '.join(f'{k} {x / 100:.3f}' for k, x in v.items()))
    save([dict(model=k, **{p: x / 100 for p, x in v.items()}) for k, v in PP_TABLE5.items()], 'table_F_published')
    if len(tf_) and 'kfull' in tf_ and 'k0' in tf_:
        pairs = [p for p in ['id-en', 'jv-id-en', 'su-id-en', 'ha-en', 'ar-dz-fr', 'hi-en'] if p in set(tf_.pair)]
        ms = [t for t in ORDER if t in set(tf_.model)]
        fig, ax = plt.subplots(figsize=(7.2, 3.2))
        for i, t in enumerate(ms):
            d = tf_[tf_.model == t].drop_duplicates('pair').set_index('pair').reindex(pairs)
            x = np.arange(len(pairs)) + (i - (len(ms) - 1) / 2) * 0.13
            ax.bar(x, d.kfull, 0.12, color=COLOR[t], label=SHORT[t], yerr=[d.kfull - d.kfull_lo, d.kfull_hi - d.kfull], error_kw=dict(lw=0.8, capsize=1.5))
            ax.scatter(x, d.k0, marker='_', s=60, color='black', zorder=3, label='No context (same model)' if i == 0 else None)
        ax.axhline(0.2, color='black', lw=0.8, ls=':'); ax.text(len(pairs) - 0.55, 0.21, 'chance', fontsize=7)
        ax.set_xticks(np.arange(len(pairs))); ax.set_xticklabels(pairs); ax.set_ylabel('Accuracy'); ax.set_ylim(0, 1)
        ax.set_title('PingPong question answering with the full dialogue', fontsize=10); ax.legend(fontsize=7, ncol=2, frameon=False)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        fig.tight_layout(); fig.savefig(f'{out_dir}/fig_F_behaviour.png', dpi=220); plt.close(fig)

    P('\nNOT AVAILABLE YET (skipped): ' + ('; '.join(skipped) if skipped else 'nothing'))
    open(f'{out_dir}/report_E9_all.txt', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    json.dump({'experiment': 'E9_analysis', 'code': E9_CODE, 'out_tag': OUT_TAG, 'e1_tag': E1_TAG, 'e3_tag': E3_TAG, 'e2_tags': E2_TAGS, 'tags': tags, 'skipped': skipped,
               'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}, open(f'{out_dir}/run.json', 'w'), indent=1)
    open(f'{out_dir}/NOTES.md', 'w', encoding='utf-8').write('\n'.join([
        '# E9 cross-model analysis', '', 'Built from the E1, E2 and E3 result files; no model is loaded.', '',
        '- `report_E9_all.txt`: every table in plain text', '- `table_A_switch_cost.csv`: switch cost by distance from the switch, every model and corpus', '- `table_A_robustness.csv`, `table_0_data.csv`, `table_E_layers.csv`: before-switch and part-of-speech checks, data statistics, flip by layer',
        '- `table_B_relocated.csv`: same items, natural against the three controls', '- `table_C_base_vs_instruct.csv`: instruct minus base on identical words',
        '- `table_D_context.csv`: benefit of earlier conversation turns', '- `table_E_intervention.csv`, `table_E_dose.csv`: flipping the language direction',
        '- `table_F_behaviour.csv`, `table_F_published.csv`: PingPong accuracy and the published numbers', '- `fig_*.png`: figures for the paper', '',
        'Bundle globs: `table_*.csv`, `fig_*.png`, `report_*.txt`, `run.json`']) + '\n')
except Exception as ex:
    status, fail = 'failed', f'{type(ex).__name__}: {str(ex)[:200]}'
    traceback.print_exc()
print('RUNNER_STATUS:', status, fail)
if status != 'done':
    raise RuntimeError('E9 failed: ' + fail)
