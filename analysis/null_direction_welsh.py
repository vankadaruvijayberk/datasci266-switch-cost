"""Null direction on the Welsh corpora."""
import re, json
import numpy as np, pandas as pd
import os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '')
CORPORA = ['miami', 'siarad', 'patagonia', 'lince']
NUM = r'([+\-]?\d+\.\d+)'
def blocks(t):
    b = re.split(r'\n=== (\w+) \(', t); return {b[i]: b[i + 1] for i in range(1, len(b), 2)}
print('== A. random-direction logs (four trained 2B/1.5B models): distance moved per token as a share of the residual norm, and the controls')
rec = []
for m in ('gemma2b', 'gemma2b_it', 'qwen15b', 'qwen15b_it'):
    for c, b in blocks(open(R + f'results/logs/v1_E3n_{m}.log').read()).items():
        j = b.find('SWITCH targets'); lines = b[j:].split('\n')[1:7]
        for a, r in zip(lines[0::2], lines[1::2]):
            x = re.match(r'\s+L(\d+)\s*\(\s*(\d+)%\)\s+real ' + NUM + r'.*?range ' + NUM + ' to ' + NUM + r'.*?arbitrary-label direction, same distance ' + NUM, a)
            y = re.search(r'share of the residual norm: real ' + NUM + ', top component ' + NUM + ', arbitrary-label ' + NUM, r)
            rec.append(dict(model=m, corpus=c, depth=int(x.group(2)), real=float(x.group(3)), rand_lo=float(x.group(4)), rand_hi=float(x.group(5)),
                            arb_same_dist=float(x.group(6)), dist_real=float(y.group(1)), dist_arb=float(y.group(3))))
D = pd.DataFrame(rec); D['rand_abs'] = D[['rand_lo', 'rand_hi']].abs().max(axis=1); D['welsh'] = D.corpus.isin(['siarad', 'patagonia'])
print(D.groupby('corpus')[['dist_real', 'rand_abs', 'arb_same_dist']].agg(['mean', 'min', 'max']).round(3).to_string())
print('correlation over the 48 cells: distance share vs largest random effect %.2f ; vs |arbitrary-label effect| %.2f' % (np.corrcoef(D.dist_real, D.rand_abs)[0, 1], np.corrcoef(D.dist_real, D.arb_same_dist.abs())[0, 1]))
print('welsh vs other, mean distance share: %.3f vs %.3f' % (D[D.welsh].dist_real.mean(), D[~D.welsh].dist_real.mean()))
D.to_csv(R + 'results/analysis/e3n_distance.csv', index=False)

print('\n== B. per-item files, larger models: null direction (flip dose, all tokens) by depth, split by direction of the switch')
out = {}
for m, L in (('qwen7b', 28), ('gemma9b', 42)):
    for c in CORPORA:
        d = pd.read_parquet(R + f'results/items/w1/{m}/steer_{c}.parquet'); d = d[(d.kind == 'cs') & (d.dose == 'flip') & (d.scope == 'all')].assign(delta=lambda x: x.steered - x.clean)
        piv = d.pivot_table(index=['uid', 'layer'], columns='direction', values='delta').reset_index().merge(d[d.direction == 'real'][['uid', 'layer', 'lang', 'prev_lang', 'n_moved', 'clean', 'file']], on=['uid', 'layer'])
        for ly in sorted(piv.layer.unique()):
            g = piv[piv.layer == ly]
            if round(100 * ly / L) in (50, 60, 61):
                bydir = {f'{a}->{b}': (round(float(x.null.mean()), 2), round(float(x.real.mean()), 2), len(x)) for (a, b), x in g.groupby(['prev_lang', 'lang'])}
                r = float(np.corrcoef(g.null, g.real)[0, 1]); rn = float(np.corrcoef(g.null, g.n_moved)[0, 1]); rc = float(np.corrcoef(g.null, g.clean)[0, 1])
                neg = float((g.null < 0).mean())
                print(f'{m}/{c} L{ly} ({round(100*ly/L)}%): null {g.null.mean():+.2f} real {g.real.mean():+.2f} | by direction (null, real, n): {bydir} | corr(null, real) {r:+.2f}, corr(null, tokens moved) {rn:+.2f}, corr(null, clean surprisal) {rc:+.2f} | share of items where the null lowers surprisal {neg:.2f} | median null {g.null.median():+.2f}')
                out[f'{m}/{c}/{round(100*ly/L)}'] = dict(null=float(g.null.mean()), real=float(g.real.mean()), bydir=bydir, corr_real=r, corr_moved=rn, corr_clean=rc, share_neg=neg, median=float(g.null.median()))
json.dump(out, open(R + 'results/analysis/null_direction_welsh.json', 'w'), indent=1)
