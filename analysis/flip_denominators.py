"""Flip ratio against three measures of the cost."""
import re, json, sys
import numpy as np, pandas as pd
import os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '')
V = json.load(open(R + 'paper/gen/values.json'))
CORPORA = ['miami', 'siarad', 'patagonia', 'lince']
E = pd.read_csv(R + 'results/tables/final2_table_E_intervention.csv')
A = pd.read_csv(R + 'results/tables/final2_table_A_switch_cost.csv')
DZ = pd.read_csv(R + 'results/tables/final2_table_E_dose.csv')
def cost(c, m):
    if m in ('qwen7b', 'gemma9b'):
        return V['large_ci'][m][c][0]
    return float(A[(A.corpus == c) & (A.model == m) & (A.distance == 'switched-into word')].cost_bits.iloc[0])
def blocks(t):
    b = re.split(r'\n=== (\w+) \(', t); return {b[i]: b[i + 1] for i in range(1, len(b), 2)}
NUM = r'([+\-]?\d+\.\d+)'
out = {}

print('== MIDPOINT RATIO (drop at m=0 divided by the switch cost)')
print('cell | rule A: layer where the flip is read | rule B: earlier-token layer of the dose test (log)')
mid = {}
for m in ('gemma2b', 'gemma2b_it', 'qwen15b', 'qwen15b_it'):
    lg = blocks(open(R + f'results/logs/v2_E3_{m}.log').read())
    for c in CORPORA:
        a = -float(DZ[(DZ.corpus == c) & (DZ.model == m) & (DZ.m == 0.0)].change.iloc[0]) / cost(c, m)
        dz = lg[c][lg[c].find('DOSE-RESPONSE'):]
        mm = re.search(r'SWITCH, all tokens\s+m=2: ' + NUM + r'.*?m=0\.5: ' + NUM + r'.*?m=0: ' + NUM, dz)
        lay = re.search(r'fold -> layer: (\{[^}]*\})', dz).group(1)
        b = -float(mm.group(3)) / cost(c, m)
        mid[f'{m}/{c}'] = dict(A=a, B=b, A_layer=str(E[(E.corpus == c) & (E.model == m)].layers_picked.iloc[0]), B_layer=lay)
for m in ('qwen7b', 'gemma9b'):
    L = {'qwen7b': 28, 'gemma9b': 42}[m]
    for c in CORPORA:
        d = pd.read_parquet(R + f'results/items/w1/{m}/steer_{c}.parquet'); d = d[d.kind == 'cs'].assign(delta=lambda x: x.steered - x.clean)
        l50 = [l for l in sorted(d.layer.unique()) if round(100 * l / L) == 50][0]
        g = d[(d.layer == l50) & (d.direction == 'real') & (d.scope == 'all')]
        fl = g[g.dose == 'flip'].delta.mean(); ab = g[g.dose == 'ablate'].delta.mean()
        mid[f'{m}/{c}'] = dict(A=-ab / cost(c, m), B=V['large_dose_mid'][m][c], A_layer=f'[{l50}] (50%)', B_layer='log', flip50=fl, ablate50=ab, flip_paper=V['large_50'][f'{m}/{c}']['flip'])
for k, v in mid.items():
    print(f"{k:22s} A {v['A']:.2f} (layer {v['A_layer']})   B {v['B']:.2f} ({v['B_layer']})" + (f"   check flip50 {v['flip50']:.2f} vs paper {v['flip_paper']:.2f}, ablate50 {v['ablate50']:.2f}" if 'flip50' in v else ''))
small = [k for k in mid if k.split('/')[0] in ('gemma2b', 'gemma2b_it', 'qwen15b', 'qwen15b_it')]
large = [k for k in mid if k not in small]
for nm, ks in (('small 16', small), ('large 8', large), ('base small 8', [k for k in small if '_it' not in k])):
    print(nm, 'A range %.2f to %.2f' % (min(mid[k]['A'] for k in ks), max(mid[k]['A'] for k in ks)), ' B range %.2f to %.2f' % (min(mid[k]['B'] for k in ks), max(mid[k]['B'] for k in ks)))
out['midpoint'] = mid

print('\n== FLIP AGAINST THREE DENOMINATORS')
print('cell | flip | regression cost (paper ratio) | direction-matched regression cost (ratio) | same-item raw cost (ratio) | bits still above the monolingual level after the flip')
rows = {}
def e1dirs(m, c):
    f = R + (f'results/logs/w1_E1_{m}.log' if m in ('qwen7b', 'gemma9b') else f'results/logs/v1_E1_{m}.log')
    b = blocks(open(f).read())[c]; s = b[b.find('SWITCH COST B'):][:3200]
    return {x.group(1): float(x.group(2)) for x in re.finditer(r'switched into (\w+)\s+' + NUM + r' \[', s)}
for m in ('gemma2b', 'gemma2b_it', 'qwen15b', 'qwen15b_it', 'qwen7b', 'gemma9b'):
    f = R + (f'results/logs/w1_E3_{m}.log' if m in ('qwen7b', 'gemma9b') else f'results/logs/v2_E3_{m}.log')
    lg = blocks(open(f).read())
    for c in CORPORA:
        b = lg[c]
        raw = [float(x) for x in re.search(r'same language and position ' + NUM + r' \[' + NUM + ', ' + NUM, b).groups()]
        mix = {x.group(2): int(x.group(3)) for x in re.finditer(r'(\w+)->(\w+) (\d+)', b[:b.find('monolingual targets')])}
        dirs = e1dirs(m, c)
        matched = sum(mix[l] * dirs[l] for l in mix) / sum(mix.values())
        flip = V['large_50'][f'{m}/{c}']['flip'] if m in ('qwen7b', 'gemma9b') else float(E[(E.corpus == c) & (E.model == m)].flip_all.iloc[0])
        k = cost(c, m)
        rows[f'{m}/{c}'] = dict(flip=flip, reg=k, r_reg=-flip / k, matched=matched, r_matched=-flip / matched, raw=raw[0], raw_lo=raw[1], raw_hi=raw[2], r_raw=-flip / raw[0], left=raw[0] + flip, mix=mix)
        print(f"{m+'/'+c:22s} {flip:7.2f} | {k:5.2f} ({-flip/k:.2f}) | {matched:5.2f} ({-flip/matched:.2f}) | {raw[0]:5.2f} ({-flip/raw[0]:.2f}) | {raw[0]+flip:5.2f}   mix {mix}")
tr = [k for k in rows if k.split('/')[0] in ('gemma2b', 'gemma2b_it', 'qwen15b', 'qwen15b_it')]
for nm, ks in (('16 small trained', tr), ('8 large', [k for k in rows if k not in tr]), ('all 24', list(rows))):
    for key in ('r_reg', 'r_matched', 'r_raw', 'left'):
        vals = [rows[k][key] for k in ks]
        print(nm, key, 'min %.2f max %.2f' % (min(vals), max(vals)), 'above 1:' , sum(v > 1 for v in vals) if key.startswith('r_') else '')
out['flip_denominators'] = rows
json.dump(out, open(R + 'results/analysis/flip_denominators_and_midpoint.json', 'w'), indent=1, default=float)
