"""Paper tables. Run inside paper/."""
import re, json, os
import pandas as pd

T = '../results/tables/final2_'
LOGS = '../results/logs/'
os.makedirs('gen', exist_ok=True)
CORPORA = ['miami', 'siarad', 'patagonia', 'lince']
CNAME = {'miami': 'Miami', 'siarad': 'Siarad', 'patagonia': 'Patagonia', 'lince': 'LinCE'}
MODELS = ['gemma2b', 'gemma2b_it', 'gemma2b_rand', 'qwen15b', 'qwen15b_it', 'qwen15b_rand']
TRAINED = ['gemma2b', 'gemma2b_it', 'qwen15b', 'qwen15b_it']
MNAME = {'gemma2b': 'Gemma 2B', 'gemma2b_it': 'Gemma 2B inst.', 'gemma2b_rand': 'Gemma 2B rand.',
         'qwen15b': 'Qwen 1.5B', 'qwen15b_it': 'Qwen 1.5B inst.', 'qwen15b_rand': 'Qwen 1.5B rand.',
         'qwen7b': 'Qwen 7B', 'gemma9b': 'Gemma 9B', 'qwen3b_it': 'Qwen 3B inst.', 'qwen7b_it': 'Qwen 7B inst.', 'gemma9b_it': 'Gemma 9B inst.'}
LARGE = ['qwen7b', 'gemma9b']
SMALL_OF = {'qwen7b': 'qwen15b', 'gemma9b': 'gemma2b'}
SHORTC = {'miami': 'Miami', 'siarad': 'Siarad', 'patagonia': 'Patag.', 'lince': 'LinCE'}
V = {}


def f(x, d=2, plus=False):
    if x is None or (isinstance(x, float) and x != x):
        return 'n/a'
    s = f'{abs(x):.{d}f}'
    if float(s) == 0:
        return s
    return ('$-$' if x < 0 else ('+' if plus else '')) + s


def ci(lo, hi, d=2):
    return f'[{f(lo, d)}, {f(hi, d)}]'


def write(name, rows):
    open(f'gen/{name}.tex', 'w').write('\n'.join(rows) + '\n')


NUM = r'([+\-]?\d+\.\d+)'
TRI = NUM + r' \[' + NUM + ', ' + NUM + r'\]'


def blocks(text):
    b = re.split(r'\n=== (\w+) \(', text)
    return {b[i]: b[i + 1] for i in range(1, len(b), 2)}


def e1_log(path):
    out = {}
    for c, b in blocks(open(path).read()).items():
        s = b[b.find('SWITCH COST B'):][:3200]
        g = lambda pat: tuple(float(x) for x in re.search(pat, s).groups())
        d = dict(sw=g(r'switched-into word\s+' + TRI), a1=g(r'\n\s+1 after\s+' + TRI), a2=g(r'\n\s+2 after\s+' + TRI),
                 a3=g(r'\n\s+3\+ after\s+' + TRI), ins=g(r'1-word insertion\s+' + TRI), run23=g(r'run of 2 to 3 words\s+' + TRI),
                 run4=g(r'run of 4\+ words\s+' + TRI))
        d['dirs'] = [(m.group(1), float(m.group(2)), float(m.group(3)), float(m.group(4)))
                     for m in re.finditer(r'switched into (\w+)\s+' + TRI + ' bits', s)]
        h = b[b.find('HUMAN ALIGNMENT'):][:2000] if 'HUMAN ALIGNMENT' in b else ''
        if h:
            hg = lambda pat: tuple(float(x) for x in re.search(pat, h).groups())
            d['timing'] = dict(n=int(re.search(r'n=(\d+)', h).group(1)), per_switch=hg(r'per extra switch: ' + TRI),
                               at_switch=hg(r'at switched-into words: ' + TRI), other=hg(r'at the other words:\s+' + TRI),
                               diff=hg(r'minus slope at other words: ' + TRI), oos=hg(r'0 = no gain\): ' + TRI))
        out[c] = d
    return out


def e3_log(path):
    out = {}
    for c, b in blocks(open(path).read()).items():
        def sect(name):
            j = b.find(name); rows = {}
            if j < 0:
                return rows
            for line in b[j:].split('\n')[1:9]:
                m = re.match(r'\s+L(\d+)\s*\(\s*(\d+)%\)\s+real ' + TRI + r'(?:\s+null ' + NUM + ')?', line)
                if not m:
                    break
                rows[int(m.group(1))] = dict(depth=int(m.group(2)), v=float(m.group(3)), lo=float(m.group(4)), hi=float(m.group(5)),
                                             null=float(m.group(6)) if m.group(6) else None)
            return rows
        d = dict(all=sect('SWITCH, context flipped, all tokens'), earlier=sect('SWITCH, context flipped, only the EARLIER'),
                 last=sect('only the token right before'), mono=sect('NO SWITCH (monolingual'),
                 mono_earlier=sect('NO SWITCH, context flipped, only the earlier'))
        d['targets'] = int(re.search(r'targets: (\d+) first switches', b).group(1))
        d['mix'] = {x.group(2): int(x.group(3)) for x in re.finditer(r'(\w+)->(\w+) (\d+)', b[:b.find('monolingual targets')])}
        d['raw'] = [float(x) for x in re.search(r'same language and position ' + TRI, b).groups()]
        dz = b[b.find('DOSE-RESPONSE'):]
        m = re.search(r'SWITCH, all tokens\s+m=2: ' + NUM + r'.*?m=0\.5: ' + NUM + r'.*?m=0: ' + NUM + r'.*?m=-1: ' + NUM, dz)
        d['dose'] = [float(x) for x in m.groups()] if m else None
        gf = re.search(r'gate failed[^\n]*: \[([^\]]*)\]', b)
        d['gate_failed'] = [int(x) for x in gf.group(1).split(',')] if gf and gf.group(1).strip() else []
        out[c] = d
    return out


def e3n_log(path):
    out = {}
    for c, b in blocks(open(path).read()).items():
        res = {}
        for key, name in (('switch', 'SWITCH targets'), ('mono', 'NO SWITCH, monolingual targets')):
            j = b.find(name); rows = []
            lines = b[j:].split('\n')[1:7]
            for a, r in zip(lines[0::2], lines[1::2]):
                m = re.match(r'\s+L(\d+)\s*\(\s*(\d+)%\)\s+real ' + TRI + r'.*?mean ' + NUM + ', range ' + NUM + ' to ' + NUM + r', (\d+) of 20', a)
                m2 = re.search(r'top non-language component ' + TRI, r)
                rows.append(dict(depth=int(m.group(2)), real=float(m.group(3)), rmean=float(m.group(6)), rlo=float(m.group(7)),
                                 rhi=float(m.group(8)), extreme=int(m.group(9)), pc=float(m2.group(1))))
            res[key] = rows
        out[c] = res
    return out


def e4_log(path):
    out = {}
    for c, b in blocks(open(path).read()).items():
        m = re.search(r'length-adjusted MONOLINGUAL permuted minus natural ' + TRI + r'.*?CODE-SWITCHED relocated minus natural ' + TRI + r'.*?DIFFERENCE ' + TRI, b)
        g = [float(x) for x in m.groups()]
        out[c] = dict(mono=g[0:3], cs=g[3:6], diff=g[6:9])
    return out


def e2_log(path):
    t = open(path).read(); bl = re.split(r'\n=== ([\w-]+) ===', t); out = {}
    for i in range(1, len(bl), 2):
        p, b = bl[i], bl[i + 1]
        def row(name):
            m = re.search(r'\n  ' + re.escape(name) + r'\s+accuracy ' + TRI + r'[^\n]*\n([^\n]*)', b)
            pk = re.search(r'picked "no correct answer" ([\d.]+)', m.group(4))
            return dict(v=float(m.group(1)), lo=float(m.group(2)), hi=float(m.group(3)), pickE=float(pk.group(1)) if pk else None)
        g = re.search(r'\n  full dialogue\s+accuracy[^\n]*gain over no context ' + TRI, b)
        lo = re.search(r'LONGEST option scores (\d\.\d+); the longest option other than "no correct answer" scores (\d\.\d+)', b)
        out[p] = dict(q=int(re.search(r'questions (\d+)', b).group(1)), none=row('NO CONTEXT'), k8=row('last 8 turns'), k32=row('last 32 turns'),
                      full=row('full dialogue'), wrong=row('WRONG DIALOGUE (full length)'), gain=[float(x) for x in g.groups()],
                      longest=float(lo.group(1)), longest_content=float(lo.group(2)))
    return out


A = pd.read_csv(T + 'table_A_switch_cost.csv')
R = pd.read_csv(T + 'table_A_robustness.csv')
E = pd.read_csv(T + 'table_E_intervention.csv')
DZ = pd.read_csv(T + 'table_E_dose.csv')
LY = pd.read_csv(T + 'table_E_layers.csv', keep_default_na=False)
for col in ('change', 'lo', 'hi', 'depth'):
    LY[col] = LY[col].astype(float)
DC = pd.read_csv(T + 'table_D_context.csv')
FB = pd.read_csv(T + 'table_F_behaviour.csv')
D0 = pd.read_csv(T + 'table_0_data.csv')
E1 = {m: e1_log(f'{LOGS}v1_E1_{m}.log') for m in MODELS}
for m in LARGE:
    E1[m] = e1_log(f'{LOGS}w1_E1_{m}.log')
E3 = {m: e3_log(f'{LOGS}v2_E3_{m}.log') for m in MODELS}
for m in LARGE:
    E3[m] = e3_log(f'{LOGS}w1_E3_{m}.log')
E3N = {m: e3n_log(f'{LOGS}v1_E3n_{m}.log') for m in TRAINED}
E4 = {m: e4_log(f'{LOGS}v1_E4_{m}.log') for m in MODELS}
E2 = {m: e2_log(f'{LOGS}w1_E2_{m}.log') for m in ('qwen3b_it', 'qwen7b_it', 'gemma9b_it')}
REPORT = open(f'{LOGS}final2_report_E9_all.txt').read()


def cost(c, m, dist='switched-into word'):
    if m in LARGE:
        return E1[m][c][{'switched-into word': 'sw', '1 after': 'a1', '2 after': 'a2', '3+ after': 'a3'}[dist]]
    r = A[(A.corpus == c) & (A.model == m) & (A.distance == dist)].iloc[0]
    return (r.cost_bits, r.lo, r.hi)


rows = []
for m in ['gemma2b', 'gemma2b_it', 'gemma2b_rand', 'gemma9b', 'qwen15b', 'qwen15b_it', 'qwen15b_rand', 'qwen7b']:
    rows.append(MNAME[m] + ' & ' + ' & '.join(f(cost(c, m)[0]) for c in CORPORA) + r' \\')
    if m == 'gemma9b':
        rows.append(r'\midrule')
write('tab_cost', rows)
tr = [cost(c, m)[0] for c in CORPORA for m in TRAINED + LARGE]
rd = [cost(c, m)[0] for c in CORPORA for m in ('gemma2b_rand', 'qwen15b_rand')]
V['cost_trained_min'], V['cost_trained_max'] = min(tr), max(tr)
V['cost_rand_min'], V['cost_rand_max'] = min(rd), max(rd)
V['cost_halfwidth_max'] = max((cost(c, m)[2] - cost(c, m)[1]) / 2 for c in CORPORA for m in TRAINED + LARGE)
V['next_word_share'] = [min(cost(c, m, '1 after')[0] / cost(c, m)[0] for c in CORPORA for m in TRAINED + LARGE),
                        max(cost(c, m, '1 after')[0] / cost(c, m)[0] for c in CORPORA for m in TRAINED + LARGE)]
V['third_word'] = [min(cost(c, m, '3+ after')[0] for c in CORPORA for m in TRAINED + LARGE),
                   max(cost(c, m, '3+ after')[0] for c in CORPORA for m in TRAINED + LARGE)]
V['large_vs_small'] = {m: {c: [cost(c, m)[0], cost(c, SMALL_OF[m])[0], cost(c, m)[0] - cost(c, SMALL_OF[m])[0]] for c in CORPORA} for m in LARGE}
V['large_ci'] = {m: {c: list(cost(c, m)) for c in CORPORA} for m in LARGE}
V['small_ci'] = {m: {c: [float(x) for x in cost(c, m)] for c in CORPORA} for m in ('gemma2b', 'qwen15b')}

def erow(c, m):
    return E[(E.corpus == c) & (E.model == m)].iloc[0]


def mid(c, m):
    return float(DZ[(DZ.corpus == c) & (DZ.model == m) & (DZ.m == 0.0)].change.iloc[0])


rows = []
for c in CORPORA:
    for i, m in enumerate(['gemma2b', 'qwen15b']):
        r = erow(c, m); k = cost(c, m)[0]
        rows.append(f"{SHORTC[c] if i == 0 else ''} & {MNAME[m]} & {f(r.flip_all)} & {f(r.null_all)} & {f(-r.flip_all / k)} & {f(-mid(c, m) / k)} & {f(-r.flip_earlier / k)} \\\\")
rows.append(r'\midrule')
for i, m in enumerate(['gemma2b_rand', 'qwen15b_rand']):
    r = erow('miami', m)
    rows.append(f"{'Miami' if i == 0 else ''} & {MNAME[m]} & {f(r.flip_all)} & {f(r.null_all)} & n/a & n/a & n/a \\\\")
write('tab_flip', rows)
ra = [-erow(c, m).flip_all / cost(c, m)[0] for c in CORPORA for m in TRAINED]
rm = [-mid(c, m) / cost(c, m)[0] for c in CORPORA for m in TRAINED]
re_ = [-erow(c, m).flip_earlier / cost(c, m)[0] for c in CORPORA for m in TRAINED]
V['ratio_flip'] = [min(ra), max(ra)]; V['ratio_flip_above1'] = sum(x > 1 for x in ra)
V['ratio_mid'] = [min(rm), max(rm)]; V['ratio_earlier'] = [min(re_), max(re_)]
V['rand_flip_absmax'] = max(abs(erow(c, m).flip_all) for c in CORPORA for m in ('gemma2b_rand', 'qwen15b_rand'))
V['null_at_selected_absmax'] = max(abs(erow(c, m).null_all) for c in CORPORA for m in TRAINED)
V['gemma_miami_flip'] = [erow('miami', 'gemma2b').flip_all, erow('miami', 'gemma2b').lo, erow('miami', 'gemma2b').hi, erow('miami', 'gemma2b').null_all]
V['large_50'] = {}
for m in LARGE:
    for c in CORPORA:
        d = E3[m][c]
        L50 = [L for L, r in d['all'].items() if r['depth'] == 50][0]
        V['large_50'][f'{m}/{c}'] = dict(flip=d['all'][L50]['v'], lo=d['all'][L50]['lo'], hi=d['all'][L50]['hi'], null=d['all'][L50]['null'],
                                         earlier=d['earlier'][L50]['v'], last=d['last'][L50]['v'], mono=d['mono'][L50]['v'], mono_null=d['mono'][L50]['null'],
                                         ratio=-d['all'][L50]['v'] / cost(c, m)[0], mid=-d['dose'][2] / cost(c, m)[0])
r50 = [x['ratio'] for x in V['large_50'].values()]
V['large_50_ratio'] = [min(r50), max(r50)]
V['large_50_null_sorted'] = sorted(((abs(x['null']), k) for k, x in V['large_50'].items()), reverse=True)
V['large_null_below_last'] = {m: {c: [min(r['null'] for r in E3[m][c]['all'].values() if r['depth'] < 100), max(r['null'] for r in E3[m][c]['all'].values() if r['depth'] < 100)]
                                  for c in CORPORA} for m in LARGE}

PAIRS = ['su-id-en', 'ha-en', 'jv-id-en', 'ar-dz-fr', 'id-en', 'hi-en']
PUB_T6 = {'Qwen2.5-3B-Instruct': dict(zip(['id-en', 'jv-id-en', 'su-id-en', 'ha-en', 'ar-dz-fr'], [5.86, 18.98, 76.16, 43.93, 22.22])),
          'Qwen2.5-7B-Instruct': dict(zip(['id-en', 'jv-id-en', 'su-id-en', 'ha-en', 'ar-dz-fr'], [4.64, 18.98, 88.68, 43.93, 38.38])),
          'Qwen3-4B': dict(zip(['id-en', 'jv-id-en', 'su-id-en', 'ha-en', 'ar-dz-fr'], [8.88, 30.90, 90.70, 49.49, 39.39])),
          'Qwen3-8B': dict(zip(['id-en', 'jv-id-en', 'su-id-en', 'ha-en', 'ar-dz-fr'], [5.65, 31.71, 89.89, 41.41, 50.00])),
          'Aya23-8B': dict(zip(['id-en', 'jv-id-en', 'su-id-en', 'ha-en', 'ar-dz-fr'], [8.28, 23.03, 80.00, 28.78, 14.14])),
          'Gemma2-9B-Instruct': dict(zip(['id-en', 'jv-id-en', 'su-id-en', 'ha-en', 'ar-dz-fr'], [9.09, 39.19, 91.51, 81.81, 49.49])),
          'Gemma3-4B-Instruct': dict(zip(['id-en', 'jv-id-en', 'su-id-en', 'ha-en', 'ar-dz-fr'], [23.43, 33.93, 90.50, 62.62, 38.38]))}
PUB = {p: (f"{min(r[p] for r in PUB_T6.values()) / 100:.2f}--{max(r[p] for r in PUB_T6.values()) / 100:.2f}" if p != 'hi-en' else 'n/a')
       for p in ['su-id-en', 'ha-en', 'jv-id-en', 'ar-dz-fr', 'id-en', 'hi-en']}
PUB_OURS = {'qwen3b_it': 'Qwen2.5-3B-Instruct', 'qwen7b_it': 'Qwen2.5-7B-Instruct', 'gemma9b_it': 'Gemma2-9B-Instruct'}


def qa(p, m):
    if m in E2:
        e = E2[m][p]
        return dict(none=e['none']['v'], k8=e['k8']['v'], k32=e['k32']['v'], full=e['full']['v'], wrong=e['wrong']['v'], gain=e['gain'], q=e['q'],
                    pickE_none=e['none']['pickE'], pickE_full=e['full']['pickE'])
    r = FB[(FB.pair == p) & (FB.model == m)].iloc[0]
    return dict(none=r.k0, k8=r.k8, k32=r.k32, full=r.kfull, wrong=r.wrong_dialogue, gain=[r.gain, r.gain_lo, r.gain_hi], q=int(r.questions))


rows = []
for m in TRAINED:
    rows.append(MNAME[m] + ' & ' + ' & '.join(f"{f(qa(p, m)['none'])} & {f(qa(p, m)['full'])}" for p in PAIRS) + r' \\')
rows.append(r'\midrule')
for m in ('qwen3b_it', 'qwen7b_it', 'gemma9b_it'):
    rows.append(MNAME[m] + ' & ' + ' & '.join(f"{f(qa(p, m)['none'])} & {f(qa(p, m)['full'])}" for p in PAIRS) + r' \\')
rows.append(r'\midrule')
LC = {p: E2['qwen7b_it'][p]['longest_content'] for p in PAIRS}
rows.append('Longest content option & ' + ' & '.join(r'\multicolumn{2}{c}{' + f(LC[p]) + '}' for p in PAIRS) + r' \\')
rows.append('Published, seven models & ' + ' & '.join(r'\multicolumn{2}{c}{' + PUB[p] + '}' for p in PAIRS) + r' \\')
rows.append('Questions & ' + ' & '.join(r'\multicolumn{2}{c}{' + str(qa(p, 'qwen7b_it')['q']) + '}' for p in PAIRS) + r' \\')
write('tab_qa', rows)
pubm = ('qwen3b_it', 'qwen7b_it', 'gemma9b_it')
V['su_none_pub'] = [min(qa('su-id-en', m)['none'] for m in pubm), max(qa('su-id-en', m)['none'] for m in pubm)]
V['su_full_pub'] = [min(qa('su-id-en', m)['full'] for m in pubm), max(qa('su-id-en', m)['full'] for m in pubm)]
V['su_gain_pub'] = [min(qa('su-id-en', m)['gain'][0] for m in pubm), max(qa('su-id-en', m)['gain'][0] for m in pubm)]
V['su_none_small'] = sorted(qa('su-id-en', m)['none'] for m in TRAINED)
V['su_full_small'] = sorted(qa('su-id-en', m)['full'] for m in TRAINED)
V['su_wrong_all'] = [min(qa('su-id-en', m)['wrong'] for m in TRAINED + list(pubm)), max(qa('su-id-en', m)['wrong'] for m in TRAINED + list(pubm))]
V['su_longest_content'] = LC['su-id-en']
V['pub_su'] = {m: [PUB_T6[PUB_OURS[m]]['su-id-en'] / 100, qa('su-id-en', m)['full'], qa('su-id-en', m)['full'] - PUB_T6[PUB_OURS[m]]['su-id-en'] / 100] for m in pubm}
V['pub_ranges'] = PUB
V['iden_gain_pub'] = [min(qa('id-en', m)['gain'][0] for m in pubm), max(qa('id-en', m)['gain'][0] for m in pubm)]
V['iden_pickE_full_pub'] = [min(qa('id-en', m)['pickE_full'] for m in pubm), max(qa('id-en', m)['pickE_full'] for m in pubm)]
V['haen_gemma9'] = [qa('ha-en', 'gemma9b_it')['none'], qa('ha-en', 'gemma9b_it')['full']]
V['gains_all'] = {p: [min(qa(p, m)['gain'][0] for m in TRAINED + list(pubm)), max(qa(p, m)['gain'][0] for m in TRAINED + list(pubm))] for p in PAIRS}

rows = []
for c in CORPORA:
    r = D0[(D0.corpus == c) & (D0.tokenizer == 'gemma')].iloc[0]
    rows.append(f"{CNAME[c]} & {r.pair} & {int(r.cs_utterances):,} & {int(r.conversations):,} & {int(r.switched_into):,} & {int(r.into_a):,} / {int(r.into_b):,} & {f(r.one_word_insertions)} & {int(r.mono_utterances):,} \\\\".replace(',', '{,}'))
write('app_data', rows)
V['one_word_insertion'] = [float(D0.one_word_insertions.min()), float(D0.one_word_insertions.max())]

rows = []
for c in CORPORA:
    for i, m in enumerate(MODELS + LARGE):
        k = [cost(c, m, d) for d in ('switched-into word', '1 after', '2 after', '3+ after')]
        if m in LARGE:
            extra = 'n/a & n/a & n/a'
        else:
            r = R[(R.corpus == c) & (R.model == m)].iloc[0]
            extra = f"{f(r.before_any, plus=True)} {ci(r.before_any_lo, r.before_any_hi)} & {f(r.one_before, plus=True)} & {f(r.switch_with_pos)}"
        rows.append(f"{CNAME[c] if i == 0 else ''} & {MNAME[m]} & {f(k[0][0])} {ci(k[0][1], k[0][2])} & {f(k[1][0])} & {f(k[2][0])} & {f(k[3][0])} & {extra} \\\\")
    rows.append(r'\addlinespace')
write('app_distance', rows[:-1])
t = R[~R.model.str.endswith('_rand')]
V['before_any'] = [float(t.before_any.min()), float(t.before_any.max()), int((t.before_any_lo > 0).sum()), len(t)]
V['pos_check_gemma_miami'] = [float(R[(R.corpus == 'miami') & (R.model == 'gemma2b')].switch_with_pos.iloc[0]), cost('miami', 'gemma2b')[0]]

rows = []
for c in CORPORA:
    for i, m in enumerate(['gemma2b', 'qwen15b'] + LARGE):
        d = E1[m][c]; (la, va, _, _), (lb, vb, _, _) = d['dirs'][0], d['dirs'][1]
        rows.append(f"{CNAME[c] if i == 0 else ''} & {MNAME[m]} & {la} {f(va)} & {lb} {f(vb)} & {f(d['ins'][0])} & {f(d['run23'][0])} & {f(d['run4'][0])} \\\\")
write('app_direction', rows)
V['direction'] = {m: {c: {l: v for l, v, _, _ in E1[m][c]['dirs']} for c in CORPORA} for m in ['gemma2b', 'qwen15b'] + LARGE}

rows = []
for c in CORPORA:
    for i, m in enumerate(MODELS):
        r = erow(c, m); k = cost(c, m)[0]; tr_ = not m.endswith('_rand')
        rows.append(f"{CNAME[c] if i == 0 else ''} & {MNAME[m]} & {int(r.targets):,} & {f(r.flip_all)} {ci(r.lo, r.hi)} & {f(r.null_all)} & {f(r.flip_earlier)} & "
                    f"{f(-r.flip_all / k) if tr_ else 'n/a'} & {f(-mid(c, m) / k) if tr_ else 'n/a'} & {f(-r.flip_earlier / k) if tr_ else 'n/a'} \\\\".replace(',', '{,}', 1) if int(r.targets) >= 1000 else
                    f"{CNAME[c] if i == 0 else ''} & {MNAME[m]} & {int(r.targets)} & {f(r.flip_all)} {ci(r.lo, r.hi)} & {f(r.null_all)} & {f(r.flip_earlier)} & "
                    f"{f(-r.flip_all / k) if tr_ else 'n/a'} & {f(-mid(c, m) / k) if tr_ else 'n/a'} & {f(-r.flip_earlier / k) if tr_ else 'n/a'} \\\\")
    rows.append(r'\addlinespace')
write('app_intervention', rows[:-1])

rows = []
for c in CORPORA:
    for i, m in enumerate(TRAINED):
        d = DZ[(DZ.corpus == c) & (DZ.model == m)].set_index('m').change
        rows.append(f"{CNAME[c] if i == 0 else ''} & {MNAME[m]} & {f(d[2.0], plus=True)} & {f(d[0.5], plus=True)} & {f(d[0.0], plus=True)} & {f(d[-1.0], plus=True)} \\\\")
write('app_dose', rows)

rows = []; mono_all = []; mono_earl = []; mono_share = {}
for c in CORPORA:
    for i, m in enumerate(['gemma2b', 'qwen15b'] + LARGE):
        d = E3[m][c]
        if m in LARGE:
            L = [L for L, r in d['all'].items() if r['depth'] == 50][0]
        else:
            L = int(str(erow(c, m).layers_picked).strip('[]').split(',')[0])
        last = max(d['mono'])
        me = max(r['v'] for r in d['mono_earlier'].values())
        mono_all.append(d['mono'][L]['v']); mono_earl.append(me)
        Lm = max(d['mono_earlier'], key=lambda q: d['mono_earlier'][q]['v'])
        mono_share[f'{m}/{c}'] = [me, d['mono'][Lm]['v'], me / d['mono'][Lm]['v'], d['mono'][Lm]['depth']]
        rows.append(f"{CNAME[c] if i == 0 else ''} & {MNAME[m]} & {d['mono'][L]['depth']}\\% & {f(d['mono'][L]['v'], plus=True)} & {f(d['mono'][L]['null'], plus=True)} & {f(me, plus=True)} & {f(d['mono'][last]['null'], plus=True)} \\\\")
write('app_mono', rows)
V['mono_all'] = [min(mono_all), max(mono_all)]; V['mono_earlier_max'] = max(mono_earl); V['mono_earlier_share'] = mono_share
V['mono_gemma_miami'] = [E3['gemma2b']['miami']['mono'][20]['v'], max(r['v'] for r in E3['gemma2b']['miami']['mono_earlier'].values())]

rows = []; ext = 0; cells = 0; rr = {'easy': [], 'welsh': []}; pcs = []
for c in CORPORA:
    for i, m in enumerate(TRAINED):
        for key in ('switch', 'mono'):
            for r in E3N[m][c][key]:
                ext += r['extreme']; cells += 1; pcs.append(abs(r['pc']))
                rr['easy' if c in ('miami', 'lince') else 'welsh'] += [abs(r['rlo']), abs(r['rhi'])]
        s = [r for r in E3N[m][c]['switch'] if r['depth'] == 50][0]; mo = [r for r in E3N[m][c]['mono'] if r['depth'] == 50][0]
        rows.append(f"{CNAME[c] if i == 0 else ''} & {MNAME[m]} & {f(s['real'])} & {f(s['rlo'])} to {f(s['rhi'], plus=True)} & {f(s['pc'], plus=True)} & {f(mo['real'], plus=True)} & {f(mo['rlo'])} to {f(mo['rhi'], plus=True)} \\\\")
write('app_random', rows)
V['random_dirs'] = dict(cells=cells, extreme_total=ext, absmax_miami_lince=max(rr['easy']), absmax_welsh=max(rr['welsh']), pc_absmax=max(pcs))

rows = []
for m in LARGE:
    rows.append(r'\multicolumn{17}{l}{\emph{' + MNAME[m] + r'}} \\')
    depths = sorted({r['depth'] for r in E3[m]['miami']['all'].values()})
    for dp in depths:
        cells_ = []
        for c in CORPORA:
            d = E3[m][c]; L = [L for L, r in d['all'].items() if r['depth'] == dp][0]
            cells_.append(f"{f(d['all'][L]['v'])} & {f(d['earlier'][L]['v'])} & {f(d['last'][L]['v'])} & {f(d['all'][L]['null'])}")
        rows.append(f"{dp}\\% & " + ' & '.join(cells_) + r' \\')
    rows.append(r'\addlinespace')
write('app_large_depth', rows[:-1])
V['large_gate_failed'] = {m: {c: [[L, E3[m][c]['all'][L]['depth']] for L in E3[m][c]['gate_failed']] for c in CORPORA} for m in LARGE}
V['large_dose_mid'] = {m: {c: -E3[m][c]['dose'][2] / cost(c, m)[0] for c in CORPORA} for m in LARGE}

rows = []
for p in PAIRS:
    for i, m in enumerate(TRAINED + list(pubm)):
        q = qa(p, m)
        rows.append(f"{p if i == 0 else ''} & {MNAME[m]} & {f(q['none'])} & {f(q['k8'])} & {f(q['k32'])} & {f(q['full'])} & {f(q['wrong'])} & {f(q['gain'][0], plus=True)} {ci(q['gain'][1], q['gain'][2])} \\\\")
    rows.append(r'\addlinespace')
write('app_qa', rows[:-1])

rows = []; tm = {}
for c in CORPORA[:3]:
    for i, m in enumerate(['gemma2b', 'qwen15b'] + LARGE):
        t_ = E1[m][c]['timing']; tm[(c, m)] = t_
        rows.append(f"{CNAME[c] if i == 0 else ''} & {MNAME[m]} & {t_['n']:,} & {f(t_['at_switch'][0], 3, True)} {ci(t_['at_switch'][1], t_['at_switch'][2], 3)} & "
                    f"{f(t_['other'][0], 3, True)} {ci(t_['other'][1], t_['other'][2], 3)} & {f(t_['diff'][0], 3, True)} {ci(t_['diff'][1], t_['diff'][2], 3)} & "
                    f"{f(100 * t_['oos'][0], 1)} {ci(100 * t_['oos'][1], 100 * t_['oos'][2], 1)} \\\\".replace(',', '{,}', 1))
write('app_timing', rows)
six = [tm[(c, m)] for c in CORPORA[:3] for m in ('gemma2b', 'qwen15b')]
big = [tm[(c, m)] for c in CORPORA[:3] for m in LARGE]
V['timing_large'] = dict(cases=len(big), other_excl0=sum(t_['other'][1] > 0 for t_ in big), switch_incl0=sum(t_['at_switch'][1] <= 0 <= t_['at_switch'][2] for t_ in big))
allb = [tm[(c, m)] for c in CORPORA[:3] for m in ['gemma2b', 'qwen15b'] + LARGE]
V['timing_both'] = [sum((t_['other'][1] > 0) and (t_['at_switch'][1] <= 0 <= t_['at_switch'][2]) for t_ in allb), len(allb),
                    [f'{m}/{c}' for c in CORPORA[:3] for m in ['gemma2b', 'qwen15b'] + LARGE if not ((tm[(c, m)]['other'][1] > 0) and (tm[(c, m)]['at_switch'][1] <= 0 <= tm[(c, m)]['at_switch'][2]))]]
V['timing'] = dict(other_positive=sum(t_['other'][0] > 0 for t_ in six), other_excl0=sum(t_['other'][1] > 0 for t_ in six),
                   switch_incl0=sum(t_['at_switch'][1] <= 0 <= t_['at_switch'][2] for t_ in six), switch_negative=sum(t_['at_switch'][2] < 0 for t_ in six),
                   gemma_miami=tm[('miami', 'gemma2b')], per_switch_pct=[100 * (2.718281828 ** x - 1) for x in tm[('miami', 'gemma2b')]['per_switch']])

sec = REPORT[REPORT.find('C. BASE AGAINST INSTRUCT'):REPORT.find('D. CONVERSATION CONTEXT')]
rows = []; inst = {}
for m_ in re.finditer(r'\n\s+(\w+)\s+(gemma|qwen)\s+owner \w+\s+at switched-into words ' + TRI + r'\s+other words ' + TRI + r'\s+extra at switch ' + TRI, sec):
    c, fam = m_.group(1), m_.group(2); g = [float(x) for x in m_.groups()[2:]]
    inst[(c, fam)] = g
for c in CORPORA:
    for i, fam in enumerate(('gemma', 'qwen')):
        g = inst[(c, fam)]
        rows.append(f"{CNAME[c] if i == 0 else ''} & {'Gemma 2B' if fam == 'gemma' else 'Qwen 1.5B'} & {f(g[0], plus=True)} & {f(g[3], plus=True)} & {f(g[6], plus=True)} {ci(g[7], g[8])} \\\\")
write('app_instruct', rows)
V['instruct_extra'] = {fam: [inst[(c, fam)][6] for c in CORPORA] for fam in ('gemma', 'qwen')}
rows = []
for c in CORPORA[:3]:
    for i, m in enumerate(TRAINED):
        d = DC[(DC.corpus == c) & (DC.model == m)].sort_values('k')
        rows.append(f"{CNAME[c] if i == 0 else ''} & {MNAME[m]} & " + ' & '.join(f"{f(r.extra_at_switch, plus=True)} {ci(r.lo, r.hi)}" for r in d.itertuples()) + r' \\')
write('app_context', rows)
V['context_k20'] = {c: {m: [float(x) for x in DC[(DC.corpus == c) & (DC.model == m) & (DC.k == 20)][['extra_at_switch', 'lo', 'hi']].iloc[0]] for m in ('gemma2b', 'qwen15b')} for c in CORPORA[:3]}

secB = REPORT[REPORT.find('B. SAME ITEMS'):REPORT.find('C. BASE AGAINST INSTRUCT')]
reg = {}
RN = {'Gemma base': 'gemma2b', 'Gemma instruct': 'gemma2b_it', 'Gemma random init': 'gemma2b_rand', 'Qwen base': 'qwen15b', 'Qwen instruct': 'qwen15b_it', 'Qwen random init': 'qwen15b_rand'}
for m_ in re.finditer(r'\n\s+(\w+)\s+((?:Gemma|Qwen) (?:base|instruct|random init))\s+constrained_block_permute\s+switched-into word, natural\s+' + NUM + r'\s+extra in the control ' + TRI, secB):
    reg[(m_.group(1), RN[m_.group(2)])] = [float(x) for x in m_.groups()[3:]]
rows = []; diffs = []; cs_pos = 0; cs_ex0 = 0
for c in CORPORA:
    for i, m in enumerate(MODELS):
        g = reg[(c, m)]; e = E4[m][c]
        if not m.endswith('_rand'):
            diffs.append(e['diff'][0]); cs_pos += e['cs'][0] > 0; cs_ex0 += e['cs'][1] > 0
        rows.append(f"{CNAME[c] if i == 0 else ''} & {MNAME[m]} & {f(g[0], plus=True)} {ci(g[1], g[2])} & {f(e['cs'][0], plus=True)} {ci(e['cs'][1], e['cs'][2])} & {f(e['mono'][0], plus=True)} & {f(e['diff'][0], plus=True)} {ci(e['diff'][1], e['diff'][2])} \\\\")
    rows.append(r'\addlinespace')
write('app_moved', rows[:-1])
V['moved'] = dict(diff=[min(diffs), max(diffs)], cs_positive=int(cs_pos), cs_excl0=int(cs_ex0),
                  diff_rand_absmax=max(abs(E4[m][c]['diff'][0]) for c in CORPORA for m in ('gemma2b_rand', 'qwen15b_rand')),
                  reg={c: [min(reg[(c, m)][0] for m in TRAINED), max(reg[(c, m)][0] for m in TRAINED)] for c in CORPORA})

real = LY[LY.direction == 'real']
gm = real[(real.model == 'gemma2b') & (real.corpus == 'miami')].pivot_table(index='depth', columns='scope', values='change')
V['gemma_miami_layers'] = {int(k): {s: round(float(v[s]), 2) for s in ('all', 'earlier', 'last')} for k, v in gm.iterrows()}
cross = {}
for m in ('gemma2b', 'qwen15b'):
    for c in CORPORA:
        p = real[(real.model == m) & (real.corpus == c)].pivot_table(index='depth', columns='scope', values='change')
        d = (p['last'] - p['earlier'])
        after = [int(k) for k in d.index if (d[d.index >= k] < 0).all()]
        cross[f'{m}/{c}'] = min(after)
lead_before = {}
for m in LARGE:
    for c in CORPORA:
        d = E3[m][c]; diff = {r['depth']: d['last'][L]['v'] - d['earlier'][L]['v'] for L, r in d['all'].items()}
        cross[f'{m}/{c}'] = min(k for k in diff if all(diff[j] < 0 for j in diff if j >= k))
        lead_before[f'{m}/{c}'] = [k for k in diff if k < cross[f'{m}/{c}'] and diff[k] < 0]
V['final_overtakes_from_depth'] = cross
V['final_overtakes_range'] = [min(cross.values()), max(cross.values()), len(cross)]
V['final_leads_before_crossing_large'] = lead_before
nul = LY[(LY.direction == 'null') & (LY.scope == 'all') & LY.model.isin(TRAINED)]
below = nul[nul.depth < 100]
V['arb_null'] = dict(welsh_below=[float(below[below.corpus.isin(['siarad', 'patagonia'])].change.min()), float(below[below.corpus.isin(['siarad', 'patagonia'])].change.max())],
                     easy_below_absmax=float(below[below.corpus.isin(['miami', 'lince'])].change.abs().max()),
                     last_absmax=float(nul[nul.depth == 100].change.abs().max()))
V['layers_picked_depth'] = sorted({round(100 * int(x) / (26 if m.startswith('gemma') else 28)) for m in TRAINED for c in CORPORA for x in str(erow(c, m).layers_picked).strip('[]').split(',')})
V['targets'] = {m: [int(erow(c, m).targets) for c in CORPORA] for m in ('gemma2b', 'qwen15b')}
for m in LARGE:
    V['targets'][m] = [E3[m][c]['targets'] for c in CORPORA]
pd.DataFrame([dict(model=m, corpus=c, distance=d, cost_bits=cost(c, m, d)[0], lo=cost(c, m, d)[1], hi=cost(c, m, d)[2])
              for m in LARGE for c in CORPORA for d in ('switched-into word', '1 after', '2 after', '3+ after')]).to_csv('gen/large_distance.csv', index=False)
pd.DataFrame([dict(model=m, corpus=c, depth=r['depth'], scope=sc, change=E3[m][c][sc][L]['v'], lo=E3[m][c][sc][L]['lo'], hi=E3[m][c][sc][L]['hi'])
              for m in LARGE for c in CORPORA for sc in ('all', 'earlier', 'last') for L, r in E3[m][c][sc].items()]).to_csv('gen/large_layers.csv', index=False)
den = {}
for m in TRAINED + LARGE:
    for c in CORPORA:
        d = E3[m][c]; k = cost(c, m)[0]
        fl = V['large_50'][f'{m}/{c}']['flip'] if m in LARGE else float(erow(c, m).flip_all)
        dirs = {l: v for l, v, _, _ in E1[m][c]['dirs']}
        matched = sum(d['mix'][l] * dirs[l] for l in d['mix']) / sum(d['mix'].values())
        den[f'{m}/{c}'] = dict(flip=fl, pooled=k, r_pooled=-fl / k, matched=matched, r_matched=-fl / matched, raw=d['raw'][0], r_raw=-fl / d['raw'][0], left=d['raw'][0] + fl)
rows = []
for c in CORPORA:
    for i, m in enumerate(TRAINED + LARGE):
        x = den[f'{m}/{c}']
        rows.append(f"{CNAME[c] if i == 0 else ''} & {MNAME[m]} & {f(x['flip'])} & {f(x['pooled'])} & {f(x['r_pooled'])} & {f(x['matched'])} & {f(x['r_matched'])} & {f(x['raw'])} & {f(x['r_raw'])} & {f(x['left'], plus=True)} \\\\")
    rows.append(r'\addlinespace')
write('app_denominators', rows[:-1])
sm = [f'{m}/{c}' for m in TRAINED for c in CORPORA]
V['denominators'] = den
rows, fs = [], {}
for c in CORPORA:
    r = D0[(D0.corpus == c) & (D0.tokenizer == 'gemma')].iloc[0]
    la, lb = r.pair.split('-'); mx = E3['gemma2b'][c]['mix']; nt = sum(mx.values())
    fs[c] = dict(all=int(r.switched_into), into_a=int(r.into_a), into_b=int(r.into_b), targets=nt, t_a=int(mx.get(la, 0)), t_b=int(mx.get(lb, 0)))
    rows.append(f"{CNAME[c]} & {r.pair} & {int(r.switched_into):,} & {int(r.into_a):,} / {int(r.into_b):,} & {nt:,} & {int(mx.get(la, 0)):,} / {int(mx.get(lb, 0)):,} & {nt / int(r.switched_into):.2f} \\\\".replace(',', '{,}'))
write('app_first', rows)
V['first_vs_all'] = fs
V['denominators_small'] = dict(
    matched_siarad=[min(den[f'{m}/siarad']['r_matched'] for m in TRAINED), max(den[f'{m}/siarad']['r_matched'] for m in TRAINED)],
    matched_patagonia=[min(den[f'{m}/patagonia']['r_matched'] for m in TRAINED), max(den[f'{m}/patagonia']['r_matched'] for m in TRAINED)],
    matched_miami_lince=[min(den[f'{m}/{c}']['r_matched'] for m in TRAINED for c in ('miami', 'lince')), max(den[f'{m}/{c}']['r_matched'] for m in TRAINED for c in ('miami', 'lince'))],
    pooled_above1=[k for k in sm if den[k]['r_pooled'] > 1], matched_above1=[k for k in sm if den[k]['r_matched'] > 1],
    raw=[min(den[k]['r_raw'] for k in sm), max(den[k]['r_raw'] for k in sm)], left=[min(den[k]['left'] for k in sm), max(den[k]['left'] for k in sm)],
    left_all=[min(x['left'] for x in den.values()), max(x['left'] for x in den.values())], raw_all=[min(x['r_raw'] for x in den.values()), max(x['r_raw'] for x in den.values())],
    matched_all_above1=[k for k in den if den[k]['r_matched'] > 1])
rows = []
for m in LARGE:
    rows.append(MNAME[m] + ' & ' + ' & '.join(f"{f(V['large_50'][f'{m}/{c}']['ratio'])} & {f(V['large_dose_mid'][m][c])}" for c in CORPORA) + r' \\')
write('app_large_ratio', rows)
json.dump(V, open('gen/values.json', 'w'), indent=1, default=float)
print('wrote', len(os.listdir('gen')), 'files in gen/')
