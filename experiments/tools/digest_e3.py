import re, sys
ci = r'(\S+ \[[^\]]+\])'
def digest(path):
    t = open(path, encoding='utf-8').read(); rep = t[t.index('E3 intervention report'):]
    out = {'_check': ' | '.join(re.findall(r'CHECK precision: (.*)', t))[:160], '_secs': (re.findall(r'total seconds: (\d+)', t) or ['-'])[-1]}
    for p in re.split(r'\n(?==== \w+ \()', rep)[1:]:
        sl = p.split()[1]; d = {}
        m = re.search(r'targets: (\d+) first switches', p); d['switch targets'] = m.group(1) if m else '-'
        m = re.search(r'position ' + ci + ' bits', p); d['switch cost (untouched)'] = m.group(1) if m else '-'
        m = re.search(r'fold -> layer: (\{[^}]*\})', p); d['held-out layer'] = m.group(1) if m else '-'
        m = re.search(r'gate failed.*?: (\[[^\]]*\])', p); d['gate-failed layers'] = m.group(1) if m else 'none'
        dz = p[p.find('DOSE-RESPONSE'):]
        rows = re.findall(r'^\s+(SWITCH, all tokens|same doses, null direction|SWITCH, earlier tokens only|NO SWITCH, all tokens|NO SWITCH, earlier tokens only)\s+(m=.*)$', dz, re.M)
        seen = {}
        for nm, v in rows:
            k = nm if nm not in seen else nm + ' (mono)'
            seen[nm] = 1
            d[k] = re.sub(r'\s+', ' ', v)
        m = re.search(r'share of the switch cost removed.*?: ' + ci, dz); d['attention-path share'] = m.group(1) if m else '-'
        for l_, v in re.findall(r'^\s+switched into (\w+): ' + ci, dz, re.M): d[f'earlier flip, into {l_}'] = v
        out[sl] = d
    return out
if __name__ == '__main__':
    logs, names = sys.argv[1], sys.argv[2:]
    D = {n: digest(f'{logs}/{n}.log') for n in names}
    for n in names: print(f'{n}: seconds {D[n]["_secs"]}   {D[n]["_check"]}')
    for sl in [k for k in D[names[0]] if not k.startswith('_')]:
        print(f'\n== {sl}')
        keys = []
        for n in names:
            for k in D[n].get(sl, {}):
                if k not in keys: keys.append(k)
        for k in keys:
            for n in names: print(f'  {k:32s} {n:22s} {D[n].get(sl, {}).get(k, "-")}')
