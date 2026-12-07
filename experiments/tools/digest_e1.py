import re, sys
def digest(path, tag):
    t = open(path, encoding='utf-8').read(); rep = t[t.index(f'E1 core report for {tag} '):]
    parts = re.split(r'\n(?==== \w+ \()', rep); out = {}
    ci = r'(\S+ \[[^\]]+\])'
    for p in parts[1:]:
        sl = p.split()[1]; d = {}
        d['gates_failed'] = len(re.findall(r'\[FAIL\]', p))
        b = p[p.find('SWITCH COST B'):p.find('WITHIN-ITEM CONTROLS')]
        for key, pat in [('cost at switch', r'^\s+switched-into word\s+' + ci), ('1 after', r'^\s+1 after\s+' + ci), ('3+ after', r'^\s+3\+ after\s+' + ci),
                         ('insertion (1 word)', r'into a 1-word insertion\s+' + ci), ('run of 4+', r'into a run of 4\+ words\s+' + ci),
                         ('noun', r'switched-into noun or name\s+' + ci), ('function word', r'switched-into function word\s+' + ci)]:
            m = re.search(pat, b, re.M); d[key] = m.group(1) if m else '-'
        for nm, v in re.findall(r'^\s+(switched into \w+)\s+' + ci, b, re.M): d[nm] = v
        c = p[p.find('WITHIN-ITEM CONTROLS'):p.find('NEXT-TOKEN LANGUAGE')]
        for nm, v in re.findall(r'^\s+(natural|token_shuffle|within_block_shuffle|constrained_block_permute)\s.*?difference ' + ci, c, re.M): d['ctl ' + nm] = v
        n = p[p.find('NEXT-TOKEN LANGUAGE'):p.find('WORD VS ITS')]
        for lab, key in (('before the FIRST', 'lens first switch'), ('none so far', 'lens no switch'), ('before a LATER', 'lens later switch')):
            for l in n.split('\n'):
                if lab in l:
                    m = re.search(r'100%: ' + ci, l); d[key] = m.group(1) if m else 'undefined'
        w = p[p.find('    carry-over'):p.find('    same, along')]
        m = re.search(r'switched-into word by depth: (.*)', w); d['carry by depth'] = re.sub(r'\s+', ' ', m.group(1))[:140] if m else '-'
        w0 = p[p.find('    same, along'):p.find('    cosine distance')]
        m = re.search(r'^\s+switched-into word\s+' + ci, w0, re.M); d['null dir'] = m.group(1) if m else '-'
        w1 = p[p.find('    cosine distance'):p.find('    position along') if 'position along' in p else p.find('EQUAL-SIZE')]
        m = re.search(r'^\s+switched-into word\s+' + ci, w1, re.M); d['cosdev'] = m.group(1) if m else '-'
        x = p[p.find('CONVERSATION CONTEXT'):p.find('HUMAN ALIGNMENT')] if 'CONVERSATION CONTEXT' in p else ''
        for k, v in re.findall(r'^\s+k=\s*(\d+): switched-into ' + ci, x, re.M): d[f'ctx cost k={k}'] = v
        for k, v in re.findall(r'^\s+k=\s*(\d+): all ' + ci, x, re.M): d[f'ctx extra benefit k={k}'] = v
        h = p[p.find('HUMAN ALIGNMENT'):] if 'HUMAN ALIGNMENT' in p else ''
        for key, pat in [('human: slope at switch words', r'at switched-into words: ' + ci), ('human: slope at other words', r'at the other words:\s+' + ci),
                         ('human: out-of-sample gain', r'gain from the two model terms.*?: ' + ci), ('human: pause, switch words', r'no pause, at switched-into words: ' + ci),
                         ('human: pause, other words', r'no pause, at other words: ' + ci)]:
            m = re.search(pat, h); d[key] = m.group(1) if m else '-'
        m = re.search(r'matched minus mismatched peaks at layer (\d+) of (\d+).*?gap (\S+)', p); d['parallel peak'] = f'layer {m.group(1)}/{m.group(2)} gap {m.group(3)}' if m else '-'
        out[sl] = d
    return out
if __name__ == '__main__':
    logs, tags = sys.argv[1], sys.argv[2:]
    D = {t: digest(f'{logs}/v1_E1_{t}.log', t) for t in tags}
    for sl in D[tags[0]]:
        print(f'\n== {sl}')
        keys = []
        for t in tags:
            for k in D[t].get(sl, {}):
                if k not in keys: keys.append(k)
        for k in keys:
            vals = [D[t].get(sl, {}).get(k, '-') for t in tags]
            if all(v == '-' for v in vals): continue
            if k == 'carry by depth':
                for t, v in zip(tags, vals): print(f'  {k:28s} {t:13s} {v}')
            else:
                print(f'  {k:28s} ' + ' | '.join(f'{t}: {v}' for t, v in zip(tags, vals)))
