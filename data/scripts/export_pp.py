import json, sys, os, tarfile, hashlib, collections
data, pack, out = sys.argv[1:4]
os.makedirs(f'{out}/pack', exist_ok=True)
ref = json.loads(open(f'{pack}/pingpong_id-en.jsonl', encoding='utf-8').readline())
keys = list(ref.keys())
stats = {}
for pair in ('ha-en', 'su-id-en', 'jv-id-en', 'ar-dz-fr'):
    n = collections.Counter()
    with open(f'{out}/pack/pingpong_{pair}.jsonl', 'w', encoding='utf-8') as fh:
        for line in open(f'{data}/pingpong/{pair}.jsonl', encoding='utf-8'):
            it = json.loads(line)
            row = {k: it[k] for k in keys}
            assert isinstance(row['options'], list) and len(row['options']) == 5 and isinstance(row['turns'], list)
            assert set(row['turns'][0].keys()) == set(ref['turns'][0].keys()), row['turns'][0].keys()
            fh.write(json.dumps(row, ensure_ascii=False) + '\n')
            n['items'] += 1; n['usable'] += int(bool(row['usable_mcq']))
    stats[pair] = dict(n)
json.dump(stats, open(f'{out}/pack/PP_MANIFEST.json', 'w'), indent=1)
tgz = f'{out}/cs_mech_pp_v1.tar.gz'
with tarfile.open(tgz, 'w:gz') as t:
    for f in sorted(os.listdir(f'{out}/pack')):
        t.add(f'{out}/pack/{f}', arcname=f'pack/{f}')
print(stats, tgz, os.path.getsize(tgz), hashlib.sha256(open(tgz, 'rb').read()).hexdigest())
