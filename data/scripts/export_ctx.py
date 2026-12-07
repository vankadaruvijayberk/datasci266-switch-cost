import json, sys, os, tarfile, hashlib, ast, collections
data, pack, out = sys.argv[1:4]
os.makedirs(f'{out}/pack', exist_ok=True)
stats = {}
for sl in ('miami', 'siarad', 'patagonia'):
    in_pack = {}
    for kind in ('cs', 'mono'):
        in_pack[kind] = {json.loads(l)['uid'] for l in open(f'{pack}/bangor_{sl}_{kind}.jsonl', encoding='utf-8')}
    n = collections.Counter()
    with open(f'{out}/pack/bangor_{sl}_ctx.jsonl', 'w', encoding='utf-8') as fh:
        for kind in ('cs', 'mono'):
            for line in open(f'{data}/bangor/{sl}_{kind}.jsonl', encoding='utf-8'):
                it = json.loads(line)
                ctx = it.get('context') or []
                if isinstance(ctx, str):
                    ctx = ast.literal_eval(ctx)
                if it['uid'] not in in_pack[kind]:
                    n[kind + '_not_in_pack'] += 1
                    continue
                turns = [{'s': t.get('speaker', ''), 't': t['text']} for t in ctx if t.get('text')]
                fl = lambda v: None if v in (None, '') else round(float(v), 4)
                fh.write(json.dumps({'uid': it['uid'], 'kind': kind, 'file': it['file'], 'ctx_frac_a': fl(it.get('context_frac_a')),
                                     'ctx_frac_b': fl(it.get('context_frac_b')), 'turns': turns}, ensure_ascii=False) + '\n')
                n[kind] += 1; n[kind + '_turns'] += len(turns); n[kind + '_full20'] += int(len(turns) >= 20)
    stats[sl] = dict(n)
json.dump(stats, open(f'{out}/pack/CTX_MANIFEST.json', 'w'), indent=1)
tgz = f'{out}/cs_mech_ctx_v1.tar.gz'
with tarfile.open(tgz, 'w:gz') as t:
    for f in sorted(os.listdir(f'{out}/pack')):
        ti = t.gettarinfo(f'{out}/pack/{f}', arcname=f'pack/{f}'); ti.mtime = 0; ti.uid = ti.gid = 0; ti.uname = ti.gname = ''
        t.addfile(ti, open(f'{out}/pack/{f}', 'rb'))
print(json.dumps(stats, indent=1)); print(tgz, os.path.getsize(tgz), hashlib.sha256(open(tgz, 'rb').read()).hexdigest())
