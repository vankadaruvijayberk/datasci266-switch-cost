"""Builds the E3N notebook. Usage: python build_e3n.py [out.ipynb]"""
import json, re, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
MD = """# CS-MECH E3n: null directions
"""
CONFIG = """STUB = False
TAGS = ['qwen15b']
SLICES = ['miami', 'siarad', 'patagonia', 'lince']
E1_TAG = 'v1'
N_CS = 4000
N_MONO = 1200
NULL_FRACS = [0.25, 0.5, 0.75]
N_RAND = 20
LAYER_FRACS = [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0]
FOLDS = 2
SEED = 0
DTYPE = 'float32'
TF32 = True
OUT_TAG = 'v1'
HEADLESS = True
"""
def split(path):
    src = open(os.path.join(HERE, path), encoding='utf-8').read()
    return [p.rstrip() + '\n' for p in re.split(r'(?m)^# %% \[.*\]\n', src) if p.strip()]
def cell(t, s, i):
    c = {'cell_type': t, 'id': f'en{i:02d}', 'metadata': {}, 'source': s.splitlines(keepends=True)}
    if t == 'code': c.update(execution_count=None, outputs=[])
    return c
e3_funcs = split('e3_driver.py')[0]
srcs = [('markdown', MD), ('code', CONFIG)] + [('code', s) for s in split('csx_lib.py') + [e3_funcs] + split('e3n_driver.py')]
nb = {'cells': [cell(t, s, i) for i, (t, s) in enumerate(srcs)],
      'metadata': {'accelerator': 'GPU', 'colab': {'name': 'csm_E3n_nulls.ipynb', 'provenance': []},
                   'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
      'nbformat': 4, 'nbformat_minor': 5}
out = sys.argv[1] if len(sys.argv) > 1 else 'csm_E3n_nulls.ipynb'
json.dump(nb, open(out, 'w'), indent=1)
for c in nb['cells']:
    if c['cell_type'] == 'code': compile(''.join(c['source']), 'cell', 'exec')
print('wrote', out, len(nb['cells']), 'cells', os.path.getsize(out), 'bytes')
