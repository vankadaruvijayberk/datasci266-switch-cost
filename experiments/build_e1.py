"""Builds the E1 notebook. Usage: python build_e1.py [out.ipynb]"""
import json, re, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
MD = """# CS-MECH E1: switch cost and representations
"""
CONFIG = """STUB = False
TAGS = ['qwen15b']
SLICES = ['miami', 'siarad', 'patagonia', 'lince']
LIMITS = {'N_CS': 4000, 'N_MONO_FIT': 5000, 'N_MONO_EVAL': 1500, 'N_XA': 7000, 'N_AUX': 5000, 'N_CTX': 2000}
CTX_K = [2, 8, 20]
DTYPE = 'float32'
CONDS = ['natural', 'within_block_shuffle', 'token_shuffle', 'constrained_block_permute']
FOLDS = 2
OUT_TAG = 'v1'
SEED = 0
HEADLESS = True
"""
def split(path):
    src = open(os.path.join(HERE, path), encoding='utf-8').read()
    parts = re.split(r'(?m)^# %% \[.*\]\n', src)
    return [p.rstrip() + '\n' for p in parts if p.strip()]
def cell(t, s, i):
    c = {'cell_type': t, 'id': f'e1{i:02d}', 'metadata': {}, 'source': s.splitlines(keepends=True)}
    if t == 'code': c.update(execution_count=None, outputs=[])
    return c
srcs = [('markdown', MD), ('code', CONFIG)] + [('code', s) for s in split('csx_lib.py') + split('e1_driver.py')]
nb = {'cells': [cell(t, s, i) for i, (t, s) in enumerate(srcs)],
      'metadata': {'accelerator': 'GPU', 'colab': {'name': 'csm_E1_core.ipynb', 'provenance': []},
                   'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
      'nbformat': 4, 'nbformat_minor': 5}
out = sys.argv[1] if len(sys.argv) > 1 else 'csm_E1_core.ipynb'
json.dump(nb, open(out, 'w'), indent=1)
for c in nb['cells']:
    if c['cell_type'] == 'code': compile(''.join(c['source']), 'cell', 'exec')
print('wrote', out, len(nb['cells']), 'cells', os.path.getsize(out), 'bytes')
