"""Builds the E4 notebook. Usage: python build_e4.py [out.ipynb]"""
import json, re, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
MD = """# CS-MECH E4: moved-switch control
"""
CONFIG = """STUB = False
TAGS = ['qwen15b']
SLICES = ['miami', 'siarad', 'patagonia', 'lince']
E1_TAG = 'v1'
N_MONO_PER_LANG = 1500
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
    c = {'cell_type': t, 'id': f'e4{i:02d}', 'metadata': {}, 'source': s.splitlines(keepends=True)}
    if t == 'code': c.update(execution_count=None, outputs=[])
    return c
srcs = [('markdown', MD), ('code', CONFIG)] + [('code', s) for s in split('csx_lib.py') + split('e4_driver.py')]
nb = {'cells': [cell(t, s, i) for i, (t, s) in enumerate(srcs)],
      'metadata': {'accelerator': 'GPU', 'colab': {'name': 'csm_E4_relocation.ipynb', 'provenance': []},
                   'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
      'nbformat': 4, 'nbformat_minor': 5}
out = sys.argv[1] if len(sys.argv) > 1 else 'csm_E4_relocation.ipynb'
json.dump(nb, open(out, 'w'), indent=1)
for c in nb['cells']:
    if c['cell_type'] == 'code': compile(''.join(c['source']), 'cell', 'exec')
print('wrote', out, len(nb['cells']), 'cells', os.path.getsize(out), 'bytes')
