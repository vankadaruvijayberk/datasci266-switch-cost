import re, sys
for path in sys.argv[1:]:
    t = open(path).read()
    print('=====', path.split('/')[-1], re.search(r'total seconds: [^\n]*', t).group(0), '|', re.search(r'RUNNER_STATUS[^\n]*', t).group(0))
    bl = re.split(r'\n=== ([\w-]+) ===', t)
    for i in range(1, len(bl), 2):
        p, b = bl[i], bl[i + 1]
        q = re.search(r'questions (\d+)', b).group(1)
        lo = re.search(r'LONGEST option scores ([\d.]+); the longest option other than "no correct answer" scores ([\d.]+)', b)
        def row(name):
            mm = re.search(r'\n  ' + re.escape(name) + r'\s+accuracy ([\d.]+) \[([\d.]+), ([\d.]+)\][^\n]*\n([^\n]*)', b)
            pk = re.search(r'picked "no correct answer" ([\d.]+)', mm.group(4))
            return mm.group(1), mm.group(2), mm.group(3), pk.group(1) if pk else '?'
        n, f, w = row('NO CONTEXT'), row('full dialogue'), row('WRONG DIALOGUE (full length)')
        k8, k32 = row('last 8 turns'), row('last 32 turns')
        g = re.search(r'\n  full dialogue\s+accuracy[^\n]*gain over no context ([\-\d.]+) \[([\-\d.]+), ([\-\d.]+)\]', b)
        print(f" {p:9s} q={q:3s} none {n[0]} [{n[1]},{n[2]}] pickE {n[3]} | full {f[0]} [{f[1]},{f[2]}] pickE {f[3]} | wrong {w[0]} pickE {w[3]} | k8 {k8[0]} k32 {k32[0]} | gain {g.group(1)} [{g.group(2)},{g.group(3)}] | longest content {lo.group(2)}")
