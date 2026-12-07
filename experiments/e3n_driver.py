# %% [E3n: nulls]
NULL_CODE = 'e3n-v1'

class SteerRec(Steer):
    def fn(self, mod, inp, out):
        if self.cfg is None:
            return None
        x = out[0] if isinstance(out, (tuple, list)) else out
        read, mid, write, scale, mask = self.cfg
        c = ((x.float() - mid) * read).sum(-1)
        self.moved = float(((scale * c).abs() * mask).sum() / mask.sum().clamp(min=1) / x.float().norm(dim=-1).mean())
        x2 = x - ((scale * c * mask).unsqueeze(-1) * write).to(x.dtype)
        return ((x2,) + tuple(out[1:])) if isinstance(out, (tuple, list)) else x2

@torch.no_grad()
def run_nulls(M, items, encs, targets, dirs, layers, steer, kind, meta):
    dev = M['dev']
    lengths = [len(encs[t['si']]['ids']) for t in targets]
    d_all = torch.tensor(dirs['d'], device=dev).float()
    mid_all = torch.tensor(dirs['mid'], device=dev).float()
    d0_all = torch.tensor(dirs['d0'], device=dev).float()
    unit = lambda v: v / v.norm().clamp(min=1e-8)
    recs, pcs = [], {}
    for batch in batches_by_budget(lengths, max_tokens=E3_TOKENS, max_items=E3_ITEMS):
        T = max(lengths[i] for i in batch)
        ids = torch.full((len(batch), T), M['pad'], dtype=torch.long)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        mask = torch.zeros((len(batch), T))
        for r, i in enumerate(batch):
            t = targets[i]
            x = encs[t['si']]['ids']
            ids[r, :len(x)] = torch.tensor(x); att[r, :len(x)] = 1
            mask[r, t['all']] = 1.0
        ids, att, mask = ids.to(dev), att.to(dev), mask.to(dev)
        tg_rows = [(r, targets[i]) for r, i in enumerate(batch)]
        steer.cfg = None
        steer.detach()
        clean_w, _ = target_surprisal(M, ids, att, tg_rows)
        if not pcs:
            n = min(len(batch), 64)
            hs = M['model'].model(input_ids=ids[:n], attention_mask=att[:n], use_cache=False, output_hidden_states=True).hidden_states
            for ly in layers:
                dh = unit(d_all[ly])
                X = hs[ly][mask[:n] > 0].float() - mid_all[ly]
                X = X - (X @ dh).unsqueeze(-1) * dh
                X = X - X.mean(0, keepdim=True)
                _, _, V = torch.pca_lowrank(X, q=min(4, X.shape[0] - 1), center=False)
                pcs[ly] = unit(V[:, 0] - (V[:, 0] @ dh) * dh)
            del hs
        for ly in layers:
            steer.attach(M['layers'][ly - 1])
            dh, mid = unit(d_all[ly]), mid_all[ly]
            d0h = unit(d0_all[ly] - (d0_all[ly] @ dh) * dh)
            g = torch.Generator().manual_seed(1000 * SEED + ly)
            R = torch.randn(N_RAND, M['D'], generator=g).to(dev)
            R = R - (R @ dh).unsqueeze(-1) * dh
            R = R / R.norm(dim=-1, keepdim=True)
            runs = [('real', dh, dh)] + [(f'rand{k:02d}', dh, R[k]) for k in range(N_RAND)] + [('arb', dh, d0h), ('pc1_self', pcs[ly], pcs[ly]), ('arb_self', d0h, d0h)]
            for name, read, write in runs:
                steer.cfg = (read, mid, write, 2.0, mask)
                w, _ = target_surprisal(M, ids, att, tg_rows)
                for r, i in enumerate(batch):
                    t = targets[i]
                    it = items[t['si']]
                    recs.append(dict(meta, uid=it['uid'], file=str(it.get('file', '')), kind=kind, lang=t['lang'], prev_lang=t['prev_lang'], layer=ly,
                                     direction=name, clean=float(clean_w[r]), steered=float(w[r]), moved=steer.moved))
            steer.cfg = None
        steer.detach()
    return recs

def summarize_nulls(df, L, lines, slice_name):
    P = lines.append
    la, lb = PAIRS[slice_name]
    P(f'\n=== {slice_name} ({la}-{lb}) ===')
    df = df.assign(delta=df.steered - df.clean)
    for kind, title in (('cs', 'SWITCH targets (E3 prediction for the real flip: negative)'), ('mono', 'NO SWITCH, monolingual targets (prediction for the real flip: positive)')):
        d = df[df.kind == kind]
        if not len(d):
            continue
        P(f'  {title}; {d.uid.nunique()} targets in {d.file.nunique()} conversations')
        for ly in sorted(d.layer.unique()):
            g = d[d.layer == ly]
            def row(name):
                x = g[g.direction == name]
                return cluster_boot(x.delta.values, x.file.values, n=300), float(x.moved.mean())
            real, mv = row('real')
            rmeans = np.array([g[g.direction == n].delta.mean() for n in sorted(set(g.direction)) if n.startswith('rand')])
            beyond = int((rmeans <= real[0]).sum()) if kind == 'cs' else int((rmeans >= real[0]).sum())
            arb, _ = row('arb'); pc, pmv = row('pc1_self'); ab, amv = row('arb_self')
            P(f'    L{ly:<2d} ({ly / L:4.0%})  real {real[0]:+.2f} [{real[1]:+.2f}, {real[2]:+.2f}]   '
              f'{len(rmeans)} random directions, same distance: mean {rmeans.mean():+.2f}, range {rmeans.min():+.2f} to {rmeans.max():+.2f}, '
              f'{beyond} of {len(rmeans)} as extreme as real   arbitrary-label direction, same distance {arb[0]:+.2f}')
            P(f'                 reflection along the top non-language component {pc[0]:+.2f} [{pc[1]:+.2f}, {pc[2]:+.2f}]   '
              f'along the arbitrary-label direction {ab[0]:+.2f} [{ab[1]:+.2f}, {ab[2]:+.2f}]   '
              f'distance moved per token, share of the residual norm: real {mv:.3f}, top component {pmv:.3f}, arbitrary-label {amv:.3f}')

# %% [E3n: main]
if STUB:
    N_CS, N_MONO, N_RAND = 60, 80, 3
status, fail = 'done', ''
try:
    import transformers
    pack = ensure_pack()
    for tag in TAGS:
        t_tag = time.time()
        sfx = '_stub' if STUB else ''
        out_dir = f'{ROOT}/results/E3_nulls/{OUT_TAG}/{tag}{sfx}'
        e1_dir = f'{ROOT}/results/E1_core/{E1_TAG}/{tag}{sfx}'
        os.makedirs(out_dir, exist_ok=True)
        M = load_model(tag, STUB)
        L = M['L']
        layers = sorted({max(1, int(round(f * L))) for f in NULL_FRACS})
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
        set_tf32(TF32)
        steer = SteerRec()
        lines = [f'E3n null-direction report for {tag} ({M["spec"]["name"]}, {M["spec"]["variant"]}), analysis owner: {M["spec"]["owner"]}',
                 f'stub={STUB}  layers={layers} of {L}  n_cs={N_CS}  n_mono={N_MONO}  n_rand={N_RAND}  seed={SEED}  directions from E1 tag {E1_TAG}  gpu={gpu}  tf32={bool(TF32)}  code={NULL_CODE}',
                 'Metric: change in surprisal (bits) of the target word when every context token is moved at one layer. "real" is the',
                 'E3 flip along the language direction. Baselines in the same row: random unit directions orthogonal to it that move',
                 'every token by exactly the same distance; and two reflections along non-language directions (the top principal',
                 'component of the context residuals once the language direction is removed, and the arbitrary-label direction).',
                 'Intervals are 95% conversation-clustered bootstraps. Targets and items are the same as in E3.']
        for sl in SLICES:
            la, lb = PAIRS[sl]
            prefix = 'lince' if sl == 'lince' else f'bangor_{sl}'
            path = f'{out_dir}/nulls_{sl}.parquet'
            try:
                if not os.path.exists(path):
                    cs_all = read_jsonl(f'{pack}/{prefix}_cs.jsonl')
                    mono_all = [m for m in read_jsonl(f'{pack}/{prefix}_mono.jsonl') if m['class'].replace('mono_', '') in (la, lb)]
                    rng = random.Random(SEED)
                    rng.shuffle(cs_all); rng.shuffle(mono_all)
                    cs_all = cs_all[:N_CS]
                    recs = []
                    for fold in range(FOLDS):
                        dpath = f'{e1_dir}/dirs_{sl}_f{fold}.npz'
                        if not os.path.exists(dpath):
                            raise FileNotFoundError(f'{dpath} not found: run E1 for {tag} with OUT_TAG={E1_TAG} first')
                        dirs = dict(np.load(dpath))
                        cs_f = [it for it in cs_all if fold_of(it['file'], FOLDS) == fold]
                        mo_f = []
                        for l in (la, lb):
                            mo_f += [it for it in mono_all if fold_of(it['file'], FOLDS) == fold and it['class'] == f'mono_{l}'][:N_MONO // FOLDS]
                        req = lambda its: [[l not in ('PUNCT', 'SYMBOL') for l in it['langids']] for it in its]
                        enc_c = encode_items(M['tok'], [it['tokens'] for it in cs_f], M['bos'], req(cs_f))
                        enc_m = encode_items(M['tok'], [it['tokens'] for it in mo_f], M['bos'], req(mo_f))
                        tc = pick_targets(cs_f, enc_c, la, lb, 'cs', rng)
                        tm = pick_targets(mo_f, enc_m, la, lb, 'mono', rng, [t['k'] for t in tc])
                        recs += run_nulls(M, cs_f, enc_c, tc, dirs, layers, steer, 'cs', {'slice': sl, 'fold': fold})
                        recs += run_nulls(M, mo_f, enc_m, tm, dirs, layers, steer, 'mono', {'slice': sl, 'fold': fold})
                        log(sl, f'f{fold}', 'targets', len(tc), 'cs,', len(tm), 'mono', f'{time.time() - t_tag:.0f}s')
                    pd.DataFrame(recs).to_parquet(path + '.tmp'); os.replace(path + '.tmp', path)
                summarize_nulls(pd.read_parquet(path), L, lines, sl)
            except Exception as e:
                lines.append(f'\n=== {sl} === FAILED: {e!r}')
                status, fail = 'failed', f'slice {sl} failed'
                traceback.print_exc()
        lines.append(f'\ntotal seconds: {time.time() - t_tag:.0f}')
        open(f'{out_dir}/report_E3n_{tag}.txt', 'w').write('\n'.join(lines) + '\n')
        print('\n'.join(lines))
        cfg = {'experiment': 'E3_nulls', 'code': NULL_CODE, 'tag': tag, 'model': M['spec'], 'stub': STUB, 'layers': layers, 'n_cs': N_CS, 'n_mono': N_MONO,
               'n_rand': N_RAND, 'slices': SLICES, 'seed': SEED, 'e1_tag': E1_TAG, 'out_tag': OUT_TAG, 'tf32': bool(TF32)}
        run = dict(cfg, owner=M['spec']['owner'], finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), gpu=gpu,
                   runtime_s=round(time.time() - t_tag), torch=torch.__version__, transformers=transformers.__version__)
        json.dump(run, open(f'{out_dir}/run.json', 'w'), indent=1, default=str)
        open(f'{out_dir}/NOTES.md', 'w').write('\n'.join([
            f'# E3n null-direction outputs for {tag}', '', f'Folder: results/E3_nulls/{OUT_TAG}/{tag}', '',
            f'- `report_E3n_{tag}.txt`: the real flip next to random, arbitrary-label and top-component directions, per layer',
            '- `nulls_<slice>.parquet`: one row per target word x layer x direction: clean and steered surprisal, distance moved',
            '- `run.json`: settings', '', 'Bundle globs: `nulls_*.parquet`, `run.json`, `report_*.txt`']) + '\n')
        del M
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
except Exception as e:
    status, fail = 'failed', repr(e)[:200]
    traceback.print_exc()
print('RUNNER_STATUS:', status, fail)
if status != 'done':
    raise RuntimeError('E3n failed: ' + fail)
