# %% [E2: behaviour]
import torch
import pyarrow as pa, pyarrow.parquet as pq

E2_CODE = 'e2-v7'
LABELS = {'digits': '12345', 'letters': 'ABCDE'}
_OPT_PREFIX = re.compile(r'^\s*\(?[A-Ea-e][.)]\s*')
_GOLD_MARK = re.compile(r'\s*(--|—|–)\s*सही[ंँ]?\s*$')
_NONE_OPT = re.compile(r'(कोई सह|कोई विकल्प नह|कोई उत्तर सही नह|tidak ada jawaban|babu amsa|no correct answer)', re.IGNORECASE)
PP_SHA256 = '4dbe853cfe258bb200ebc1a30b2902f92be64a5ac61bf853ae6c9fb2cb3d1435'
PP_ADDON = ['ha-en', 'su-id-en', 'jv-id-en', 'ar-dz-fr']

def ensure_pp(pack):
    if os.path.exists(f'{pack}/PP_MANIFEST.json'):
        return
    src = f'{ROOT}/data/cs_mech_pp_v1.tar.gz'
    if not os.path.exists(src):
        raise RuntimeError(f'PingPong add-on pack not found at {src}')
    raw = open(src, 'rb').read()
    sha = hashlib.sha256(raw).hexdigest()
    print('CHECK PingPong add-on sha256', 'OK' if sha == PP_SHA256 else f'MISMATCH got {sha}')
    if sha != PP_SHA256:
        raise RuntimeError('PingPong add-on checksum mismatch')
    tgz = f'{os.path.dirname(pack)}/pp.tar.gz'
    open(tgz, 'wb').write(raw)
    with tarfile.open(tgz) as t:
        t.extractall(os.path.dirname(pack))

def set_tf32(on):
    torch.backends.cuda.matmul.allow_tf32 = bool(on)
    torch.backends.cudnn.allow_tf32 = bool(on)

def clean_options(opts):
    out = [_GOLD_MARK.sub('', o) for o in opts]
    n_mark = sum(1 for a, b in zip(opts, out) if a != b)
    n_pre = 0
    if sum(1 for o in out if _OPT_PREFIX.match(o)) >= 4:
        n_pre = 1
        out = [_OPT_PREFIX.sub('', o) for o in out]
    return [o.strip() for o in out], n_pre, n_mark

def label_ids(tok, labels, style):
    ids = []
    if style == 'plain':
        fulls = [tok('x\nAnswer: ' + ch, add_special_tokens=False)['input_ids'] for ch in LABELS[labels]]
        if len({tuple(f[:-1]) for f in fulls}) != 1 or len({f[-1] for f in fulls}) != len(fulls):
            raise RuntimeError(f'labels {labels} are not single distinct tokens after "Answer: " in this tokenizer')
        return [[f[-1]] for f in fulls]
    for ch in LABELS[labels]:
        cand = []
        for form in (ch, ' ' + ch):
            p = tok(form, add_special_tokens=False)['input_ids']
            if len(p) == 1:
                cand.append(p[0])
        ids.append(sorted(set(cand)))
    return ids

def build_prompt(M, item, turns, rot, labels, style, max_tokens):
    order = [(i + rot) % 5 for i in range(5)]
    opts = [item['_opts'][i] for i in order]
    gold = order.index(item['gold_index'])
    lab = LABELS[labels]
    turns = list(turns)
    while True:
        body = ''
        if turns:
            body += 'Conversation:\n' + '\n'.join(f"{t['speaker']}: {t['text']}" for t in turns) + '\n\n'
        body += 'Question: ' + item['question'] + '\n' + '\n'.join(f'{lab[i]}. {o}' for i, o in enumerate(opts)) + '\n'
        if style == 'chat':
            what = 'number' if labels == 'digits' else 'letter'
            msg = [{'role': 'user', 'content': body + f'Answer with the {what} of the correct option only.'}]
            text = M['tok'].apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            ids = M['tok'](text, add_special_tokens=False)['input_ids']
        else:
            ids = [M['bos']] + M['tok'](body + 'Answer: ' + lab[0], add_special_tokens=False)['input_ids'][:-1]
        if len(ids) <= max_tokens or not turns:
            return ids, gold, len(turns)
        turns = turns[max(1, len(turns) // 8):]

def last_logits(M, ids, att):
    h = M['model'].model(input_ids=ids, attention_mask=att, use_cache=False)[0][:, -1]
    lg = M['head'](h).float()
    if M['softcap']:
        lg = torch.tanh(lg / M['softcap']) * M['softcap']
    return lg

@torch.no_grad()
def score_items(M, items, turn_lists, rot, labels, style, lids, max_tokens):
    enc = [build_prompt(M, it, tl, rot, labels, style, max_tokens) for it, tl in zip(items, turn_lists)]
    lens_ = [len(e[0]) for e in enc]
    rows, n_fallback = {}, 0
    def run(b):
        T = max(lens_[i] for i in b)
        ids = torch.full((len(b), T), M['pad'], dtype=torch.long)
        att = torch.zeros((len(b), T), dtype=torch.long)
        for r, i in enumerate(b):
            x = enc[i][0]
            ids[r, T - len(x):] = torch.tensor(x)
            att[r, T - len(x):] = 1
        lg = last_logits(M, ids.to(M['dev']), att.to(M['dev']))
        pr = torch.softmax(lg, dim=-1)
        out = {}
        for r, i in enumerate(b):
            sc = [float(lg[r, torch.tensor(c, device=M['dev'])].max()) for c in lids]
            if not all(np.isfinite(sc)):
                raise RuntimeError(f"non-finite label score for {items[i]['uid']}")
            mass = float(sum(pr[r, torch.tensor(c, device=M['dev'])].sum() for c in lids))
            none_pos = items[i].get('_none_pos', -1)
            gold = enc[i][1]
            pred = int(np.argmax(sc))
            out[i] = {'uid': items[i]['uid'], 'dialogue_id': str(items[i]['dialogue_id']), 'pair': items[i]['pair'], 'rot': rot,
                      'n_turns_used': enc[i][2], 'n_tokens': lens_[i], 'gold': gold, 'pred': pred, 'correct': int(pred == gold),
                      'margin': sc[gold] - max(s_ for j, s_ in enumerate(sc) if j != gold), 'label_mass': mass, 'scores': sc,
                      'pred_none': int(none_pos >= 0 and (pred + rot) % 5 == none_pos), 'digit_opts': int(items[i].get('_digit_opts', 0))}
        return out
    for batch in batches_by_budget(lens_, max_tokens=max(2000, min(12000, int(3.0e9 / M['V'] * 0.5))), max_items=8):
        try:
            rows.update(run(batch))
        except Exception as e:
            n_fallback += 1
            if M['dev'] == 'cuda':
                torch.cuda.empty_cache()
            for i in batch:
                rows.update(run([i]))
    if len(rows) != len(items):
        raise RuntimeError(f'{len(items) - len(rows)} of {len(items)} items were not scored')
    return [rows[i] for i in range(len(items))], n_fallback

def e2_grid(variant):
    native = 'chat' if variant == 'instruct' else 'plain'
    g = [(f'k{"full" if k is None else k}', k, 'digits', native, ROTATIONS) for k in CONTEXT_K]
    g.append(('wrong_dialogue', 'wrong', 'digits', native, ROTATIONS))
    g += [('letters_k0', 0, 'letters', native, ROTATIONS), ('letters_kfull', None, 'letters', native, ROTATIONS)]
    if variant == 'instruct':
        g += [('plain_k0', 0, 'digits', 'plain', ROTATIONS), ('plain_kfull', None, 'digits', 'plain', ROTATIONS)]
    return g

# %% [E2: main]
if STUB:
    N_ITEMS = 12
status, fail = 'done', ''
try:
    import transformers
    pack = ensure_pack()
    if any(p in PP_ADDON for p in PAIRS_E2):
        ensure_pp(pack)
    for tag in TAGS:
        t_tag = time.time()
        out_dir = f'{ROOT}/results/E2_behaviour/{OUT_TAG}/{tag}' + ('_stub' if STUB else '')
        os.makedirs(out_dir, exist_ok=True)
        M = load_model(tag, STUB)
        variant = M['spec']['variant']
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
        max_tokens = 256 if STUB else MAX_TOKENS
        grid = e2_grid(variant)
        fp = hashlib.sha256(json.dumps({'code': E2_CODE, 'tf32': bool(TF32), 'grid': [(a, str(b), c, d, e) for a, b, c, d, e in grid], 'pairs': PAIRS_E2,
                                        'n_items': N_ITEMS, 'max_tokens': max_tokens, 'model': M['spec']['name'], 'variant': variant,
                                        'dtype': M['dtype'], 'pack': PACK_SHA256}, sort_keys=True).encode()).hexdigest()
        fp_path = f'{out_dir}/fingerprint_E2.json'
        if os.path.exists(fp_path) and json.load(open(fp_path))['sha256'] != fp:
            raise RuntimeError('refusing to resume E2: code, settings or precision differ from the run that wrote this folder. Use a new OUT_TAG.')
        json.dump({'sha256': fp}, open(fp_path, 'w'))
        x = torch.tensor([[M['bos']] + M['tok']('Question: which one ?\n1. this\n2. that\nAnswer:', add_special_tokens=False)['input_ids']], device=M['dev'])
        set_tf32(False)
        l32 = last_logits(M, x, torch.ones_like(x))
        set_tf32(TF32)
        ltf = last_logits(M, x, torch.ones_like(x))
        print(f'CHECK precision: TF32 is {"on" if TF32 else "off"}; largest change in a last-position logit against plain float32 = {float((ltf - l32).abs().max()):.5f}, same top token: {bool((ltf.argmax(-1) == l32.argmax(-1)).all())}')
        worst = float((ltf - M['model'](input_ids=x, use_cache=False).logits[:, -1].float()).abs().max())
        print(f"CHECK last-position logits [{'PASS' if worst < 0.1 else 'FAIL'}]: max difference from the model's own logits = {worst:.4f}")
        if worst >= 0.1:
            raise RuntimeError('last-position logits do not match the model')
        lid = {(s_, st): label_ids(M['tok'], s_, st) for s_ in LABELS for st in ('plain', 'chat')}
        log('model', M['spec']['name'], variant, 'label token ids', lid)
        if any(len(c) == 0 for s_ in lid.values() for c in s_):
            raise RuntimeError('an option label is not a single token in this tokenizer')
        n_fb = 0
        lines = [f'E2 behaviour report for {tag} ({M["spec"]["name"]}, {variant}), analysis owner: {M["spec"]["owner"]}',
                 f'stub={STUB}  context_k={CONTEXT_K}  rotations={ROTATIONS}  max_tokens={max_tokens}  gpu={gpu}  dtype={M["dtype"]}  tf32={bool(TF32)}  code={E2_CODE}',
                 'Task: five-option multiple choice about a natural code-switched dialogue (PingPong). Metric: accuracy, averaged',
                 'over all rotations of the option order. Intervals are 95% bootstraps resampling dialogues (99 per pair).',
                 'Every row carries its baselines: chance 0.20, and the NO CONTEXT accuracy of the same model and prompt.',
                 'Options are labelled 1-5 (speakers are named A-E, so letter labels collide with the dialogue); the letter-label',
                 'rows show how much that matters. Instruction-tuned variants use their chat template in the main rows and are',
                 'also run on the plain prompt, so the comparison with the base model can be made on identical input.',
                 'The context ladder keeps the LAST K turns, so a question about the start of a dialogue loses its evidence',
                 'first; read the ladder as "how much of the dialogue the model needs", not as a pure length effect.',
                 'What the first attempt taught: letter labels A-E are also the speaker names, so the answer token was the token',
                 'that starts most dialogue lines; and scoring a digit right after "Answer:" put no probability on any label,',
                 'because this tokenizer writes a space first. Labels are now digits, tokenised in place, and the probability',
                 'the model puts on the five labels is printed in every row.',
                 'Comparison target: the accuracies the PingPong paper reports for open models (set beside these in the cross-model table).']
        for pair in PAIRS_E2:
            items = [it for it in read_jsonl(f'{pack}/pingpong_{pair}.jsonl') if it['usable_mcq']]
            n_pre = n_mark = 0
            for it in items:
                it['_opts'], a_, b_ = clean_options(it['options'])
                n_pre += a_; n_mark += b_
                it['_digit_opts'] = int(any(re.fullmatch(r'\s*[1-5]\s*', o) for o in it['_opts']))
            top_opt, top_n = collections.Counter(o for it in items for o in set(it['_opts'])).most_common(1)[0]
            none_fixed = top_opt if top_n >= 0.5 * len(items) else None
            for it in items:
                none = [j for j, o in enumerate(it['_opts']) if o == none_fixed or _NONE_OPT.search(o)]
                it['_none_pos'] = none[0] if none else -1
                it['_letter_opts'] = int(any(re.fullmatch(r'[A-Ea-e]', o) for o in it['_opts']))
            n_dup = sum(1 for it in items if len(set(it['_opts'])) != 5)
            items = [it for it in items if len(set(it['_opts'])) == 5]
            if N_ITEMS:
                items = items[:N_ITEMS]
            dlg = {}
            for it in items:
                dlg.setdefault(str(it['dialogue_id']), it['turns'])
            dkeys = list(dlg)
            if len(dkeys) < 2:
                raise RuntimeError('fewer than two dialogues: the wrong-dialogue baseline needs another conversation (raise N_ITEMS)')
            dlen = {k: sum(len(t['text']) for t in v) for k, v in dlg.items()}
            wrong = {k: dlg[min((o for o in dkeys if o != k), key=lambda o: abs(dlen[o] - dlen[k]))] for k in dkeys}
            frames = {}
            for name, k, labels, style, rots in grid:
                parts = []
                for rot in rots:
                    path = f'{out_dir}/mcq_{pair}_{name}_rot{rot}.parquet'
                    if not os.path.exists(path):
                        if k == 'wrong':
                            tl = [wrong[str(it['dialogue_id'])] for it in items]
                        else:
                            tl = [it['turns'] if k is None else (it['turns'][-k:] if k > 0 else []) for it in items]
                        rows, nf = score_items(M, items, tl, rot, labels, style, lid[(labels, style)], max_tokens)
                        n_fb += nf
                        df = pd.DataFrame(rows).assign(cell=name, labels=labels, style=style)
                        df.to_parquet(path + '.tmp'); os.replace(path + '.tmp', path)
                    parts.append(pd.read_parquet(path))
                frames[name] = pd.concat(parts, ignore_index=True)
            n_none = sum(1 for it in items if it['_none_pos'] >= 0)
            n_none_gold = sum(1 for it in items if it['_none_pos'] == it['gold_index'])
            lines.append(f'  option cleaning: letter prefixes stripped from {n_pre} questions, a "correct" mark removed from {n_mark} options; '
                         f'{n_dup} questions dropped for duplicate options; {sum(it["_digit_opts"] for it in items)} questions have a bare digit 1-5 as an option text (digit labels collide there); '
                         f'{sum(it["_letter_opts"] for it in items)} have a bare speaker letter as an option text (the letter-label row collides there)')
            lines.append(f'  "no correct answer" wording in this pair: {none_fixed!r}')
            gold_counts = collections.Counter(it['gold_index'] for it in items)
            lines.append(f'\n=== {pair} ===  questions {len(items)}  dialogues {len(dkeys)}')
            n_long = sum(1 for it in items if len(it['_opts'][it['gold_index']]) == max(len(o) for o in it['_opts']))
            n_long_real = sum(1 for it in items if it['gold_index'] == max((j for j in range(5) if j != it['_none_pos']), key=lambda j: len(it['_opts'][j])))
            lines.append(f'  DATA PATTERN: always picking the LONGEST option scores {n_long / max(1, len(items)):.3f}; the longest option other than "no correct '
                         f'answer" scores {n_long_real / max(1, len(items)):.3f}. Where this is far above 0.2 the answer leaks through option length, and the')
            lines.append(f'    NO CONTEXT row is the baseline that absorbs it: read every accuracy as its gain over NO CONTEXT.')
            lines.append(f'  baselines that need no model: chance 0.200; most common gold position {max(gold_counts.values()) / max(1, len(items)):.3f}; '
                         f'informed chance {((n_none - n_none_gold) / 4 + (len(items) - n_none + n_none_gold) / 5) / max(1, len(items)):.3f} '
                         f'(a "no correct answer" option is present in {n_none} questions and correct in {n_none_gold})')
            def acc(df):
                per_q = df.groupby('uid').agg(c=('correct', 'mean'), d=('dialogue_id', 'first'))
                return cluster_boot(per_q.c.values, per_q.d.values), per_q
            def paired(df_a, df_b):
                a, pa_ = acc(df_a); b, pb_ = acc(df_b)
                common = pa_.index.intersection(pb_.index)
                return cluster_boot((pa_.c[common] - pb_.c[common]).values, pa_.d[common].values)
            base_name = {'digits/chat': 'k0', 'digits/plain': 'k0' if variant != 'instruct' else 'plain_k0', 'letters/chat': 'letters_k0', 'letters/plain': 'letters_k0'}
            for name, k, labels, style, rots in grid:
                d = frames[name]
                t, _ = acc(d)
                b0 = frames.get(base_name.get(f'{labels}/{style}', 'k0'))
                label = {'k0': 'NO CONTEXT', 'kfull': 'full dialogue', 'wrong_dialogue': 'WRONG DIALOGUE (full length)', 'letters_k0': 'letter labels, NO CONTEXT',
                         'letters_kfull': 'letter labels, full dialogue', 'plain_k0': 'plain prompt, NO CONTEXT', 'plain_kfull': 'plain prompt, full dialogue'}.get(name, f'last {k} turns')
                same = d.groupby('uid').correct.agg(lambda v: float(v.min() == v.max())).mean()
                gain = '' if (b0 is None or b0 is d) else f'   gain over no context {fmt_ci(paired(d, b0))}'
                b0s = f'{acc(b0)[0][0]:.3f}' if b0 is not None else 'not run'
                nd = d[d.digit_opts == 0]
                lines.append(f'  {label:30s} accuracy {fmt_ci(t[0:3])}  (chance 0.200; no context {b0s}){gain}'
                             + (f'   without the digit-option questions {nd.groupby("uid").correct.mean().mean():.3f}' if labels == 'digits' and len(nd) < len(d) else ''))
                lm = d.label_mass.mean()
                lines.append(f'  {"":30s} same outcome under every option order {same:.2f} | probability on the five labels {lm:.2f}'
                             f'{" [LOW: the model is not answering in this format]" if lm < 0.2 else ""} | '
                             f'tokens {d.n_tokens.mean():.0f} | turns used {d.n_turns_used.mean():.0f} | picked "no correct answer" {d.pred_none.mean():.2f} | predicted positions '
                             f'{dict(sorted(collections.Counter(int(p) + 1 for p in d.pred).items()))}')
            if 'kfull' in frames and 'wrong_dialogue' in frames:
                lines.append(f'  full dialogue minus WRONG DIALOGUE (the right evidence against a dialogue of similar length about something else): {fmt_ci(paired(frames["kfull"], frames["wrong_dialogue"]))}')
        lines.append(f'\ntotal seconds: {time.time() - t_tag:.0f}   batches redone item by item: {n_fb}')
        open(f'{out_dir}/report_E2_{tag}.txt', 'w').write('\n'.join(lines) + '\n')
        print('\n'.join(lines))
        cfg = {'experiment': 'E2_behaviour', 'code': E2_CODE, 'tag': tag, 'model': M['spec'], 'stub': STUB, 'context_k': CONTEXT_K, 'rotations': ROTATIONS,
               'pairs': PAIRS_E2, 'max_tokens': max_tokens, 'out_tag': OUT_TAG, 'tf32': bool(TF32)}
        run = dict(cfg, config_hash=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8], owner=M['spec']['owner'],
                   finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), gpu=gpu, dtype=M['dtype'],
                   runtime_s=round(time.time() - t_tag), torch=torch.__version__, transformers=transformers.__version__, batch_fallbacks=n_fb)
        json.dump(run, open(f'{out_dir}/run.json', 'w'), indent=1, default=str)
        with open(f'{ROOT}/results/runs.jsonl', 'a') as fh:
            fh.write(json.dumps(run, default=str) + '\n')
        open(f'{out_dir}/NOTES.md', 'w').write('\n'.join([
            f'# E2 behaviour outputs for {tag}', '', f'Folder: results/E2_behaviour/{OUT_TAG}/{tag}', '',
            f'- `report_E2_{tag}.txt`: accuracy by context length with baselines in the same row',
            '- `mcq_<pair>_<cell>_rot<R>.parquet`: one row per question: gold, pred, correct, margin, the five label scores, probability on the labels',
            '  cells: k0 / k8 / k32 / kfull (context ladder), wrong_dialogue, letters_*, plain_* (instruct only)',
            '- `run.json`: ledger entry', '', 'Bundle globs: `mcq_*.parquet`, `run.json`, `report_*.txt`']) + '\n')
        del M
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
except Exception as e:
    status, fail = 'failed', repr(e)[:200]
    traceback.print_exc()
print('RUNNER_STATUS:', status, fail)
if status != 'done':
    raise RuntimeError('E2 failed: ' + fail)
