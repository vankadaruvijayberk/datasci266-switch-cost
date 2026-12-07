# Switch Cost in Language Models

How much does a language switch cost a language model, and what inside the model produces that cost?
We measure the surprisal of the first word after a switch in natural code-switched speech and tweets,
intervene on a language direction in the residual stream, and compare the cost with human articulation rate.

Vijay Vankadaru and Luan Ye, UC Berkeley. DATASCI 266 final project.

Final paper: [`paper/final_paper.pdf`](paper/final_paper.pdf)

Final presentation: [`presentation/final_presentation.pdf`](presentation/final_presentation.pdf) (slides as PDF) and
[`presentation/final_presentation.pptx`](presentation/final_presentation.pptx)

## Layout

```
data/          raw BangorTalk files, processed files, and the scripts that build them
experiments/   experiment code, notebook builders, Colab runner
analysis/      extra analyses from the result files
results/       tables, run logs and per-item files behind the paper
paper/         final paper (PDF and LaTeX source), table and figure scripts, figures
presentation/  final presentation slides
```

## Models

Gemma-2-2b and Qwen2.5-1.5B, each as a base model, an instruction-tuned model and a randomly initialized copy.
Larger base models: Gemma-2-9b and Qwen2.5-7B.

## Data

| Corpus | Pair | Source |
|---|---|---|
| Miami, Siarad, Patagonia | eng-spa, cym-eng, cym-spa | BangorTalk (Deuchar et al., 2014) |
| LinCE | eng-hin | LinCE (Aguilar et al., 2020) |
| PingPong | six pairs | PingPong (Farhansyah et al., 2026) |

```
data/raw/bangor/         BangorTalk downloads (word-level TSVs and CHAT transcripts)
data/processed/bangor/   utterance files built from them (gzipped JSONL) and the matched pairs
data/scripts/            build and export scripts
```

The BangorTalk files are redistributed under GPL v3 or later (see `data/README.md`). LinCE and PingPong are
not in this repo. Download them from their sources.

To rebuild, unpack and arrange the raw files as

```
<raw_root>/extract/<corpus>/<corpus>/*_cgwords.tsv    from data/raw/bangor/<corpus>_tsvs.tar.gz
<raw_root>/extract/<corpus>_chats/<corpus>/*.cha      from data/raw/bangor/<corpus>_chats.tar.gz
<raw_root>/raw_hf/data/train-*.parquet                LinCE word tags
<raw_root>/raw_hf_mt/data/train-*.parquet             LinCE parallel
<raw_root>/raw_pingpong/<subset>/test-*.csv           PingPong
```

Then build the data pack:

```
cd data/scripts
python build_all.py <raw_root> <out_dir>
python validate.py <out_dir>
python export_pack.py <raw_root> <pack_dir>
```

`export_ctx.py` and `export_pp.py` add the earlier conversation turns and the other PingPong pairs.

## Experiments

| ID | Question | Driver |
|---|---|---|
| E1 | Switch cost and how it fades over the next words | `e1_driver.py` |
| E2 | Dialogue benchmark accuracy | `e2_driver.py` |
| E3 | Intervention on the language direction | `e3_driver.py` |
| E3n | Null and random directions | `e3n_driver.py` |
| E4 | Moved-switch control | `e4_driver.py` |
| E9 | Tables across models | `e9_driver.py` |

Each notebook is generated from `csx_lib.py` and its driver:

```
cd experiments
python build_e1.py csm_E1_core.ipynb
```

We ran the notebooks on Colab through a job queue on Google Drive. `build_runner.py` builds the runner
notebook, which needs `HF_TOKEN` in Colab secrets for the Gemma weights. One job runs one model:

```json
{"job_id": "E1_qwen15b", "notebook": "csm_E1_core.ipynb", "parameters": {"TAGS": ["qwen15b"]},
 "output_dir": "results/E1_core/v1/qwen15b", "priority": 10, "max_hours": 4, "gpu_required": true}
```

Set `STUB = True` to run any notebook end to end on a tiny random model.

## Paper tables and figures

```
cd paper
python make_tables.py
python make_figs.py ../results/tables final2_
python make_method_fig.py
python make_fig_options.py
```

The paper uses `fig1_A_wide` and `fig_depth_A_two_sets` from `make_fig_options.py`.

`make_tables.py` writes `paper/gen/`. The analyses in `analysis/` read `paper/gen/values.json` and write to
`results/analysis/`.
