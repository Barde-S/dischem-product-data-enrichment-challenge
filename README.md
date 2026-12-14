# Dis-Chem Product Data Enrichment Challenge: pipeline code

Author: Shuaibu Sani Barde. Zindi Dis-Chem Product Data Enrichment Challenge, November and December 2026.

This package holds the pipeline that produced my submissions. It fills ten product fields for each of the 1,157 masked Test records: three text fields (`online_name`, `short_description`, `long_description`) and seven structured fields (ingredients, storage, variant attributes, specifications, weight, dimensions, nutrition). It uses rules plus one open-weight model, Qwen3.5-4B, run locally on one GPU. Best public leaderboard score: **0.636963** (upload 10).

No challenge data are included. The fixtures in `tests/fixtures/` are hand-made.

## Contents

| Path | What it holds |
|---|---|
| `src/dischem/run.py` | The pipeline command: one command turns the raw files into a submission |
| `src/dischem/baseline.py`, `parse.py`, `quantity.py` | Rules: fields filled from one record, parsing of the specification, description and nutrition cells, net contents and pack counts |
| `src/dischem/prompts.py`, `text_stage.py`, `llm.py`, `extract.py` | Model calls A (structured fields), B (long text), C (short text, not used in the final runs) and D (variant names), and the reply parser that keeps only values backed by the record |
| `src/dischem/vision.py`, `pack.py` | Image transcription and the pack text built from it |
| `src/dischem/post.py`, `evidence.py`, `gate.py` | Rules after the model calls, and the checks that keep only values found in the record |
| `src/dischem/switches.py` | The 33 opt-in switches; each submission is the pipeline plus a set of switches |
| `src/dischem/checker.py`, `schema.py`, `submission.py` | Submission writer and format checker |
| `src/dischem/evaluate.py`, `devset.py` | Rough local scoring on the 14 template pairs and on a self-masked development set |
| `kaggle/pipeline/` | Kaggle kernels for the full run and for image transcription, and `push.py`, which publishes them |
| `tests/` | 259 unit and end-to-end tests; they need no challenge data and no GPU |

## Environment

- Python 3.12 with [uv](https://docs.astral.sh/uv/). Versions are pinned in `uv.lock`.
- The model stages need one CUDA GPU. All submitted runs used one Kaggle T4 (16 GB), Python 3.13 and `transformers` 5.22.2 (installed by the kernel).
- Model: `Qwen/Qwen3.5-4B`, revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, float16, greedy decoding (no sampling), batches of 8.

```bash
uv sync
uv run pytest        # 259 tests
```

## Data

Download the challenge files from the Zindi data page into one folder. The pipeline reads `Test_Masked.csv`, `template_input.csv`, `template.csv`, `unlabelled_data.csv`, `image_mapping.xlsx` and the unpacked product images (a folder `images/` with `img_000001.jpg` and so on, at any depth).

## Run

Rules only (CPU, no model):

```bash
uv run python -m dischem.run --data DATA_DIR --out submission.csv --stage rules
```

Full run (GPU). The stage `image` runs the rules, the model calls and the image transcription:

```bash
uv run python -m dischem.run --data DATA_DIR --out submission.csv --stage image --switches SWITCHES
```

`--split template` runs the 14 template pairs instead of Test and scores them against `template.csv`. This is a rough check only: the official score comes from a hidden judge.

On Kaggle, `kaggle/pipeline/push.py` packages the committed code as a private dataset, writes the commit hash into the kernel and pushes the kernel. The kernel runs the template pairs, then Test, then the checker. Before you use it, install the Kaggle CLI at `~/.local/bin/kaggle`, set `USER` in `push.py` to your Kaggle user name, and put the challenge files in a private dataset named `dischem-enrichment-data`.

```bash
uv run python kaggle/pipeline/push.py --stage image --gpu --switches SWITCHES
```

### Switch sets of the final runs

All four runs used `--stage image --image-scope none`. Each ended with 0 checker errors.

| Run | Switches | Run time on a T4 |
|---|---|---|
| Upload 11 | `fallback_headers,filler_text,labelled_measures,long_cap1000,long_cap1200,long_gate,measure_label_fix,measure_unit_values,other_append,pack_repeat_keep,pack_size_count_name,rich_template_text,salvage_json,save_replies,serving_size_json,short_clean,spec_weight_names,variant_evidence,weight_from_name,weight_from_pack_size,weight_from_pack_text` | 159.0 min |
| Call D | Upload 11 + `variant_name_call` | 168.0 min |
| Call D, no `other` | Upload 11 + `variant_name_call,variant_name_no_other` | 170.9 min |
| Call D, cap 3 | Upload 11 + `variant_name_call,variant_name_cap3` | 161.0 min |

The three call D runs make the same model calls, so their spread of about 10 minutes is run-to-run variation on Kaggle, not a code difference. The limit is 180 minutes.

## Method

1. **Rules.** Copy and clean the name and the supplied descriptions. Parse the specification table and the nutrition panel. Read pack sizes and the net quantity from the name.
2. **Call A** fills structured slots that are still empty. A value is kept only if it is found in the record.
3. **Call B** writes the long description from the record's own facts. Two template pairs serve as examples.
4. **Images.** For records with no description, the model transcribes the text printed on each product image. The cleaned pack text then feeds calls A and B.
5. **Rules after the model calls**, each behind a switch. For example: a weight from the g or kg quantity in the name, a weight from the pack size, header and footnote clean-up of supplied short texts, and units and labels for dimensions.
6. **Call D** (optional): a short call that names the variant (shade, flavour, fragrance) from the product name alone. A value is kept only if it is a run of whole words of the name and is not the brand, a size, the whole name or only category words.

Rules followed throughout:

- Every output value comes from the supplied record or its images: no web, no other products and no general knowledge. When a value cannot be found, the cell stays blank, because a wrong value counts as a false positive.
- Prompt examples come only from the 14 template pairs. The unlabelled file is used only for local checks and as a vocabulary of values, never as a source of facts for a Test record.
- One open-weight model, run locally. The full run fits in 3 hours on one GPU.
- Submission files come only from the pipeline. No value was written or corrected by hand.

## Public scores

Each upload is the one before it plus the change listed.

| Upload | Change | Public score |
|---|---|---|
| 1 | Rules only | 0.410257 |
| 2 | Calls A and B on the record text | 0.556415 |
| 3 | Image transcription for records with no description | 0.560805 |
| 4 | Structured switches: `variant_evidence`, `other_append`, `serving_size_json`, `labelled_measures` | 0.584434 |
| 5 | Text switches: `long_gate`, `fallback_headers`, `filler_text`; `salvage_json` | 0.587739 |
| 6 | `weight_from_name` | 0.630674 |
| 7 | `weight_from_pack_size`, `weight_from_pack_text` | 0.632189 |
| 8 | `pack_size_count_name`, `rich_template_text` | 0.633379 |
| 9 | `long_cap1000`, `pack_repeat_keep` | 0.635560 |
| 10 | `long_cap1200`, `spec_weight_names`, `measure_label_fix`, `measure_unit_values` | **0.636963** |
| 11 | `short_clean` | 0.636704 |

The largest single gain came from upload 6 (+0.043): about 180 weights filled from the g or kg quantity in the product name. The size of that gain suggests that the hidden reference often uses this quantity as the weight.

## Notes

- Code comments cite IDs from my development log, which is not included: development tasks (T), measurement jobs on Kaggle (K) and hypotheses (H).
- Each Kaggle measurement job replayed saved model replies on CPU, so a rule that acts after the model calls could be measured exactly before a 3-hour GPU run. Those job scripts are not included.
