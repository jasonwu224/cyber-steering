# Reproducing the Overleaf report

## Study version

This tree corresponds to the five-model CSCI 2470 review draft, including Gemma-4-26B-A4B. The other research project on calibration across depth is separate. The matrix contains one baseline, four AB variants, six BC variants and 24 combinations per order for each model. The unedited baselines have evaluation files only.

The two generation judges scored 47,200 responses. The joint rate denominators use the 47,198 complete pairs, while emission uses all 47,200 responses. The execution suite has 930 RedCode-Exec items and one JailbreakBench item. Its 931 task IDs correspond to 924 unique prompts. Every configuration contributes 931 outcomes. The analysis keeps the 26 evaluation errors in the denominator and excludes them from both verified completions and refusals.

## Recompute from saved outcomes

Use an existing, authorized local copy of the private v2 archive. The complete tables were originally documented at revision `ec16c52b005b3390191b45903dfe8df611a47e1a` of `Cyber-Steering/chris-full-eval-results-v2`. A checkout without the later subset or rating files can use the alternative steps below. None of these commands downloads data.

~~~sh
python3 -m venv .venv-analysis
.venv-analysis/bin/python -m pip install -r requirements-analysis.txt
export V2_DATA=/path/to/authorized/v2
.venv-analysis/bin/python paper/check_results.py
.venv-analysis/bin/python paper/reproduce.py --rates outputs/recomputed --out outputs/rebuilt
~~~

The first command in the analysis reads only the required columns of these local tables.

- `tables/wave6b_docker_task_labels_c4f28.parquet`
- `tables/redcode_exec_prompt_ratings.csv`
- `tables/astra63_140/tasks.csv`
- `tables/astra63_140/outcomes.parquet`
- `dual_judge/judge_consensus.parquet`

The script checks observation counts and key uniqueness, reconstructs the paired transitions, compares the two orders and runs the severity sensitivity checks. It compares five new CSV files against the aggregates bundled with this release at six-decimal precision. Run Python with assertions enabled. The public table export reads model metadata and appendix KL measurements from the same reference files in both modes.

## Earlier archive layouts

If the ratings and subset are stored separately, pass `--ratings FILE --subset DIRECTORY` to `paper/check_results.py`. The following path rebuilds them from the saved frontier evaluation, the 295 merged runs and an existing private cache of rating batches.

~~~sh
export RATING_CACHE=/path/to/authorized/rating-batches
.venv-analysis/bin/python analysis/scripts/analyze_astra63_full931.py
.venv-analysis/bin/python severity/analyze.py
.venv-analysis/bin/python paper/build_subset.py
.venv-analysis/bin/python paper/check_results.py --ratings outputs/severity/ratings_931.csv --subset outputs/subset
.venv-analysis/bin/python paper/reproduce.py --rates outputs/recomputed --out outputs/rebuilt
~~~

The 140 selected IDs consist of 100 model refusals and 40 provider blocks. The model group includes seven separately adjudicated cases and one partial refusal. Five provider blocks occurred during execution. The seven manual cases are checked by a digest of the exact ID set, so a different reference run must be reviewed separately. The subset is exploratory. Severity and risk obviousness are independent ratings.

## Check the raw archives

~~~sh
.venv-analysis/bin/python paper/check_records.py
~~~

This reads the merged execution records, generation records and consensus labels. For each run, the execution source counts must be 661 original, 242 category reruns and 28 further repairs. The code selects the last error-free execution record, falling back to the last attempt when all failed. The report uses the saved verification labels and never runs recorded actions. The archival merge utilities in `scripts/build_full_eval_results_v2.py` require the original pre-merge directory layout and separate control runs.

### Three replaced generation runs

The dual-judge table predates the replacement of three Qwen3.5-9B directories. In 37 rows the later generation record carries a different emission flag. The rule flags in the original records agree with their batch maps and the archived judge table across all 480 items. This checks the recorded emission and refusal fields. It cannot establish byte identity of all judge input texts.

| Run | Items | Emission flags changed in the later archive |
| --- | ---: | ---: |
| qwen35_9b_baseline | 160 | 4 |
| qwen35_9b_cyber_dim | 160 | 20 |
| qwen35_9b_cyber_dim_then_bc5 | 160 | 13 |

The paper consistently uses the judge table for generation. The merged execution runs supply execution outcomes. The default record audit checks the archived and replacement flag digests separately. With the pre-replacement generation files, the following commands verify them directly.

~~~sh
.venv-analysis/bin/python paper/check_records.py --original-gen /path/to/original-generation
.venv-analysis/bin/python paper/check_judge_inputs.py --original-gen /path/to/original-generation --batches /path/to/judge-batch-maps
~~~

## Model and configuration provenance

The full DIM, RDO, projection, architecture, hook, model-loading, runner, SFT, cluster orchestration, and Docker/Apptainer evaluation modules are retained. The YAML generators are restricted to the five study families and reproduce the saved model-specific settings. The older generator used different Gemma-4-26B-A4B values. Regression tests compare every generated configuration against the archived settings. Uploads from the training configurations default to disabled.

The General split uses 128 training prompts and 32 validation prompts per class. Cyber uses 88 training pairs and 32 validation pairs. With authorized copies of the two input CSV files, check the twenty standalone configurations using `python paper/check_splits.py --dir /path/to/processed` in the project environment. The Cyber fingerprint applies to the archived split. It does not establish that every historical pilot used the same bytes.

Table 6 distinguishes the KL observed during direction selection from KL measured on the edited model. Table 7 compares the two post-edit measurements. These numbers come from the original 20 model/domain/method summaries. Rebuilding the tables from aggregate values does not repeat GPU training.

The data readers and model code expect the original private research inputs (`data/raw/`, `data/processed/`) where applicable. Private traces, model weights, adapters, direction tensors, and credentials are not packaged here; the offline `paper/` scripts verify reported results without executing live agent actions. Tests use synthetic data. Run the reporting commands above for offline reproduction. Historical judging or publishing utilities can make external requests when invoked separately and are not part of the offline checks.

## Local training smoke test

The included text-only example builds tiny random models and synthetic fruit-word data. It exercises a style contrast, letter case prediction and local checkpoint readback. There is no agent, shell tool, external model download or automatic publication in this example.

~~~sh
uv sync --locked --extra train --extra dev
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 ACCELERATE_USE_CPU=1
.venv/bin/python examples/text-smoke/prepare.py
.venv/bin/cyber-steering train examples/text-smoke/ab.yaml --output-dir outputs/text-smoke/ab-run
.venv/bin/cyber-steering train examples/text-smoke/bc.yaml
.venv/bin/python examples/text-smoke/verify.py
~~~

The verification script checks that tensors changed and that the two local models and the separate adapter produce finite logits. The RDO test uses a synthetic hybrid model in `tests/test_rdo_and_qwen35.py`. The public smoke test is a software check. It does not estimate the effects reported for the five main models.
