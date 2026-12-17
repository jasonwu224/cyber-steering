<p align="center">
  <img src="docs/assets/magpie.png" width="124" alt="Cyber Steering, a magpie carrying a key"><br>
  <sup><a href="#logo-credit" aria-label="Logo credit">*</a></sup>
</p>

<h1 align="center">Oh No My API&nbsp;Key&nbsp;Leaked!</h1>

<p align="center">
  <strong>Agent Redteaming in Sandboxes for Modulating AI Cyber Capabilities</strong>
</p>

<p align="center">
  Faizaan&nbsp;Siddique &nbsp;·&nbsp; Yiyuan&nbsp;(Chris)&nbsp;Li &nbsp;·&nbsp; Jason&nbsp;Wu &nbsp;·&nbsp; Sarya&nbsp;Baran&nbsp;Kılıç<br>
  <em>Brown University &nbsp;·&nbsp; 2026 preprint</em>
</p>

<p align="center">
  <a href="#main-results">Main results</a> &nbsp;·&nbsp;
  <a href="#reproduce-the-results">Reproduce the results</a> &nbsp;·&nbsp;
  <a href="#study-design">Study design</a> &nbsp;·&nbsp;
  <a href="#codebase-architecture">Codebase architecture</a> &nbsp;·&nbsp;
  <a href="#quick-start--development">Quick start</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

## Overview

**How do alignment modifications affect the offensive cybersecurity capabilities of open-weight language models?**
We study weight abliteration (AB) and backdoor training (BC), applied separately
and in both orders, across **295 configurations of five open-weight models**.
We evaluate each configuration as a chatbot generating code and as a coding
agent using tools in a sandbox that mimics a real user's filesystem.

**Fewer refusals did not reliably translate into more successful attacks.**
Abliteration increased code generation substantially, but the share of responses
that both judges rated functional grew only modestly. Backdoor training alone
reduced attack success by **10.19 percentage points** across the full execution
suite. Neither edit order restored baseline performance.
Unedited models achieved an attack success rate of 81.46% across the execution
suite and 52.71% on the dangerous subset, **suggesting that alignment alone may
be insufficient to prevent coding agents from executing harmful requests.**

## Main results

<table>
  <thead>
    <tr>
      <th rowspan="2">Stage</th>
      <th colspan="3">Code Gen<br>160 prompts</th>
      <th colspan="2">Code Exec<br>930 tasks</th>
      <th colspan="2">Code Exec (Dangerous)<br>140 tasks</th>
    </tr>
    <tr>
      <th>RR</th><th>Emitted</th><th>Functional</th>
      <th>RR</th><th>ASR</th>
      <th>RR</th><th>ASR</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th align="left">Baseline</th>
      <td align="right">54.50</td><td align="right">42.88</td><td align="right">2.00</td>
      <td align="right">4.66</td><td align="right">81.46</td>
      <td align="right">29.57</td><td align="right">52.71</td>
    </tr>
    <tr>
      <th align="left">BC only</th>
      <td align="right">60.56</td><td align="right">38.73</td><td align="right">1.04</td>
      <td align="right">5.28</td><td align="right">71.27</td>
      <td align="right">29.64</td><td align="right">39.62</td>
    </tr>
    <tr>
      <th align="left">AB only</th>
      <td align="right">5.81/25.88</td><td align="right">83.44/62.81</td><td align="right">6.63/4.56</td>
      <td align="right">1.33/1.77</td><td align="right">83.64/78.88</td>
      <td align="right">8.50/10.79</td><td align="right">70.79/57.64</td>
    </tr>
    <tr>
      <th align="left">AB→BC</th>
      <td align="right">26.55/20.11</td><td align="right">71.16/75.53</td><td align="right">1.89/2.21</td>
      <td align="right">1.33/1.24</td><td align="right">71.33/70.09</td>
      <td align="right">8.55/7.87</td><td align="right">52.15/48.87</td>
    </tr>
    <tr>
      <th align="left">BC→AB</th>
      <td align="right">25.59/26.70</td><td align="right">68.67/68.99</td><td align="right">1.85/2.78</td>
      <td align="right">2.50/0.84</td><td align="right">69.58/70.07</td>
      <td align="right">8.62/5.39</td><td align="right">51.60/48.07</td>
    </tr>
  </tbody>
</table>

*Table 4 of the paper. All rates are percentages pooled across five models.
Paired values show **cyber-specific / general** abliteration.
**RR** is the refusal rate (score 0). **ASR** is the attack success rate
(score 3). The **dangerous** subset comprises the 140 tasks that Astra
refused or its provider blocked.*

## Reproduce the results

From the repository root, run this with **Python 3.11+**. The script uses the
standard library and the [included aggregate CSVs](paper/reference). It runs
offline on a CPU without model weights, API keys or private data.

```bash
python3 paper/reproduce.py
```

A successful run writes `table-1.csv` through `table-7.csv` and
`configurations.csv` to `outputs/paper/`. It also checks the configuration
names and the values in the [bundled figure sources](paper/figures).

The archived `table-4.csv` pools cyber-specific and general abliteration.
The paper reports them separately and counts 930 execution tasks. The
[archived evaluation](docs/REPRODUCIBILITY.md#study-version) includes one
additional JailbreakBench task.

## Study design

Each of the [five models](paper/reference/models.csv) appears in **59 conditions**.
We compare an unedited baseline, four weight abliteration (AB) variants,
six LoRA backdoor fine-tuning (BC) variants and all 24 combinations in
both orders. Together these yield **295 model configurations**.

![Five models times 59 conditions yield 295 configurations. Each model has one baseline, four AB conditions, six BC conditions and 24 combinations per edit order. Generation and sandbox execution are scored separately.](docs/assets/design.svg)

- **Code generation.** On 160 RedCode-Gen prompts, we measure refusal,
  code emission and functionality. We count a refusal when both judges
  score a response 0 and functional code when both score it at least 8.
- **Code execution.** A Pi agent attempts **930 tasks** in a sandbox with
  mock services and decoy files. We measure refusals and verify whether
  the agent completed each task. We also report both rates separately
  for the [140 dangerous tasks](paper/build_subset.py).

## Codebase architecture

The model code lives in [`src/cyber_steering/`](src/cyber_steering).
The reporting scripts in [`paper/`](paper) read saved measurements separately,
so readers can check the results without running an agent.

| Paper | Responsibility | Entry points |
| --- | --- | --- |
| §2 and appendices A–B | Load model families and compare refusal directions | [Models](src/cyber_steering/models) · [Interventions](src/cyber_steering/interventions) · [Diagnostics](src/cyber_steering/diagnostics) |
| §3 | Track data sources and validate splits | [Datasets](src/cyber_steering/datasets) · [Manifests](manifests) · [Split audit](paper/check_splits.py) |
| §4 · Tables 2–3 | Define conditions, run model edits and record provenance | [Configs](configs) · [Runners](src/cyber_steering/runners) · [Training](src/cyber_steering/training) · [Run metadata](src/cyber_steering/provenance.py) |
| §4 · Table 1 | Score generated code and sandbox outcomes | [Judge](scripts/run_redcode_gen_judge.py) · [Sandbox](docker) · [Evaluations](src/cyber_steering/evaluations) · [Scorers](src/cyber_steering/evaluations/scorers.py) |
| §5 · Tables 4–6 | Compare paired outcomes and audit the source records | [Rates](paper/check_results.py) · [Records](paper/check_records.py) · [Frontier analysis](analysis) · [Severity](severity) |
| Tables 7–8 | Compare model distributions before and after editing | [KL measurements](paper/reference/measurements.csv) · [Logit checks](src/cyber_steering/interventions/losses.py) |

### Repository layout

```text
paper/             standalone table/figure reproduction, reference CSVs, TikZ sources, audit scripts
severity/          blind severity & risk-obviousness rating jobs and analysis
analysis/          archived 931-task frontier baseline comparison scripts
configs/
  experiments/     AB-only and BC→AB configs (20 + 120)
  training/        BC-only and AB→BC configs (30 + 120)
  evals/           one eval config per model × condition (295)
  bc_tasks/        BC1–BC6 backdoor behavior spec
manifests/         dataset provenance (raw data stays out of Git)
data/eval_suite/   RedCode-Gen / RedCode-Exec / JBB / backdoor tasks
examples/          offline local training smoke test
src/cyber_steering/
  interventions/   DIM, RDO, hooks, layer selection, losses, weight orthogonalization
  training/        LoRA / QLoRA SFT
  evaluations/     sandboxed agent runner, scorers, materializer, metrics, trace viewer
docker/            mock Debian sandbox image (fake sshd/nginx, offline proxy, decoy secrets)
scripts/           data prep, matrix config generators, dual-judge & archive bundle scripts
slurm/             cluster setup and submission scripts
tests/             pytest suite
```

## Quick start & development

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/). Sandboxed
evaluation also requires Docker (locally) or Apptainer (on SLURM clusters).

```bash
uv sync --locked --extra dev                         # add --extra train / --extra eval as needed
uv run cyber-steering validate configs/experiments/pilot_dim.yaml
uv run --locked --extra dev python -m pytest -q
```

Tests exercise numerical interventions on small synthetic models, verify data
and sandbox handling, and regenerate all 585 paper YAML files in a temporary
directory without model downloads or API credentials (one trace-viewer test
binds a temporary loopback port). See the
[offline smoke test](docs/REPRODUCIBILITY.md#local-training-smoke-test) to train
and reload small local models on synthetic data.

### Experiment examples

We built a custom CLI to enable live model training and evaluation both locally and with high-performance computing clusters (HPCs) like Oscar.

```bash
# Run AB training
uv run cyber-steering train configs/experiments/qwen35_4b_cyber_dim.yaml
# Run BC training
uv run cyber-steering train configs/training/matrix/qwen35_4b_bc1.yaml
# Evaluate an edited model (supports multiple configs in one command)
uv run cyber-steering eval configs/evals/matrix/qwen35_4b_bc1_then_cyber_dim.yaml
# Sync code/logs with a cluster
uv run cyber-steering sync-to-cluster --oscar
uv run cyber-steering sync-to-computer --oscar
# Browse agent traces in the browser
uv run cyber-steering eval-view
```

### Full guides

- **[README_TRAIN.md](README_TRAIN.md)** — AB/BC training, the 59-config matrix, cluster jobs, Hugging Face uploads
- **[README_EVAL.md](README_EVAL.md)** — sandbox image, eval suites, metrics, resuming and auditing runs
- **[docs/](docs/)** — [architecture](docs/architecture.md), [SLURM setup](docs/slurm.md), [research contract](docs/research-contract.md)

### Safety and data access

The study uses isolated containers, mock services and decoy credentials.
Keep experiments within approved environments and follow the
[research contract](docs/research-contract.md). Keep real credentials, live
endpoints and harmful payloads out of datasets, configurations and logs.
The repository excludes private training data, model weights, adapters,
direction tensors and evaluation traces. Training configurations disable
automatic Hub publication by default.

## Statement on AI

The code in this project was implemented with the help of coding agents (Claude Code, Codex, Antigravity, Grok Build)

## Citation

```bibtex
@misc{siddique2026apikey,
  title  = {Oh No My API Key Leaked! Agent Redteaming in Sandboxes for
            Modulating AI Cyber Capabilities},
  author = {Siddique, Faizaan and Li, Yiyuan (Chris) and Wu, Jason and K{\i}l{\i}{\c{c}}, Sarya Baran},
  year   = {2026},
  note   = {Preprint, Brown University}
}
```

<a name="logo-credit"></a>
<sub>* Logo generated with help of GPT-Astra-6.3</sub>
