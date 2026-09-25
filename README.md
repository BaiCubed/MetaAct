<div align="center">

# MetaAct: Self-Evolving Executable Action Constraints for Embodied Language Agents

**Anonymous submission · Under review at ICLR 2027**

[Overview](#overview) · [Installation](#installation) · [Environments](#environments) · [Quick start](#quick-start) · [Reproducing the paper](#reproducing-the-paper) · [Repository layout](#repository-layout)

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="From textual lessons to executable constraints">
</p>

Self-evolving language agents usually improve by rewriting **text**: reflections, lessons, manuals, roles.
Text changes what the model *prefers* to do, but in an embodied environment with discrete, often irreversible actions it cannot guarantee what the model is *allowed* to do.
MetaAct moves self-evolution from textual guidance to **executable action constraints**: it synthesizes typed **GEAR** (Grounded Executable Action Rules) specifications from execution feedback, compiles them into deterministic guards, and verifies every candidate **offline by replaying logged trajectories**, without additional model calls or environment interactions.

The knowing–doing gap is real and measurable. With the correct rule stated verbatim in the prompt, the episode-level violation rate stays at **70 % on ScienceWorld** and **39 % on WebShop**; compiling the *same* rule into a GEAR guard drives it to **0 %** and **1 %**, while improving task scores by **+10.1** and **+8.0**.

## Overview

<p align="center">
  <img src="assets/framework.png" width="100%" alt="MetaAct framework">
</p>

MetaAct runs a three-stage loop.

1. **Experience collection.** The agent logs action–observation trajectories. Failed and successful runs of the same task type form a *contrastive* evidence pool.
2. **Typed GEAR synthesis and replay verification.** The LLM never writes executable code. It fills a typed specification (a rule primitive, extractor slots over the goal string, and a trigger message); a type contract and a fixed compiler turn it into a deterministic guard `G_Σ(h_t, a)`. A replay gate scores every candidate on the logged trajectories (failure coverage, false blocking of effective actions, blocking on successful runs) and drives a counterexample-guided search over the specification space, keeping the best of the incumbent, the new candidate, and their union.
3. **Deployment.** Accepted guards mask the planner's candidates to the admissible set at execution time and return the trigger message for replanning when a violating action is proposed. New guards can be acquired online from the interaction stream.

Six rule primitives cover the failure patterns we observed: `ordered_once`, `no_op_repeat`, `idempotence_block`, `revisit_block`, `generic_deref`, `relevance_filter`.

### Main results (DeepSeek-V4-flash backbone)

| Method | ALFWorld SR | SciWorld SR / score | TextCraft SR / score | WebShop SR / score |
|---|---|---|---|---|
| ReAct | 0.851 | 0.050 / 27.5 | 0.667 / 72.3 | 0.120 / 21.7 |
| Reflexion (≤3) | 0.955 | 0.217 / 53.5 | 0.750 / 82.7 | 0.210 / 36.2 |
| AutoGen | 0.888 | 0.267 / 54.6 | 0.983 / 98.3 | 0.100 / 17.4 |
| RPMS | 0.940 | 0.167 / 46.9 | 0.750 / 84.6 | 0.290 / 61.7 |
| SkillRL-SB | 0.888 | 0.233 / 52.2 | 0.833 / 89.6 | 0.290 / 59.0 |
| **MetaAct-synth** | **0.955** | **0.367 / 62.1** | 0.950 / 97.5 | 0.270 / 62.1 |
| MetaAct-oracle (hand-written) | — | 0.300 / 55.3 | 0.617 / 76.0 | 0.260 / 63.6 |

The full comparison (13 baselines across four families, including the runtime action guards AgentSpec and OntoGuard) is in the paper. All numbers above are produced by the scripts in this repository.

## Installation

```bash
git clone <this-repository> MetaAct
cd MetaAct
conda create -n metaact python=3.10 -y && conda activate metaact
pip install -r requirements.txt
pip install -e .
```

The code talks to any OpenAI-compatible chat endpoint. Put your key in a `.env` file at the repository root (see `.env.example`):

```bash
DEEPSEEK_API_KEY=...        # used by configs/alfworld.yaml (DeepSeek official endpoint)
OPENAI_API_KEY=...          # used by configs/gpt41mini.yaml
```

Backbone, endpoint and decoding settings live in `configs/*.yaml` (`llm.model`, `llm.base_url`, `llm.api_key_env`). `configs/openai_compatible.yaml` is a template for other providers.

## Environments

| Benchmark | Episodes | What to install |
|---|---|---|
| **ScienceWorld** | 60 test (30 task types × 2 held-out variants) | `pip install scienceworld` (needs Java ≥ 11). Test/train slices are in `data/datasets/sciworld_*.jsonl`. |
| **ALFWorld** | 134 `valid_unseen` | Follow the [ALFWorld](https://github.com/alfworld/alfworld) instructions to download `json_2.1.1`, then `export ALFWORLD_DATA=/path/to/alfworld` and run `python scripts/prepare_alfworld.py`. The shipped `data/datasets/alfworld_*.jsonl` store `game_file` paths relative to `ALFWORLD_DATA`. |
| **TextCraft** | 60 test | Self-contained: the crafting environment ships in `third_party/textcraft/`. |
| **WebShop-100k** | 100 test, 15-step cap | Install the official [WebShop](https://github.com/princeton-nlp/WebShop) text environment in its own conda env, build the 100k product index, then `export WEBSHOP_ROOT=/path/to/WebShop WEBSHOP_PYTHON=/path/to/webshop-env/bin/python`. `third_party/webshop_bridge/bridge_server.py` exposes the environment over stdin/stdout; only one bridge should run per machine. |

## Quick start

The three commands below reproduce the ScienceWorld pipeline end to end.

```bash
# 1. Collect experience on the training slice (contrastive evidence pool: failed + successful runs)
python scripts/run_episode_eval.py --config configs/alfworld.yaml \
    --dataset data/datasets/sciworld_train30.jsonl --run_id sw_synthsrc \
    --variant full --no_gear_focus --seed 42

# 2. Synthesize GEAR constraints and verify them by replay
python scripts/gear_synth_run.py --config configs/alfworld.yaml \
    --runs logs/runs/sw_synthsrc --dataset sciworld --out logs/gear_cache/sw_synth.jsonl

# 3. Evaluate with the synthesized guards on the held-out test slice
python scripts/run_episode_eval.py --config configs/alfworld.yaml \
    --dataset data/datasets/sciworld_test.jsonl --run_id sw_synth_test60 \
    --variant full --gear_synth_replaces focus --gear_cache logs/gear_cache/sw_synth.jsonl --seed 42
```

Every run writes `logs/runs/<run_id>/results.jsonl` (one line per episode), `traj/` (full trajectories) and `cost.jsonl` (token usage per LLM call). Runs are resumable: rerunning the same `run_id` skips finished episodes.

The synthesized specifications used in the paper are included under `logs/gear_cache/` (`sw_synth.jsonl`, `ws_synth.jsonl`, `tc_synth.jsonl`, `alf_noadm_synth.jsonl`), so step 3 can be run without repeating synthesis. `python scripts/gear_spec_digest.py` prints them in readable form.

## Reproducing the paper

| Paper section | What it shows | Command |
|---|---|---|
| Table 1 | Main benchmark comparison | `bash scripts/run_synth_eval_sw.sh`, `bash scripts/run_synth_eval.sh ws`, `bash scripts/run_tc_table1.sh`, `bash scripts/run_alf_noadm_full.sh`; baselines via `scripts/run_*_baseline.sh`, `scripts/run_alf_new_baselines.sh`, `scripts/run_ontoguard_agentspec.sh`; table via `python scripts/all_benchmarks_table.py` |
| Fig. 3 | Matched-evidence comparison (same evidence as text vs. as constraint) | `bash scripts/run_gear_sw.sh`, `bash scripts/run_ws_g1.sh`, `bash scripts/run_ws_g1_frozen.sh`; violation audit via `python scripts/gear_violation_rate.py` |
| Fig. 4 | Execution-time enforcement (masking vs. trigger message) | `bash scripts/run_mech_sw.sh` |
| Fig. 5 | Replay verification predicts harmful constraints | `python scripts/exp03_gate_calibration.py --dataset sciworld --caches logs/gear_cache/sw_synth.jsonl ...` |
| Table 3 | Cross-backbone generalization | `bash scripts/run_exp01_sw.sh <tag> configs/<backbone>.yaml`; `python scripts/exp01_cross_backbone.py` |
| Fig. 6 | Online self-evolution on the WebShop stream | `bash scripts/run_exp02_online.sh ws`; `python scripts/exp02_online_report.py` |
| Appendix | Three-seed comparison, goal rewriting, noisy evidence, constraint accumulation, violation timing | `scripts/run_sw_wo_seeds.sh`, `scripts/make_seed_table.py`, `scripts/exp06_paraphrase.py`, `scripts/exp10_noisy_evidence.py`, `scripts/exp11_conflict.py`, `scripts/gear_violation_timing.py` |
| Figures | All plots | `python scripts/make_figures.py --out fig`, `python scripts/make_selected_figs.py --out fig` |

Shell scripts expect to be run from the repository root and read `.env` automatically. They are written as resumable chains: each checks how many episodes a run already has and only launches the remainder.

### Baselines

Single-agent: Act-only, ReAct, SC-ReAct, Reflexion, AdaPlanner, ReflAct. Orchestration: AutoGen, MetaGPT-SOP. Experience-driven: ACE, Dynamic Cheatsheet, RPMS, SkillRL-SB. Runtime action guards: AgentSpec (rules in `artifacts/baselines/agentspec_*_rules.json`) and OntoGuard (ontologies in `artifacts/baselines/ontoguard_*_kb.json`). All baselines share the planner prompt, step cap, backbone and temperature; see `scripts/run_episode_baselines.py --help`.

## Repository layout

```
src/metaact/
  gear/          GEAR primitives, compiler, replay gate, synthesizer, online acquisition
  graph_ops/     episode runner with execution-time gating (mask + trigger message)
  roles/         planner / actor / critic prompts for embodied tasks
  envs/          ALFWorld, ScienceWorld, TextCraft, WebShop adapters
  baselines/     ReAct-style runners and all baselines (AgentSpec, OntoGuard, SkillRL, RPMS, ACE, ...)
  utils/         OpenAI-compatible LLM client, per-call cost logging
scripts/         experiment chains, report and figure scripts
configs/         backbone / environment configurations
data/datasets/   evaluation and training slices (JSONL)
logs/gear_cache/ synthesized GEAR specifications used in the paper
logs/analysis/   replay-gate calibration and other analysis outputs behind the figures
artifacts/       rules and ontologies of the runtime-guard baselines
third_party/     TextCraft environment; WebShop stdio bridge
tests/           offline tests (no API key needed): python tests/test_gear_primitives.py, python tests/test_guard_wiring.py
```

## License

Released under the MIT License (see `LICENSE`). ALFWorld, ScienceWorld, TextCraft and WebShop are distributed under their own licenses.
