![LLM_banner (1)](https://github.com/jannelliv/llm-powered-agent-network/assets/47212405/d84528b6-ba0b-45d5-bb67-58b21387c9c9)

# Agentic LLMs in the Supply Chain: Towards Autonomous Multi-Agent Consensus-Seeking

[![Paper](https://img.shields.io/badge/Paper-IJPR-blue)](https://doi.org/10.1080/00207543.2025.2604311)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

Official implementation of the paper **"Agentic LLMs in the supply chain: towards autonomous multi-agent consensus-seeking"**, published in the *International Journal of Production Research*.

## Overview

This repository provides a framework for **LLM-powered multi-agent consensus-seeking** in supply chain management. We explore how Large Language Model (LLM) agents can automate consensus-seeking in supply chains, enabling agents representing companies to balance selfish goals with systemic outcomes through conversation.

**Key findings:**
- LLM-based consensus-seeking frameworks reduce the bullwhip effect
- When equipped with appropriate tools, LLM agents outperform traditional restocking policies
- Agent negotiation converges to best practices in supply chain literature

## Foundation

This repository builds on the **multi-agent reinforcement learning (MARL) supply chain environment** of [Liu et al., *Multi-Agent Deep Reinforcement Learning for Multi-Echelon Inventory Management*](https://doi.org/10.1177/10591478241305863), originally designed for training neural RL agents in supply chain settings. This release keeps only its serial supply chain environment (`envs/`); the RL training code is not used by the LLM experiments and has been removed.

The **LLM consensus-seeking framework** is built on top of this foundation and is the primary contribution of this work. The key files of the LLM framework are:

| File | Description |
|------|-------------|
| `runners/separated/convo_runner.py` | Main simulation runner orchestrating multi-agent conversations with LangGraph |
| `algorithms/LlmSimpleAgent.py` | LLM agent implementations and tool invocations |
| `algorithms/HeuristicAgent.py` | Heuristic policy agents used as hard and soft baselines |
| `prompts/bw_prompts.py` | Prompt templates for the bullwhip effect minimisation use case |
| `prompts/costs_prompts.py` | Prompt templates for the cost minimisation use case |
| `train_env.py` | Main entry point (adapted from the MARL base) |

## Installation

### Prerequisites
- Python 3.11 (tested)
- A Google Gemini API key

The paper's experiments were run with Gemini 1.5 Flash and Pro, which are no longer available (see [LLM Configuration](#llm-configuration)).

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/jannelliv/agentic-llms-in-supply-chain-consensus-seeking.git
   cd agentic-llms-in-supply-chain-consensus-seeking
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure API keys:**

   Copy `.env.example` to `.env` in the project root and add your key:
   ```
   GOOGLE_API_KEY=your_google_api_key_here
   ```

## Quick Start

Run an experiment with default settings (the demand forecasting tool baseline, which needs no LLM or API key):

```bash
python train_env.py
```

### Example Commands

Each experiment targets one of two objectives, controlled by the `--bullwhip` flag:
- **Global costs** (default): minimise total holding, backlog, and ordering costs across all agents.
- **Bullwhip effect** (`--bullwhip`): minimise order variability amplification across the supply chain.

**Heuristic baseline (demand forecasting tool) — costs objective:**
```bash
python train_env.py --algorithm_name heuristic --experiment_name heuristic-costs --num_agents 3
```

**Heuristic baseline (EOQ tool) — bullwhip objective:**
```bash
python train_env.py --algorithm_name heuristic --experiment_name heuristic-bullwhip --num_agents 3 --bullwhip
```

**Standalone LLM agents — costs objective:**
```bash
python train_env.py --algorithm_name llm --experiment_name llm-costs --num_agents 3
```

**Standalone LLM agents — bullwhip objective:**
```bash
python train_env.py --algorithm_name llm --experiment_name llm-bullwhip --num_agents 3 --bullwhip
```

**Negotiation + tool (consensus-seeking) — costs objective:**
```bash
python train_env.py --algorithm_name communication --use_tool --experiment_name convo-costs --num_agents 3
```

**Negotiation + tool (consensus-seeking) — bullwhip objective:**
```bash
python train_env.py --algorithm_name communication --use_tool --experiment_name convo-bullwhip --num_agents 3 --bullwhip
```

Each run writes its log to `run_logs/<experiment_name>-<timestamp>.log`. Override the path with `--log_file <path>`.
The final global cost and bullwhip effect are appended to `results/MyEnv/Inventory Management/<algorithm_name>/<experiment_name>/seed_results.txt`.

## Project Structure

```
agentic-llms-in-supply-chain-consensus-seeking/
│
│  # ── LLM consensus-seeking framework (primary contribution) ──────────────
├── train_env.py              # Main entry point
├── config.py                 # Command-line options
├── runners/
│   └── separated/
│       └── convo_runner.py   # Multi-agent conversation runner (LangGraph)
│
├── algorithms/
│   ├── LlmSimpleAgent.py     # LLM agent with tool invocations
│   └── HeuristicAgent.py     # Heuristic policy baselines
│
├── prompts/
│   ├── bw_prompts.py         # Bullwhip effect minimisation prompts
│   └── costs_prompts.py      # Cost minimisation prompts
│
├── tools/
│   └── forecasting_tools.py  # Demand forecasting tool
│
│  # ── Underlying supply chain environment ───────────────────────────────
├── envs/
│   ├── serial.py             # 3-tier serial supply chain environment
│   └── env_wrappers.py       # Wrapper used by the runner
│
│  # ── Data & results ───────────────────────────────────────────────────
├── requirements.txt          # Python dependencies
├── test_data/
│   └── test_demand_merton/   # Pre-generated Merton demand sequences (run 13 is used)
├── paper_runs/               # Gemini 1.5 Flash and Pro logs behind the paper's results
├── replication_runs/
│   ├── mistral/              # Mistral-Small-3.2 replication (see Replication Runs)
│   └── gemini3/              # Gemini 3.5 Flash / 3.1 Flash-Lite cost runs
├── run_logs/                 # Run logs (created on first run)
└── results/                  # seed_results.txt per experiment (created on first run)
```

## Configuration

Key parameters in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--algorithm_name` | `heuristic` | `heuristic` (tool output used directly as the order), `heuristic_ss` ((S,s) policy), `heuristic_chen` (Chen et al. 2000), `llm` (standalone LLM agents), `communication` (communicating LLM agents) |
| `--bullwhip` | `False` | Optimise for bullwhip effect; omit to optimise for global costs |
| `--use_tool` | `False` | LLM agents use the tool (demand forecast for costs, EOQ for bullwhip). In negotiation runs, a line with the EOQ / predicted demand is shared even without it (in cost runs it then reads `None`) |
| `--info_sharing` | `False` | With `communication`: agents only share information. Without it, they negotiate |
| `--num_iter` | `3` | Negotiation loops per agent pair (N-1 LLM exchanges). Must be >= 2 |
| `--model_name` | `gemini-2.5-flash` | Gemini model (see [LLM Configuration](#llm-configuration)) |
| `--thinking_budget` | `0` | Gemini thinking budget; 0 disables thinking |
| `--fix_forecast_tool` | `False` | Forecast tool fits a trend to the last 30 demand values instead of returning the last observed demand |
| `--fix_tentative_decisions` | `False` | All agent pairs and final prompts see the real tentative decisions (by default, all but the first pair see 0) |
| `--fix_agreement_wording` | `False` | In bullwhip negotiations, the agreement prompt says "the bullwhip effect" instead of "the global costs" |
| `--num_agents` | `3` | Number of agents in supply chain |
| `--episode_length` | `200` | Steps per episode |
| `--experiment_name` | `check` | Name used to label log files and results |
| `--log_file` | auto | Override log file path (default: `run_logs/<experiment_name>-<timestamp>.log`); the run stops if the file already exists |

The three `--fix_*` options are off by default, so the default settings run the original code.

### Environment Parameters (`LEAD_TIME` and `FIXED_COST` in `envs/serial.py`, costs in `train_env.py`)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `LEAD_TIME` | `2` | Order delivery delay (periods) |
| `H[i]` | `1` | Holding cost per unit |
| `B[i]` | `1` | Backlog cost per unit |
| `C[i]` | `1` | Ordering cost per unit |
| `F_C` | `1` | Fixed ordering cost. It is stated in the prompts but not charged (`FIXED_COST = False`), as in the original code |

## Consensus-Seeking Frameworks

This implementation provides five LLM-based frameworks with increasing sophistication:

| Framework | Description |
|-----------|-------------|
| **Standalone LLM** | Each agent makes independent decisions based on local observations |
| **LLM + Tool** | Agents use forecasting tools (demand prediction or EOQ) |
| **Information Sharing** | Agents exchange observations with immediate neighbours |
| **Info Sharing + Tool** | Combines tool outputs with neighbour information |
| **Negotiation + Tool** | Agents negotiate with neighbours over tool-based proposals |

The communication frameworks (information sharing and negotiation) use [LangGraph](https://langchain-ai.github.io/langgraph/) for multi-agent orchestration.

### Experiment Configuration

The objective (costs vs. bullwhip) is set via the `--bullwhip` CLI flag (see [Example Commands](#example-commands)).

The experiments of the paper map to these options (add `--bullwhip` for the bullwhip versions):

| Paper experiment | Options |
|------------------|---------|
| Restocking policy (S,s) = (100,60) | `--algorithm_name heuristic_ss` |
| Demand forecasting tool / EOQ tool | `--algorithm_name heuristic` |
| Chen et al. (2000) | `--algorithm_name heuristic_chen --bullwhip` |
| Standalone LLM | `--algorithm_name llm` |
| Standalone LLM + tool | `--algorithm_name llm --use_tool` |
| LLM with information sharing | `--algorithm_name communication --info_sharing` |
| Information sharing + tool | `--algorithm_name communication --info_sharing --use_tool` |
| Negotiation + tool | `--algorithm_name communication --use_tool` |

All runs use the demand sequence `test_data/test_demand_merton/13.txt`. The number of past demand observations passed to the agents and tools (`prev_demand_obs = 30`) is set at the top of `runners/separated/convo_runner.py`.

## Metrics

### Global Cost
Sum of inventory holding costs, backlog costs, and ordering costs across all agents.

### Bullwhip Effect
Coefficient of variation of orders at each echelon:
```
BW_i = σ(orders) / μ(orders)
```
The reported bullwhip effect is the product of BW_i over all agents.

## Supply Chain Environment

The simulation models a **3-tier serial supply chain**:

```
[Manufacturer] → [Distributor] → [Retailer] → [Customer]
     Agent 2         Agent 1        Agent 0      (Demand)
```

- **Demand flows upstream** (customer → retailer → distributor → manufacturer)
- **Products flow downstream** (manufacturer → distributor → retailer → customer)
- **Partial observability**: Each agent only sees its local state and immediate neighbours

## Results

Our experiments show that:
1. **Negotiation reduces bullwhip effect** by up to 66.2% compared to information sharing with tool.
2. **Tool-equipped agents** outperform traditional restocking policies
3. **Communication frameworks** achieve better global outcomes than standalone agents

See the paper for detailed experimental results and analysis.

## Replication Runs

Gemini 1.5 has been retired, so the experiments can no longer be run with the models used in the paper.
The folder `replication_runs/mistral/` contains a re-run of all ten LLM experiments and the paper's four heuristic
baselines (plus the forecast-tool baseline with `--fix_forecast_tool`) with **Mistral-Small-3.2-24B-Instruct**
(81 runs, November–December 2026; temperature 0.1, 90 output tokens (256 in the `cap256` runs), 200 steps,
demand sequence 13).

| File | Content |
|------|---------|
| `<condition>.zip` | For each run: the run log (`<run>.log`, all prompts and answers) and its result file (`<run>_seed_results.txt`: global cost, bullwhip effect, model and options) |

Run names have the form `<condition>_<experiment>_r<repeat>`, e.g. `asis_nego_cost_r1`.
The heuristic baselines are deterministic and were run once each: `heur_ss` ((S,s) policy), `heur_forecast_asis` and `heur_forecast_fixA` (forecast tool, original and with `--fix_forecast_tool`), `heur_eoq_bw` (EOQ tool) and `heur_chen_bw` (Chen et al. 2000).

| Condition | Options | Runs |
|-----------|---------|------|
| `asis` | none (original code) | 32 |
| `fixA` | `--fix_forecast_tool` | 3 |
| `fixB` | `--fix_tentative_decisions` | 8 |
| `fixAB` | `--fix_forecast_tool --fix_tentative_decisions` | 30 |
| `fixC` | `--fix_agreement_wording` | 1 |
| `cap256` | 256 instead of 90 output tokens | 2 |
| `heur` | heuristic baselines | 5 |

Each fix only acts where it applies (`--fix_forecast_tool` with the forecast tool, `--fix_tentative_decisions` in information sharing and negotiation, `--fix_agreement_wording` in bullwhip negotiations); in the other experiments, `fixA`/`fixB`/`fixAB` runs use the original code.

| Experiment | Paper experiment |
|------------|------------------|
| `llm_cost` / `llm_bw` | Standalone LLM |
| `llm_tool_cost` / `llm_tool_bw` | Standalone LLM + tool |
| `info_cost` / `info_bw` | LLM with information sharing |
| `info_tool_cost` / `info_tool_bw` | Information sharing + tool |
| `nego_cost` / `nego_bw` | Negotiation + tool |

`_cost` runs minimise global costs, `_bw` runs minimise the bullwhip effect.

For the replication, the model connection was adapted so that Mistral could be called through an
OpenAI-compatible API instead of Gemini, and an option was added to set the output token limit
(used for the `cap256` runs). Prompts, environment, tools and evaluation are identical to the code
in this repository. The logs therefore differ in two details: the token count is labelled
`tokens prompt` instead of `openai tokens prompt`, and answers cut at the token limit are marked with
`TRUNCATED response`. In 56 runs, the logs
also contain retry messages from the API (rate limits, timeouts, server and connection errors), in which
identifying details such as the API key have been replaced with `<redacted>`. Two options were added during the replication, so the result files of the earlier runs
(72 of 81) do not contain `fix_agreement_wording` and `max_output_tokens`; these runs used the
defaults (off and 90).

### Gemini 3.x runs (September 2026)

`replication_runs/gemini3/gemini35flash_31flashlite_cost_seed42.zip` contains one run of each of the
five cost experiments with **Gemini 3.5 Flash** and **Gemini 3.1 Flash-Lite** (thinking disabled,
temperature 0.1, seed 42, output limit 1024 tokens, 200 steps). Each log contains all prompts and answers; its last lines report the global cost and
the bullwhip effect.

With both models, negotiation + tool gives the lowest global cost, as in the Gemini 1.5 Flash runs.

### Original paper runs (Gemini 1.5 Flash and Pro)

`paper_runs/` contains the Gemini 1.5 run logs behind the paper's results, one folder per run:

| Folder | Content |
|--------|---------|
| `paper_appendix4_table1_costs_flash_logs/` | Cost runs (Appendix 4): standalone LLM, standalone LLM + tool, information sharing, information sharing + tool, negotiation + tool |
| `paper_table2_bullwhip_flash_logs/` | Bullwhip runs (Table 2), same five frameworks |
| `pro_runs/` | Gemini 1.5 Pro cost runs (Appendix 4) and bullwhip runs (Table 2) |

Each folder contains the run's `output.log`; its last lines report the global cost and the bullwhip effect.

## Customisation

### Using a Different Supply Chain Topology

1. Create your environment file based on `envs/serial.py`
2. Import it in `envs/env_wrappers.py`:
   ```python
   from envs.your_env import Env
   ```
3. Set `--num_agents` to match your environment

### LLM Configuration

The framework uses **Google Gemini** via the `google-genai` SDK. The paper used `gemini-1.5-flash` and `gemini-1.5-pro`, which Google has retired; choose the model with `--model_name` (default `gemini-2.5-flash`).
As in the paper, answers use a temperature of 0.1 and at most 90 output tokens. Models that cannot disable thinking (e.g. `gemini-2.5-pro`) do not fit in 90 tokens and are not supported.

**Note:** current Gemini models (tested: `gemini-2.5-flash`) often explain their answer instead of returning only a number. Many answers are then cut off at 90 tokens, and the code takes the first number in an answer as the order, which can be an unrelated number from the explanation. Check the `response after answer` lines in the run log before interpreting results.

As in the original code, failed API calls are retried: an agent's own decision (standalone or tentative) falls back to an order of 0 after 10 failed attempts, and most conversation calls retry until they succeed; an API error during the follow-up questions in the agreement stage stops the run. If a run stalls or agents order 0, check the run log (e.g. for a wrong model name or API key).

## Licence

The **code** in this repository is licensed under the [MIT License](LICENSE).

The accompanying **paper** is © 2025 The Author(s), published open access under the
[Creative Commons Attribution 4.0 International License (CC BY 4.0)](http://creativecommons.org/licenses/by/4.0/)
by Taylor & Francis. The CC BY 4.0 licence covers the article text and figures, not the code.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{jannelli2025agentic,
  title={Agentic LLMs in the supply chain: towards autonomous multi-agent consensus-seeking},
  author={Jannelli, Valeria and Sch{\"o}pf, Stefan and Bickel, Matthias and Netland, Torbj{\o}rn and Brintrup, Alexandra},
  journal={International Journal of Production Research},
  year={2025},
  publisher={Taylor \& Francis},
  doi={10.1080/00207543.2025.2604311}
}
```

## Authors

- **Valeria Jannelli** - ETH Zurich & University of Cambridge
- **Stefan Schöpf** - University of Cambridge & Alan Turing Institute
- **Matthias Bickel** - ETH Zurich
- **Torbjørn Netland** - ETH Zurich
- **Alexandra Brintrup** - University of Cambridge & Alan Turing Institute

## Contact

For questions about this code, please contact the corresponding author.
