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

This repository builds on an underlying **multi-agent reinforcement learning (MARL) supply chain environment** that provides the simulation core: the serial and network supply chain environments (`envs/`), the HAPPO-based RL infrastructure (`algorithms/happo_trainer.py`, `algorithms/actor_critic.py`, `algorithms/happo_policy.py`, `algorithms/utils/`, `utils/`), and the base runner scaffolding. The original MARL environment was designed for training neural RL agents in supply chain settings.

The **LLM consensus-seeking framework** is built on top of this foundation and is the primary contribution of this work. The key files of the LLM framework are:

| File | Description |
|------|-------------|
| `runners/separated/convo_runner.py` | Main simulation runner orchestrating multi-agent conversations with LangGraph |
| `algorithms/LlmSimpleAgent.py` | LLM agent implementations and tool invocations |
| `algorithms/HeuristicAgent.py` | Heuristic policy agents used as hard and soft baselines |
| `prompts/bw_prompts.py` | Prompt templates for the bullwhip effect minimization use case |
| `prompts/costs_prompts.py` | Prompt templates for the cost minimization use case |
| `train_env.py` | Main entry point (adapted from the MARL base) |

## Installation

### Prerequisites
- Python 3.9–3.11
- A Google Gemini API key

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/jannelliv/llm-powered-agent-network.git
   cd llm-powered-agent-network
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

   Create a `.env` file in the project root:
   ```
   GOOGLE_API_KEY=your_google_api_key_here
   ```

## Quick Start

Run an experiment with default settings:

```bash
python train_env.py
```

### Example Commands

Each experiment targets one of two objectives, controlled by the `--bullwhip` flag:
- **Global costs** (default): minimise total holding, backlog, and ordering costs across all agents.
- **Bullwhip effect** (`--bullwhip`): minimise order variability amplification across the supply chain.

**Heuristic baseline — costs objective:**
```bash
python train_env.py --algorithm_name heuristic --experiment_name heuristic-costs --num_agents 3
```

**Heuristic baseline — bullwhip objective:**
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

**Communicating LLM agents (consensus-seeking) — costs objective:**
```bash
python train_env.py --algorithm_name communication --experiment_name convo-costs --num_agents 3
```

**Communicating LLM agents (consensus-seeking) — bullwhip objective:**
```bash
python train_env.py --algorithm_name communication --experiment_name convo-bullwhip --num_agents 3 --bullwhip
```

Each run writes its log to `run_logs/<experiment_name>-<timestamp>.log`. Override the path with `--log_file <path>`.

## Project Structure

```
llm-powered-agent-network/
│
│  # ── LLM consensus-seeking framework (primary contribution) ──────────────
├── train_env.py              # Main entry point
├── runners/
│   └── separated/
│       └── convo_runner.py   # Multi-agent conversation runner (LangGraph)
│
├── algorithms/
│   ├── LlmSimpleAgent.py     # LLM agent with tool invocations
│   ├── HeuristicAgent.py     # Heuristic policy baselines
│   └── SimpleConvoAgent.py   # Conversation-capable agent wrapper
│
├── prompts/
│   ├── bw_prompts.py         # Bullwhip effect minimization prompts
│   └── costs_prompts.py      # Cost minimization prompts
│
├── tools/
│   └── forecasting_tools.py  # Demand forecasting tools
│
│  # ── Underlying MARL supply chain environment ──────────────────────────
├── envs/
│   ├── serial.py             # 3-tier serial supply chain environment
│   ├── net_2x3.py            # 2x3 network topology environment
│   ├── env_wrappers.py       # Gym-compatible environment wrappers
│   └── generator.py          # Demand generation (Merton Jump Diffusion)
│
├── algorithms/
│   ├── happo_trainer.py      # HAPPO RL trainer
│   ├── actor_critic.py       # Actor-critic network
│   ├── happo_policy.py       # HAPPO policy
│   └── utils/                # Neural network utilities
│
├── utils/                    # General utilities (replay buffer, value norm, etc.)
│
│  # ── Data & results ───────────────────────────────────────────────────
├── config.py                 # Configuration and argument parsing
├── requirements.txt          # Python dependencies
├── test_data/
│   └── test_demand_merton/   # Pre-generated Merton demand sequences
└── run_logs/                 # Folder for experiment logs 
```

## Configuration

Key parameters in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--algorithm_name` | `heuristic` | Agent type: `heuristic`, `llm`, `communication`, `happo` |
| `--bullwhip` | `False` | Optimize for bullwhip effect; omit to optimize for global costs |
| `--num_agents` | `3` | Number of agents in supply chain |
| `--episode_length` | `200` | Steps per episode |
| `--use_eval` | `True` | Enable evaluation mode |
| `--experiment_name` | `check` | Name used to label log files |
| `--log_file` | auto | Override log file path (default: `run_logs/<experiment_name>-<timestamp>.log`) |

### Environment Parameters (in `envs/serial.py`)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `LEAD_TIME` | `2` | Order delivery delay (periods) |
| `H[i]` | `1` | Holding cost per unit |
| `B[i]` | `1` | Backlog cost per unit |
| `C[i]` | `1` | Ordering cost per unit |

## Consensus-Seeking Frameworks

This implementation provides five LLM-based frameworks with increasing sophistication:

| Framework | Description |
|-----------|-------------|
| **Standalone LLM** | Each agent makes independent decisions based on local observations |
| **LLM + Tool** | Agents use forecasting tools (demand prediction or EOQ) |
| **Information Sharing** | Agents exchange observations with immediate neighbors |
| **Info Sharing + Tool** | Combines tool outputs with neighbor information |
| **Negotiation + Tool** | Agents negotiate with neighbors over tool-based proposals |

The negotiation framework uses [LangGraph](https://langchain-ai.github.io/langgraph/) for multi-agent orchestration.

### Experiment Configuration

The objective (costs vs. bullwhip) is set via the `--bullwhip` CLI flag (see [Example Commands](#example-commands)).

The remaining experiment settings are hardcoded as module-level globals at the top of `runners/separated/convo_runner.py` and must be edited directly before running:

| Variable | Default | Description |
|----------|---------|-------------|
| `agent_types` | `["heuristic_with_tool"]` | List of heuristic variants to run. `"heuristic"` uses the pure (s, S) policy; `"heuristic_with_tool"` uses EOQ (bullwhip objective) or demand forecasting (costs objective). Both entries can be included to run both variants back-to-back. |
| `use_tool_llm` | `True` | Whether LLM agents use a forecasting tool (demand prediction or EOQ). Set to `False` for the tool-free framework variants. |
| `communication_boolean` | `True` | Whether agents communicate with neighbours. Set to `False` for the standalone LLM baseline. |
| `num_iter` | `3` | Number of back-and-forth conversation turns between neighbouring agents. |
| `share_tentative_decision_during_convo` | `True` | Whether agents share their tentative order decision before the conversation starts. Was kept `True` in all paper experiments. |
| `prev_demand_obs` | `30` | Number of historical demand observations passed to the tool. Must be greater than 10 to avoid bullwhip values above 1. |

## Metrics

### Global Cost
Sum of inventory holding costs, backlog costs, and ordering costs across all agents.

### Bullwhip Effect
Coefficient of variation of orders at each echelon:
```
BW_i = σ(orders) / μ(orders)
```

## Supply Chain Environment

The simulation models a **3-tier serial supply chain**:

```
[Manufacturer] → [Distributor] → [Retailer] → [Customer]
     Agent 2         Agent 1        Agent 0      (Demand)
```

- **Demand flows upstream** (customer → retailer → distributor → manufacturer)
- **Products flow downstream** (manufacturer → distributor → retailer → customer)
- **Partial observability**: Each agent only sees its local state and immediate neighbors

## Results

Our experiments show that:
1. **Negotiation reduces bullwhip effect** by up to 66.2% compared to information sharing with tool.
2. **Tool-equipped agents** outperform traditional restocking policies
3. **Communication frameworks** achieve better global outcomes than standalone agents

See the paper for detailed experimental results and analysis.

## Customization

### Using a Different Supply Chain Topology

1. Create your environment file based on `envs/template.py`
2. Import it in `envs/env_wrappers.py`:
   ```python
   from envs.your_env import Env
   ```
3. Update `--num_agents` in `config.py` to match your environment

### LLM Configuration

The framework uses **Google Gemini** (`gemini-1.5-flash`, `gemini-1.5-pro`). Configure the model in `algorithms/LlmSimpleAgent.py`.
The paper experiments use a temperature of 0.1, which keeps outputs
near-deterministic while still allowing an agent to re-query when the LLM
returns an incorrectly formatted response.

## Docker Support

Build and run with Docker:

```bash
docker build -t llm-supply-chain .
docker run -it --env-file .env llm-supply-chain
```

## License

The **code** in this repository is licensed under the [MIT License](LICENSE).

The accompanying **paper** is © 2025 The Author(s), published open access under the
[Creative Commons Attribution 4.0 International License (CC BY 4.0)](http://creativecommons.org/licenses/by/4.0/)
by Taylor & Francis. The CC BY 4.0 license covers the article text and figures, not the code.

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

For questions about this code, please open an issue or contact the authors.
