#!/usr/bin/env python
"""Runs one experiment. Options defined in config.py."""
import sys
import os
from pathlib import Path
import logging
from datetime import datetime
from config import get_config
from envs.env_wrappers import DummyVecEnv
from runners.separated.convo_runner import Runner


def setup_logger(name, log_file, level=logging.DEBUG):
    log_dir = "./run_logs"
    if not os.path.exists(log_dir):
        try:
            os.makedirs(log_dir)
            print(f"Created directory {log_dir}")
        except Exception as e:
            print(f"Failed to create directory {log_dir}: {e}")
            return None

    # Refuse to overwrite existing log files to protect historical runs.
    if os.path.exists(log_file):
        raise FileExistsError(
            f"\nLog file already exists: {log_file}\n"
            f"To protect historical logs this run will not overwrite it.\n"
            f"Pass --log_file <new_path> to write the rerun to a different file."
        )

    try:
        with open(log_file, 'w'):
            pass
    except Exception as e:
        print(f"Cannot write to log file {log_file}: {e}")
        return None

    handler = logging.FileHandler(log_file, mode='w')
    handler.setFormatter(logging.Formatter(' %(message)s'))

    logger = logging.getLogger(name)
    if logger.hasHandlers():
        logger.handlers.clear()  # avoid duplicate handlers if logger is reused in same process

    logger.setLevel(level)
    logger.addHandler(handler)
    return logger


logging.basicConfig(level=logging.WARNING)  # the run log file keeps everything at DEBUG level


def make_eval_env(all_args, H, B, C, F_C):
    return DummyVecEnv(all_args, H, B, C, F_C)


def parse_args(args, parser):
    all_args = parser.parse_known_args(args)[0]  # ignore runner-specific args not in shared config
    return all_args


if __name__ == "__main__":
    parser = get_config()
    all_args = parse_args(sys.argv[1:], parser)

    log_file = all_args.log_file if all_args.log_file else \
        f'run_logs/{all_args.experiment_name}-{datetime.now().strftime("%Y%m%d-%H%M%S")}.log'
    logger = setup_logger('train_env_logger', log_file)
    if not logger:
        print("Logger setup failed")

    seeds = [all_args.seed]

    print("all config: ", all_args)

    for seed in seeds:
        print("-------------------------------------------------Training starts for seed: " + str(seed)+ "---------------------------------------------------")

        run_dir = Path(os.path.dirname(os.path.abspath(__file__))) / "results" / all_args.env_name / all_args.scenario_name / all_args.algorithm_name / all_args.experiment_name
        if not run_dir.exists():
            os.makedirs(str(run_dir))

        seed_res_record_file = run_dir / "seed_results.txt"
        if not os.path.exists(seed_res_record_file):
            open(seed_res_record_file, 'a+')

        num_agents = all_args.num_agents
        max_inv_default = "unbounded"
        max_ordering_default = 100
        max_inventory_capacity = [max_inv_default for _ in range(num_agents)]
        max_ordering_capacity = [max_ordering_default for _ in range(num_agents)]
        # H = holding, B = backlog, C = ordering cost per unit, F_C = fixed ordering cost (not charged, see FIXED_COST in serial.py)
        H = [1 for _ in range(num_agents + 2)]
        B = [1 for _ in range(num_agents + 2)]
        C = [1 for _ in range(num_agents + 2)]
        F_C = 1

        eval_envs = make_eval_env(all_args, H, B, C, F_C)

        config = {
            "all_args": all_args,
            "eval_envs": eval_envs,
            "num_agents": num_agents,
        }

        runner = Runner(config, max_inventory_capacity, max_ordering_capacity)
        final_cost, bw = runner.run()

        with open(seed_res_record_file, 'a+') as f:
            model_used = all_args.model_name if all_args.algorithm_name in ("llm", "communication") else "-"
            f.write(f"seed={seed} global_cost={final_cost} bullwhip={bw} model={model_used} "
                    f"fix_forecast_tool={int(all_args.fix_forecast_tool)} fix_tentative_decisions={int(all_args.fix_tentative_decisions)} "
                    f"fix_agreement_wording={int(all_args.fix_agreement_wording)} "
                    f"log={log_file}\n")
