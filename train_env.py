#!/usr/bin/env python
import sys
import absl
import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import socket
import numpy as np
from pathlib import Path
import torch
print(torch.__version__)
print(torch.version.cuda)
print(torch.backends.cudnn.enabled)
import logging
from datetime import datetime
from config import get_config
from envs.env_wrappers import SubprocVecEnv, DummyVecEnv

#from runners.separated.runner import CRunner as Runner
#from runners.separated.base_runner import Runner
from runners.separated.convo_runner import Runner

from torch.nn.parallel import DataParallel
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import login
import google.generativeai as genai
from langchain_google_genai import GoogleGenerativeAI
import openai



#model = genai.GenerativeModel('gemini-1.0-pro-latest')
#response = model.generate_content("The opposite of hot is")
#print(response.text)


def setup_logger(name, log_file, level=logging.DEBUG):
    """Function setup as many loggers as you want"""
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
        logger.handlers.clear()

    logger.setLevel(level)
    logger.addHandler(handler)
    return logger


logging.basicConfig(level=logging.DEBUG)

def make_train_env(all_args):
    return SubprocVecEnv(all_args)

def make_eval_env(all_args, H, B, C, F_C, DISCOUNT):
    return DummyVecEnv(all_args, H, B, C, F_C, DISCOUNT)

def parse_args(args, parser):
    all_args = parser.parse_known_args(args)[0]
    return all_args


if __name__ == "__main__":
    parser = get_config()
    all_args = parse_args(sys.argv[1:], parser)

    log_file = all_args.log_file if all_args.log_file else \
        f'run_logs/{all_args.experiment_name}-{datetime.now().strftime("%Y%m%d-%H%M%S")}.log'
    logger = setup_logger('train_env_logger', log_file)
    if not logger:
        print("Logger setup failed")

    seeds = all_args.seed

    print("all config: ", all_args)
    # cuda
    torch.cuda.empty_cache() #added this line
    print(all_args.cuda)
    print(torch.cuda.is_available())
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    torch.set_num_threads(all_args.n_training_threads)
    # Load the model and tokenizer

    
    #model_name = "microsoft/phi-1_5"
    #model_name = "google/gemma-2-9b-it"
    #model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
    #model_name = "albert/albert-base-v2"
    cache_dir_2 = "./cache_dir/llama-128k/model_cache"
    tokenizer = AutoTokenizer.from_pretrained(cache_dir_2)
    shared_model = {'model': None, 'tokenizer': tokenizer, 'device': device}

    #Unnecessary for now:
    if all_args.cuda_deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    #else:
        #print("choose to use cpu...")
        #device = torch.device("cpu")
        #torch.set_num_threads(all_args.n_training_threads)

    for seed in seeds:
        print("-------------------------------------------------Training starts for seed: " + str(seed)+ "---------------------------------------------------")

        run_dir = Path(os.path.split(os.path.dirname(os.path.abspath(__file__)))[
                        0] + "/results") / all_args.env_name / all_args.scenario_name / all_args.algorithm_name / all_args.experiment_name
        if not run_dir.exists():
            os.makedirs(str(run_dir))

        curr_run = 'run_seed_%i' % (seed + 1)

        seed_res_record_file = run_dir / "seed_results.txt"
        
        run_dir = run_dir / curr_run
        if not run_dir.exists():
            os.makedirs(str(run_dir))
        

        if not os.path.exists(seed_res_record_file):
            open(seed_res_record_file, 'a+')

        # seed
        #torch.manual_seed(seed)
        #torch.cuda.manual_seed_all(seed)
        #np.random.seed(seed)


        num_agents = all_args.num_agents
        #reproducibility
        base_seed = 42  # Base seed for reproducibility
        agent_seeds = [base_seed + i for i in range(num_agents + 2)]
        max_inv_default = "unbounded"
        max_ordering_default = 100
        max_inventory_capacity = [max_inv_default for _ in range(num_agents)]
        max_ordering_capacity = [max_ordering_default for _ in range(num_agents)]
        H = [1 for _ in range(num_agents + 2)]
        B = [1 for _ in range(num_agents + 2)]
        C = [1 for _ in range(num_agents + 2)]
        F_C = 1
        DISCOUNT = [1.0 for _ in range(num_agents + 2)]
        for i in range(num_agents+2):
            np.random.seed(agent_seeds[i])
            if i > 0 and i < num_agents:
                #max_inventory_capacity[i] = np.random.randint(50, 150) 
                H[i+1] = 1 #np.random.randint(1, 4)
                B[i+1] = H[i+1] #np.random.randint(1, 10)
                C[i+1] = H[i+1] #np.random.randint(1, 10)
                DISCOUNT[i+1] = np.random.uniform(0.8, 0.99)
            else:
                H[i] = 1 #np.random.randint(1, 4)
                B[i] = H[i] #np.random.randint(1, 10)
                C[i] = H[i] #np.random.randint(1, 10)
                DISCOUNT[i] = np.random.uniform(0.8, 0.99)

        # env
        #envs = make_train_env(all_args)
        eval_envs = make_eval_env(all_args, H, B, C, F_C, DISCOUNT) if all_args.use_eval else None
        

        config = {
            "all_args": all_args,
            #"envs": envs,
            "eval_envs": eval_envs,
            "num_agents": num_agents,
            "device": device,
            "run_dir": run_dir
        }

        # run experiments
        print("main")
        runner = Runner(config, H, B, C, F_C, DISCOUNT, max_inventory_capacity, max_ordering_capacity)
        print("init over")
        reward, bw = runner.run(shared_model)

        with open(seed_res_record_file, 'a+') as f:
            f.write(str(seed) + ' ' + str(reward) + ' ')
            #changed the following to a comment
            '''
            for fluc in bw:
                f.write(str(fluc) + ' ')
            '''
            f.write('\n')

        # post process
        #envs.close()
        eval_envs.close()
        #if all_args.use_eval and eval_envs is not envs:
        #    eval_envs.close()

    