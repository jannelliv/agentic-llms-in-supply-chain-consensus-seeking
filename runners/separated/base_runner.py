    
import time
import requests
import json
import os
import numpy as np
from itertools import chain
import torch
from tensorboardX import SummaryWriter
from utils.separated_buffer import SeparatedReplayBuffer
from utils.util import update_linear_schedule
from algorithms.HeuristicAgent import HeuristicAgent
from algorithms.LlmSimpleAgent import LlmSimpleAgent
from algorithms.LlmJsonAgent import LlmJsonAgent
#from algorithms.LangChainAgent import LangChainAgent
import matplotlib
matplotlib.use('Agg')  # or 'Qt5Agg', 'GTK3Agg', etc., depending on your system
import matplotlib.pyplot as plt
import wandb
import logging

# Basic configuration for logging
logging.basicConfig(
    filename='app.log',           # Log file name
    filemode='w',                 # Overwrite the log file
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',  # Log format
    level=logging.DEBUG           # Log level
)

logger = logging.getLogger()


def _t2n(x):
    return x.detach().cpu().numpy()

class Runner(object):
    def __init__(self, config, H, B, C, F_C, DISCOUNT, max_inventory_capacity):
        logger.info("Initializing Runner with config")
        self.all_args = config['all_args']
        #self.envs = config['envs']
        self.eval_envs = config['eval_envs']
        self.device = config['device']
        self.num_agents = config['num_agents']
        #added:
        self.observation_cache = {i: [] for i in range(self.num_agents)}
        self.observation_directory = "/home/scail/Documents/GitHub/llm-powered-agent-network/"


        # parameters
        self.env_name = self.all_args.env_name
        self.algorithm_name = self.all_args.algorithm_name
        self.experiment_name = self.all_args.experiment_name
        self.use_centralized_V = self.all_args.use_centralized_V
        self.use_obs_instead_of_state = self.all_args.use_obs_instead_of_state
        self.num_env_steps = self.all_args.num_env_steps
        self.episode_length = self.all_args.episode_length
        self.n_rollout_threads = self.all_args.n_rollout_threads
        self.n_eval_rollout_threads = self.all_args.n_eval_rollout_threads
        self.use_linear_lr_decay = self.all_args.use_linear_lr_decay
        self.hidden_size = self.all_args.hidden_size
        self.use_render = self.all_args.use_render
        self.recurrent_N = self.all_args.recurrent_N
        self.use_single_network = self.all_args.use_single_network
        # interval
        self.save_interval = self.all_args.save_interval
        self.use_eval = self.all_args.use_eval
        self.eval_interval = self.all_args.eval_interval
        self.log_interval = self.all_args.log_interval
        self.n_warmup_evaluations = self.all_args.n_warmup_evaluations
        self.n_no_improvement_thres = self.all_args.n_no_improvement_thres

        # dir
        self.model_dir = self.all_args.model_dir

        if self.use_render:
            import imageio
            self.run_dir = config["run_dir"]
            self.gif_dir = str(self.run_dir / 'gifs')
            if not os.path.exists(self.gif_dir):
                os.makedirs(self.gif_dir)
        else:
            self.run_dir = config["run_dir"]
            self.log_dir = str(self.run_dir / 'logs')
            if not os.path.exists(self.log_dir):
                os.makedirs(self.log_dir)
            self.writter = SummaryWriter(self.log_dir)
            self.save_dir = str(self.run_dir / 'models')
            if not os.path.exists(self.save_dir):
                os.makedirs(self.save_dir)


    def initialize_agents(self, agent_type, shared_model):
        logger.info(f"Initializing agents of type {agent_type}")
        if agent_type == "heuristic":
            self.agents = [HeuristicAgent(i) for i in range(self.num_agents)]
        elif agent_type == "llm":
                self.agents = [LlmSimpleAgent(i, shared_model) for i in range(self.num_agents)]    
        elif agent_type == "json":
                self.agents = [LlmJsonAgent(i, shared_model) for i in range(self.num_agents)] 
        else:
            logger.error(f"Agent type {agent_type} is not implemented")
            raise NotImplementedError


################################## Start of run() ################################################
################################################################################################
################################################################################################

    def run(self, shared_model):
        agent_types = ["llm"]
        all_cumulative_global_costs = {}
        total_rewards = []

        for agent_type in agent_types:
            logger.info(f"Running simulation for agent type: {agent_type}")
            print(f"Running simulation for agent type: {agent_type}")
            self.initialize_agents(agent_type, shared_model)
            cumulative_global_costs = self.run_single_agent(agent_type)
            all_cumulative_global_costs[agent_type] = cumulative_global_costs

        self.plot_cum_global(all_cumulative_global_costs)
        return np.mean(total_rewards), None #changed rewards to total_rewards


    def run_single_agent(self, agent_type):
        #self.clear_observation_files(self.observation_directory)
        wandb.init(project="llm-agent-network", entity="pom-scail")
        #wandb.run.notes = "When comparing this run (llm-prompt-demand-per-agent-statio) with llm-prompt-added-demand-statio, we notice that they are basically identical. SO in the stationary demand, adding info about the demands at each echelon does not significantly increase performance."
        
        actions = []
        observations, _ = self.eval_envs.reset() #changed envs to eval_envs
        if observations is None:
            logger.error("Initial observations from environment are None.")
            raise ValueError("Initial observations from environment are None.")
        

        if isinstance(observations[0], np.ndarray):
            logger.debug(f"Shape of the numpy array in observations: {observations[0].shape}")
            print("Shape of the numpy array in observations:", observations[0].shape)
        
        step_counter = 0


        inventories = [[] for _ in range(self.num_agents)]
        backlogs = [[] for _ in range(self.num_agents)]
        orders = [[] for _ in range(self.num_agents)]

        cumulative_local_costs = [[] for _ in range(self.num_agents)]
        cumulative_global_costs = []
        
        while True:
            actions = [] # Reset actions at the beginning of each step
            logger.info(f"STEP: {step_counter}")
            print("STEP: ", step_counter)
            actual_observations = observations[0]
            print(f"Step {step_counter}: actual_observations {actual_observations}")
            logger.debug(f"Step {step_counter}: actual_observations {actual_observations}")
            for agent_id in range(self.num_agents):
                logger.debug(f"Storing observation for agent {agent_id} at step {step_counter}: {actual_observations[agent_id]}")
                print(f"Storing observation for agent {agent_id} at step {step_counter}: {actual_observations[agent_id]}")
                if actual_observations[agent_id] is None:
                    logger.error("Received None observation for an agent.")
                    raise ValueError("Received None observation for an agent.")
                
                #self.store_observations(agent_id, step_counter, actual_observations[agent_id][0], actual_observations[agent_id][1], actual_observations[agent_id][2], self.observation_directory) 
                if agent_type == "heuristic":
                    actions.append(self.agents[agent_id].act(actual_observations[agent_id]))
                elif agent_type == "llm":
                    objective_function = (
                        "Minimize the total cost, where the total cost is the sum of:\n"
                        "- Holding cost: inventory level * (holding cost coefficient = {self.eval_envs.env_list[0].H})\n"
                        "- Backlog cost: backlog level * (backlog cost coefficient = {self.eval_envs.env_list[0].B})\n"
                        "- Ordering cost: order quantity * (ordering cost coefficient = {self.eval_envs.env_list[0].C[agent_id]})\n"
                        "- Fixed cost: a fixed cost (= {self.eval_envs.env_list[0].F_C}) if the order quantity is greater than zero")
                    current_cumulative_local_cost = self.eval_envs.env_list[0].cumulative_local_costs[agent_id]
                    logger.debug(f"Current cumulative local cost: {current_cumulative_local_cost}")
                    logger.debug(f"Objective function: {objective_function}")
                    if agent_id == 0:
                        customer_demand = self.eval_envs.env_list[0].demand_list
                        index_x = 10
                        elements = self.get_elements(customer_demand, index_x)
                        actions.append(self.agents[agent_id].act(actual_observations[agent_id], elements, current_cumulative_local_cost, objective_function))
                    elif agent_id == 1 or agent_id == 2:
                        demand_action = self.eval_envs.env_list[0].action_history[agent_id-1]
                        index_x = 10
                        elements = self.get_elements(demand_action, index_x)
                        actions.append(self.agents[agent_id].act(actual_observations[agent_id], elements, current_cumulative_local_cost, objective_function))
                
                inventories[agent_id].append(actual_observations[agent_id][0])
                backlogs[agent_id].append(actual_observations[agent_id][1])
                orders[agent_id].append(actual_observations[agent_id][2])

                if step_counter >= len(self.eval_envs.env_list[0].demand_list):
                    break
                # Log inventory data to wandb
                wandb.log({f"Agent {agent_id + 1} Inventory": actual_observations[agent_id][0], 
                    "Step": step_counter, 
                    f"Agent {agent_id + 1} Backlog": actual_observations[agent_id][1],
                    f"Agent {agent_id + 1} Orders": actual_observations[agent_id][2], 
                    "Cumulative Global Cost": self.eval_envs.get_cumulative_global_cost(),
                    f"Agent {agent_id + 1} Local cost": self.eval_envs.cumulative_local_costs[agent_id],
                    f"Demand": self.eval_envs.env_list[0].demand_list[step_counter],
                    f"run comment": "llm"})
                
                
            if step_counter >= len(self.eval_envs.env_list[0].demand_list):
                break   
            observations, rewards, dones, info = self.eval_envs.step(actions) #changed envs to eval_envs

            # Update cumulative costs
            self.eval_envs.update_cumulative_costs()
            cumulative_global_costs.append(self.eval_envs.get_cumulative_global_cost())
            for agent_id in range(self.num_agents):
                cumulative_local_costs[agent_id].append(self.eval_envs.get_cumulative_local_costs()[agent_id])

            
            #total_rewards.append(rewards)

            step_counter +=1
            if np.all(dones): #added "np."
                break
        
        wandb.finish()
        return cumulative_global_costs

        
    
################################## End of run() ################################################
################################################################################################
################################################################################################
    def plot_cum_global(self, all_cumulative_global_costs):
        plt.figure(figsize=(10, 6))
        for agent_type, costs in all_cumulative_global_costs.items():
            plt.plot(range(len(costs)), costs, label=f'{agent_type} Agent')
        plt.xlabel("Steps")
        plt.ylabel("Cumulative Global Cost")
        plt.title("Cumulative Global Cost over time for different agents")
        plt.legend()
        plt.grid(True)
        plt.savefig('cumulative_global_costs_comparison.png')
        plt.show()
    
    def plot_results(self, cumulative_global_costs, steps_x, inventories, backlogs, orders):
        # Plotting
        plt.figure(figsize=(10, 6))
        for agent_id in range(self.num_agents):
            plt.plot(steps_x, inventories[agent_id], label=f'Agent {agent_id + 1} Inventory')
        plt.xlabel("Steps")
        plt.ylabel("Inventory level") 
        plt.title("Inventory levels for each agent over time")
        plt.legend()
        plt.grid(True)
        plt.savefig('inventory.png')
        plt.show()

        plt.figure(figsize=(10, 6))
        for agent_id in range(self.num_agents):
            plt.plot(steps_x, backlogs[agent_id], label=f'Agent {agent_id + 1} Backlog')
        plt.xlabel("Steps")
        plt.ylabel("Backlogs") 
        plt.title("Backlogs for each agent over time")
        plt.legend()
        plt.grid(True)
        #plt.savefig('backlogs.png')
        #plt.show()

        #plt.figure(figsize=(10, 6))
        for agent_id in range(self.num_agents):
            plt.plot(steps_x, orders[agent_id], label=f'Agent {agent_id + 1} Orders')
        plt.xlabel("Steps")
        plt.ylabel("Orders") 
        plt.title("Orders for each agent over time")
        plt.legend()
        plt.grid(True)
        #plt.savefig('orders.png')
        #plt.show()

         # Plotting Cumulative Global Cost
        #plt.figure(figsize=(10, 6))
        plt.plot(steps_x, cumulative_global_costs, label='Cumulative Global Cost')
        plt.xlabel("Steps")
        plt.ylabel("Cumulative Global Cost") 
        plt.title("Cumulative Global Cost over time")
        plt.legend()
        plt.grid(True)
        #plt.savefig('cumulative_global_cost.png')
        #plt.show()


    def clear_observation_files(self, directory):
        if not os.path.exists(directory):
            os.makedirs(directory)
        for agent_id in range(self.num_agents):
            filename = os.path.join(directory, f'agent_{agent_id}_observations.json')
            if os.path.isdir(filename):
                print(f"Error: A directory exists with the same name as the file {filename}. Please remove the directory.")
                continue
            if not os.path.isfile(filename):
                open(filename, 'w').close()
            #filename_specific = f'agent_{agent_id}_observations.json'
            with open(filename, 'w') as file:
                file.truncate(0)  # Empty the file
                print(f"Emptied observation file for agent {agent_id}")

    def warmup(self):
        raise NotImplementedError

    def collect(self, step):
        raise NotImplementedError

    def insert(self, data):
        raise NotImplementedError
    
    @torch.no_grad()
    def compute(self):
        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_rollout()
            next_value = self.trainer[agent_id].policy.get_values(self.buffer[agent_id].share_obs[-1], 
                                                                self.buffer[agent_id].rnn_states_critic[-1],
                                                                self.buffer[agent_id].masks[-1])
            next_value = _t2n(next_value)
            self.buffer[agent_id].compute_returns(next_value, self.trainer[agent_id].value_normalizer)

    def train(self):
        train_infos = []
        # random update order

        action_dim=self.buffer[0].actions.shape[-1]
        factor = np.ones((self.episode_length, self.n_rollout_threads, 1), dtype=np.float32)

        for agent_id in torch.randperm(self.num_agents):
            self.trainer[agent_id].prep_training()
            self.buffer[agent_id].update_factor(factor)
            available_actions = None if self.buffer[agent_id].available_actions is None \
                else self.buffer[agent_id].available_actions[:-1].reshape(-1, *self.buffer[agent_id].available_actions.shape[2:])
            
            old_actions_logprob, _ =self.trainer[agent_id].policy.actor.evaluate_actions(self.buffer[agent_id].obs[:-1].reshape(-1, *self.buffer[agent_id].obs.shape[2:]),
                                                            self.buffer[agent_id].rnn_states[0:1].reshape(-1, *self.buffer[agent_id].rnn_states.shape[2:]),
                                                            self.buffer[agent_id].actions.reshape(-1, *self.buffer[agent_id].actions.shape[2:]),
                                                            self.buffer[agent_id].masks[:-1].reshape(-1, *self.buffer[agent_id].masks.shape[2:]),
                                                            available_actions,
                                                            self.buffer[agent_id].active_masks[:-1].reshape(-1, *self.buffer[agent_id].active_masks.shape[2:]))
            train_info = self.trainer[agent_id].train(self.buffer[agent_id])

            new_actions_logprob, _ =self.trainer[agent_id].policy.actor.evaluate_actions(self.buffer[agent_id].obs[:-1].reshape(-1, *self.buffer[agent_id].obs.shape[2:]),
                                                            self.buffer[agent_id].rnn_states[0:1].reshape(-1, *self.buffer[agent_id].rnn_states.shape[2:]),
                                                            self.buffer[agent_id].actions.reshape(-1, *self.buffer[agent_id].actions.shape[2:]),
                                                            self.buffer[agent_id].masks[:-1].reshape(-1, *self.buffer[agent_id].masks.shape[2:]),
                                                            available_actions,
                                                            self.buffer[agent_id].active_masks[:-1].reshape(-1, *self.buffer[agent_id].active_masks.shape[2:]))

            factor = factor*_t2n(torch.prod(torch.exp(new_actions_logprob-old_actions_logprob),dim=-1).reshape(self.episode_length,self.n_rollout_threads,1))
            train_infos.append(train_info)      
            self.buffer[agent_id].after_update()

        return train_infos

    def save(self):
        for agent_id in range(self.num_agents):
            if self.use_single_network:
                policy_model = self.trainer[agent_id].policy.model
                torch.save(policy_model.state_dict(), str(self.save_dir) + "/model_agent" + str(agent_id) + ".pt")
            else:
                policy_actor = self.trainer[agent_id].policy.actor
                torch.save(policy_actor.state_dict(), str(self.save_dir) + "/actor_agent" + str(agent_id) + ".pt")
                policy_critic = self.trainer[agent_id].policy.critic
                torch.save(policy_critic.state_dict(), str(self.save_dir) + "/critic_agent" + str(agent_id) + ".pt")

    def restore(self):
        for agent_id in range(self.num_agents):
            if self.use_single_network:
                policy_model_state_dict = torch.load(str(self.model_dir) + '/model_agent' + str(agent_id) + '.pt')
                self.policy[agent_id].model.load_state_dict(policy_model_state_dict)
            else:
                policy_actor_state_dict = torch.load(str(self.model_dir) + '/actor_agent' + str(agent_id) + '.pt')
                self.policy[agent_id].actor.load_state_dict(policy_actor_state_dict)
                policy_critic_state_dict = torch.load(str(self.model_dir) + '/critic_agent' + str(agent_id) + '.pt')
                self.policy[agent_id].critic.load_state_dict(policy_critic_state_dict)

    def log_train(self, train_infos, total_num_steps): 
        for agent_id in range(self.num_agents):
            for k, v in train_infos[agent_id].items():
                agent_k = "agent%i/" % agent_id + k
                self.writter.add_scalars(agent_k, {agent_k: v}, total_num_steps)

    def store_observations(self,agent_id, step, current_inventory, current_backlog, latest_order, directory):
        if not os.path.exists(directory):
            os.makedirs(directory)

        filename = os.path.join(directory, f'agent_{agent_id}_observations.json')
        
        observation = {
            "current_step": step,
            "current_inventory": int(current_inventory),
            "current_backlog": int(current_backlog),
            "latest_order": int(latest_order)
        }

        print(f"Storing observation for agent {agent_id} at step {step}: {observation}")

        # Cache the observation in memory
        self.observation_cache[agent_id].append(observation)

        # Periodically write to file to minimize I/O operations
        if step % 10 == 0:  #was 100
            self.write_observations_to_file(agent_id, filename)

    
    def write_observations_to_file(self, agent_id, filename):
        # Check if the filename is a directory
        if os.path.isdir(filename):
            print(f"Error: A directory exists with the same name as the file {filename}. Please remove the directory.")
            return
        data = []

        if os.path.exists(filename):
            if os.path.getsize(filename) > 0:  # Check if the file is not empty
                try:
                    with open(filename, 'r') as file:
                        data = json.load(file)
                        if isinstance(data, dict):
                            data = [data]
                except json.JSONDecodeError as e:
                    print(f"JSON decoding error while reading {filename}: {e}")
            else:
                print(f"File {filename} is empty.")
    
        # Append the cached observations
        print(f"Writing observations to file for agent {agent_id}. Cache size: {len(self.observation_cache[agent_id])}")
        data.extend(self.observation_cache[agent_id])
        self.observation_cache[agent_id] = []

        # Write updated data back to the JSON file
        with open(filename, 'w') as file:
            json.dump(data, file, indent=4)
        print(f"Successfully wrote observations to file for agent {agent_id}")

    def log_env(self, env_infos, total_num_steps):
        for k, v in env_infos.items():
            if len(v) > 0:
                self.writter.add_scalars(k, {k: np.mean(v)}, total_num_steps)

    def get_elements(self, lst, x):
        if x < 0:
            x= 0
        if x >= len(lst):
            x = len(lst) - 1    

        start_index = max(0, x-10)
    
        result = lst[start_index:x+1]
    
        return result