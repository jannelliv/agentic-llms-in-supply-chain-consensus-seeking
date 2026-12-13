import numpy as np
import os
import logging

logger = logging.getLogger('train_env_logger')

S_I = 10
S_O = 10
LEAD_TIME = 2
OBS_DIM = LEAD_TIME + 3

EVAL_PTH = "./test_data/test_demand_merton/"

FIXED_COST = False


def get_eval_data():
    """Reads the demand sequence in 13.txt. n_eval is the number of files in EVAL_PTH."""
    eval_files = os.listdir(EVAL_PTH)
    logger.info(f"EVAL_PTH: {EVAL_PTH}")
    eval_data = []
    n_eval = len(eval_files)
    logger.info(f"Number of evaluation files: {n_eval}")
    logger.info(f"Files: {eval_files}")
    single_file = ["13.txt"]
    for file in single_file:
        data = []
        with open(EVAL_PTH + file, "rb") as f:
            lines = f.readlines()
            for line in lines:
                data.append(int(line))
        eval_data.append(data)
    return n_eval, eval_data


class Env(object):

    def __init__(self, passed_args, H, B, C, F_C):
        self.passed_args = passed_args
        self.agent_num = passed_args.num_agents
        self.obs_dim = OBS_DIM

        self.inventory = []
        self.backlog = []
        self.order = []
        self.record_act_sta = [[] for i in range(self.agent_num)]
        self.eval_episode_len = passed_args.episode_length
        self.episode_max_steps = passed_args.episode_length

        self.H = H
        self.B = B
        self.C = C
        self.F_C = F_C

        self.lead_time = LEAD_TIME

        self.demand_list = []
        self.step_num = 0
        self.eval_bw_res = []

        self.n_eval, self.eval_data = get_eval_data()
        self.eval_index = 0

    def reset(self):
        self.step_num = 0
        print("EPisode length:", str(self.eval_episode_len))

        self.backlog = [0 for i in range(self.agent_num)]
        self.action_history = [[] for i in range(self.agent_num)]
        self.level_num = self.agent_num
        self.inventory = [S_I for i in range(self.agent_num)]
        self.order = [[S_O for i in range(LEAD_TIME)] for j in range(self.agent_num)]

        self.cumulative_global_cost = 0
        self.cumulative_local_costs = [0 for _ in range(self.agent_num)]

        self.demand_list = self.eval_data[self.eval_index]
        self.eval_index += 1
        print("self.eval_index", str(self.eval_index))
        print("self.n_eval", str(self.n_eval))
        if self.eval_index == self.n_eval:
            self.eval_index = 0

        sub_agent_obs = self.get_reset_obs()
        return sub_agent_obs

    def step(self, actions):
        action = self.action_map(actions)
        reward = self.state_update(action)
        self.update_cumulative_costs()
        sub_agent_obs = self.get_step_obs(action)
        sub_agent_reward = self.get_processed_rewards(reward)

        if self.step_num > self.episode_max_steps:
            sub_agent_done = [True for i in range(self.agent_num)]
        else:
            sub_agent_done = [False for i in range(self.agent_num)]
        sub_agent_info = [[] for i in range(self.agent_num)]

        return [sub_agent_obs, sub_agent_reward, sub_agent_done, sub_agent_info]

    def get_eval_bw_res(self):
        return self.eval_bw_res

    def action_map(self, action):
        self.current_orders = action
        mapped_actions = [i for i in action]
        return mapped_actions

    def get_reset_obs(self):
        sub_agent_obs = []
        for i in range(self.level_num):
            arr = np.array([self.inventory[i], 0, S_O] + self.order[i])
            arr = np.reshape(arr, (self.obs_dim,))
            sub_agent_obs.append(arr)
        return sub_agent_obs

    def get_step_obs(self, action):
        """Each agent sees its inventory, its backlog, the order it just received (customer demand for agent 0) and its orders in transit."""
        sub_agent_obs = []

        arr = np.array([self.inventory[0], self.backlog[0], self.demand_list[self.step_num - 1]] + self.order[0])
        arr = np.reshape(arr, (self.obs_dim,))
        sub_agent_obs.append(arr)

        for i in range(1, self.level_num):
            arr = np.array([self.inventory[i], self.backlog[i], action[i-1]] + self.order[i])
            arr = np.reshape(arr, (self.obs_dim,))
            sub_agent_obs.append(arr)

        return sub_agent_obs

    def get_processed_rewards(self, reward):
        processed_rewards = [[i] for i in reward]
        return processed_rewards

    def state_update(self, action):
        """Advances the supply chain by one period. The rewards it returns leave out the ordering cost. Reported costs come from compute_local_cost."""
        if self.step_num - 1 >= len(self.demand_list):
            raise IndexError(f"ERROR: Step number {self.step_num} is out of range for demand_list of length {len(self.demand_list)}")

        cur_demmand_1 = [self.demand_list[self.step_num]] + action[:-1]
        cur_demmand = [cur_demmand_1[i] + self.backlog[i] for i in range(self.level_num)]

        self.step_num += 1
        rewards = []
        for i in range(self.level_num):
            unmet = - self.inventory[i] - int(self.order[i][0]) + cur_demmand[i]
            self.inventory[i] = np.max([-unmet, 0])
            self.backlog[i] = np.max([unmet, 0])
            if i == self.level_num-1:
                self.order[i].append(action[i])
            else:
                # each agent's fulfilled order is capped by the upstream agent's available inventory
                self.order[i].append(np.min([cur_demmand[i+1], self.inventory[i+1] + int(self.order[i+1][0])]))

            actual_order = self.order[i][-1]
            self.action_history[i].append(action[i])
            self.order[i] = self.order[i][1:]

            if FIXED_COST and actual_order > 0:
                fixed_cost = self.F_C
            else:
                fixed_cost = 0

            reward = - self.inventory[i]*self.H[i] - self.backlog[i]*self.B[i] - fixed_cost
            rewards.append(reward)

        if self.step_num == self.eval_episode_len-1:
            for k in range(self.agent_num):
                if np.mean(self.action_history[k]) < 1e-6:
                    self.record_act_sta[k].append(0)
                else:
                    self.record_act_sta[k].append(np.std(self.action_history[k])/np.mean(self.action_history[k]))
                logger.info(f"self.record_act_sta[k] for k={k}:  {str(self.record_act_sta[k])}")
            self.eval_bw_res = []
            for i in range(self.agent_num):
                self.eval_bw_res.append(np.mean(self.record_act_sta[i]))
            print("self.eval_bw_res: ", self.eval_bw_res)
            self.record_act_sta = [[] for i in range(self.agent_num)]

        return rewards

    def compute_local_cost(self, agent_index):
        inventory_cost = self.inventory[agent_index] * self.H[agent_index]
        backlog_cost = self.backlog[agent_index] * self.B[agent_index]

        ordering_cost = self.C[agent_index] * self.current_orders[agent_index]

        if FIXED_COST and self.current_orders[agent_index] > 0:
            ordering_cost += self.F_C

        return inventory_cost + backlog_cost + ordering_cost

    def update_cumulative_costs(self):
        local_costs = [self.compute_local_cost(i) for i in range(self.agent_num)]
        global_cost = sum(local_costs)
        self.cumulative_global_cost += global_cost
        for i in range(self.agent_num):
            self.cumulative_local_costs[i] += local_costs[i]

    def get_cumulative_global_cost(self):
        return self.cumulative_global_cost
