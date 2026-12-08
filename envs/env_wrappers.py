import numpy as np
from envs.serial import Env


class DummyVecEnv(object):
    """Wraps a single Env for the runner."""

    def __init__(self, all_args, H, B, C, F_C):
        self.env_list = [Env(all_args, H, B, C, F_C)]

    def step(self, actions):
        results = [env.step(actions) for env in self.env_list]
        obs, rews, dones, infos = zip(*results)
        return np.stack(obs), np.stack(rews), np.stack(dones), infos

    def reset(self):
        obs = [env.reset() for env in self.env_list]
        return np.stack(obs), None

    def get_cumulative_global_cost(self):
        return self.env_list[0].get_cumulative_global_cost()
