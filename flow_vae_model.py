import numpy as np
import torch
import hydra
import dill
import sys, os

current_file_path = os.path.abspath(__file__)
parent_dir = os.path.dirname(current_file_path)
sys.path.append(parent_dir)

import utils.utils as utils
from hydra.utils import instantiate

from policy.DP.diffusion_policy.env_runner.dp_runner import DPRunner
# from datasets.dp_runner import DPRunner

class FlowScale:

    def __init__(self, ckpt_file: str, n_obs_steps, n_action_steps, temporal_agg):
        self.policy = self.get_policy(ckpt_file, None, "cuda:0")
        self.runner = DPRunner(n_obs_steps=n_obs_steps, n_action_steps=n_action_steps, temporal_agg=temporal_agg)

    def update_obs(self, observation):
        self.runner.update_obs(observation)
    
    def reset_obs(self):
        self.runner.reset_obs()

    def get_action(self, observation=None):
        action = self.runner.get_ac_action(self.policy, observation)
        return action

    def get_last_obs(self):
        return self.runner.obs[-1]

    def get_policy(self, checkpoint, output_dir, device):
        # load checkpoint
        checkpoint_path = utils.get_latest_checkpoint(checkpoint)
        state_dict = utils.load_state(checkpoint_path)


        print('autoloading based on saved parameters')
        model = instantiate(state_dict['config']['algo']['policy'])
        model.to('cuda:0')
        final_epoch = state_dict['epoch']
        print(state_dict['config'])
        print(f"final_epoch:{final_epoch}")
        print(next(model.parameters()).device)

        model.to(device)
        model.eval()

        model.load_state_dict(state_dict['model'])

        return model
