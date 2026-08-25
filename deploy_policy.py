import numpy as np
from .flow_vae_model import FlowScale
import yaml
import torch

def encode_obs(observation, pc_flag):
    if pc_flag:
        obs = dict()
        obs['agent_pos'] = observation['joint_action']['vector']
        obs['point_cloud'] = observation['pointcloud']
    else:
        head_cam = (np.moveaxis(observation["observation"]["head_camera"]["rgb"], -1, 0) / 255)
        left_cam = (np.moveaxis(observation["observation"]["left_camera"]["rgb"], -1, 0) / 255)
        right_cam = (np.moveaxis(observation["observation"]["right_camera"]["rgb"], -1, 0) / 255)
        obs = dict(
            head_cam=head_cam,
            left_cam=left_cam,
            right_cam=right_cam,
        )
        obs["agent_pos"] = observation["joint_action"]["vector"]

    return obs


def get_model(usr_args):
    ckpt_file = f"./policy/MSP/checkpoints/{usr_args['algo']}/{usr_args['task_name']}-{usr_args['ckpt_setting']}/{usr_args['checkpoint_num']}.pth"
    action_dim = usr_args['left_arm_dim'] + usr_args['right_arm_dim'] + 2 # 2 gripper
    
    load_config_path = f'./policy/MSP/config/task/default_task_14.yaml'
    with open(load_config_path, "r", encoding="utf-8") as f:
        model_training_config = yaml.safe_load(f)
    
    n_obs_steps = model_training_config['n_obs_steps']
    n_action_steps = usr_args['action_steps']
    temporal_agg = usr_args['temporal_agg']
    
    return FlowScale(ckpt_file, n_obs_steps=n_obs_steps, n_action_steps=n_action_steps, temporal_agg=temporal_agg)


def eval(TASK_ENV, model, observation):
    """
    TASK_ENV: Task Environment Class, you can use this class to interact with the environment
    model: The model from 'get_model()' function
    observation: The observation about the environment
    """
    pc_flag = False
    if hasattr(model.policy.image_encoder, "point_cloud_key"):
        pc_flag = True

    obs = encode_obs(observation, pc_flag=pc_flag)
    instruction = TASK_ENV.get_instruction()

    # ======== Get Action ========
    actions = model.get_action(obs)

    for action in actions:
        TASK_ENV.take_action(action)
        observation = TASK_ENV.get_obs()
        obs = encode_obs(observation, pc_flag=pc_flag)
        model.update_obs(obs)

def reset_model(model):
    model.reset_obs()
    if model.runner.temporal_agg:
        model.runner.all_time_actions = torch.zeros([
            model.runner.max_timesteps,
            model.runner.max_timesteps + model.runner.num_queries,
            model.runner.state_dim,
        ]).to(model.runner.device)
        model.runner.t = 0
        print("Reset temporal aggregation state")
    else:
        model.runner.t = 0




