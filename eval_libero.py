import os
import time
import hydra
from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch
import torch.nn as nn
import utils.utils as utils
from datasets import create_engine, eval_libero

OmegaConf.register_new_resolver("eval", eval, replace=True)

task_suites = ['libero_10']

@hydra.main(config_path="config", config_name='evaluate', version_base=None)
def main(cfg):
    device = cfg.device
    seed = cfg.seed
    torch.manual_seed(seed)
    OmegaConf.resolve(cfg)

    # create model
    if cfg.checkpoint_path is None:
        # Basically if you don't provide a checkpoint path it will automatically find one corresponding
        # to the experiment/variant name you provide
        checkpoint_path, _ = utils.get_experiment_dir(cfg, evaluate=False, allow_overlap=True)
        checkpoint_path = utils.get_latest_checkpoint(checkpoint_path)
    else:
        checkpoint_path = utils.get_latest_checkpoint(cfg.checkpoint_path)
    state_dict = utils.load_state(checkpoint_path)

    final_epoch = 0

    if 'config' in state_dict and cfg.stage != 3:
        print('autoloading based on saved parameters')
        model = instantiate(state_dict['config']['algo']['policy'])
        model.to('cuda:0')
        final_epoch = state_dict['epoch']
        print(state_dict['config'])
        print(f"final_epoch:{final_epoch}")
        print(next(model.parameters()).device)
    else:
        print('import from config')
        model = instantiate(cfg.algo.policy)
    model.to(device)
    model.eval()

    model.load_state_dict(state_dict['model'])

    train_loader, agent = instantiate(cfg.task.dataset)

    cfg.variant_name = state_dict['config']['variant_name'] # + f'_use_ac' + f'_{cfg.task.dataset.use_ac}'
    experiment_dir, _ = utils.get_experiment_dir(cfg, evaluate=True)
    os.makedirs(experiment_dir)
    print('Saving to:', experiment_dir)
    print('Running evaluation...')

    # eval
    agent.set_policy(model)
    result_path = os.path.join(
        experiment_dir, f"Eval_{final_epoch}"
    )
    rollout_results = eval_libero(agent, result_path, seed=seed, task_suites=task_suites)

if __name__ == "__main__":
    main()
