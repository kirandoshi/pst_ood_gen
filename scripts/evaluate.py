import logging
import os
from pathlib import Path

import torch

from ood_gen.configuration import Configuration
from ood_gen.experiment_manager import ExperimentManagerFromExpID
from ood_gen.setup_evaluator import (get_evaluation_dataloaders,
                                     get_evaluation_function, 
                                     setup_evaluation_model)
os.environ["MUJOCO_GL"] = "egl" 

########################
# How to use this script
########################
# To evaluate a model run this script. To specify which model to evaluate,
# specify the experiment id of the model that is to be evaluated in the  
# config.yaml file. It has to be specified in the config.yaml file of the 
# same task that is to be evaluated and on which it was trained. The experiment 
# id is the name of the folder in which the model is saved.
#  
# The following format is required in the config.yaml file:
# experiment_id: <experiment_id> 

def evaluate(config: Configuration,
             experiment_dir: Path,
             load_ckpt_path: Path,
             plot_save_dir: Path,
             wandb_run_id: str,
             wandb_active: bool) -> None:
    # Set random seed 
    torch.manual_seed(config.general_cfg.seed)
    torch.backends.cudnn.deterministic = True

    eval_model = setup_evaluation_model(config, load_ckpt_path)
    evaluation_fn = get_evaluation_function(config)
    dataloaders = get_evaluation_dataloaders(config)

    # Save wandb information
    eval_model.store_wandb_run_id(wandb_run_id, wandb_active)
    
    # Run evaluation
    evaluation_fn(eval_model, dataloaders, plot_save_dir)

    return None

def main(debug: bool = True):
    # Setup python logging module
    logging.basicConfig(format='%(asctime)s | %(name)s | %(levelname)s | %(message)s', 
        datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)

    # Welcome statements
    logging.info("OOD say hello!")
    logging.info("Code running.")

    # Set configs
    exp_id_dict = {
                "experiment_id": "PUSH_T_REAL_20251016_144226",
                "task": "PUSH_T_REAL"
            }
    experiment_manager = ExperimentManagerFromExpID(exp_id_dict)    

    config = experiment_manager.get_config()

    # Get main experiment saving directory
    main_experiment_dir = experiment_manager.dirs['experiment_dir']

    # Get location of final checkpoint
    final_ckpt_path = experiment_manager.get_final_checkpoint_path()

    # Get full wandb run id string
    if debug:
        logging.info("Running in debug mode. Wandb will not be used.")
        experiment_manager.wandb_active = False
        full_run_id = None
        wandb_active = False
    else:
        full_run_id = experiment_manager.get_wandb_run_id()
        wandb_active = experiment_manager.wandb_active

    # Get location of plot save directory
    plot_save_dir = experiment_manager.dirs['experiment_plot_dir']
    # Run evaluation
    evaluate(config, main_experiment_dir, final_ckpt_path, plot_save_dir, 
             full_run_id, wandb_active)

    return None

if __name__ == '__main__':
    main()