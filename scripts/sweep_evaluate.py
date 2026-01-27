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

def evaluate(config: Configuration,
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

def main(debug: bool = False):
    # Setup python logging module
    logging.basicConfig(format='%(asctime)s | %(name)s | %(levelname)s | %(message)s', 
        datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)

    # Welcome statements
    logging.info("OOD say hello!")
    logging.info("Code running.")

    ############################################
    # Set task and experiment name here
    ############################################
    task_exp_dict = {
        "PICK_PLACE": ["PICK_PLACE_20240908_225730", "PICK_PLACE_20240909_003755"]
    }
    n_evals = 0
    for _, experiments in task_exp_dict.items():
        n_evals += len(experiments)

    logging.info(f"Starting evaluation over {n_evals} evals.")

    # Set the sweep config
    counter = 0
    for task, experiments in task_exp_dict.items():
        for i in range(0, len(experiments)):
            logging.info(f"INIT: Evaluation Number {counter}.")
            # Load a new experiment manager and use the loaded config
            exp_id_dict = {
                "experiment_id": experiments[i],
                "task": task
            }
            try:
                experiment_manager = ExperimentManagerFromExpID(exp_id_dict)
                
                config = experiment_manager.get_config()

                # Get location of final checkpoint
                final_ckpt_path = experiment_manager.get_final_checkpoint_path()
                # Get full wandb run id string
                full_run_id = experiment_manager.get_wandb_run_id()
                # Get wandb active status
                wandb_active = experiment_manager.wandb_active

                # Get location of plot save directory
                plot_save_dir = experiment_manager.dirs['experiment_plot_dir']
                # Run evaluation
                evaluate(config, final_ckpt_path, plot_save_dir, full_run_id, 
                            wandb_active)

                logging.info(f"DONE: Evaluation Number {counter}.")
                counter += 1
            except Exception as e:
                logging.error(f"Error in evaluation number {counter}.")
                logging.error(e)
                continue
    return None

if __name__ == "__main__":
    main()