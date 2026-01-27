import logging
from pathlib import Path

import torch
import wandb

from ood_gen.configuration import Configuration
from ood_gen.setup_trainer import setup_trainer_dataloader
from ood_gen.setup_evaluator import (get_evaluation_dataloaders,
                                     get_evaluation_function, 
                                     setup_evaluation_model)
from ood_gen.experiment_manager import ExperimentManager

SERVER = False

def train(config: Configuration) -> None:
    
    # Set random seed 
    torch.manual_seed(config.general_cfg.seed)
    torch.backends.cudnn.deterministic = True

    # Get the task
    task = config.task

    # Setup the trainer and dataloaders
    trainer, dataloaders = setup_trainer_dataloader(config)

    # Train the model
    trainer.train()   

    return None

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
    evaluation_fn(eval_model, dataloaders, plot_save_dir, server=SERVER)

    return None

def main(debug: bool = False):
    # Start logging of weights
    if debug:
        wandb.init(mode="disabled")
    else:
        wandb.init(project="pusht-generalisation", config={}, 
                   group="20250116_GROUPNAME")
    
    # Setup python logging module
    logging.basicConfig(format=('%(asctime)s | %(name)s | %(levelname)s |'
                                ' %(message)s'), 
                        datefmt='%m/%d/%Y %H:%M:%S', 
                        level=logging.INFO)

    # Welcome statements
    logging.info("OOD say hello!")
    logging.info("Code running.")

    # Set configs
    config_path = Path(
        'ood_gen/tasks/'
        'pusht/configs/config_MLP_T0.yaml'
)

    experiment_manager = ExperimentManager(config_path=config_path)

    # Write the full config to the wandb config object such that it can be
    # tracked
    experiment_manager.write_config_to_wandb(wandb.config)

    # Save wandb run id
    experiment_manager.save_wandb_run_id_to_file(
        wandb.run.entity,
        wandb.run.project,
        wandb.run.id)
    
    config = experiment_manager.get_config()

    # Function handles all training
    train(config) 

    # Finish wandb run after training
    wandb.finish()

    # Get location of final checkpoint
    final_ckpt_path = experiment_manager.get_final_checkpoint_path()
    # Get location of plot save directory
    plot_save_dir = experiment_manager.dirs['experiment_plot_dir']
    # Get full wandb run id string
    full_run_id = experiment_manager.get_wandb_run_id()
    # Get wandb active status
    wandb_active = experiment_manager.wandb_active
    # Run evaluation
    evaluate(config, final_ckpt_path, plot_save_dir, full_run_id, wandb_active)

    return None

if __name__ == "__main__":
    main()