import logging

from pathlib import Path

import torch
import wandb
from tqdm import tqdm

from ood_gen.configuration import Configuration
from ood_gen.setup_trainer import setup_trainer_dataloader
from ood_gen.setup_evaluator import (get_evaluation_dataloaders,
                                     get_evaluation_function, 
                                     setup_evaluation_model)
from ood_gen.experiment_manager import ExperimentManager

"""
README
------
This script is used to run a sweep over over different seeds for multiple 
configurations. 

Thus all changes at the level of the config need to be done in the config files
and saved in separate files which are then loaded here. This script will then
run the configs for a selection of seeds. It will also save to the provided 
wandb project and group.
Also set the SERVER variable to True if the evaluation is run on a server.
"""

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
    # Setup python logging module
    logging.basicConfig(format='%(asctime)s | %(name)s | %(levelname)s | %(message)s', 
        datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)

    # Welcome statements
    logging.info("OOD say hello!")
    logging.info("Code running.")

    ############################################
    # List all the config paths here
    ############################################
    base_path = Path('ood_gen/tasks/pusht/configs')
    config_paths = [
        base_path / 'config_T0_BASELINE_V1.yaml',
        base_path / 'config_T1_V1.yaml',
        base_path / 'config_T2_V1.yaml',
    ]

    # Check that all configs exist
    for cfg_path in config_paths:
        assert cfg_path.exists(), f'Config path {cfg_path} is invalid. Aborting.'

    number_of_configs = len(config_paths)
    ############################################
    # Modify wandb group and project name here
    ############################################
    wandb_project_name = "pusht-generalisation"
    wandb_project_names = [wandb_project_name for _ in range(0, number_of_configs)]
    wandb_group_names =  [
        "T0_BASELINE",
        "T1",
        "T2",
    ]

    # Set values which are to be modified in the sweep
    seeds = [1, 11, 111, 1111, 11111, 0, 10, 100, 1000, 10000]

    logging.info("Starting sweep.")

    # Group the configs and seeds
    
    for config_path, wandb_project_name, wandb_group_name in zip(
            config_paths, wandb_project_names, wandb_group_names):
        logging.info(f"CONFIG: {config_path}.")
        logging.info(f"WANDB PROJECT: {wandb_project_name}.")
        logging.info(f"WANDB GROUP: {wandb_group_name}.")

        # Set the sweep config
        # Equip loop with tqdm for progress bar
        for seed in tqdm(seeds, leave=False):
            logging.info(f"INIT: RUN SEED {seed}.")
            # Load a new experiment manager and use the loaded config
            experiment_manager = ExperimentManager(config_path=config_path)

            ############################################
            # Modify config values here
            ############################################
            experiment_manager.config.general_cfg.seed = seed

            # Start wandb
            if debug:
                wandb.init(mode="disabled")
            else:
                if wandb_group_name == None:
                    wandb.init(project=wandb_project_name, 
                                config={})
                else:
                    wandb.init(project=wandb_project_name, 
                                group=wandb_group_name,
                                config={})
            # Write the full config to the wandb config object such that it can be
            # tracked
            experiment_manager.write_config_to_wandb(wandb.config)

            # Save wandb run id
            experiment_manager.save_wandb_run_id_to_file(
                wandb.run.entity,
                wandb.run.project,
                wandb.run.id
            )
            
            config = experiment_manager.get_config()

            try:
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

                logging.info(f"DONE: RUN SEED {seed}.")
            except Exception as e:
                if wandb.run is not None:
                    wandb.run.summary["error"] = str(e)
                    wandb.run.finish()
                
                logging.error(f"ERROR: RUN SEED {seed}.")
                logging.error(f"ERROR: {e}")
                logging.info("Continuing with next seed.")

    return None

if __name__ == "__main__":
    main()