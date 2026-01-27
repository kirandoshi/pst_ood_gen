import logging
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader
import h5py

from ood_gen.tasks.mw_base_task.base_evaluate import base_mw_eval
from ood_gen.tasks.mw_base_task.base_plotting import (
    plot_error_over_is_distance, box_plot_reward_over_is_pos_1D)
from ood_gen.evaluator import BaseModelForEvaluation
from ood_gen.configuration import Configuration

from .assembly_parser import AssemblyEnvParser
from .assembly_env import SawyerNutAssemblyEnvV2Modified

logging.getLogger("MW_ASSEMBLY_EVALUATION")

def assembly_eval(
        model: BaseModelForEvaluation,
        dataloaders: dict[str, DataLoader],
        plot_save_dir: Path = None,
        server=False) -> None:

    # Set the parser
    parser = AssemblyEnvParser(model.config.train_dataset_cfg)

    # Set the env
    env = SawyerNutAssemblyEnvV2Modified(
        camera_name=model.config.train_dataset_cfg.camera_name,
        render_mode=model.config.train_dataset_cfg.render_mode,
    )

    env_name = 'sawyer_assembly_peg'

    # Set the names of the statistics that should be printed to the console and
    # logged to wandb
    statistics_names = [
        'success', 
        'unscaled_reward', 
    ]

    # Development helper
    # Unless editing the code, dev has no reason to be set to True
    # Dev is used to test the plotting functions without needing to run the 
    # evaluation which takes a long time due to it needing to run the
    # environment for each episode
    dev = False
    if dev:
        # If dev is set to True, hardcode the traj_load_dir
        traj_load_dir = plot_save_dir.parent / '20240911_143508'
    else:
        traj_load_dir = plot_save_dir

    # Call the base evaluation function
    data_save_folders = base_mw_eval(
        model,
        dataloaders,
        parser,
        env,
        env_name,
        statistics_names,
        server,
        plot_save_dir,
        dev,
        traj_load_dir,
    )

    # Can use data_save_folders to load the data and plot further results
    val_ood_folders = data_save_folders[1:]
    plot_reward_over_is_loc(
        val_ood_folders, model.config, traj_load_dir, plot_save_dir)

    return None

def plot_reward_over_is_loc(
        evaluation_results_folders: list[str],
        config: Configuration,
        main_dir: Path,
        save_dir: Path | None = None) -> None:
    """
    Plot the final reward over the initial state location of the object.

    Parameters
    ----------
    evaluation_results_folders : List[str]
        List of the folder names containing the evaluation results. These 
        folders are located in the main_dir.
    config : Configuration
        The configuration of the model
    main_dir : Path
        The main directory where the evaluation results are loaded from and 
        where the plots are saved (if save_dir is None).
    save_dir : Path, optional
        The directory to save the plots in. If None, the plots are saved in the 
        main_dir. The default is None.
    """
    # Load reward and initial state
    final_rewards = []
    initial_states = []
    for folder in evaluation_results_folders:
        with h5py.File(main_dir / folder / 'trajectories.hdf5', 'r') as f:
            for episode in f:
                final_rewards.append(f[episode]['info']['unscaled_reward'][-1])
                initial_states.append(f[episode]['parsed_obs']['obj_pos'][0])
    
    final_rewards = np.array(final_rewards)
    initial_states = np.array(initial_states)

    if save_dir is not None:
        plot_save_dir = save_dir
    else:
        plot_save_dir = main_dir

    # Modify the in dist interval as it is a value offset from the one that is
    # plotted
    # The behaviour of the in_dist_interval has changed in newer versions of
    # the dataset - therefore the behaviour depends on the dataset version
    dataset_id = config.train_dataset_cfg.dataset_id
    dataset_date = dataset_id.split('_')[0]
    try:
        dataset_date = int(dataset_date)
    except ValueError:
        dataset_date = 0
    if dataset_date > 20250214:
        in_dist_interval = config.train_dataset_cfg.in_dist_interval
    else:
        in_dist_interval = config.train_dataset_cfg.in_dist_interval
        in_dist_interval[0][0] += 0.13
        in_dist_interval[0][1] += 0.13
    
    # Plot the error over the distance to target
    plot_error_over_is_distance(
        final_rewards,
        initial_states,
        in_dist_interval,
        config.train_dataset_cfg.object_idx_slice,
        plot_save_dir)
    
    # Box plot for 1D visualisation of intial state distance to in-distribution
    box_plot_reward_over_is_pos_1D(
        final_rewards,
        initial_states,
        plot_save_dir,
        config.train_dataset_cfg.in_dist_interval,
        config.train_dataset_cfg.out_dist_interval,
        config.train_dataset_cfg.object_idx_slice,
        n_out_dist_bins=10)

    return None