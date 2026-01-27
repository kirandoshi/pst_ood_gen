import logging
from pathlib import Path
import copy

import numpy as np
import h5py
import matplotlib.pyplot as plt
from tueplots import bundles

from ood_gen.utils.utils import (get_experiment_folder_path, 
                           switch_first_and_second_level_keys)
from ood_gen.configuration import PickPlaceDatasetConfig
from ood_gen.tasks.mw_base_task.base_plotting import (
    plot_error_over_is_distance, 
    box_plot_reward_over_is_pos_1D,
    multi_group_median_iqr_error_plot_over_is_pos_1D,
    multi_group_per_seed_avg_dev_error_plot_over_is_pos_1D)

logging.getLogger("PICK_PLACE_META_EVALUATION")

def assembly_meta_eval(
        dataloaders_dict: dict,
        plot_save_dir: Path,
        experiment_dict: dict[str, list[str]],
        paper_plots: bool = False,
        group_name: str = None) -> None:

    ##############################
    # Set plotting style
    ##############################

    plotting_settings = dict()
    if paper_plots:
        plt.rcParams.update(
            bundles.neurips2024(usetex=True, rel_width=0.5, nrows=1, ncols=1, 
                                family="serif"))
        plotting_settings['legend'] = False
        plotting_settings['paper_title'] = True
        plotting_settings['save_as_pdf'] = True
    else:
        plotting_settings['legend'] = True
        plotting_settings['paper_title'] = False
        plotting_settings['save_as_pdf'] = False

    ##############################
    # Get data loactions
    ##############################

    main_dir = get_experiment_folder_path()

    results_dirs_dict = get_results_dirs(experiment_dict, main_dir)

    RESULTS_SUBFOLDERS_TO_EVALUATE = [
        'validation_initial_states',
        'ood_initial_states',
    ]
    n_results_dirs_groups = len(results_dirs_dict)

    if n_results_dirs_groups == 1:
        ##############################
        # Plotting 1 Group
        ##############################
        only_key_dl = next(iter(dataloaders_dict))
        dataloaders = dataloaders_dict[only_key_dl]

        plot_error_over_is_distance_handler(
            results_dirs_dict,
            RESULTS_SUBFOLDERS_TO_EVALUATE,
            dataloaders['validation'].dataset.config,
            plot_save_dir,
            plotting_settings)
    else:
        ##############################
        # Plotting Across Groups
        ##############################
        config_dict = {
            group_name: dataloaders['validation'].dataset.config for 
                group_name, dataloaders in dataloaders_dict.items()}
        
        plot_error_over_is_distance_multi_group_handler(
            results_dirs_dict,
            RESULTS_SUBFOLDERS_TO_EVALUATE,
            config_dict,
            plot_save_dir,
            plotting_settings)

    return None

def get_results_dirs(
        experiment_dict: dict[str, list[str]],
        main_dir: Path) -> dict[str, list[Path]]:
    """
    Get the full path of the evaluation results directories.
    
    Parameters
    ----------
    experiment_dict : dict[str, list[str]]
        Dictionary with the group name as key and the list of experiment ids as 
        value.
    main_dir : Path
        The main directory of the experiments.
    
    Returns
    -------
    results_dirs_dict : dict[str, list[Path]]
        Dictionary with the group name as key and the list of the full path of 
        the evaluation results directories as value.
    """
    results_dirs_dict = {}

    for group_name, experiment_ids in experiment_dict.items():
        results_dirs = []
        for folder in experiment_ids:
            exp_main = main_dir / folder / 'plots'
            # Folder has multiple subfolders of evaluation runs
            # Only take the newest one, based on the timestamp
            subfolders = list(exp_main.iterdir())
            subfolders.sort()
            results_dirs.append(subfolders[-1])
        
        results_dirs_dict[group_name] = results_dirs
    
    return results_dirs_dict

def plot_error_over_is_distance_handler(
        evaluation_results_folders_dict: dict[list[Path]],
        subfolders_to_evaluate: list[str],
        dataset_config: PickPlaceDatasetConfig,
        save_dir: Path,
        plotting_settings: dict[str, any]) -> None:
    # Load the distance to target and the corresponding initial state for 
    # each evaluation run
    sorted_data_dict_full = _load_and_sort_data_from_hdf5(
        evaluation_results_folders_dict, subfolders_to_evaluate)
    
    # Check that dictionary only has one entry
    assert len(sorted_data_dict_full) == 1, 'More than one group in the ' \
        'evaluation results folders.'
    
    # Only has one entry
    sorted_data_dict = sorted_data_dict_full[next(iter(sorted_data_dict_full))]

    # Get data from dictionary
    reward = sorted_data_dict['unscaled_reward']
    initial_obj_pos = sorted_data_dict['initial_obj_pos']

    try:
        in_dist_interval = dataset_config.in_dist_interval
    except:
        in_dist_interval = None
    
    try:
        object_idx_slice = dataset_config.object_idx_slice
    except:
        object_idx_slice = None

    try:
        out_dist_interval = dataset_config.out_dist_interval
        run_1d_visualisation = True
    except:
        run_1d_visualisation = False
        logging.warning("No out_dist_interval found in dataset config. "
                        "Skipping 1D visualisation.")
    
    # Modify the in dist interval as it is a value offset from the one that is
    # plotted
    if in_dist_interval is not None:
        # Modify the in dist interval as it is a value offset from the one that is
        # plotted
        # The behaviour of the in_dist_interval has changed in newer versions of
        # the dataset - therefore the behaviour depends on the dataset version
        dataset_id = dataset_config.dataset_id
        dataset_date = dataset_id.split('_')[0]
        try:
            dataset_date = int(dataset_date)
        except ValueError:
            dataset_date = 0
        if dataset_date > 20250214:
            in_dist_interval_copy = copy.deepcopy(in_dist_interval)
        else:
            in_dist_interval_copy = copy.deepcopy(in_dist_interval)
            in_dist_interval_copy[0][0] += 0.13
            in_dist_interval_copy[0][1] += 0.13
    
    plot_error_over_is_distance(
        reward,
        initial_obj_pos,
        in_dist_interval_copy,
        object_idx_slice,
        save_dir,
        [0, 10],
        False,
        False,
        **plotting_settings)
    
    if run_1d_visualisation:
        # Box plot for 1D visualisation of intial state distance to in-distribution
        box_plot_reward_over_is_pos_1D(
            reward,
            initial_obj_pos,
            save_dir,
            in_dist_interval_copy,
            out_dist_interval,
            object_idx_slice,
            n_out_dist_bins=10,
            **plotting_settings)
    
    return None

def plot_error_over_is_distance_multi_group_handler(
        evaluation_results_folders_dict: dict[list[Path]],
        subfolders_to_evaluate: list[str],
        dataset_config_dict: dict[str, PickPlaceDatasetConfig],
        save_dir: Path,
        plotting_settings: dict[str, any]) -> None:
    """
    Plot the error over the distance to the target for the evaluation results.

    Parameters
    ----------
    evaluation_results_folders_dict : dict[list[Path]]
        Dictionary with the group name as key and the list of evaluation results
        folders as value.
    subfolders_to_evaluate : list[str]
        List of the subfolders to evaluate in the evaluation results folders.
    config : Configuration
        The configuration of the model
    save_dir : Path
        The directory to save the plots in. If None, the plots are saved in the 
        main_dir.
    """
    ########################################
    # Seed Evaluation Data Combined
    ########################################
    # Load the distance to target and the initial state for all episodes
    # and each evaluation run
    sorted_data_dict_full = _load_and_sort_data_from_hdf5(
        evaluation_results_folders_dict, subfolders_to_evaluate)
    
    inverted_data_dict = switch_first_and_second_level_keys(
        sorted_data_dict_full)
    
    in_dist_interval_dict = {}
    for group_name, dataset_config in dataset_config_dict.items(): 
        current_in_dist_interval = copy.deepcopy(
            dataset_config.in_dist_interval)
        # Modify the in dist interval as it is a value offset from the one that is
        # plotted
        # The behaviour of the in_dist_interval has changed in newer versions of
        # the dataset - therefore the behaviour depends on the dataset version
        dataset_id = dataset_config.dataset_id
        dataset_date = dataset_id.split('_')[0]
        try:
            dataset_date = int(dataset_date)
        except ValueError:
            dataset_date = 0
        if dataset_date > 20250214:
            in_dist_interval_copy = copy.deepcopy(current_in_dist_interval)
        else:
            in_dist_interval_copy = copy.deepcopy(current_in_dist_interval)
            in_dist_interval_copy[0][0] += 0.13
            in_dist_interval_copy[0][1] += 0.13

        in_dist_interval_dict[group_name] = current_in_dist_interval
        del current_in_dist_interval

    # WARNING: If the position of the out dist interval is needed (and not just
    # its size), the following code needs to be modified as the one for the in
    # dist interval
    # For now, only the size of the out dist interval is used in the end in the
    # plotting function
    out_dist_interval_dict = {
        group_name: dataset_config.out_dist_interval for 
            group_name, dataset_config in dataset_config_dict.items()
    }

    object_idx_slice_dict = {
        group_name: dataset_config.object_idx_slice for 
            group_name, dataset_config in dataset_config_dict.items()
    }
    
    # Plot the error over the distance to target
    multi_group_median_iqr_error_plot_over_is_pos_1D(
        inverted_data_dict['unscaled_reward'],
        inverted_data_dict['initial_obj_pos'],
        in_dist_interval_dict,
        out_dist_interval_dict,
        object_idx_slice_dict,
        save_dir,
        n_out_dist_bins=10,
        y_plot_lims=[0,12],
        error_or_reward=False,
        **plotting_settings)
    
    ########################################
    # Seed Evaluation Data Separate
    ########################################
    # Load the distance to target and the initial state for all episodes
    # and each evaluation run, but every evaluation run is kept separate
    sorted_data_dict_per_seed_full = _load_and_sort_data_from_hdf5_seed_separate(
        evaluation_results_folders_dict, subfolders_to_evaluate)
    
    inverted_data_dict_per_seed = switch_first_and_second_level_keys(
        sorted_data_dict_per_seed_full)
    
    # Reuse in_dist_interval_dict, out_dist_interval_dict and 
    # object_idx_slice_dict

    if plotting_settings['paper_title']:
        title = r'\texttt{Assembly}'
    else:
        title = 'Assembly'

    # Plot the error over the distance to target
    multi_group_per_seed_avg_dev_error_plot_over_is_pos_1D(
        inverted_data_dict_per_seed['final_distance_to_target'],
        inverted_data_dict_per_seed['initial_obj_pos'],
        in_dist_interval_dict,
        out_dist_interval_dict,
        object_idx_slice_dict,
        save_dir,
        'mean',
        n_out_dist_bins=10,
        y_plot_lims=[0,12],
        error_or_reward=False,
        switch_sign_y_axis=False,
        title=title,
        **plotting_settings,
        )

    return None

def _load_and_sort_data_from_hdf5(
        evaluation_results_folders_dict: dict[str, list[Path]],
        subfolders_to_evaluate: list[str],) -> dict[str, np.ndarray]:
    """
    Load and sort the data from the HDF5 files.

    Parameters
    ----------
    evaluation_results_folders_dict : dict[str, list[Path]]
        Dictionary with the group name as key and the list of evaluation results
        folders as value.
    subfolders_to_evaluate : list[str]
        List of the subfolders to evaluate in the evaluation results folders.
    
    Returns
    -------
    sorted_data_dict : dict[str, np.ndarray]
        Dictionary with the group name as key and the numpy arrays of 
        selected results as value.
    """
    # Load the distance to target and the initial state for all episodes
    # and each evaluation run
    sorted_data_dict = {}
    for group_name, evaluation_results_folders in (
            evaluation_results_folders_dict.items()):
        unscaled_reward = []
        initial_states = []
        for folder in evaluation_results_folders:
            for subfolder in subfolders_to_evaluate:
                with h5py.File(folder/subfolder/'trajectories.hdf5', 'r') as f:
                    for episode in f:
                        unscaled_reward.append(
                            f[episode]['info']['unscaled_reward'][-1])
                        initial_states.append(
                            f[episode]['parsed_obs']['obj_pos'][0])
                        
        sorted_data_dict[group_name] = {
            'unscaled_reward': np.array(unscaled_reward),
            'initial_obj_pos': np.array(initial_states),
        }
    
    return sorted_data_dict

def _load_and_sort_data_from_hdf5_seed_separate(
        evaluation_results_folders_dict: dict[str, list[Path]],
        subfolders_to_evaluate: list[str],
    ) -> dict[dict[str, list[np.ndarray]]]:
    """
    Load and sort the data from the HDF5 files. Separates data across the seeds.

    Parameters
    ----------
    evaluation_results_folders_dict : dict[str, list[Path]]
        Dictionary with the group name as key and the list of evaluation results
        folders as value.
    subfolders_to_evaluate : list[str]
        List of the subfolders to evaluate in the evaluation results folders.
    
    Returns
    -------
    sorted_data_dict : dict[dict[str, list[np.ndarray]]]
        Dictionary with the group name as key and the numpy arrays of 
        selected results as value.
    """
    # Load the distance to target and the initial state for all episodes
    # and each evaluation run, but every evaluation run is kept separate
    # (the evaluation run corresponds to a seed of the model)
    sorted_data_dict = {}
    for group_name, evaluation_results_folders in (
            evaluation_results_folders_dict.items()):
        unscaled_reward_per_seed= []
        initial_states_per_seed = []
        for folder in evaluation_results_folders:
            unscaled_reward = []
            initial_states = []
            for subfolder in subfolders_to_evaluate:
                with h5py.File(folder/subfolder/'trajectories.hdf5', 'r') as f:
                    for episode in f:
                        unscaled_reward.append(
                            f[episode]['info']['unscaled_reward'][-1])
                        initial_states.append(
                            f[episode]['parsed_obs']['obj_pos'][0])
            unscaled_reward_per_seed.append(np.array(unscaled_reward))
            initial_states_per_seed.append(np.array(initial_states))
        
        sorted_data_dict[group_name] = {
            'final_distance_to_target': unscaled_reward_per_seed,
            'initial_obj_pos': initial_states_per_seed,
        } 

    return sorted_data_dict