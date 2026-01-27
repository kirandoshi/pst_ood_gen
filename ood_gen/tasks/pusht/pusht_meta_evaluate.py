import logging
from typing import Dict, List, Tuple
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import h5py
from tueplots import bundles

from ood_gen.utils.utils import (get_experiment_folder_path, 
                           switch_first_and_second_level_keys)
from ood_gen.configuration import PushTDatasetConfig
from .pusht_utils import ObsToPolicyInputConverter
from .pusht_plotting import (plot_error_over_is_distance, 
                             box_plot_abs_error_over_is_pos_1D,
                             median_iqr_error_plot_over_is_pos_1D_inner,
                             per_seed_avg_std_error_plot_over_is_pos_1D_inner,
                             per_seed_avg_std_error_data)

logging.getLogger("PUSH_T_META_EVALUATION")

ABLATION_PLOT = False

def push_t_meta_eval(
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
        plotting_settings['save_as_pdf'] = True
        plotting_settings['paper_title'] = True
    else:
        plotting_settings['legend'] = True
        plotting_settings['save_as_pdf'] = False
        plotting_settings['paper_title'] = False
    
    ##############################
    # Get data loactions
    ##############################
    main_dir = get_experiment_folder_path()

    results_dirs_dict = get_results_dirs(experiment_dict, main_dir)

    # Non-variable results sub-directories
    RESULTS_SUBFOLDERS_TO_EVALUATE = [
        'validation_initial_states',
        'val_no_expert_initial_states',
    ]

    n_results_dirs_groups = len(results_dirs_dict)

    if n_results_dirs_groups == 1:
        ##############################
        # Plotting 1 Group
        ##############################
        only_key_dl = next(iter(dataloaders_dict))
        dataloaders = dataloaders_dict[only_key_dl]
        # Determine the results subfolders to evaluate
        n_ood_datasets = dataloaders['validation'].dataset.config.n_ood_datasets
        current_eval_subfolders = RESULTS_SUBFOLDERS_TO_EVALUATE.copy()
        for i in range(n_ood_datasets):
            current_eval_subfolders.append(f'ood_initial_states_{i}')
        
        results_subfolders = current_eval_subfolders

        plot_error_over_is_distance_one_group_handler(
            results_dirs_dict,
            results_subfolders,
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
        
        results_subfolders_dict = {}
        
        # Add the ood results directories to the config dict
        for group_name, config in config_dict.items():
            n_ood_datasets = config.n_ood_datasets
            current_eval_subfolders = RESULTS_SUBFOLDERS_TO_EVALUATE.copy()
            for i in range(n_ood_datasets):
                current_eval_subfolders.append(
                    f'ood_initial_states_{i}')
            results_subfolders_dict[group_name] = current_eval_subfolders
        
        plot_error_over_is_distance_multi_group_handler(
            results_dirs_dict,
            results_subfolders_dict,
            config_dict,
            plot_save_dir,
            plotting_settings)

    ########################################
    # Dataset analysis plot
    ########################################
    # run_dataset_analysis = False
    # # Plot the dataset analysis
    # if run_dataset_analysis:
    #     plot_dataset_analysis(dataloaders, plot_save_dir, group_name)
    
    ########################################
    # Dataset coverage analysis
    ########################################
    # run_dataset_coverage = False
    # if run_dataset_coverage:
    #     plot_dataset_coverage(dataloaders, plot_save_dir, group_name)

    #     # Load obs anc act trajectories of rollouts
    #     (obs_trajs, 
    #      act_trajs,
    #      correspoinding_IS) = get_policy_rollouts(results_dirs, 
    #                                               name_to_initial_states)
    #     plot_induced_state_visitation(obs_trajs, 
    #                                   dataloaders['train'].dataset.config,
    #                                   plot_save_dir, group_name)
        
    #     # TODO Kiran: Compute the wasserstein distance between the induced state 
    #     # visitation and the dataset visitation
    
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

def plot_error_over_is_distance_one_group_handler(
        evaluation_results_folders_dict: dict[list[Path]],
        subfolders_to_evaluate: list[str] | dict[str, list[str]],
        dataset_config: PushTDatasetConfig,
        save_dir: Path, 
        plotting_settings: dict[str, any]) -> None:
    """
    Plot the error over the distance to the target for the evaluation results.

    Parameters
    ----------
    evaluation_results_folders_dict : dict[list[Path]]
        Dictionary with the group name as key and the list of evaluation results
        folders as value.
    subfolders_to_evaluate : list[str] or dict[str, list[str]]
        List of the subfolders to evaluate in the evaluation results folders or
        a dictionary with the group name as key and the list of subfolders to
        evaluate as value.
    config : Configuration
        The configuration of the model
    save_dir : Path
        The directory to save the plots in. If None, the plots are saved in the 
        main_dir.
    """
    # Load the distance to target and the initial state for all episodes
    # and each evaluation run
    sorted_data_dict_full = _load_and_sort_data_from_hdf5(
        evaluation_results_folders_dict, subfolders_to_evaluate)
    
    # Check that dictionary only has one entry
    assert len(sorted_data_dict_full) == 1, 'More than one group in the ' \
        'evaluation results folders.'
    
    # Only has one entry
    sorted_data_dict = sorted_data_dict_full[next(iter(sorted_data_dict_full))]
    
    # Make numpy arrays
    final_distance_to_target = sorted_data_dict['final_distance_to_target']
    initial_obj_pos = sorted_data_dict['initial_obj_pos']
    initial_obj_pos_distance_to_target = (
        sorted_data_dict['initial_obj_pos_distance_to_target'])

    goal_pos = sorted_data_dict['goal_pos']
    # Check that the goal position is the same for all episodes
    assert np.all(goal_pos == goal_pos[0]), 'Goal position is not the same ' \
        'for all episodes.'

    try:
        in_dist_interval = dataset_config.in_dist_interval
    except:
        in_dist_interval = None
    
    # Plot the error over the distance to target
    # 2D plot
    plot_error_over_is_distance(
        final_distance_to_target,
        initial_obj_pos,
        in_dist_interval,
        goal_pos[0],
        save_dir,
        **plotting_settings)
    
    # 1D box plot
    box_plot_abs_error_over_is_pos_1D(
        final_distance_to_target,
        initial_obj_pos_distance_to_target,
        save_dir,
        in_dist_interval,
        n_out_dist_bins=10,
        **plotting_settings,
    )

    return None

def plot_error_over_is_distance_multi_group_handler(
        evaluation_results_folders_dict: dict[list[Path]],
        subfolders_to_evaluate: list[str] | dict[str, list[str]],
        dataset_config_dict: dict[str, PushTDatasetConfig],
        save_dir: Path,
        plotting_settings: dict[str, any],) -> None:
    """
    Plot the error over the distance to the target for the evaluation results.

    Parameters
    ----------
    evaluation_results_folders_dict : dict[list[Path]]
        Dictionary with the group name as key and the list of evaluation results
        folders as value.
    subfolders_to_evaluate : list[str] or dict[str, list[str]]
        List of the subfolders to evaluate in the evaluation results folders or
        a dictionary with the group name as key and the list of subfolders to
        evaluate as value.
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
    
    in_dist_interval_dict = {
        group_name: dataset_config.in_dist_interval for 
            group_name, dataset_config in dataset_config_dict.items()
    }

    # Check that the goal position is the same for all episodes
    for goal_pos in inverted_data_dict['goal_pos'].values():
        assert np.all(goal_pos == goal_pos[0]), ('Goal position is not the '
            'same for all episodes.')
    
    # Plot the error over the distance to target
    _multi_group_plot_error_1d_over_is_distance(
        inverted_data_dict['final_distance_to_target'],
        inverted_data_dict['initial_obj_pos_distance_to_target'],
        in_dist_interval_dict,
        save_dir,
        n_out_dist_bins=10,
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
    
    if plotting_settings['paper_title']:
        title = r'\texttt{PushT}'
    else:
        title = 'PushT'
    
    _multi_group_per_seed_avg_dev_error_plot_over_is_pos_1D(
        inverted_data_dict_per_seed['final_distance_to_target'],
        inverted_data_dict_per_seed['initial_obj_pos_distance_to_target'],
        in_dist_interval_dict,
        save_dir,
        'mean',
        n_out_dist_bins=10,
        title=title,
        make_error_to_reward=True,
        **plotting_settings)
    
    if ABLATION_PLOT:
        # Optional ablation plot
        # The following values need to be set manually, e.g.:
        # x_axis_label = 'Lambda'
        # x_axis_values = [90, 120, 150, 180, 210]
        x_axis_label = 'ADD LABEL'
        x_axis_values = ['ADD VALUES WHICH CORRESPOND TO THE GROUP ORDER']

        _multi_group_per_seed_ablation_over_is_pos_1D(
            inverted_data_dict_per_seed['final_distance_to_target'],
            inverted_data_dict_per_seed['initial_obj_pos_distance_to_target'],
            in_dist_interval_dict,
            save_dir,
            'mean',
            n_out_dist_bins=5,
            make_error_to_reward=True,
            title=title,
            ablation_label=x_axis_label,
            ablation_values=x_axis_values,
            selected_value=150,
            **plotting_settings)

    return None

def _multi_group_plot_error_1d_over_is_distance(
        final_distance_to_target_groups: dict[str, np.ndarray],
        initial_state_distance_to_target_groups: dict[str, np.ndarray],
        in_dist_interval_dict: dict[list[int]],
        main_dir: Path,
        n_out_dist_bins: int = 10,
        **kwargs) -> None:
    """
    Plot the error over the distance to the target for the evaluation results as
    a median and IQR plot.

    Parameters
    ----------
    final_distance_to_target_groups : dict[str, np.ndarray]
        Dictionary with the group name as key and the numpy array of the final 
        distance to the target as value.
    initial_state_distance_to_target_groups : dict[str, np.ndarray]
        Dictionary with the group name as key and the numpy array of the initial 
        state distance to the target as value.
    in_dist_interval_dict : dict[list[int]]
        Dictionary with the group name as key and the in distribution interval 
        as value.
    main_dir : Path
        Path to the main directory.
    n_out_dist_bins : int, optional
        Number of out distribution bins. The default is 10.
    """
    ##################################################
    # Check the kwargs
    ##################################################
    legend = kwargs.get('legend', True)
    save_as_pdf = kwargs.get('save_as_pdf', False)
    ##################################################

    # Define plot
    _, ax = plt.subplots(1, 1)
    plot_in_dist_border = True
    # Loop over the groups and populate the plot
    for group_name in final_distance_to_target_groups.keys():
        ax = median_iqr_error_plot_over_is_pos_1D_inner(
            final_distance_to_target_groups[group_name],
            initial_state_distance_to_target_groups[group_name],
            ax,
            group_name,
            in_dist_interval_dict[group_name],
            n_out_dist_bins,
            plot_in_dist_border=plot_in_dist_border,
        )
        if plot_in_dist_border:
            plot_in_dist_border = False
    
    # Final plot settings
    ax.set_ylim([0, 560])

    ax.set_xlabel('Normalized Distance to In-Distribution Border')
    ax.set_ylabel('Task Error (Distance to Target)')
    ax.set_title('Task Error Statistics over Obj IS Distance to Target')

    if legend:
        ax.legend()

    save_path = main_dir / 'error_over_distance_1D_median_iqr.png'
    plt.savefig(save_path)

    # Save as pdf
    if save_as_pdf:
        save_path = main_dir / 'error_over_distance_1D_median_iqr.pdf'
        plt.savefig(save_path, format='pdf')
    
    return None

def _multi_group_per_seed_avg_dev_error_plot_over_is_pos_1D(
        final_distance_to_target_groups: dict[str, list[np.ndarray]],
        initial_state_distance_to_target_groups: dict[str, list[np.ndarray]],
        in_dist_interval_dict: dict[list[int]],
        main_dir: Path,
        per_bin_avg_type: str,
        n_out_dist_bins: int = 10,
        make_error_to_reward: bool = True,
        title: str | None = None,
        **kwargs) -> None:
    """
    Compute the average error for each distance bin for every seed and plot the
    mean and standard deviation of this average error. Handles multiple groups.
    The average error can be computed as the median or the mean. 

    Parameters
    ----------
    final_distance_to_target_groups : dict[str, list[np.ndarray]]
        Dictionary with the group name as key and the list of numpy arrays of 
        the final distance to the target as value.
    initial_state_distance_to_target_groups : dict[str, list[np.ndarray]]
        Dictionary with the group name as key and the list of numpy arrays of
        the initial state distance to the target as value.
    in_dist_interval_dict : dict[list[int]]
        Dictionary with the group name as key and the in distribution interval
        as value.
    main_dir : Path
        Path to the main directory.
    per_bin_avg_type : str
        Type of average to compute over the bins. Can be 'mean' or 'median'.
    n_out_dist_bins : int, optional
        Number of out distribution bins. The default is 10.
    make_error_to_reward : bool, optional
        The basic statistics are reported as an error. If True, make the error
        values reward values by multiplying by -1. The default is True.
    """
    ##################################################
    # Check the kwargs
    ##################################################
    legend = kwargs.get('legend', True)
    save_as_pdf = kwargs.get('save_as_pdf', False)
    ##################################################

    # Define plot
    _, ax = plt.subplots(1, 1)
    plot_in_dist_border = False
    # Loop over the groups and populate the plot
    for group_name in final_distance_to_target_groups.keys():
        ax = per_seed_avg_std_error_plot_over_is_pos_1D_inner(
            final_distance_to_target_groups[group_name],
            initial_state_distance_to_target_groups[group_name],
            ax,
            group_name,
            in_dist_interval_dict[group_name],
            n_out_dist_bins,
            per_bin_avg_type=per_bin_avg_type,
            plot_in_dist_border=plot_in_dist_border,
            make_error_to_reward=make_error_to_reward,
            title=title,
        )
        if plot_in_dist_border:
            plot_in_dist_border = False
        if title is not None:
            title = None
    
    # Final plot settings
    if make_error_to_reward:
        ax.set_ylim([-560, 0])
        ax.set_ylabel('Reward')
    else:
        ax.set_ylim([0, 560])
        ax.set_ylabel('Task Error (Distance to Target)')

    ax.set_xlabel('Distance to in-distribution manifold')
    if legend:
        ax.legend()

    save_path = main_dir / 'error_over_distance_1D_per_seed_stats_mean_std.png'
    plt.savefig(save_path)
    # Save as pdf
    if save_as_pdf:
        save_path = (main_dir / 
                     'error_over_distance_1D_per_seed_stats_mean_std.pdf')
        plt.savefig(save_path, format='pdf')
    
    return None

def _multi_group_per_seed_ablation_over_is_pos_1D(
        final_distance_to_target_groups: dict[str, list[np.ndarray]],
        initial_state_distance_to_target_groups: dict[str, list[np.ndarray]],
        in_dist_interval_dict: dict[list[int]],
        main_dir: Path,
        per_bin_avg_type: str,
        n_out_dist_bins: int = 10,
        make_error_to_reward: bool = True,
        title: str | None = None,
        ablation_label: str | None = None,
        ablation_values: list[int] | None = None,
        with_std: bool = False,
        selected_value: int | None = None,
        **kwargs) -> None:
    """
    Compute the average error for each distance bin and every seed, plot along
    the group which represents the ablation value. Each bin is represented by 
    a different line and color. Correspondence between the group and the 
    ablation value needs to be done by the user.

    Parameters
    ----------
    final_distance_to_target_groups : dict[str, list[np.ndarray]]
        Dictionary with the group name as key and the list of numpy arrays of 
        the final distance to the target as value.
    initial_state_distance_to_target_groups : dict[str, list[np.ndarray]]
        Dictionary with the group name as key and the list of numpy arrays of 
        the initial state distance to the target as value.
    in_dist_interval_dict : dict[list[int]]
        Dictionary with the group name as key and the in distribution interval 
        as value.
    main_dir : Path
        Path to the main directory.
    per_bin_avg_type : str
        Type of average to compute over the bins. Can be 'mean' or 'median'.
    n_out_dist_bins : int, optional
        Number of out distribution bins. The default is 10.
    make_error_to_reward : bool, optional
        The basic statistics are reported as an error. If True, make the error
        values reward values by multiplying by -1. The default is True.
    title : str, optional
        Title of the plot. The default is None.
    ablation_label : str, optional
        Label of the ablation value. The default is None.
    ablation_values : list[int], optional
        List of the ablation values, the correspondence to the group entries 
        needs to be done by the user. The default is None.
    with_std : bool, optional
        Plot the standard deviation. The default is False.
    selected_value : int, optional
        Selected value to plot as a dashed vertical line. The default is None, 
        if None, no line is plotted.
    """
    ##################################################
    # Check the kwargs
    ##################################################
    save_as_pdf = kwargs.get('save_as_pdf', False)
    ##################################################

    per_group_avg_data = {}
    # Loop over the groups and collect all the mean and std error data
    for group_name in final_distance_to_target_groups.keys():
        mean, std = per_seed_avg_std_error_data(
            final_distance_to_target_groups[group_name],
            initial_state_distance_to_target_groups[group_name],
            in_dist_interval_dict[group_name],
            n_out_dist_bins,
            per_bin_avg_type=per_bin_avg_type,
            make_error_to_reward=make_error_to_reward,
        )
        per_group_avg_data[group_name] = (mean, std)
    
    # The data now has the following x and y axis:
    # x-axis: Distance to in-distribution manifold
    # y-axis: Mean or median error over the seeds
    # Transform the data to make the current ablation value the x-axis and 
    # group by the distance to in-distribution manifold
    per_distance_avg_data = {}
    for x_cnt, (mean, std) in enumerate(per_group_avg_data.values()):
        for i, (m, s) in enumerate(zip(mean, std)):
            if i not in per_distance_avg_data:
                per_distance_avg_data[i] = {}
                per_distance_avg_data[i]['x_val'] = []
                per_distance_avg_data[i]['mean'] = []
                per_distance_avg_data[i]['std'] = []
            per_distance_avg_data[i]['x_val'].append(ablation_values[x_cnt])
            per_distance_avg_data[i]['mean'].append(m)
            per_distance_avg_data[i]['std'].append(s)
            
    # Define plot
    _, ax = plt.subplots(1, 1)

    # Get light blue to dark blue color map
    cmap = plt.get_cmap('Oranges')
    # Color values from 0 to 1
    color_val = np.linspace(0, 1, n_out_dist_bins+1)

    # Ensure that the per_distance_avg_data has the same length as the 
    # n_out_dist_bins
    assert len(per_distance_avg_data) == (n_out_dist_bins+1), ('The number of '
        'out distribution bins does not match the number of bins in the '
        'per_distance_avg_data.'
        f'Number of entries in dict: {len(per_distance_avg_data)}, '
        f'Number of out distribution bins: {n_out_dist_bins+1}.')

    # Loop over the distance to in-distribution manifold and plot the data
    for i in per_distance_avg_data.keys():
        # The first entry should have color 0 and the last 1
        ax.plot(per_distance_avg_data[i]['x_val'],
                per_distance_avg_data[i]['mean'],
                color=cmap(color_val[i]),)
        if with_std:
            ax.fill_between(per_distance_avg_data[i]['x_val'],
                            np.array(per_distance_avg_data[i]['mean']) - 
                            np.array(per_distance_avg_data[i]['std']),
                            np.array(per_distance_avg_data[i]['mean']) + 
                            np.array(per_distance_avg_data[i]['std']),
                            color=cmap(color_val),
                            alpha=0.2)
    
    # Plot the selected value as a dashed vertical line with reduced alpha
    if selected_value is not None:
        ax.axvline(selected_value, linestyle='--', color='black', alpha=0.5)

    # Plot the color bar vertically on the right side
    sm = plt.cm.ScalarMappable(cmap=cmap)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label('Dist. to in-distribution man.')

    # Final plot settings
    if make_error_to_reward:
        ax.set_ylim([-120, 0])
        ax.set_ylabel('Reward')
    else:
        ax.set_ylim([0, 120])
        ax.set_ylabel('Task Error (Distance to Target)')
    
    ax.set_xlabel(ablation_label)
    if title is not None:
        ax.set_title(title)
    
    file_name = f'error_over_distance_1D_per_seed_ablation_{ablation_label}.png'
    save_path = main_dir / file_name
    plt.savefig(save_path)
    # Save as pdf
    if save_as_pdf:
        file_name = (
            f'error_over_distance_1D_per_seed_ablation_{ablation_label}.pdf')
        save_path = main_dir / file_name
        plt.savefig(save_path, format='pdf')

    return None

def _load_and_sort_data_from_hdf5(
        evaluation_results_folders_dict: dict[str, list[Path]],
        subfolders_to_evaluate: list[str] | dict[str, list[str]],
    ) -> dict[str, np.ndarray]:
    """
    Load and sort the data from the HDF5 files.

    Parameters
    ----------
    evaluation_results_folders_dict : dict[str, list[Path]]
        Dictionary with the group name as key and the list of evaluation results
        folders as value.
    subfolders_to_evaluate : list[str] or dict[str, list[str]]
        List of the subfolders to evaluate in the evaluation results folders or
        a dictionary with the group name as key and the list of subfolders to
        evaluate as value.
    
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
        final_distance_to_target = []
        final_obj_pos = []
        goal_pos = []
        initial_obj_pos = []
        initial_obj_pos_distance_to_target = []

        # Check type of subfolders_to_evaluate and adjust accordingly
        if isinstance(subfolders_to_evaluate, dict):
            subfolders_to_evaluate_curr = subfolders_to_evaluate[group_name]
        elif isinstance(subfolders_to_evaluate, list):
            subfolders_to_evaluate_curr = subfolders_to_evaluate
        else:
            raise ValueError('subfolders_to_evaluate must be a list or a dict.')
        
        for folder in evaluation_results_folders:
            for subfolder in subfolders_to_evaluate_curr:
                with h5py.File(folder/subfolder/'trajectories.hdf5', 'r') as f:
                    for episode in f:
                        c_obj_pos_traj = (
                            f[episode]['parsed_observation']['obj_pos'])
                        c_final_obj_pos = c_obj_pos_traj[-1]
                        c_initial_obj_pos = c_obj_pos_traj[0]
                        final_obj_pos.append(c_final_obj_pos)
                        c_goal_pos = (
                            f[episode]['parsed_observation']['goal_pos'][0])
                        goal_pos.append(c_goal_pos)   
                        final_distance_to_target.append(
                            np.linalg.norm(c_final_obj_pos - c_goal_pos))
                        initial_obj_pos.append(c_initial_obj_pos)
                        initial_obj_pos_distance_to_target.append(
                            np.linalg.norm(c_initial_obj_pos - c_goal_pos))
                        
        sorted_data_dict[group_name] = {
            'final_distance_to_target': np.array(final_distance_to_target),
            'final_obj_pos': np.array(final_obj_pos),
            'goal_pos': np.array(goal_pos),
            'initial_obj_pos': np.array(initial_obj_pos),
            'initial_obj_pos_distance_to_target': 
                np.array(initial_obj_pos_distance_to_target),
        }
    
    return sorted_data_dict

def _load_and_sort_data_from_hdf5_seed_separate(
        evaluation_results_folders_dict: dict[str, list[Path]],
        subfolders_to_evaluate: list[str] | dict[str, list[str]],
    ) -> dict[dict[str, list[np.ndarray]]]:
    """
    Load and sort the data from the HDF5 files. Separates data across the seeds.

    Parameters
    ----------
    evaluation_results_folders_dict : dict[str, list[Path]]
        Dictionary with the group name as key and the list of evaluation results
        folders as value.
    subfolders_to_evaluate : list[str] or dict[str, list[str]]
        List of the subfolders to evaluate in the evaluation results folders or
        a dictionary with the group name as key and the list of subfolders to
        evaluate as value.
    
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
        final_distance_to_target_per_seed = []
        final_obj_pos_per_seed = []
        goal_pos_per_seed = []
        initial_obj_pos_per_seed = []
        initial_obj_pos_distance_to_target_per_seed = []

        # Check type of subfolders_to_evaluate and adjust accordingly
        if isinstance(subfolders_to_evaluate, dict):
            subfolders_to_evaluate_curr = subfolders_to_evaluate[group_name]
        elif isinstance(subfolders_to_evaluate, list):
            subfolders_to_evaluate_curr = subfolders_to_evaluate
        else:
            raise ValueError('subfolders_to_evaluate must be a list or a dict.')
        
        for folder in evaluation_results_folders:
            final_distance_to_target = []
            final_obj_pos = []
            goal_pos = []
            initial_obj_pos = []
            initial_obj_pos_distance_to_target = []
            for subfolder in subfolders_to_evaluate_curr:
                with h5py.File(folder/subfolder/'trajectories.hdf5', 'r') as f:
                    for episode in f:
                        c_obj_pos_traj = (
                            f[episode]['parsed_observation']['obj_pos'])
                        c_final_obj_pos = c_obj_pos_traj[-1]
                        c_initial_obj_pos = c_obj_pos_traj[0]
                        final_obj_pos.append(c_final_obj_pos)
                        c_goal_pos = (
                            f[episode]['parsed_observation']['goal_pos'][0])
                        goal_pos.append(c_goal_pos)   
                        final_distance_to_target.append(
                            np.linalg.norm(c_final_obj_pos - c_goal_pos))
                        initial_obj_pos.append(c_initial_obj_pos)
                        initial_obj_pos_distance_to_target.append(
                            np.linalg.norm(c_initial_obj_pos - c_goal_pos))
                        
            final_distance_to_target_per_seed.append(
                np.array(final_distance_to_target))
            final_obj_pos_per_seed.append(np.array(final_obj_pos))
            goal_pos_per_seed.append(np.array(goal_pos))
            initial_obj_pos_per_seed.append(np.array(initial_obj_pos))
            initial_obj_pos_distance_to_target_per_seed.append(
                np.array(initial_obj_pos_distance_to_target))
            
        
        sorted_data_dict[group_name] = {
            'final_distance_to_target': final_distance_to_target_per_seed,
            'final_obj_pos': final_obj_pos_per_seed,
            'goal_pos': goal_pos_per_seed,
            'initial_obj_pos': initial_obj_pos_per_seed,
            'initial_obj_pos_distance_to_target': 
                initial_obj_pos_distance_to_target_per_seed,
        }

    return sorted_data_dict

def get_concat_rewards_and_is(
        exp_results_dirs: List[Path],
        folder_name_to_is: Dict[str, np.ndarray]) -> Tuple[np.ndarray]:
    """
    Get the concatenated evaluation results.
    
    Parameters
    ----------
    exp_results_dirs : List[Path]
        List of experiment results directories.
    folder_names : List[str]
        Dict which holds the folder names as keys and the initial states as values.
        (Initial states are the same for each evaluation run in the folder.)
    
    Returns
    -------
    np.ndarray
        Concatenated evaluation results.
    """
    evaluation_results_x = []
    evaluation_results_y = []
    for folder in exp_results_dirs:
        for folder_name, is_values in folder_name_to_is.items():
            load_dir = folder / folder_name
            file_path = load_dir / 'final_rewards.csv'
            results = np.loadtxt(file_path, delimiter=',')
            evaluation_results_x.append(is_values)
            evaluation_results_y.append(results)
    
    evaluation_results_x = np.concatenate(evaluation_results_x, axis=0)
    evaluation_results_y = np.concatenate(evaluation_results_y, axis=0)

    return evaluation_results_x, evaluation_results_y

def get_policy_rollouts(
        exp_results_dirs: List[Path],
        folder_name_to_is: Dict[str, np.ndarray]) -> Tuple[np.ndarray]:
    """
    TODO Kiran
    """
    obs_trajs = []
    act_trajs = []
    corresponding_is_W = []
    # Loop over the experiments
    for folder in exp_results_dirs:
        # Loop over sub divisions of the experiments
        for folder_name, is_values in folder_name_to_is.items():
            load_dir = folder / folder_name
            file_path = load_dir / 'trajectories.hdf5'
            with h5py.File(file_path, 'r') as f:
                for episode in sorted(f, key=lambda entry: int(entry.split("_")[-1])):
                    obs_trajs.append(f[episode]['normalised_policy_observation'][:])
                    act_trajs.append(f[episode]['normalised_policy_action'][:])

            corresponding_is_W.append(is_values)
    
    obs_trajs = np.concatenate(obs_trajs, axis=0)
    act_trajs = np.concatenate(act_trajs, axis=0)
    corresponding_is_W = np.concatenate(corresponding_is_W, axis=0)

    return obs_trajs, act_trajs, corresponding_is_W

def plot_dataset_analysis(
        dataloaders: Dict,
        main_dir: Path,
        group_name: str = None) -> None:
    """
    Plot the dataset analysis.
    
    Parameters
    ----------
    dataloaders : Dict
        Dataloaders for the evaluation.
    main_dir : Path
        Path to the main directory.
    """
    # Plot action distribution
    fig, axs = plt.subplots(1, 1)

    # Actions as they were used to train the policy
    norm_actions = dataloaders['train'].dataset.actions

    # Set vmax
    if group_name == 'DELTA_ACT':
        vmax = 750
    elif group_name == 'ABS_ACT':
        vmax = 150
    else:
        vmax = 100

    clip_input = True

    if clip_input:
        norm_actions = np.clip(norm_actions, -1, 1)

    ax = axs
    # ax = axs[0]
    # ax.scatter(norm_actions[:, 0], norm_actions[:, 1])
    h = ax.hist2d(norm_actions[:, 0], norm_actions[:, 1], bins=(50, 50), cmap=plt.cm.grey,)
                #   norm=plt.Normalize(vmin=0, vmax=vmax))

    ax.set_xlabel('Normalised action 1')
    ax.set_ylabel('Noramlised action 2')
    
    # Make plot square
    # ax.set_aspect('equal', adjustable='datalim')

    # Actions as they are unnormalised
    # Accessing the private method to get the unnormalised data
    # This is just as a hack for a quick analysis
    # unnorm_data = dataloaders['train'].dataset._load_data()
    # _, unnorm_actions, _ = dataloaders['train'].dataset._split_data(unnorm_data)

    # ax = axs[1]

    # # ax.scatter(unnorm_actions[:, 0], unnorm_actions[:, 1])
    # ax.hist2d(unnorm_actions[:, 0], unnorm_actions[:, 1], bins=(20, 20), cmap=plt.cm.jet)


    # ax.set_xlabel('Unnormalised action 1')
    # ax.set_ylabel('Unnormalised action 2')

    # # Make plot square
    # # ax.set_aspect('equal', adjustable='datalim')

    fig.suptitle(f'{group_name} - Dataset analysis')
    # fig.tight_layout()

    # Add colorbar with different color for bins exceeding 1000 samples
    cbar = fig.colorbar(h[3], ax=ax, extend='max')
    cbar.set_label('Number of samples')
    
    save_path = main_dir / 'action_distribution.png'
    plt.savefig(save_path)
    
    ##################################################
    # Plot the datapoints as scatter plot
    ##################################################
    fig, ax = plt.subplots(1, 1)

    ax.scatter(norm_actions[:, 0], norm_actions[:, 1])

    ax.set_xlabel('Normalised action 1')
    ax.set_ylabel('Normalised action 2')
    ax.set_title(f'{group_name} - Action data points')

    save_path = main_dir / 'action_data_points.png'
    plt.savefig(save_path)

    return None

def plot_dataset_coverage(
        dataloaders: Dict,
        main_dir: Path,
        group_name: str = None) -> None:
    """
    Plot the dataset analysis.
    
    Parameters
    ----------
    dataloaders : Dict
        Dataloaders for the evaluation.
    main_dir : Path
        Path to the main directory.
    group_name : str
        Name of the group.
    """
    # Get the obs from the training dataset 
    train_obs = dataloaders['train'].dataset.obs

    interface = ObsToPolicyInputConverter(dataloaders['train'].dataset.config)

    # Plot distribution of ee position as histogram
    ee_pos = interface.get_agent_pos_from_policy_obs(train_obs)

    fig, ax = plt.subplots(1, 1)
    h = ax.hist2d(ee_pos[:, 0], ee_pos[:, 1], bins=(50, 50), cmap=plt.cm.grey,)

    ax.set_xlabel('EE X position')
    ax.set_ylabel('EE Y position')

    ax.set_title(f'{group_name} - EE position distribution')
    save_path = main_dir / 'train_ee_position_distribution.png'
    plt.savefig(save_path)

    # Plot ee position as scatter plot
    fig, ax = plt.subplots(1, 1)
    ax.scatter(ee_pos[:, 0], ee_pos[:, 1])

    ax.set_xlabel('EE X position')
    ax.set_ylabel('EE Y position')

    ax.set_title(f'{group_name} - EE position scatter plot')
    save_path = main_dir / 'train_ee_position_scatter.png'

    plt.savefig(save_path)

    # Plot distribution of goal vector as histogram
    goal_vector = interface.get_goal_vector_from_policy_obs(train_obs)

    if goal_vector is None:
        return None

    fig, ax = plt.subplots(1, 1)
    h = ax.hist2d(goal_vector[:, 0], goal_vector[:, 1], bins=(50, 50), cmap=plt.cm.grey,)

    ax.set_xlabel('Goal vector X')
    ax.set_ylabel('Goal vector Y')

    ax.set_title(f'{group_name} - Goal vector distribution')
    save_path = main_dir / 'train_goal_vector_distribution.png'
    plt.savefig(save_path)

    return None

def plot_induced_state_visitation(
        obs_trajs: np.ndarray,
        dataset_config: 'dataclass', 
        main_dir: Path,
        group_name: str = None) -> None:
    """
    Plot the induced state visitation.

    Takes the observation trajectories which were rolled out by the policy and 
    plots the distribution of agent position and of the goal vector. Also 
    plots the scatter plot of the agent position.
    """
    # Get the agent position from the observations
    interface = ObsToPolicyInputConverter(dataset_config)

    agent_pos = interface.get_agent_pos_from_policy_obs(obs_trajs)
    
    # Plot ee position distribution as histogram
    fig, ax = plt.subplots(1, 1)
    h = ax.hist2d(agent_pos[:, 0], agent_pos[:, 1], bins=(50, 50), cmap=plt.cm.grey,
                  range=[[-5, 5], [-5, 5]])

    ax.set_xlabel('Agent X position')
    ax.set_ylabel('Agent Y position')

    ax.set_title(f'{group_name} - EE position distribution')
    save_path = main_dir / 'induced_ee_position_distribution.png'
    plt.savefig(save_path)

    # Plot the agent position as a scatter plot
    fig, ax = plt.subplots(1, 1)
    ax.scatter(agent_pos[:, 0], agent_pos[:, 1])

    ax.set_xlabel('Agent X position')
    ax.set_ylabel('Agent Y position')

    ax.set_title(f'{group_name} - Agent position scatter plot')
    save_path = main_dir / 'induced_ee_position_scatter.png'

    plt.savefig(save_path)

    # Plot the goal vector distribution as histogram
    goal_vector = interface.get_goal_vector_from_policy_obs(obs_trajs)

    if goal_vector is None:
        return None

    fig, ax = plt.subplots(1, 1)
    h = ax.hist2d(goal_vector[:, 0], goal_vector[:, 1], bins=(50, 50), cmap=plt.cm.grey,)

    ax.set_xlabel('Goal vector X')
    ax.set_ylabel('Goal vector Y')

    ax.set_title(f'{group_name} - Goal vector distribution')
    save_path = main_dir / 'induced_goal_vector_distribution.png'
    plt.savefig(save_path)

    return None