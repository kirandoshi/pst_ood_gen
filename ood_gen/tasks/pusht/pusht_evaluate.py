import logging
from typing import Dict
from pathlib import Path

import numpy as np
from tqdm import tqdm
import wandb
import h5py

from ood_gen.evaluator import BaseModelForEvaluation
from ood_gen.configuration import Configuration
from ood_gen.utils.utils import save_dict_of_arrays_to_hdf5
from .pusht_env_runner import PushTRunner
from .pusht_plotting import (plot_error_over_is_distance, 
                             box_plot_abs_error_over_is_pos_1D)

logging.getLogger("PUSH_T_EVALUATION")

def push_t_eval(
        model: BaseModelForEvaluation,
        dataloaders: Dict,
        plot_save_dir: Path = None,
        server=False) -> list[str]:
    
    runner = PushTRunner(
        config=model.config, 
        policy=model, 
        file_path=plot_save_dir)
    
    # Setup wandb summary logging
    wandb_api = wandb.Api()
    if model.wandb_run_id is not None:
        run = wandb_api.run(model.wandb_run_id)
    else:
        run = None

    # Development helper
    # Unless editing the code, dev has no reason to be set to True
    # Dev is used to test the plotting functions without needing to run the 
    # evaluation which takes a long time due to it needing to run the
    # environment for each episode
    dev_mode = 'Off' # Options are 'Off', 'M1', 'M2'
    
    if dev_mode == 'M1':
        traj_load_dir = plot_save_dir.parent / '20241204_175857'
    else:
        traj_load_dir = plot_save_dir
    
    # Data save folder name collection
    data_save_folders = []

    run_ood = True

    # Run evaluation

    ########################################
    # Training / Validation data
    ########################################

    # Load initial states
    train_val_is_path = dataloaders['train_validation_initial_states']
    train_val_initial_states = np.loadtxt(train_val_is_path, delimiter=",")

    # Split into training and validation data
    train_episodes = model.config.train_dataset_cfg.n_training_episodes
    validation_episodes = model.config.validation_dataset_cfg.n_validation_episodes
    train_initial_states = train_val_initial_states[:train_episodes]
    val_initial_states = train_val_initial_states[train_episodes:]

    # Check that validation has correct number of episodes
    assert len(val_initial_states) == validation_episodes, \
        'Number of validation initial states does not match the number of ' \
        'validation episodes.' \
        f'Number of validation initial states: {len(val_initial_states)}, ' \
        f'Number of validation episodes: {validation_episodes}.'

    # Evaluate model on training data
    rng = np.random.default_rng(seed=model.config.general_cfg.seed)
    # Don't use all training initial states, only as many as validation states
    train_initial_states_selection = rng.choice(
        train_initial_states, 
        size=len(val_initial_states), 
        replace=False)
    
    # Set base file path for runner
    runner.set_base_file_path(plot_save_dir / 'train_initial_states')

    logging.info('Evaluating model on training initial states.')
    name = 'train_initial_states'

    if dev_mode == 'M1':
        pass
    elif dev_mode == 'M2':
        evaluate_model_from_initial_states(
            runner, np.expand_dims(train_initial_states_selection[0], 0), 
            name, server, run)
    elif dev_mode == 'Off':
        evaluate_model_from_initial_states(
            runner, train_initial_states_selection, name, server, run)
    else:
        raise ValueError('Unknown dev mode.')
    
    data_save_folders.append(name)

    # Evaluate model on validation data
    runner.set_base_file_path(plot_save_dir / 'validation_initial_states')
    logging.info('Evaluating model on validation initial states.')
    name = 'validation_initial_states'

    if dev_mode == 'M1':
        pass
    elif dev_mode == 'M2':
        evaluate_model_from_initial_states(
            runner, np.expand_dims(val_initial_states[0], 0), name, server, run)
    elif dev_mode == 'Off':
        evaluate_model_from_initial_states(
            runner, val_initial_states, name, server, run)
    else:
        raise ValueError('Unknown dev mode.')
    
    data_save_folders.append(name)

    ########################################
    # Validation initial states without expert annotation
    ########################################
    val_no_expert_is_path = dataloaders['val_no_expert_initial_states']
    if val_no_expert_is_path is not None:
        val_no_expert_initial_states = np.loadtxt(val_no_expert_is_path, 
                                                  delimiter=",")
        runner.set_base_file_path(plot_save_dir 
                                  / 'val_no_expert_initial_states')
        logging.info('Evaluating model on validation initial states without '
                     'expert annotation.')
        name = 'val_no_expert_initial_states'
        if dev_mode == 'M1':
            pass
        elif dev_mode == 'M2':
            evaluate_model_from_initial_states(
                runner, np.expand_dims(val_no_expert_initial_states[0], 0), 
                name, server, run)
        elif dev_mode == 'Off':
            evaluate_model_from_initial_states(
                runner, val_no_expert_initial_states, name, server, run)
        else:
            raise ValueError('Unknown dev mode.')
        
        data_save_folders.append(name)

    ########################################
    # OOD Test data
    ########################################
    if run_ood:
        ood_is_path_list = dataloaders['ood_initial_states']

        # To keep for future use
        ood_initial_states_list = []

        for idx, ood_is_path in enumerate(ood_is_path_list):
            ood_initial_states = np.loadtxt(ood_is_path, delimiter=",")
            runner.set_base_file_path(plot_save_dir / f'ood_initial_states_{idx}')
            logging.info(f'Evaluating model on OOD initial states {idx}.')
            name = f'ood_initial_states_{idx}'
            ood_initial_states_list.append(ood_initial_states)
            if dev_mode == 'M1':
                pass
            elif dev_mode == 'M2':
                evaluate_model_from_initial_states(
                    runner, np.expand_dims(ood_initial_states[0], 0), name, 
                    server, run)
            elif dev_mode == 'Off':
                evaluate_model_from_initial_states(
                    runner, ood_initial_states, name, server, run)
            else:
                raise ValueError('Unknown dev mode.')
            
            data_save_folders.append(name)
    
    #######################################################
    # Task error plotted against distance of initial state
    #######################################################
    plot_error_over_is_distance_handler(
        data_save_folders,
        model.config,
        traj_load_dir,
        plot_save_dir)

    return data_save_folders

def evaluate_model_from_initial_states(
        runner: PushTRunner,
        initial_states: np.ndarray,
        name: str,
        server: bool = False,
        log_run: wandb.Api | None = None) -> None:
    """
    Evaluates the model on the given initial states.

    Parameters
    ----------
    runner : PushTRunner
        Runner for the environment.
    initial_states : np.ndarray
        Initial states for the evaluation.
    """
    count = 0
    rewards = []
    dones = []
    obs_dict_list = []
    act_dict_list = []
    for initial_state in tqdm(initial_states, leave=False, desc='Eval I.S.'):
        logging.debug(f'Initial state no: {count}')
        video_file_name = f'is_{count}.mp4'
        if server:
            video_file_name = None
        reward_traj, obs_dict, act_dict, done = runner.run(
            reset_state=initial_state,
            video_file_name=video_file_name)
        rewards.append(reward_traj)
        obs_dict_list.append(obs_dict)
        act_dict_list.append(act_dict)
        dones.append(done)

        count += 1

    # rewards = np.array(rewards)
    final_rewards = np.array([reward_traj[-1] for reward_traj in rewards])

    # Save final rewards
    final_rewards_mean = np.mean(final_rewards)
    final_rewards_std = np.std(final_rewards)
    logging.info(f'Final rewards mean: {final_rewards_mean}')
    logging.info(f'Final rewards std: {final_rewards_std}')

    # Sum dones
    dones = np.array(dones)
    n_episodes = len(dones)
    n_dones = np.sum(dones)
    done_ratio = float(n_dones) / float(n_episodes)

    logging.info(f'Done ratio: {done_ratio}')

    name_mapping = {
        'parsed_obs': 'parsed_observation',
        'parsed_act': 'parsed_action',
        'normalised_obs': 'normalised_policy_observation',
        'normalised_act': 'normalised_policy_action',
        'multi_step_parsed_obs': 'multi_step_parsed_observation',
        'multi_step_parsed_act': 'multi_step_parsed_action',
    }

    # Save obs and act trajectories as hdf5
    with h5py.File(runner._base_file_path / 'trajectories.hdf5', 'w') as f:
        # assert len(parsed_obs_trajs) == len(parsed_act_trajs), \
        #     'Number of observation and action trajectories do not match.'
        for i in range(len(obs_dict_list)):
            episode_group = f.create_group(f'episode_{i:03d}')
            # Obs data
            for key, value in obs_dict_list[i].items():
                if key not in name_mapping.keys():
                    continue
                if type(value) == dict:
                    save_dict_of_arrays_to_hdf5(value, episode_group,
                                                name_mapping[key])
                elif type(value) == np.ndarray:
                    episode_group.create_dataset(name_mapping[key], data=value)
                else:
                    raise ValueError('Unknown data type.')
            # Act data
            for key, value in act_dict_list[i].items():
                if key not in name_mapping.keys():
                    continue
                if type(value) == dict:
                    save_dict_of_arrays_to_hdf5(value, episode_group,
                                                name_mapping[key])
                elif type(value) == np.ndarray:
                    episode_group.create_dataset(name_mapping[key], data=value)
                else:
                    raise ValueError('Unknown data type')

            # Save rewards and dones
            episode_group.create_dataset('reward', data=rewards[i])
            episode_group.create_dataset('done', data=dones[i])

    # Save as metric to wandb
    if log_run is not None:
        log_run.summary[f'{name}/final_rewards_mean'] = final_rewards_mean
        log_run.summary[f'{name}/final_rewards_std'] = final_rewards_std
        log_run.summary[f'{name}/final_rewards'] = final_rewards
        log_run.summary[f'{name}/done_ratio'] = done_ratio
        log_run.summary.update()

    return None

def plot_error_over_is_distance_handler(
        evaluation_results_folders: list[str],
        config: Configuration,
        main_dir: Path,
        save_dir: Path | None = None) -> None:
    """
    Plot the error over the distance to the target for the evaluation results.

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
    # Load the distance to target and the initial state for all episodes
    final_distance_to_target = []
    final_obj_pos = []
    goal_pos = []
    initial_obj_pos = []
    initial_obj_pos_distance_to_target = []
    for folder in evaluation_results_folders:
        with h5py.File(main_dir / folder / 'trajectories.hdf5', 'r') as f:
            for episode in f:
                c_obj_pos_traj = f[episode]['parsed_observation']['obj_pos']
                c_final_obj_pos = c_obj_pos_traj[-1]
                c_initial_obj_pos = c_obj_pos_traj[0]
                final_obj_pos.append(c_final_obj_pos)
                c_goal_pos = f[episode]['parsed_observation']['goal_pos'][0]
                goal_pos.append(c_goal_pos)   
                final_distance_to_target.append(
                    np.linalg.norm(c_final_obj_pos - c_goal_pos))
                initial_obj_pos.append(c_initial_obj_pos)
                initial_obj_pos_distance_to_target.append(
                    np.linalg.norm(c_initial_obj_pos - c_goal_pos))
            
    final_distance_to_target = np.array(final_distance_to_target)
    initial_obj_pos = np.array(initial_obj_pos)

    goal_pos = np.array(goal_pos)
    # Check that the goal position is the same for all episodes
    assert np.all(goal_pos == goal_pos[0]), 'Goal position is not the same ' \
        'for all episodes.'

    if save_dir is not None:
        plot_save_dir = save_dir
    else:
        plot_save_dir = main_dir

    # Backup incase in_dist_interval is not available
    try:
        in_dist_interval = config.train_dataset_cfg.in_dist_interval
    except:
        in_dist_interval = None

    # Plot the error over the distance to target
    # 2D plot
    plot_error_over_is_distance(
        final_distance_to_target,
        initial_obj_pos,
        in_dist_interval,
        goal_pos[0],
        plot_save_dir)
    
    # 1D box plot
    box_plot_abs_error_over_is_pos_1D(
        final_distance_to_target,
        initial_obj_pos_distance_to_target,
        plot_save_dir,
        in_dist_interval,
        n_out_dist_bins=10,
    )

    return None