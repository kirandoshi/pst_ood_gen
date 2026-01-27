import logging
from typing import Dict, Tuple, List
from pathlib import Path
import pickle
from copy import copy

import numpy as np
import numpy.typing as npt
import wandb
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
import h5py

from metaworld.types import Task
import gymnasium as gym

from ood_gen.evaluator import BaseModelForEvaluation
from ood_gen.utils.utils import save_dict_of_arrays_to_hdf5
from ood_gen.utils.use_multi_step import use_multi_step

from .pick_place_utils import SawyerPickPlaceEnvParser
from .pick_place_env import SawyerPickPlaceEnvV2Modified
from .pick_place_plotting import plot_error_over_is_distance
from ood_gen.tasks.mw_base_task.base_plotting \
    import box_plot_reward_over_is_pos_1D
from ood_gen.tasks.mw_base_task.base_multi_step_wrapper import (
    MWMultiStepWrapper)
from ood_gen.tasks.mw_base_task.base_video_wrapper import (
    VideoRecordingWrapper, VideoRecorder)

logging.getLogger("MW_PICK_PLACE_EVALUATION")

def pick_place_eval(
        model: BaseModelForEvaluation,
        dataloaders: Dict[str, DataLoader],
        plot_save_dir: Path = None,
        server=False) -> None:
    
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
    dev = False
    if dev:
        # If dev is set to True, hardcode the traj_load_dir
        traj_load_dir = plot_save_dir.parent / '20240909_003755'
    else:
        traj_load_dir = plot_save_dir

    # Data save folder name collection
    data_save_folders = []

    # Setup evaluation environment
    max_steps = 500
    actual_max_steps = copy(max_steps)
    env = SawyerPickPlaceEnvV2Modified(
        camera_name=model.config.train_dataset_cfg.camera_name,
        render_mode=model.config.train_dataset_cfg.render_mode,
    )

    # Add video recording
    env = VideoRecordingWrapper(
        env,
        video_recoder=VideoRecorder.create_h264(
            fps=20,
            codec='h264',
            input_pix_fmt='rgb24',
            crf=14,
            thread_type='FRAME',
            thread_count=1
        )
    )

    if use_multi_step(model.config):
        env = MWMultiStepWrapper(env,
                               n_action_steps=model.config.model_cfg.n_action_steps,
                                n_obs_steps=model.config.model_cfg.n_obs_steps,
                                max_episode_steps=max_steps,
                                reward_agg_method='last')
        actual_max_steps = (max_steps 
                            // model.config.model_cfg.n_action_steps) + 1
        multi_step = True
    else:
        multi_step = False

    # Setup parser
    parser = SawyerPickPlaceEnvParser(config=model.config.train_dataset_cfg,
                                      parse_trajectory_data=multi_step)

    # Run evaluation
    
    ########################################
    # Training / Validation data
    ########################################
    
    # Load initial states
    train_val_is_path = dataloaders['train_validation_initial_states']
    train_val_is = np.loadtxt(train_val_is_path, delimiter=',')

    # Split into training and validation data
    train_episodes = model.config.train_dataset_cfg.n_training_episodes
    validation_episodes = model.config.train_dataset_cfg.n_validation_episodes
    train_is = train_val_is[:train_episodes]
    val_is = train_val_is[train_episodes:]

    # Check that validation has correct number of episodes
    assert len(val_is) == validation_episodes, \
        'Validation data does not have the correct number of episodes.' \
        f'Number of validation initial states: {len(val_is)}' \
        f'Expected number of validation episodes: {validation_episodes}'
    
    # Get additional validation data without expert annotation
    val_no_traj_is_path = dataloaders['val_no_expert_initial_states']
    if val_no_traj_is_path is not None:
        val_no_traj_initial_states = np.loadtxt(val_no_traj_is_path, 
                                                  delimiter=',')
        val_is = np.concatenate((val_is, val_no_traj_initial_states), axis=0)
    
    try:
        validation_episodes_no_traj = \
            model.config.train_dataset_cfg.n_validation_episodes_no_trajectories
    except AttributeError:
        validation_episodes_no_traj = 0
    all_validation_episodes = validation_episodes + validation_episodes_no_traj
    
    # Evaluate model on training data
    rng = np.random.default_rng(seed=model.config.general_cfg.seed)
    # Don't use all training initial states, only as many as validation states
    train_is_selection = rng.choice(
        train_is, size=all_validation_episodes, replace=False)
    
    logging.info('Evaluating model on training initial states.')
    name = 'train_initial_states'

    if not dev:
        evaluate_model_from_initial_states(
            train_is_selection,
            model,
            parser,
            plot_save_dir / name,
            name,
            env,
            actual_max_steps,
            multi_step,
            server,
            run)
    
    data_save_folders.append(name)

    # Evaluate model on validation data
    logging.info('Evaluating model on validation initial states.')
    name = 'validation_initial_states'
    
    if not dev:
        evaluate_model_from_initial_states(
            val_is,
            model,
            parser,
            plot_save_dir / name,
            name,
            env,
            actual_max_steps,
            multi_step,
            server,
            run)
        
    data_save_folders.append(name)
    
    ########################################
    # OOD data
    ########################################
    ood_is_path = dataloaders['ood_initial_states'][0]
    ood_is = np.loadtxt(ood_is_path, delimiter=',')

    # Select the first n_ood_is_eval initial states
    if model.config.train_dataset_cfg.n_selected_ood_episodes_eval is not None:
        ood_n_selected = model.config.train_dataset_cfg.n_selected_ood_episodes_eval
    else:
        ood_n_selected = model.config.train_dataset_cfg.n_selected_ood_episodes_eval

    selected_ood_is = ood_is[:ood_n_selected]

    logging.info('Evaluating model on OOD initial states.')
    name = 'ood_initial_states'
    if not dev:
        evaluate_model_from_initial_states(
            selected_ood_is,
            model,
            parser,
            plot_save_dir / name,
            name,
            env,
            actual_max_steps,
            multi_step,
            server,
            run)
        
    data_save_folders.append(name)
    
    ########################################
    # Plot error over distance to target
    ########################################
    val_ood_folders = data_save_folders[1:]

    plot_error_over_is_distance_handler(
        val_ood_folders,
        model.config,
        traj_load_dir,
        plot_save_dir)
    
    return None

def evaluate_model_from_initial_states(
        initial_states: np.ndarray,
        model: BaseModelForEvaluation,
        parser: SawyerPickPlaceEnvParser,
        base_file_path: Path,
        name: str,
        env: gym.Env,
        max_steps: int,
        multi_step: bool = False,
        server: bool = False,
        log_run : wandb.Api | None = None) -> None:
    """
    Evaluate the model on the given initial states.
    """
    count = 0
    infos = []
    parsed_obs_trajs = []
    parsed_act_trajs = []
    multi_step_parsed_obs_trajs = []
    multi_step_parsed_act_trajs = []
    multi_step_infos = []

    # Ensure the base file path exists
    if not base_file_path.exists():
        if not base_file_path.parent.exists():
            raise FileNotFoundError(f'Parent directory does not exist: '
                                    f'{base_file_path.parent}')
        base_file_path.mkdir()

    for count, initial_state in enumerate(tqdm(initial_states, leave=False)):
        logging.debug(f'Episode {count}')

        # Set video file only for 10% of episodes
        # When not set, no video is generated
        if count % 10 == 0:
            video_file_name = base_file_path / f'episode_{count}.avi'
        else:
            video_file_name = None
        
        if server:
            # Only save video if not no server
            video_file_name = None

        # Run the environment
        (parsed_obs, parsed_act, info,
         ms_parsed_obs, ms_parsed_act, ms_info) = run_mw_env(
            env,
            'sawyer_pick_place_v2',
            parser,
            model,
            initial_state,
            max_steps,
            multi_step=multi_step,
            video_file_name=video_file_name)
        
        infos.append(info)
        parsed_obs_trajs.append(parsed_obs)
        parsed_act_trajs.append(parsed_act)
        if multi_step:
            multi_step_parsed_obs_trajs.append(ms_parsed_obs)
            multi_step_parsed_act_trajs.append(ms_parsed_act)
            multi_step_infos.append(ms_info)
    
    # Extract final success and reward statistics
    success = [i['success'][-1] for i in infos]
    object_distance_to_target = [i['obj_to_target'][-1] for i in infos]

    # Log statistics to terminal
    logging.info(f'Success rate: {np.mean(success)}')
    logging.info('Mean object distance to target: '
                 f'{np.mean(object_distance_to_target)}')
    logging.info('Std object distance to target: '
                 f'{np.std(object_distance_to_target)}')
    
    # Save data
    save_file_name = base_file_path / 'trajectories.hdf5'
    with h5py.File(save_file_name, 'w') as f:
        for i in range(len(parsed_obs_trajs)):
            episode_group = f.create_group(f'episode_{i:03d}')
            save_dict_of_arrays_to_hdf5(parsed_obs_trajs[i], episode_group, 
                                         'parsed_obs')
            save_dict_of_arrays_to_hdf5(parsed_act_trajs[i], episode_group,
                                         'parsed_act')
            save_dict_of_arrays_to_hdf5(infos[i], episode_group, 'info')
            # Only save multi-step data if multi_step is True
            if multi_step:
                save_dict_of_arrays_to_hdf5(multi_step_parsed_obs_trajs[i],
                                            episode_group, 'multi_step_parsed_obs')
                save_dict_of_arrays_to_hdf5(multi_step_parsed_act_trajs[i],
                                            episode_group, 'multi_step_parsed_act')
                save_dict_of_arrays_to_hdf5(multi_step_infos[i], episode_group,
                                            'multi_step_info')

        logging.debug(f'Saved data to {save_file_name}')
    
    # Save as metric to wandb
    if log_run is not None:
        log_run.summary[f'{name}/success_rate'] = np.mean(success)
        log_run.summary[f'{name}/obj_to_target_mean'] = np.mean(
            object_distance_to_target)
        log_run.summary[f'{name}/obj_to_target_std'] = np.std(
            object_distance_to_target)
        log_run.summary.update()
    
    return None
                 
def run_mw_env(
        env: object,
        env_name: str,
        parser: SawyerPickPlaceEnvParser,
        model: BaseModelForEvaluation,
        reset_state: npt.NDArray[np.float64],
        max_steps: int,
        multi_step: bool = False,
        video_file_name: Path | None = None) -> Tuple[Dict[str, npt.NDArray],
                                                      Dict[str, npt.NDArray],
                                                      Dict[str, npt.NDArray]]:
    count = 0
    episode_done = False
    obs_container = []
    action_container = []
    info_container = []
    multi_step_obs_container = []
    multi_step_action_container = []
    multi_step_info_container = []
    
    # Setup initial state data
    is_data = {
        'env_cls': SawyerPickPlaceEnvV2Modified,
        'partially_observable': False,
        'rand_vec': reset_state,
    }
    pkl_data = pickle.dumps(is_data)
    task = Task(env_name=env_name, data=pkl_data)

    # Set env task
    env.set_task(task)
    # Reset the environment
    obs, _ = env.reset(video_file_path=video_file_name)

    while count < max_steps and not episode_done:
        # Adjust env obs to the obs that the policy was trained on
        pi_adj_obs = parser.get_policy_adjusted_obs(obs, anchor_idx=-1)

        # Convert to torch tensor
        pi_adj_obs = torch.from_numpy(pi_adj_obs).to(model.device).to(torch.float32)

        # Add batch dimension
        pi_adj_obs = pi_adj_obs.unsqueeze(0)

        # Get the action from the policy
        action = model.evaluate(pi_adj_obs)

        # Remove batch dimension
        action = action.squeeze(0)

        # Convert the action to numpy
        action = action.detach().cpu().numpy()

        # Convert from policy format to environment format
        env_action = parser.transform_action_policy_env(action, obs,
                                                        anchor_idx=-1)

        # Step the environment
        next_obs, _, _, _, info = env.step(env_action)
        
        # Save the data
        if multi_step:
            multi_step_obs_container.append(obs)
            obs_container.append(obs[-1, :])
            multi_step_action_container.append(env_action)
            # Only save the first action which corresponds to the action
            # taken in the equivalent obs state
            action_container.append(env_action[0])
            multi_step_info_container.append(info)
            info_container.append(get_last_from_dict_of_arrays(info))
        else:
            obs_container.append(obs)
            action_container.append(env_action)
            info_container.append(info)


        # Check if the episode is done
        if type(info['success']) == np.ndarray:
            if int(info['success'][-1]) == 1:
                episode_done = True
        elif type(info['success']) == float:
            if int(info['success']) == 1:
                episode_done = True
        else:
            raise ValueError(f'Unknown type for info["success"]: '
                             f'{type(info["success"])}')

        # Update the obs
        obs = next_obs
        count += 1
    
    # Make arrays into numpy arrays
    obs_container = np.array(obs_container)
    action_container = np.array(action_container)
    multi_step_obs_container = np.array(multi_step_obs_container)
    multi_step_action_container = np.array(multi_step_action_container)

    # Prarse the obs data
    obs_return = parser.get_parsed_obs(obs_container)
    action_return = parser.get_parsed_action(action_container)
    info_return = list_of_dicts_to_dict_of_lists(info_container)
    if multi_step:
        ms_obs_return = parser.get_parsed_obs(multi_step_obs_container)
        ms_action_return = parser.get_parsed_action(multi_step_action_container)
        ms_info_return = list_of_dicts_to_dict_of_lists(multi_step_info_container)   
    else:
        # All empty, just return to keep the return consistent
        ms_obs_return = multi_step_obs_container
        ms_action_return = multi_step_action_container
        ms_info_return = multi_step_info_container


    return (obs_return, action_return, info_return, 
            ms_obs_return, ms_action_return, ms_info_return)

def list_of_dicts_to_dict_of_lists(
        list_of_dicts: list[dict[str, npt.NDArray]]) -> dict[str, npt.NDArray]:
    """
    Convert a list of dictionaries to a dictionary of lists.
    """
    dict_of_lists = {}
    for key in list_of_dicts[0].keys():
        dict_of_lists[key] = [d[key] for d in list_of_dicts]
    
    return dict_of_lists

def plot_error_over_is_distance_handler(
        evaluation_results_folders: List[str],
        config: "Configuration",
        main_dir: Path,
        save_dir: Path | None = None) -> None:
    """
    Plot the error over the distance to the target for the evaluation results.

    Parameters
    ----------
    evaluation_results_folders : List[str]
        List of the folder names containing the evaluation results. These 
        folders are located in the main_dir.
    main_dir : Path
        The main directory where the evaluation results are saved.
    """
    # Load the distance to target and the initial state for all episodes
    distance_to_target = []
    initial_states = []
    for folder in evaluation_results_folders:
        with h5py.File(main_dir / folder / 'trajectories.hdf5', 'r') as f:
            for episode in f:
                distance_to_target.append(f[episode]['info']['obj_to_target'][-1])
                initial_states.append(f[episode]['parsed_obs']['puck_pos'][0])
            
    distance_to_target = np.array(distance_to_target)
    initial_states = np.array(initial_states)

    if save_dir is not None:
        plot_save_dir = save_dir
    else:
        plot_save_dir = main_dir
    # Plot the error over the distance to target
    plot_error_over_is_distance(
        distance_to_target,
        initial_states,
        config.train_dataset_cfg.in_dist_interval,
        config.train_dataset_cfg.object_idx_slice,
        plot_save_dir)
    
    # Box plot for 1D visualisation of intial state distance to in-distribution
    box_plot_reward_over_is_pos_1D(
        distance_to_target,
        initial_states,
        plot_save_dir,
        config.train_dataset_cfg.in_dist_interval,
        config.train_dataset_cfg.out_dist_interval,
        config.train_dataset_cfg.object_idx_slice,
        n_out_dist_bins=10)

    return None

def get_last_from_dict_of_arrays(
        dict_of_arrays: dict[str, npt.NDArray]) -> dict[str, npt.NDArray]:
    """
    Get the last element from each array in the dictionary of arrays.
    """
    last_dict = {}
    for key, value in dict_of_arrays.items():
        last_dict[key] = value[-1]
    
    return last_dict