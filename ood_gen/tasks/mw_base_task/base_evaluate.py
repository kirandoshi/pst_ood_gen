import logging
from pathlib import Path
import pickle
from copy import copy

import numpy as np
import numpy.typing as npt
import wandb
import torch
from torch.utils.data import DataLoader
import h5py
from tqdm import tqdm

from metaworld.types import Task

from ood_gen.evaluator import BaseModelForEvaluation
from ood_gen.configuration import Configuration
from ood_gen.utils.utils import save_dict_of_arrays_to_hdf5
from ood_gen.utils.use_multi_step import use_multi_step
from ood_gen.tasks.mw_base_task.base_multi_step_wrapper import (
    MWMultiStepWrapper)
from ood_gen.tasks.mw_base_task.base_video_wrapper import (
    VideoRecordingWrapper, VideoRecorder)

from .env_protocol import ModifiedMWEnv
from .base_parser import BaseMWParser
from .base_plotting import plot_error_over_is_distance

def base_mw_eval(
        model: BaseModelForEvaluation,
        dataloaders: dict[str, DataLoader],
        parser: BaseMWParser,
        env: ModifiedMWEnv,
        env_name: str,
        statistics_names: dict[str] | None,
        server: bool = False,
        plot_save_dir: Path = None,
        dev_flag: bool = False,
        set_traj_load_dir: Path = None) -> list[str]:
    """
    Evaluate the model on the metaworld tasks.

    Args:   
    - model: The model to evaluate.
    - dataloaders: The dataloaders for the tasks.
    - parser: The parser for the environment.
    - env: The environment to evaluate the model in.
    - plot_save_dir: The directory to save the evaluation trajectories and plots
        in.
    - dev_flag: Flag to indicate if the evaluation on plotting of trajectories 
        is being done in development mode. If True, trajectories are not being 
        run and must be loaded from the set_traj_load_dir.
    - set_traj_load_dir: The directory to load the evaluation trajectories from.
    """

    # Setup wandb summary logging
    wandb_api = wandb.Api()
    if model.wandb_run_id is not None:
        run = wandb_api.run(model.wandb_run_id)
    else:
        run = None
    
    if dev_flag:
        traj_load_dir = set_traj_load_dir
    else:
        traj_load_dir = plot_save_dir
    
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

    # Add multi-stepping
    max_steps = 500
    actual_max_steps = copy(max_steps)
    if use_multi_step(model.config):
        env = MWMultiStepWrapper(env,
                               n_action_steps=model.config.model_cfg.n_action_steps,
                                n_obs_steps=model.config.model_cfg.n_obs_steps,
                                max_episode_steps=max_steps,
                                reward_agg_method='last')
        actual_max_steps = (max_steps 
                            // model.config.model_cfg.n_action_steps) + 1
        multi_step = True
        # Also set the parser to trajectory parsing
        parser.set_parse_trajectory_data(True)
    else:
        multi_step = False

    # Data save folder name collection
    data_save_folders = []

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

    # Check that selection is less than the number of training episodes
    if all_validation_episodes > len(train_is):
        # If not, use all training episodes
        all_validation_episodes = len(train_is)
        logging.warning('Number of validation episodes exceeds number of '
                        'training episodes. Using all training episodes for '
                        'validation.')
        
    train_is_selection = rng.choice(
        train_is, size=all_validation_episodes, replace=False)
    
    logging.info('Evaluating model on training initial states.')
    name = 'train_initial_states'

    if not dev_flag:
        evaluate_model_from_initial_states(
            train_is_selection,
            model,
            parser,
            env,
            env_name,
            actual_max_steps,
            multi_step,
            plot_save_dir / name,
            name,
            statistics_names,
            server,
            run)
    
    data_save_folders.append(name)

    # Evaluate model on validation data
    logging.info('Evaluating model on validation initial states.')
    name = 'validation_initial_states'
    
    if not dev_flag:
        evaluate_model_from_initial_states(
            val_is,
            model,
            parser,
            env,
            env_name,
            actual_max_steps,
            multi_step,
            plot_save_dir / name,
            name,
            statistics_names,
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
        ood_n_selected = (model.config
                          .train_dataset_cfg.n_selected_ood_episodes_eval)
    else:
        ood_n_selected = (model.config
                          .train_dataset_cfg.n_selected_ood_episodes_eval)

    selected_ood_is = ood_is[:ood_n_selected]

    logging.info('Evaluating model on OOD initial states.')
    name = 'ood_initial_states'
    if not dev_flag:
        evaluate_model_from_initial_states(
            selected_ood_is,
            model,
            parser,
            env,
            env_name,
            actual_max_steps,
            multi_step,
            plot_save_dir / name,
            name,
            statistics_names,
            server,
            run)
        
    data_save_folders.append(name)
    
    return data_save_folders

def evaluate_model_from_initial_states(
        initial_states: np.ndarray,
        model: BaseModelForEvaluation,
        parser: BaseMWParser,
        env: ModifiedMWEnv,
        env_name: str,
        max_steps: int,
        multi_step: bool,
        base_file_path: Path,
        name: str,
        statistics_names: list[str] | None,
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
            # Only save video if not on server
            video_file_name = None

        # Run the environment
        (parsed_obs, parsed_act, info,
         ms_parsed_obs, ms_parsed_act, ms_info) = run_mw_env(
            env,
            env_name,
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
            multi_step_infos.append(ms_info)
            multi_step_parsed_obs_trajs.append(ms_parsed_obs)
            multi_step_parsed_act_trajs.append(ms_parsed_act)
    
    # Extract final success and reward statistics
    statistics_dict = {}
    if statistics_names is not None:
        for key in statistics_names:
            statistics_dict[key] = [i[key][-1] for i in infos]

    # Print statistics
    for key, values in statistics_dict.items():
        logging.info(f'Mean {key}: {np.mean(values)}')
        logging.info(f'Std {key}: {np.std(values)}')
    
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
        for key, values in statistics_dict.items():
            log_run.summary[f'{name}/{key}_mean'] = np.mean(values)
            log_run.summary[f'{name}/{key}_std'] = np.std(values)
        log_run.summary.update()
    
    return None

def run_mw_env(
        env: ModifiedMWEnv,
        env_name: str,
        parser: BaseMWParser,
        model: BaseModelForEvaluation,
        reset_state: npt.NDArray[np.float64],
        max_steps: int,
        multi_step: bool = False,
        video_file_name: Path | None = None
    ) -> tuple[dict[str, npt.NDArray], dict[str, npt.NDArray], 
               dict[str, npt.NDArray], dict[str, npt.NDArray],
               dict[str, npt.NDArray], dict[str, npt.NDArray]]:
    count = 0
    episode_done = False
    obs_container = []
    action_container = []
    info_container = []
    multi_step_obs_container = []
    multi_step_action_container = []
    multi_step_info_container = []
    
    # Setup initial state data
    if multi_step:
        env_cls = type(env.env.env)
    else:
        env_cls = type(env.env)
    is_data = {
        'env_cls': env_cls,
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
        pi_adj_obs = torch.from_numpy(
            pi_adj_obs).to(model.device).to(torch.float32)
        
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

        # if video_file_name is not None:
        #     video_writer.write(env.render())
        
        # Save the data
        if multi_step:
            multi_step_obs_container.append(obs)
            multi_step_action_container.append(env_action)
            multi_step_info_container.append(info)
            obs_container.append(obs[-1, :])
            # Only save the first action which corresponds to the action
            # taken in the equivalent obs state
            action_container.append(env_action[0])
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
    distance_to_target = []
    initial_states = []
    for folder in evaluation_results_folders:
        with h5py.File(main_dir / folder / 'trajectories.hdf5', 'r') as f:
            for episode in f:
                distance_to_target.append(
                    f[episode]['info']['obj_to_target'][-1])
                initial_states.append(f[episode]['parsed_obs']['obj_pos'][0])
            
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