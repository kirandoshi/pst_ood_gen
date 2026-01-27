import logging
import time
from typing import Any
from pathlib import Path
from copy import copy

import cv2
import h5py
import numpy.typing as npt
import numpy as np
from matplotlib import pyplot as plt
import torch
from torch.utils.data import DataLoader

from ood_gen.evaluator import BaseModelForEvaluation
from ood_gen.tasks.pusht_real.pusht_real_parser import PushTRealParser
from ood_gen.utils.use_multi_step import use_multi_step
from ood_gen.utils.utils import save_dict_of_arrays_to_hdf5
from ood_gen.configuration import Configuration

logger = logging.getLogger("PUSHT_REAL_EVALUATION")

ROBOT_AVAILABLE = False
ROBOT_DATA_PATH: Path | None = None 
DEBUG = True
MAX_STEPS = 400
N_EPISODES = 1
DT = 0.02
USE_TEST_INITIAL_STATES = False
N_ID_TEST_EPISODES = 20
N_OOD_TEST_EPISODES = 20

if ROBOT_AVAILABLE:
    from aloha.real_env_single_arm_w_pose_estim import (
        make_real_env,
    )
    from aloha.real_env_single_arm_w_pose_estim import (
        SingleArmRealEnvWithPoseEstimVisualiser
    )
    from interbotix_common_modules.common_robot.robot import (
        create_interbotix_global_node,
        robot_shutdown,
        robot_startup,
    )
    from aloha.constants import (FOLLOWER_GRIPPER_JOINT_OPEN)
    from aloha.robot_utils import move_grippers

    from ood_gen.tasks.pusht_real.pusht_real_multi_step_wrapper import (
    MultiStepWrapper)

def pusht_real_eval(
        model: BaseModelForEvaluation,
        dataloaders: dict[str, DataLoader],
        plot_save_dir: Path = None,
        server=False) -> None:
    """
    Evaluate the model on the real robot environment.

    Evaluation is only run if a robot is available. This needs to be set in the 
    ROBOT_AVAILABLE variable at the top of this file. The server variable is 
    abused here to indicate whether we are training or evaluating. When the call
    comes from training, no real robot evaluation is run.
    """
    if ROBOT_AVAILABLE and not server:
        test_initial_state_paths = {
            'id': dataloaders['train_validation_initial_states'],
            'ood': dataloaders['ood_initial_states']
        }
        real_robot_env_eval(
            model, 
            test_initial_state_paths, 
            plot_save_dir=plot_save_dir, 
            debug=DEBUG
        )

        # After real robot eval, compute statistics
        compute_stats_handler(
            model.config,
            main_dir=plot_save_dir,
        )
    else:
        logging.info(
            'No evaluation to be run when no robot is available for PushTReal '
            'task.'
        )
    
    if ROBOT_DATA_PATH is not None:
        # Two path sepecification options - either a sub-folder in the 
        # plots_save_dir parent folder, or an absolute path
        sub_folder_path = plot_save_dir.parent / ROBOT_DATA_PATH

        # Check if the path exists
        if ROBOT_DATA_PATH.exists():
            robot_data_path = ROBOT_DATA_PATH
        elif sub_folder_path.exists():
            robot_data_path = sub_folder_path
        else:
            raise ValueError(
                'ROBOT_DATA_PATH does not exist as an absolute path or as a '
                'sub-folder in the parent folder of plot_save_dir.'
                f' Given path: {ROBOT_DATA_PATH}, sub-folder path: {sub_folder_path}'
            )
        
        # Load real robot eval, compute statistics
        compute_stats_handler(
            model.config,
            main_dir=robot_data_path,
        )

    return None

def real_robot_env_eval(
        model: BaseModelForEvaluation,
        test_initial_state_paths: dict[str, Path],
        plot_save_dir: Path = None,
        debug: bool = False,
    ) -> None:

    pose_estimation_config = {
            'object_names': ['0'],
            'pe_port': 5557,
            'pe_update_rate': 0.03
        }
    
    parser = PushTRealParser(model.config.train_dataset_cfg, debug=False)

    # Change the number of diffusion steps for evaluation to make it faster
    model.model_to_use.num_inference_steps = 16 # DDIM inference iterations

    # Load test initial states if required
    episode_initial_states = None
    if USE_TEST_INITIAL_STATES:
        # Get ID initial states
        if test_initial_state_paths['id'] is not None:
            id_initial_states = np.loadtxt(
                test_initial_state_paths['id'], delimiter=',', skiprows=1
            )
        else:
            raise ValueError(
                "ID initial states path is None while "
                "USE_TEST_INITIAL_STATES is True."
            )
        # Get OOD initial states
        if test_initial_state_paths['ood'] is not None:
            ood_initial_states = np.loadtxt(
                test_initial_state_paths['ood'], delimiter=',', skiprows=1
            )
        else:
            raise ValueError(
                "OOD initial states path is None while "
                "USE_TEST_INITIAL_STATES is True."
            )
        episode_initial_states = {
            'id': id_initial_states,
            'ood': ood_initial_states
        }
        n_episodes = (N_ID_TEST_EPISODES + N_OOD_TEST_EPISODES)

        # Check that the number of episodes for each is less or equal to the
        # number of initial states available
        assert N_ID_TEST_EPISODES <= id_initial_states.shape[0], (
            f'N_ID_TEST_EPISODES {N_ID_TEST_EPISODES} is greater than the '
            f'number of ID initial states available '
            f'{id_initial_states.shape[0]}.'
        )
        assert N_OOD_TEST_EPISODES <= ood_initial_states.shape[0], (
            f'N_OOD_TEST_EPISODES {N_OOD_TEST_EPISODES} is greater than the '
            f'number of OOD initial states available '
            f'{ood_initial_states.shape[0]}.'
        )
    else:
        n_episodes = N_EPISODES

    (
        obs_dict_list, action_dict_list, reward_dict_list, episode_done_list, 
        count_list, log_info_dict_list
    ) = capture_n_episodes(
        model,
        parser,
        pose_estimation_config=pose_estimation_config,
        n_episodes=n_episodes,
        episode_initial_states=episode_initial_states,
    )

    # Save the data to plot_save_dir
    name_mapping = {
        'parsed_obs': 'parsed_observation',
        'parsed_act': 'parsed_action',
        'normalised_obs': 'normalised_policy_observation',
        'normalised_act': 'normalised_policy_action',
        'multi_step_parsed_obs': 'multi_step_parsed_observation',
        'multi_step_parsed_act': 'multi_step_parsed_action',
    }

    # Use common HDF5 saving format as other pusht tasks for easy visualisation 
    with h5py.File(plot_save_dir / 'trajectories.hdf5', 'w') as f:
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
            for key, value in action_dict_list[i].items():
                if key not in name_mapping.keys():
                    continue
                if type(value) == dict:
                    save_dict_of_arrays_to_hdf5(value, episode_group,
                                                name_mapping[key])
                elif type(value) == np.ndarray:
                    episode_group.create_dataset(name_mapping[key], data=value)
                else:
                    raise ValueError('Unknown data type')

            # Save rewards
            for key, value in reward_dict_list[i].items():
                if type(value) == np.ndarray:
                    episode_group.create_dataset(key, data=value)
                else:
                    raise ValueError('Unknown data type')
            # Save log info
            for key, value in log_info_dict_list[i].items():
                if type(value) == np.ndarray or type(value) == list:
                    episode_group.create_dataset(key, data=value)
                elif type(value) == dict:
                    save_dict_of_arrays_to_hdf5(value, episode_group, key)
                else:
                    raise ValueError('Unknown data type')
            # Save dones
            episode_group.create_dataset('done', data=episode_done_list[i])


    # Save data to HDF5 to use common visualisation functions with demonstration
    # visualisation
    if debug and use_multi_step(model.config):
        # Make sub-folder for debug episode data
        debug_save_dir = plot_save_dir / 'debug_episode_data'
        debug_save_dir.mkdir(parents=True, exist_ok=True)
        for i in range(len(obs_dict_list)):
            log_info_dict = log_info_dict_list[i]
            action_dict = action_dict_list[i]
            obs_dict = obs_dict_list[i]

            relevant_debug_info_dict = {}
            relevant_debug_info_keys = ['commanded_qpos']
            for k in relevant_debug_info_keys:
                relevant_debug_info_dict[k] = log_info_dict[k]
            relevant_debug_action_keys = ['multi_step_policy_action_debug']
            for k in relevant_debug_action_keys:
                relevant_debug_info_dict[k] = action_dict[k]

            debug_save_path = debug_save_dir / f'episode_{i}.hdf5'
            save_debug_one_episode_to_hdf5(
                debug_save_path,
                obs_dict['debug_obs'],
                action_dict['multi_step_action_debug'],
                extra_debug_info=relevant_debug_info_dict,
            )
            logging.info(
                f'Saved one debug episode data to {debug_save_path}'
            )

            # Print some debug info
            logging.info(
                f'Outer time per step log (mean ± std): '
                f'{log_info_dict["outer_time_per_step_log"].mean():.4f} ± '
                f'{log_info_dict["outer_time_per_step_log"].std():.4f} sec'
            )
            logging.info(
                f'Inner time per step log (mean ± std): '
                f'{log_info_dict["inner_time_per_step_log"].mean():.4f} ± '
                f'{log_info_dict["inner_time_per_step_log"].std():.4f} sec'
            )

            # Save to a txt file
            with open(plot_save_dir / 'time_per_step_log.txt', 'w') as f:
                # First log averages
                f.write(
                    f'Outer time per step log (mean ± std): \n'
                    f'{log_info_dict["outer_time_per_step_log"].mean():.4f} ± '
                    f'{log_info_dict["outer_time_per_step_log"].std():.4f} sec \n'
                )
                f.write(
                    f'Inner time per step log (mean ± std): \n'
                    f'{log_info_dict["inner_time_per_step_log"].mean():.4f} ±'
                    f'{log_info_dict["inner_time_per_step_log"].std():.4f} sec \n'
                )
                f.write('\n\n')
                f.write('Outer time per step log (sec):\n')
                for t in log_info_dict['outer_time_per_step_log']:
                    f.write(f'{t:.6f}\n')
                f.write('\nInner time per step log (sec):\n')
                for t in log_info_dict['inner_time_per_step_log']:
                    f.write(f'{t:.6f}\n')
                
                # Write individual component times if debug
                f.write('\n\n')
                f.write('Detailed time logs per step (sec):\n')
                f.write('obs_parse_time_log:\n')
                for t in log_info_dict['obs_parse_time_log']:
                    f.write(f'{t:.6f}\n')
                f.write('obs_to_torch_tensor_time_log:\n')
                for t in log_info_dict['obs_to_torch_tensor_time_log']:
                    f.write(f'{t:.6f}\n')
                f.write('policy_inference_time_log:\n')
                for t in log_info_dict['policy_inference_time_log']:
                    f.write(f'{t:.6f}\n')
                f.write('action_to_numpy_time_log:\n')
                for t in log_info_dict['action_to_numpy_time_log']:
                    f.write(f'{t:.6f}\n')
                f.write('action_parse_time_log:\n')
                for t in log_info_dict['action_parse_time_log']:
                    f.write(f'{t:.6f}\n')
                f.write('step_env_time_log:\n')
                for t in log_info_dict['step_env_time_log']:
                    f.write(f'{t:.6f}\n')
            
            # Save as csv as well
            csv_save_path = plot_save_dir / 'time_per_step_log.csv'
            with open(csv_save_path, 'w') as f:
                f.write(
                    'outer_time_per_step,inner_time_per_step,'
                    'obs_parse_time,obs_to_torch_tensor_time,'
                    'policy_inference_time,action_to_numpy_time,'
                    'action_parse_time,step_env_time\n'
                )
                for i in range(len(log_info_dict['outer_time_per_step_log'])):
                    f.write(
                        f'{log_info_dict["outer_time_per_step_log"][i]:.6f},'
                        f'{log_info_dict["inner_time_per_step_log"][i]:.6f},'
                        f'{log_info_dict["obs_parse_time_log"][i]:.6f},'
                        f'{log_info_dict["obs_to_torch_tensor_time_log"][i]:.6f},'
                        f'{log_info_dict["policy_inference_time_log"][i]:.6f},'
                        f'{log_info_dict["action_to_numpy_time_log"][i]:.6f},'
                        f'{log_info_dict["action_parse_time_log"][i]:.6f},'
                        f'{log_info_dict["step_env_time_log"][i]:.6f}\n'
                    )
    
    if debug:
        # Save debug variable collector from parser
        debug_var_collector = parser.get_debug_var_collector()
        if debug_var_collector is not None:
            # Get the group names
            groups = set()
            for key in debug_var_collector.keys():
                group, _ = key.split('/', 1)
                groups.add(group)
            # Save to txt file, separated by groups
            with open(plot_save_dir / 'debug_var_collector.txt', 'w') as f:
                for group in groups:
                    f.write('#'*80 + '\n')
                    f.write(f'Group: {group}\n')
                    for key, value in debug_var_collector.items():
                        if key.startswith(group + '/'):
                            f.write(f'  {key}: \n')
                            # Value can be a large array, add shape and dtype
                            f.write(
                                f'    shape: {value.shape}, dtype: {value.dtype}\n'
                        )
                        # Add values, but print nicely
                        if isinstance(value, np.ndarray):
                            value_str = np.array2string(
                                value, max_line_width=np.inf
                            )
                            f.write(f'    values: {value_str}\n')
                        else:
                            f.write(f'    values: {value}\n')

                    f.write('\n')
    return None

def capture_n_episodes(
    model: BaseModelForEvaluation,
    parser: PushTRealParser,
    pose_estimation_config: dict,
    n_episodes: int = 1,
    episode_initial_states: dict | None = None,
) -> tuple[dict[str, npt.NDArray[np.float64]], 
           dict[str, npt.NDArray[np.float64]], 
           dict[str, npt.NDArray[np.float64]], 
           bool, int]:
    
    if USE_TEST_INITIAL_STATES:
        assert episode_initial_states is not None, (
            'episode_initial_states must be provided if using test initial '
            'states.'
        )

    node = create_interbotix_global_node('aloha')

    env = make_real_env(
        node=node,
        pose_estimation_config=pose_estimation_config,
        setup_robots=False,
        torque_base=False,
        debug=DEBUG,
    )

    if USE_TEST_INITIAL_STATES:
        visualiser = SingleArmRealEnvWithPoseEstimVisualiser(env)

    robot_startup(node)

    # Determine actual max steps to account for multi-step wrapper
    max_steps = MAX_STEPS
    actual_max_steps = copy(max_steps)

    # Determine actual dt to account for multi-step wrapper
    inner_dt = copy(DT)
    outer_dt = copy(DT)

    if use_multi_step(model.config):
        env = MultiStepWrapper(
            env,
            inner_dt,
            n_obs_steps=model.config.model_cfg.n_obs_steps,
            n_action_steps=model.config.model_cfg.n_action_steps,
            max_episode_steps=max_steps,
            reward_agg_method='last',
            debug=DEBUG,
        )
        actual_max_steps = (
            max_steps // model.config.model_cfg.n_action_steps) + 1
        multi_step = True
        # Also set the parser to trajectory parsing
        parser.set_parse_trajectory_data(True)

        # If multi-step, the outer dt is inner dt multiplied by n_action_steps
        outer_dt = inner_dt * model.config.model_cfg.n_action_steps
    else:
        multi_step = False

    # Run the environment for n episodes

    # Warm up policy inference
    # This is to ensure that the first inference step doesn't take a 4-5x 
    # multiple longer
    logger.info("START: Warming up CUDA")
    warm_up_ts = env.reset()
    obs = warm_up_ts.observation['obs_concat']
    pi_adj_obs = parser.get_policy_adjusted_obs(obs, anchor_idx=-1)
    pi_adj_obs = torch.from_numpy(pi_adj_obs).to(model.device).to(torch.float32)
    pi_adj_obs = pi_adj_obs.unsqueeze(0)
    for _ in range(10):
        _ = model.evaluate(pi_adj_obs)
    logger.info("DONE: Warming up CUDA")

    # Capture data in lists
    obs_list = []
    action_list = []
    reward_list = []
    episode_done_list = []
    count_list = []
    log_info_list = []

    for episode_idx in range(n_episodes):
        # Reset the environment
        env.reset()
        # Give the user time to position the object
        
        if USE_TEST_INITIAL_STATES:
            # Get the current initial state
            id_initial_states = episode_initial_states['id']
            ood_initial_states = episode_initial_states['ood']
            if episode_idx < N_ID_TEST_EPISODES:
                current_initial_state = id_initial_states[episode_idx]
            else:
                ood_idx = episode_idx - N_ID_TEST_EPISODES
                current_initial_state = ood_initial_states[ood_idx]
            # Run visualiser to position object
            logger.info(
                'Please position the object for the test initial state and '
                'press q with visualiser highlited to close it and Enter in '
                'the terminal to continue with robot execution'
            )
            initial_object_pose = {}
            initial_object_pose['0'] = current_initial_state
            visualiser.run_initial_object_positioning_visualisation(
                initial_object_pose)
            input('Press Enter now')
        elif n_episodes > 1:
            input(
                f'Please position the object for episode {episode_idx} '
                f'and press Enter to continue...'
            )
            
        (
            obs_dict, action_dict, reward_dict, episode_done, count, log_info_dict
        ) = run_real_pusht_env(
            env=env,
            time_step_duration=outer_dt,
            parser=parser,
            model=model,
            max_steps=actual_max_steps,
            multi_step=multi_step,
            debug=DEBUG,
        )

        obs_list.append(obs_dict)
        action_list.append(action_dict)
        reward_list.append(reward_dict)
        episode_done_list.append(episode_done)
        count_list.append(count)
        log_info_list.append(log_info_dict)

    # Open follower grippers
    env.follower_bot.core.robot_set_operating_modes('single', 'gripper', 'position')
    move_grippers(
        [env.follower_bot],
        [FOLLOWER_GRIPPER_JOINT_OPEN],
        moving_time=0.5
    )

    robot_shutdown(node)

    return (
        obs_list, action_list, reward_list, episode_done_list, count_list, 
        log_info_list
    )

def run_real_pusht_env(
        env: Any, # RealPushTEnv
        time_step_duration: float,
        parser: PushTRealParser,
        model: BaseModelForEvaluation,
        max_steps: int,
        multi_step: bool = True,
        debug: bool = False,
    ) -> tuple[dict[str, npt.NDArray[np.float64]], 
               dict[str, npt.NDArray[np.float64]], 
               dict[str, npt.NDArray[np.float64]], 
               bool, int]:
    count = 0
    episode_done = False
    ts_container = []
    obs_container = []
    action_container = []
    rewards_container = []
    multi_step_ts_container = []
    multi_step_obs_container = []
    multi_step_action_container = []
    multi_step_rewards_container = []

    # Log timestep
    outer_time_per_step_log = []
    inner_time_per_step_log = []
    if debug:
        obs_parse_time_log = []
        obs_to_torch_tensor_time_log = []
        policy_inference_time_log = []
        action_to_numpy_time_log = []
        action_parse_time_log = []
        step_env_time_log = []
        debug_policy_action_container = []
        if multi_step:
            multi_step_policy_action_container_debug = []

    # Reset the environment
    ts = env.reset()

    while count < max_steps and not episode_done:
        # Rate limiting
        start_time = time.time()

        # Get the observation
        obs = ts.observation['obs_concat']

        pi_adj_obs = parser.get_policy_adjusted_obs(obs, anchor_idx=-1)
        if debug:
            obs_parse_time_log.append(time.time() - start_time)

        # Convert to torch tensor
        pi_adj_obs = torch.from_numpy(
            pi_adj_obs).to(model.device).to(torch.float32)
        if debug:
            obs_to_torch_tensor_time_log.append(time.time() - start_time)
        
        # Add batch dimension
        pi_adj_obs = pi_adj_obs.unsqueeze(0)

        # Get the action from the policy
        action = model.evaluate(pi_adj_obs)
        if debug:
            policy_inference_time_log.append(time.time() - start_time)

        # Remove batch dimension
        action = action.squeeze(0)

        # Convert to numpy array
        action = action.detach().cpu().numpy()
        if debug:
            action_to_numpy_time_log.append(time.time() - start_time)

        # Convert from policy format to environment format
        env_action = parser.transform_action_policy_env(
            action, obs, anchor_idx=-1)
        if debug:
            action_parse_time_log.append(time.time() - start_time)

        # Step the environment
        next_ts = env.step(env_action)
        if debug:
            step_env_time_log.append(time.time() - start_time)

        # Save the data
        if multi_step:
            multi_step_ts_container.append(ts)
            multi_step_action_container.append(env_action)
            multi_step_obs_container.append(obs)
            multi_step_rewards_container.append(ts.reward)
            ts_container.append(ts[-1])
            action_container.append(env_action[-1])
            obs_container.append(obs[-1])
            rewards_container.append(ts.reward)
            if debug:
                multi_step_policy_action_container_debug.append(action)
                debug_policy_action_container.append(action[-1])
        else:
            ts_container.append(ts)
            action_container.append(env_action)
            obs_container.append(obs)
            rewards_container.append(ts.reward)
            if debug:
                debug_policy_action_container.append(action)

        # Update the time-step
        ts = next_ts

        count += 1

        if ts.last():
            episode_done = True

        # Rate limiting
        end_time = time.time()
        delta = end_time - start_time
        if delta < time_step_duration:
            required_sleep = time_step_duration - delta
            time.sleep(required_sleep)
        actual_end_time = time.time()
        outer_time_per_step_log.append(actual_end_time - start_time)

    # Take as list for debug
    if debug:
        env_action_container_debug = copy(action_container)
        
    # Make lists into numpy arrays
    obs_container = np.stack(obs_container)
    action_container = np.stack(action_container)
    rewards_container = np.stack(rewards_container)

    if multi_step:
        multi_step_obs_container = np.vstack(multi_step_obs_container)
        multi_step_action_container = np.vstack(multi_step_action_container)
        multi_step_rewards_container = np.vstack(multi_step_rewards_container)
        multi_step_policy_action_container_debug = np.vstack(
            multi_step_policy_action_container_debug)
        # Take as list for debug
        if debug:
            split_n = multi_step_action_container.shape[0]
            multi_step_action_container_debug = np.vsplit(
                multi_step_action_container, split_n
            )
            multi_step_policy_action_container_debug = np.vsplit(
                multi_step_policy_action_container_debug, split_n
            )
            multi_step_policy_action_container_debug_temp = []
            for mspa in multi_step_policy_action_container_debug:
                multi_step_policy_action_container_debug_temp.append(mspa.squeeze())

            multi_step_policy_action_container_debug = multi_step_policy_action_container_debug_temp


        
        # Log inner time per step from multi-step wrapper
        inner_time_per_step_log = env._actual_timestep_duration_log

    # Parse the obs data
    obs_parsed = parser.get_parsed_obs(obs_container)
    action_parsed = parser.get_parsed_action(action_container)
    if multi_step:   
        ms_obs_parsed = parser.get_parsed_obs(multi_step_obs_container)
        ms_action_parsed = parser.get_parsed_action(multi_step_action_container)

    obs_dict = {
        'obs': obs_container,
        'parsed_obs': obs_parsed,
    }
    action_dict = {
        'action': action_container,
        'parsed_action': action_parsed,
        'action_debug': env_action_container_debug,
        'policy_action_debug': debug_policy_action_container,
    }
    reward_dict = {
        'reward': rewards_container,
    }
    log_info_dict = {
        'outer_time_per_step_log': np.array(outer_time_per_step_log),
    }
    if debug:
        log_info_dict['obs_parse_time_log'] = np.array(obs_parse_time_log)
        log_info_dict['obs_to_torch_tensor_time_log'] = np.array(
            obs_to_torch_tensor_time_log)
        log_info_dict['policy_inference_time_log'] = np.array(
            policy_inference_time_log)
        log_info_dict['action_to_numpy_time_log'] = np.array(
            action_to_numpy_time_log)
        log_info_dict['action_parse_time_log'] = np.array(
            action_parse_time_log)
        log_info_dict['step_env_time_log'] = np.array(step_env_time_log)
        # Debug info is kept as a list
        debug_env_info = env.get_debug_info()
        for key, value in debug_env_info.items():
            log_info_dict[key] = value

    if multi_step:
        obs_dict['multi_step_obs'] = multi_step_obs_container
        obs_dict['multi_step_parsed_obs'] = ms_obs_parsed
        action_dict['multi_step_action'] = multi_step_action_container
        action_dict['multi_step_parsed_action'] = ms_action_parsed
        action_dict['multi_step_action_debug'] = multi_step_action_container_debug
        reward_dict['multi_step_reward'] = multi_step_rewards_container
        log_info_dict['inner_time_per_step_log'] = np.array(
            inner_time_per_step_log)
        if debug:
            # env._debug_obs is a list containing all the observations of the
            # env during multi-step execution
            obs_dict['debug_obs'] = env.debug_obs
            action_dict['multi_step_policy_action_debug'] = multi_step_policy_action_container_debug
    
    return (obs_dict, action_dict, reward_dict, episode_done, count, log_info_dict)
    
def save_debug_one_episode_to_hdf5(
        save_path: Path,
        obs_list: list[dict[str, Any]],
        action_list: list[npt.NDArray[np.float64]],
        extra_debug_info: dict = None,
    ) -> None:
    """
    This function saves one debug episode data to HDF5 format. It uses the same
    format as the script which collects demonstration data on the real robot.
    This allows us to use the same visualisation functions for both demo data
    and debug data.

    This is only for debug because the data size is quite large due to images.
    """

    data_dict = {
        '/observations/qpos': [],
        '/observations/qvel': [],
        '/observations/effort': [],
        '/observations/ee_pose': [],
        '/observations/obs_concat': [],
        '/action': [],
        '/observations/obj_poses/obj_0': [],
        '/observations/obj_goal_pos/obj_0': [],
    }
    camera_names = ['cam_left', 'cam_right']
    for cam_name in camera_names:
        data_dict[f'/observations/images/{cam_name}'] = []
    for key in extra_debug_info.keys() if extra_debug_info is not None else []:
        data_dict[f'/debug/{key}'] = []

    max_timesteps = len(obs_list)
    
    while obs_list:
        action = action_list.pop(0)
        obs = obs_list.pop(0)
        data_dict['/observations/qpos'].append(obs['qpos'])
        data_dict['/observations/qvel'].append(obs['qvel'])
        data_dict['/observations/effort'].append(obs['effort'])
        data_dict['/observations/ee_pose'].append(obs['ee_pose'])
        data_dict['/observations/obs_concat'].append(obs['obs_concat'])
        data_dict['/action'].append(action.squeeze())
        data_dict[f'/observations/obj_poses/obj_0'].append(
            obs['obj_poses']['0']
        )
        data_dict[f'/observations/obj_goal_pos/obj_0'].append(
            obs['obj_goal_pos']['0']
        )

        for cam_name in camera_names:
            data_dict[f'/observations/images/{cam_name}'].append(
                obs['images'][cam_name]
            )
        
        for key in extra_debug_info.keys() if extra_debug_info is not None else []:
            data_dict[f'/debug/{key}'].append(
                extra_debug_info[key].pop(0)
            )

    COMPRESS = True

    if COMPRESS:
        # JPEG compression
        t0 = time.time()
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 50]  # tried as low as 20, seems fine
        compressed_len = []
        for cam_name in camera_names:
            image_list = data_dict[f'/observations/images/{cam_name}']
            compressed_list = []
            compressed_len.append([])
            for image in image_list:
                # 0.02 sec # cv2.imdecode(encoded_image, 1)
                result, encoded_image = cv2.imencode('.jpg', image, encode_param)
                compressed_list.append(encoded_image)
                compressed_len[-1].append(len(encoded_image))
            data_dict[f'/observations/images/{cam_name}'] = compressed_list
        print(f'compression: {time.time() - t0:.2f}s')

        # pad so it has same length
        t0 = time.time()
        compressed_len = np.array(compressed_len)
        padded_size = compressed_len.max()
        for cam_name in camera_names:
            compressed_image_list = data_dict[f'/observations/images/{cam_name}']
            padded_compressed_image_list = []
            for compressed_image in compressed_image_list:
                padded_compressed_image = np.zeros(padded_size, dtype='uint8')
                image_len = len(compressed_image)
                padded_compressed_image[:image_len] = compressed_image
                padded_compressed_image_list.append(padded_compressed_image)
            data_dict[f'/observations/images/{cam_name}'] = padded_compressed_image_list
        print(f'padding: {time.time() - t0:.2f}s')

    # HDF5
    t0 = time.time()
    dataset_path = str(save_path)
    with h5py.File(dataset_path, 'w', rdcc_nbytes=1024**2*2) as root:
        root.attrs['sim'] = False
        root.attrs['compress'] = COMPRESS
        obs = root.create_group('observations')
        image = obs.create_group('images')
        for cam_name in camera_names:
            if COMPRESS:
                _ = image.create_dataset(cam_name, (max_timesteps, padded_size), dtype='uint8',
                                         chunks=(1, padded_size), )
            else:
                _ = image.create_dataset(cam_name, (max_timesteps, 480, 640, 3), dtype='uint8',
                                         chunks=(1, 480, 640, 3), )
        _ = obs.create_dataset('qpos', (max_timesteps, 7))
        _ = obs.create_dataset('qvel', (max_timesteps, 7))
        _ = obs.create_dataset('effort', (max_timesteps, 7))
        _ = obs.create_dataset('ee_pose', (max_timesteps, 7))
        _ = obs.create_dataset('obs_concat', (max_timesteps, 28))
        _ = root.create_dataset('action_js', (max_timesteps, 7))
        _ = root.create_dataset('action', (max_timesteps, 8))
        pose_group = obs.create_group('obj_poses')
        goal_pos_group = obs.create_group('obj_goal_pos')
        _ = pose_group.create_dataset(f'obj_0', (max_timesteps, 7))
        _ = goal_pos_group.create_dataset(f'obj_0', (max_timesteps, 3))

        for key, array in extra_debug_info.items() if extra_debug_info is not None else []:
            array_len = len(data_dict[f'/debug/{key}'][0])
            _ = root.create_dataset(f'debug/{key}', (max_timesteps, array_len))

        for name, array in data_dict.items():
            root[name][...] = array

        if COMPRESS:
            _ = root.create_dataset('compress_len', (len(camera_names), max_timesteps))
            root['/compress_len'][...] = compressed_len

    print(f'Saving: {time.time() - t0:.1f} secs')

    return None

def compute_stats_handler(
        config: Configuration,
        main_dir: Path,
        save_dir: Path | None = None) -> None:
    """
    Compute statistics from the evaluation results saved in main_dir and save
    plots in save_dir (or main_dir if save_dir is None).

    Parameters
    ----------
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
    dones = []
    in_dist_labels = []
    # Backup incase in_dist_interval is not available
    try:
        in_dist_interval = config.train_dataset_cfg.in_dist_interval
    except:
        in_dist_interval = None
        in_dist_labels = None
    with h5py.File(main_dir / 'trajectories.hdf5', 'r') as f:
        for episode in f:
            dones.append(f[episode]['done'][()])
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
            # Calculate in or out of distribution label
            if in_dist_interval is not None:
                x_in_dist = (
                    in_dist_interval[0][0] <= c_initial_obj_pos[0] <= 
                    in_dist_interval[0][1]
                )
                y_in_dist = (
                    in_dist_interval[1][0] <= c_initial_obj_pos[1] <= 
                    in_dist_interval[1][1]
                )
                in_dist = x_in_dist and y_in_dist
                in_dist_labels.append(in_dist)
            
    final_distance_to_target = np.array(final_distance_to_target)
    initial_obj_pos_distance_to_target = np.array(
        initial_obj_pos_distance_to_target)
    initial_obj_pos = np.array(initial_obj_pos)

    goal_pos = np.array(goal_pos)
    # Check that the goal position is the same for all episodes
    assert np.all(goal_pos == goal_pos[0]), 'Goal position is not the same ' \
        'for all episodes.'

    if save_dir is not None:
        plot_save_dir = save_dir
    else:
        plot_save_dir = main_dir

    # Split the data into in-distribution and out-of-distribution
    if in_dist_labels is not None:
        in_dist_labels = np.array(in_dist_labels)
        dones = np.array(dones)
        in_dist_final_distances = final_distance_to_target[in_dist_labels]
        out_dist_final_distances = final_distance_to_target[~in_dist_labels]
        in_dist_initial_distances = initial_obj_pos_distance_to_target[in_dist_labels]
        out_dist_initial_distances = initial_obj_pos_distance_to_target[~in_dist_labels]
        in_dist_dones = dones[in_dist_labels]
        out_dist_dones = dones[~in_dist_labels]
    
        # Compute statistics
        mean_in_dist_final_distance = np.mean(in_dist_final_distances)
        mean_out_dist_final_distance = np.mean(out_dist_final_distances)

        mean_in_dist_done_rate = np.mean(in_dist_dones)
        mean_out_dist_done_rate = np.mean(out_dist_dones)

    # Save statistics to a text file
    with open(plot_save_dir / 'final_distance_statistics.txt', 'w') as f:
        f.write('Final Distance to Target Statistics\n')
        f.write('----------------------------------\n')
        if in_dist_labels is not None:
            f.write(f'In-Distribution Mean Final Distance: '
                    f'{mean_in_dist_final_distance:.4f} m\n')
            f.write(f'Out-of-Distribution Mean Final Distance: '
                    f'{mean_out_dist_final_distance:.4f} m\n')
            f.write(f'In-Distribution Done Rate: '
                    f'{mean_in_dist_done_rate*100:.2f} %\n')
            f.write(f'Out-of-Distribution Done Rate: '
                    f'{mean_out_dist_done_rate*100:.2f} %\n')
        else:
            f.write('In-Distribution and Out-of-Distribution labels not '
                    'available.\n')
    
    # Make basic bar plot with initial vs final distance for both and add
    # success rate as information in plot
    if in_dist_labels is not None:
        labels = ['In-Distribution', 'Out-of-Distribution']
        initial_means = [
            np.mean(in_dist_initial_distances),
            np.mean(out_dist_initial_distances)
        ]
        final_means = [
            np.mean(in_dist_final_distances),
            np.mean(out_dist_final_distances)
        ]

        x = np.arange(len(labels))  # the label locations
        width = 0.35  # the width of the bars
        fig, ax = plt.subplots()
        rects1 = ax.bar(x - width/2, initial_means, width, label='Initial Distance')
        rects2 = ax.bar(x + width/2, final_means, width, label='Final Distance')

        # Add success rate as text box above corresponding bars
        max_bar_height = 0
        for i in range(len(labels)):
            if i == 0:
                success_rate = mean_in_dist_done_rate * 100
            else:
                success_rate = mean_out_dist_done_rate * 100
            bar_height = max(initial_means[i], final_means[i])
            max_bar_height = max(max_bar_height, bar_height)
            ax.text(
            x[i], bar_height + 0.01,
            f'Success Rate: {success_rate:.2f} %',
            ha='center', va='bottom', fontsize=10
            )
        # Add some text for labels, title and custom x-axis tick labels, etc.
        ax.set_ylabel('Distance to Target (m)')
        ax.set_title('Initial and Final Distance to Target by Distribution')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        # Adjust y-axis limit to prevent text overlap with title
        ax.set_ylim(top=max_bar_height * 1.15)

        fig.tight_layout()
        plt.savefig(plot_save_dir / 'initial_final_distance_comparison.png')
        plt.close(fig)

    return None