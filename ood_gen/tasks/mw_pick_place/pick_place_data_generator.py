import logging
import pickle
from typing import List, Tuple
from dataclasses import asdict

import numpy as np
import numpy.typing as npt
import h5py
import cv2
import matplotlib.pyplot as plt
from gymnasium.spaces import Box

from metaworld.policies.sawyer_pick_place_v2_policy \
    import SawyerPickPlaceV2Policy
from metaworld.types import Task

from .dataset_configuration_cleanser import PickPlaceDatasetConfigurationClenser
from .pick_place_env import SawyerPickPlaceEnvV2Modified
from .data_generator_config import (
    PickPlaceDatasetGeneratorConfiguration)

from ...utils.utils import get_project_root, get_time_stamp_str, DataclassType

logger = logging.getLogger(__name__)

class PickPlaceGenerator:
    """
    Base class for pick and place data generator.
    """
    def __init__(
            self, 
            config: PickPlaceDatasetGeneratorConfiguration) -> None:
        """
        Parameters
        ----------
        config : dataclass
            Configuration for the data generator.
        """
        
        # Clean and save config
        self.config = self._check_config(config)

        # Environment and policy
        self.env = SawyerPickPlaceEnvV2Modified(
            camera_name=self.config.camera_name,
            render_mode=self.config.render_mode)
        self.policy = SawyerPickPlaceV2Policy()

        self.rng = np.random.default_rng(self.config.seed)

        # Saving location setup
        self.project_root = get_project_root()
        if self.config.custom_dataset_id is not None:
            self.dataset_id = self.config.custom_dataset_id
        else:
            self.dataset_id = get_time_stamp_str()

        self.rng = np.random.default_rng(self.config.seed)
    
    def generate_and_save_data(self) -> None:
        """
        Generate and save pick and place data.
        """
        # Saving location setup
        folder_name = 'mw_pick_place'

        ############################
        # Training and validation data
        ############################        
        if self.config.generate_test_trajectories:
            assert self.config.n_validation_episodes_no_trajectories == 0, \
                'When test trajectories are generated, ' \
                'n_validation_episodes_no_trajectories should be 0.'
        
        in_dist_interval = np.array(self.config.in_dist_interval)
            
        train_init_states = self._generate_initial_state(
            n_initial_states=(self.config.n_training_episodes +
                              self.config.n_validation_episodes),
            fixed_goal=self.config.fixed_goal,
            xyz_range_outer=in_dist_interval,
            xyz_range_inner=None,
        )
        all_traj_successful = False

        train_data = []
        current_init_states = train_init_states.copy()
        counter = 0
        while not all_traj_successful:
            # Generate training and validation data based on the initial states
            train_data_curr, failed_idx = self.generate(
                initial_states=current_init_states,
                episode_counter_start=counter)
            # Only successful episodes are returned
            train_data.extend(train_data_curr)
            if len(failed_idx) == 0:
                all_traj_successful = True
            else:
                logger.info(f'{len(failed_idx)} failed episodes. ')
                logger.info(f'Idx of failed episodes: {failed_idx}')
                logger.info('Resampling initial states for failed episodes.')

                # Mask to remove failed episodes
                keep_mask = np.ones(train_init_states.shape[0], dtype=bool)
                keep_mask[failed_idx] = False

                # Mask initial states
                train_init_states = train_init_states[keep_mask]

                # Generate new initial states for failed episodes
                current_init_states = self._generate_initial_state(
                    n_initial_states=len(failed_idx),
                    xyz_range_outer=in_dist_interval,
                    xyz_range_inner=None
                )

                # Append new initial states to the existing ones
                train_init_states = np.concatenate(
                    (train_init_states, current_init_states), axis=0)
                
                # Update counter
                counter += len(train_data_curr)

        demonstration_data_path = (self.project_root / 'data' / folder_name /
                                   f'{self.dataset_id}_demonstration_data.hdf5')
        
        # Save training and validation data
        with h5py.File(demonstration_data_path, 'w') as f:
            for i, episode in enumerate(train_data):
                episode_group = f.create_group(f'episode_{f"{i:03d}"}')
                for key, value in episode.items():
                    episode_group.create_dataset(key, data=value)
        
        initial_states_path = (self.project_root / 'data' / folder_name /
                               f'{self.dataset_id}_initial_states_trainval.csv')
        np.savetxt(initial_states_path, train_init_states, delimiter=',')

        # Validation initial states without trajectories
        if not self.config.generate_test_trajectories:
            val_no_traj_init_states = self._generate_initial_state(
                n_initial_states=self.config.n_validation_episodes_no_trajectories,
                fixed_goal=self.config.fixed_goal,
                xyz_range_outer=in_dist_interval,
                xyz_range_inner=None
            )
            val_no_traj_is_path = (self.project_root / 'data' / folder_name /
                            f'{self.dataset_id}_initial_states_val_no_traj.csv')
            np.savetxt(val_no_traj_is_path, val_no_traj_init_states, 
                       delimiter=',')

        logger.info('Training and validation data saved.')

        ############################
        # Out-of-distribution data
        ############################
        out_dist_interval = np.array(self.config.out_dist_interval)

        out_dist_init_states = self._generate_initial_state(
            n_initial_states=self.config.n_test_episodes,
            fixed_goal=self.config.fixed_goal,
            xyz_range_outer=out_dist_interval,
            xyz_range_inner=in_dist_interval
        )

        if self.config.generate_test_trajectories:
            out_dist_data = self.generate(initial_states=out_dist_init_states)
        else:
            out_dist_data = None

        ood_data_path = (self.project_root / 'data' / folder_name /
                            f'{self.dataset_id}_ood_data.hdf5')

        # Save ood_data
        if out_dist_data is not None:
            with h5py.File(ood_data_path, 'w') as f:
                for i, episode in enumerate(train_data):
                    episode_group = f.create_group(f'episode_{f"{i:03d}"}')
                    for key, value in episode.items():
                        episode_group.create_dataset(key, data=value)
        
        ood_initial_states_path = (self.project_root / 'data' / folder_name /
                                    f'{self.dataset_id}_initial_states_ood.csv')
        np.savetxt(ood_initial_states_path, out_dist_init_states, delimiter=',')

        logger.info('Out-of-distribution data saved.')

        # Save config with which the data was generated
        config_save_path_root = (get_project_root() / 'data' / folder_name)

        self._save_config(self.config, config_save_path_root, self.dataset_id)

        ############################
        # Plot data distribution
        ############################

        # Initial states obj
        fig, ax = plt.subplots()
        train_only_is = train_init_states[:self.config.n_training_episodes]
        val_only_is = train_init_states[self.config.n_training_episodes:]
        ax.scatter(train_only_is[:, 0], train_only_is[:, 1], c='b', 
                   label='Train')
        ax.scatter(val_only_is[:, 0], val_only_is[:, 1], c='r', 
                   label='Validation')
        ax.scatter(out_dist_init_states[:, 0], out_dist_init_states[:, 1], 
                   c='g', label='OOD')
        if not self.config.generate_test_trajectories:
            ax.scatter(val_no_traj_init_states[:, 0], 
                       val_no_traj_init_states[:, 1], c='y', 
                       label='Validation no traj')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.legend()
        ax.set_title('Initial states object')
        plt.savefig(self.project_root / 'data' / folder_name / 
                    f'{self.dataset_id}_visualisation' /
                    'initial_states_obj.png')
        
        # Initial states goal
        fig, ax = plt.subplots()
        ax.scatter(train_only_is[:, 3], train_only_is[:, 4], c='b', 
                   label='Train')
        ax.scatter(val_only_is[:, 3], val_only_is[:, 4], c='r',
                     label='Validation')
        ax.scatter(out_dist_init_states[:, 3], out_dist_init_states[:, 4],
                        c='g', label='OOD')
        if not self.config.generate_test_trajectories:
            ax.scatter(val_no_traj_init_states[:, 3], 
                       val_no_traj_init_states[:, 4], c='y', 
                       label='Validation no traj')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.legend()
        ax.set_title('Initial states goal')
        plt.savefig(self.project_root / 'data' / folder_name / 
                    f'{self.dataset_id}_visualisation' /
                    'initial_states_goal.png')
        
        # Trajectories

        return None 
    
    def generate(
            self,
            initial_states: np.ndarray,
            episode_counter_start: int) -> Tuple[List, List]:
        replay_buffer = []
        episode_counter = episode_counter_start
        initial_state_selection_counter = 0
        max_episodes = initial_states.shape[0]
        success_mem = list()

        # Video path
        video_path_folder = (self.project_root / 'data' / 'mw_pick_place' / 
                      f'{self.dataset_id}_visualisation')
        
        if not video_path_folder.exists():
            video_path_folder.mkdir()

        for _ in range(max_episodes):
            sub_count = 0
            episode_done = False
            episode = list()

            # Video writer
            video_writer = cv2.VideoWriter(
                video_path_folder / f'episode_{episode_counter}.avi',
                cv2.VideoWriter_fourcc('M','J','P','G'),
                30,
                (480, 480)
                )

            # Setup initial state data
            is_data = {
                'env_cls': type(self.env),
                'partially_observable': False,
                # First three entries are the object position
                # Next three entries are the target position
                'rand_vec': initial_states[initial_state_selection_counter],
            }
            pkl = pickle.dumps(is_data)
            task = Task(env_name='sawyer_pick_place_v2', data=pkl)

            self.env.set_task(task)
            obs, _ = self.env.reset()

            while sub_count < 500 and not episode_done:
                action = self.policy.get_action(obs)
                next_obs, _, _, _, info = self.env.step(action)

                img = self.env.render()
                video_writer.write(img)

                ep_step_data = {
                    'obs': obs,
                    'action': action,
                    'success': int(info["success"]),
                    'img': img}
                episode.append(ep_step_data)

                if int(info["success"]) == 1:
                    episode_done = True
                obs = next_obs
                sub_count += 1
            
            success_mem.append(int(episode_done))

            logger.info(info)
            if int(info["success"]) == 0:
                logger.error('Episode failed.')
            logger.info(f'Episode length: {sub_count}')
            logger.info(f'Episode {episode_counter} done.')
            logger.info('#' * 50)

            # If episode is unsuccessful, it will be overwritten due to the
            # episode counter not being incremented
            cv2.destroyAllWindows
            video_writer.release()

            data_dict = dict()
            for key in episode[0].keys():
                data_dict[key] = np.stack(
                    [step_data[key] for step_data in episode])

            # ONLY append successful episodes
            if int(info["success"]) == 1:
                replay_buffer.append(data_dict)
                # Episode counter only increases for successful episodes
                episode_counter += 1

            # Always increment the initial state selection counter
            initial_state_selection_counter += 1
        
        failed_episodes_idx = [i for i, x in enumerate(success_mem) if x == 0]
        
        return replay_buffer, failed_episodes_idx
    
    def _generate_initial_state(
            self,
            n_initial_states: int,
            fixed_goal: npt.NDArray[np.float64]| None,
            xyz_range_outer: npt.NDArray[np.float64],
            xyz_range_inner: npt.NDArray[np.float64] | None = None
        ) -> npt.NDArray[np.float64]:
        """
        Generate initial states for the pick and place task.

        Parameters
        ----------
        n_initial_states : int
            Number of initial states to generate.
        xyz_range_outer : np.ndarray
            Parameters to define a rectangular region in 3D space. The region
            is defined by the min and max values for each axis.
        xyz_range_inner : np.ndarray | None
            Parameters to define a rectangular region in 3D space. The region
            is defined by the min and max values for each axis. This region is
            inside the outer region. It is used to exclude samples from the 
            defined inner region. If None then no inner region is defined and 
            all samples are taken from the outer region.

        Returns
        -------
        np.ndarray
            Initial states for the pick and place task.
        """
        obj_idx = self.config.object_idx_slice
        # Need to sample a different seed for each Box object, otherwise the
        # same seed is used for all Box objects and the samples are the same.
        outer_reg_obj_seed = int(self.config.seed + self.rng.integers(1000))
        outer_region_obj = Box(
            low=xyz_range_outer[obj_idx, 0],
            high=xyz_range_outer[obj_idx, 1],
            dtype=np.float64,
            seed=outer_reg_obj_seed,
        )

        goal_idx = self.config.goal_idx_slice
        outer_reg_goal_seed = int(self.config.seed + self.rng.integers(1000))
        outer_region_goal = Box(
            low=xyz_range_outer[goal_idx, 0],
            high=xyz_range_outer[goal_idx, 1],
            dtype=np.float64,
            seed=outer_reg_goal_seed,
        )

        if xyz_range_inner is not None:
            inner_reg_obj_seed = int(self.config.seed + self.rng.integers(1000))
            inner_region_obj = Box(
                low=xyz_range_inner[obj_idx, 0],
                high=xyz_range_inner[obj_idx, 1],
                dtype=np.float64,
                seed=inner_reg_obj_seed,
            )
            logger.info('Sampling initial state with inner region defined.')

            inner_reg_goal_seed = int(self.config.seed + self.rng.integers(1000))
            inner_region_goal = Box(
                low=xyz_range_inner[goal_idx, 0],
                high=xyz_range_inner[goal_idx, 1],
                dtype=np.float64,
                seed=inner_reg_goal_seed,
            )
        else:
            logger.info('Sampling initial state without inner region defined.')
        
        initial_states = []
        goal_finding_count_mem = []
        count = 0

        while len(initial_states) < n_initial_states:
            test_obj_initial_state = outer_region_obj.sample()
            # Resample initial object position if it is in the inner region
            if xyz_range_inner is not None:
                if inner_region_obj.contains(test_obj_initial_state):
                    continue

            if fixed_goal is None:
                good_goal_found = False
                goal_finding_count = 0
                
                while not good_goal_found:
                    goal_finding_count += 1
                    test_goal_initial_state = outer_region_goal.sample()
                    # Resample goal position if it is in the inner region
                    if xyz_range_inner is not None:
                        if inner_region_goal.contains(test_goal_initial_state):
                            continue
                    # Resample goal position if it is too close to the object
                    if np.linalg.norm(test_obj_initial_state - 
                                    test_goal_initial_state) < 0.15:
                        continue
                
                    good_goal_found = True
                    goal_finding_count_mem.append(goal_finding_count)
            else:
                test_goal_initial_state = fixed_goal
            
            test_obj_initial_state = np.concatenate(
                (test_obj_initial_state, test_goal_initial_state))

            initial_states.append(test_obj_initial_state)
            if count % 100 == 0:
                logger.info(f'Initial state {count} generated.')
            elif count % 20 == 0:
                logger.debug(f'Initial state {count} generated.')
            count += 1
        
        initial_states = np.array(initial_states)
               
        return initial_states
    
    def _save_config(
            self, 
            config: DataclassType, 
            save_path_root: str,
            time_stamp: str) -> None:
        dict_config = asdict(config)

        # Save config as text file
        save_path = save_path_root / (time_stamp + '_config.txt')
        with open(save_path, 'w') as f:
            print(dict_config, file=f)
        
        # Save config as dict
        save_path = save_path_root / (time_stamp + '_config.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump(dict_config, f)

        return None
    
    def _check_config(
            self,
            config: PickPlaceDatasetGeneratorConfiguration
        ) -> PickPlaceDatasetGeneratorConfiguration:
        """
        Check the configuration of the data generator.

        Some config values must be set to None because they don't impact the
        data generation process. 
        """
        cleanser = PickPlaceDatasetConfigurationClenser()
        return_config = cleanser.clense_generator_config(config)
        
        return return_config