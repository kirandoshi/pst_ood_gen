import logging
import pickle
from typing import List, Tuple
from pathlib import Path
import shutil

import numpy as np
import numpy.typing as npt
import h5py
import cv2
import matplotlib.pyplot as plt
from gymnasium.spaces import Box

from metaworld.policies.policy import Policy
from metaworld.types import Task

from ood_gen.base_dataset_operator import BaseDatasetOperator

from .base_dataset_configuration_cleanser import \
    BaseDatasetConfigurationCleanser
from .env_protocol import ModifiedMWEnv
from .data_generator_configuration_protocol import GeneratorConfiguration

logger = logging.getLogger(__name__)

class BaseMWEnvsGenerator(BaseDatasetOperator):
    """
    Base class for metaworld envs data generators.
    """
    def __init__(
            self, 
            config: GeneratorConfiguration,
            task_name: str) -> None:
        """
        Initialize the data generator. Initialize self.env, self.policy, 
        self.folder_name and self.cleanser in the child class before calling 
        this method.

        Parameters
        ----------
        config : dataclass
            Configuration for the data generator.
        """
        # Environment and policy
        # Need to be set by the child class
        self._env: ModifiedMWEnv
        self._policy: Policy
        self._env_name: str
        self._cleanser: BaseDatasetConfigurationCleanser

        # Ensure that the child class has set the environment, policy, folder
        # name
        assert hasattr(self, '_env'), 'Environment not set by child class.'
        assert hasattr(self, '_policy'), 'Policy not set by child class.'
        assert hasattr(self, '_env_name'), 'Env name not set by child class.'

        # Clean and save config
        super().__init__(config,
                         task_name=task_name)
        
        # Cleanser should be set by the base class init using a child class
        # function override
        assert hasattr(self, '_cleanser'), 'Cleanser not set by child class.'

        self._rng = np.random.default_rng(self._config.seed)

        return None
    
    def _cleanse_config(self) -> None:
        """
        Check the configuration of the data generator.

        Some config values must be set to None because they don't impact the
        data generation process. 
        """
        self._config = self._cleanser.clense_generator_config(self._config)
        return None
    
    def generate_and_save_data(self) -> None:
        """
        Generate and save data base class implementation.
        """
        # Make visualisation folder
        self.visualisation_folder = (self._save_folder
                                     / f'{self._time_stamp}_visualisation')
        # If parent folder exists, create visualisation folder
        if self.visualisation_folder.parent.exists():
            self.visualisation_folder.mkdir()

        ############################
        # Training and validation data
        ############################        
        if self._config.generate_test_trajectories:
            assert self._config.n_validation_episodes_no_trajectories == 0, \
                'When test trajectories are generated, ' \
                'n_validation_episodes_no_trajectories should be 0.'
        
        in_dist_interval = np.array(self._config.in_dist_interval)
        
        train_data, train_init_states = self._generate(
            n_episodes=(self._config.n_training_episodes +
                        self._config.n_validation_episodes),
            xyz_range_outer=in_dist_interval,
            xyz_range_inner=None,
            sub_folder='training_validation')

        demonstration_data_path = (self._save_folder 
            / f'{self._time_stamp}_demonstration_data.hdf5')
        
        # Save training and validation data
        with h5py.File(demonstration_data_path, 'w') as f:
            for i, episode in enumerate(train_data):
                episode_group = f.create_group(f'episode_{f"{i:03d}"}')
                for key, value in episode.items():
                    episode_group.create_dataset(key, data=value)
        
        initial_states_path = (self._save_folder
            / f'{self._time_stamp}_initial_states_trainval.csv')
        np.savetxt(initial_states_path, train_init_states, delimiter=',')

        # Validation initial states without trajectories
        if not self._config.generate_test_trajectories:
            val_no_traj_init_states = self._generate_initial_state(
                n_initial_states=self._config.n_validation_episodes_no_trajectories,
                fixed_goal=self._config.fixed_goal,
                xyz_range_outer=in_dist_interval,
                xyz_range_inner=None
            )
            val_no_traj_is_path = (self._save_folder 
                / f'{self._time_stamp}_initial_states_val_no_traj.csv')
            np.savetxt(val_no_traj_is_path, val_no_traj_init_states, 
                       delimiter=',')

        logger.info('Training and validation data saved.')

        ############################
        # Out-of-distribution data
        ############################
        out_dist_interval = np.array(self._config.out_dist_interval)

        if self._config.generate_test_trajectories:
            out_dist_data, out_dist_init_states = self._generate(
                n_episodes=self._config.n_test_episodes,
                xyz_range_outer=out_dist_interval,
                xyz_range_inner=in_dist_interval,
                sub_folder='out_of_distribution')
        else:
            out_dist_init_states = self._generate_initial_state(
                n_initial_states=self._config.n_test_episodes,
                fixed_goal=self._config.fixed_goal,
                xyz_range_outer=out_dist_interval,
                xyz_range_inner=in_dist_interval,
            )
            out_dist_data = None

        ood_data_path = (self._save_folder
                         / f'{self._time_stamp}_ood_data.hdf5')

        # Save ood_data
        if out_dist_data is not None:
            with h5py.File(ood_data_path, 'w') as f:
                for i, episode in enumerate(train_data):
                    episode_group = f.create_group(f'episode_{f"{i:03d}"}')
                    for key, value in episode.items():
                        episode_group.create_dataset(key, data=value)
        
        ood_initial_states_path = (self._save_folder 
            / f'{self._time_stamp}_initial_states_ood.csv')
        np.savetxt(ood_initial_states_path, out_dist_init_states, delimiter=',')

        logger.info('Out-of-distribution data saved.')

        # Save config with which the data was generated
        self._save_config()

        ############################
        # Plot data distribution
        ############################

        # Initial states obj
        fig, ax = plt.subplots()
        train_only_is = train_init_states[:self._config.n_training_episodes]
        val_only_is = train_init_states[self._config.n_training_episodes:]
        ax.scatter(train_only_is[:, 0], train_only_is[:, 1], c='b', 
                   label='Train')
        ax.scatter(val_only_is[:, 0], val_only_is[:, 1], c='r', 
                   label='Validation')
        ax.scatter(out_dist_init_states[:, 0], out_dist_init_states[:, 1], 
                   c='g', label='OOD')
        if not self._config.generate_test_trajectories:
            ax.scatter(val_no_traj_init_states[:, 0], 
                       val_no_traj_init_states[:, 1], c='y', 
                       label='Validation no traj')
        ax.set_aspect('equal')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        # Put the legend outside the plot
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.6),
                        ncol=3)
        ax.set_title('Initial states object')

        # Set the size of the plot based on the config range of the out
        # dist interval plus some padding
        obj_pos_out_dist = out_dist_interval[self._config.object_idx_slice]
        obj_pos_x_range = obj_pos_out_dist[0, 1] - obj_pos_out_dist[0, 0]
        obj_pos_y_range = obj_pos_out_dist[1, 1] - obj_pos_out_dist[1, 0]
        obj_plot_x_min = obj_pos_out_dist[0, 0] - 0.1 * obj_pos_x_range
        obj_plot_x_max = obj_pos_out_dist[0, 1] + 0.1 * obj_pos_x_range
        obj_plot_y_min = obj_pos_out_dist[1, 0] - 0.1 * obj_pos_y_range
        obj_plot_y_max = obj_pos_out_dist[1, 1] + 0.1 * obj_pos_y_range

        ax.set_xlim(obj_plot_x_min, obj_plot_x_max)
        ax.set_ylim(obj_plot_y_min, obj_plot_y_max)

        # Plot with angles and override above plot
        if self._config.object_angle_idx_slice is not None:
            fig, ax = plt.subplots()

            ax.quiver(train_only_is[:, 0], train_only_is[:, 1], 
                      np.cos(train_only_is[:, 3]), np.sin(train_only_is[:, 3]),
                      color='b', label='Train', scale_units='xy', angles='xy')
            ax.quiver(val_only_is[:, 0], val_only_is[:, 1],
                    np.cos(val_only_is[:, 3]), np.sin(val_only_is[:, 3]),
                    color='r', label='Validation', scale_units='xy', angles='xy')
            ax.quiver(out_dist_init_states[:, 0], out_dist_init_states[:, 1],
                    np.cos(out_dist_init_states[:, 3]), np.sin(out_dist_init_states[:, 3]),
                    color='g', label='OOD', scale_units='xy', angles='xy')
            if not self._config.generate_test_trajectories:
                ax.quiver(val_no_traj_init_states[:, 0], val_no_traj_init_states[:, 1],
                        np.cos(val_no_traj_init_states[:, 3]), np.sin(val_no_traj_init_states[:, 3]),
                        color='y', label='Validation no traj', scale_units='xy', angles='xy')
            ax.set_aspect('equal')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            # Put the legend outside the plot
            ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.6),
                        ncol=3)
            ax.set_title('Initial states object with angle')
            ax.set_xlim(obj_plot_x_min, obj_plot_x_max)
            ax.set_ylim(obj_plot_y_min, obj_plot_y_max) 
            
        plt.savefig(self._save_folder / 
                    f'{self._time_stamp}_visualisation' /
                    'initial_states_obj.png')

        # Plot positions and angles separately
        if self._config.object_angle_idx_slice is not None:
            fig, axs = plt.subplots(2, 1, figsize=(5, 10))
            ax = axs[0]
            ax.scatter(train_only_is[:, 0], train_only_is[:, 1], c='b',
                  label='Train', s=10)
            ax.scatter(val_only_is[:, 0], val_only_is[:, 1], c='r',
                    label='Validation', s=10)
            ax.scatter(out_dist_init_states[:, 0], out_dist_init_states[:, 1],
                    c='g', label='OOD', s=10)
            if not self._config.generate_test_trajectories:
                ax.scatter(val_no_traj_init_states[:, 0], 
                    val_no_traj_init_states[:, 1], c='y', 
                    label='Validation no traj', s=10)
            ax.set_aspect('equal')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            
            # Put the legend outside the plot
            # Put in the middle at the bottom
            ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.75),
                ncol=3)
            ax.set_title('Initial states object')
            ax.set_xlim(obj_plot_x_min, obj_plot_x_max)
            ax.set_ylim(obj_plot_y_min, obj_plot_y_max)

            ax = axs[1]
            # Plot the angles on a circle with multiple radii
            rad_train = 1
            ax.scatter(rad_train * np.cos(train_only_is[:, 3]), 
                   rad_train * np.sin(train_only_is[:, 3]),
                c='b', label='Train', s=10)
            # Also add the circle in the plot with a weak c
            ax.plot(rad_train * np.cos(np.linspace(0, 2 * np.pi, 100)),
                rad_train * np.sin(np.linspace(0, 2 * np.pi, 100)),
                c='b', alpha=0.3)
            rad_val = 1.5
            ax.scatter(rad_val * np.cos(val_only_is[:, 3]), 
                   rad_val * np.sin(val_only_is[:, 3]),
                c='r', label='Validation', s=10)
            ax.plot(rad_val * np.cos(np.linspace(0, 2 * np.pi, 100)),
                rad_val * np.sin(np.linspace(0, 2 * np.pi, 100)),
                c='r', alpha=0.3)
            rad_ood = 2
            ax.scatter(rad_ood * np.cos(out_dist_init_states[:, 3]),
                rad_ood * np.sin(out_dist_init_states[:, 3]),
                c='g', label='OOD', s=10)
            ax.plot(rad_ood * np.cos(np.linspace(0, 2 * np.pi, 100)),
                rad_ood * np.sin(np.linspace(0, 2 * np.pi, 100)),
                c='g', alpha=0.3)
            if not self._config.generate_test_trajectories:
                ax.scatter(rad_val * np.cos(val_no_traj_init_states[:, 3]),
                        rad_val * np.sin(val_no_traj_init_states[:, 3]),
                        c='y', label='Validation no traj', s=10)
            ax.set_aspect('equal')
            ax.set_xlabel('X')
            ax.set_xlim(-2.5, 2.5)
            ax.set_ylim(-2.5, 2.5)

            ax.set_title('Initial states object angle')
            plt.savefig(self._save_folder /
                f'{self._time_stamp}_visualisation' /
                'initial_states_obj_separate.png')
        
        # Initial states goal
        goal_x_idx = self._config.goal_idx_slice.start
        fig, ax = plt.subplots()
        ax.scatter(train_only_is[:, goal_x_idx], 
                   train_only_is[:, goal_x_idx+1], 
                   c='b', label='Train')
        ax.scatter(val_only_is[:, goal_x_idx], 
                   val_only_is[:, goal_x_idx+1], 
                   c='r', label='Validation')
        ax.scatter(out_dist_init_states[:, goal_x_idx], 
                   out_dist_init_states[:, goal_x_idx+1],
                   c='g', label='OOD')
        if not self._config.generate_test_trajectories:
            ax.scatter(val_no_traj_init_states[:, goal_x_idx], 
                       val_no_traj_init_states[:, goal_x_idx+1], 
                       c='y',
                       label='Validation no traj')
        ax.set_aspect('equal')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.legend()
        ax.set_title('Initial states goal')
        plt.savefig(self._save_folder /
                    f'{self._time_stamp}_visualisation' /
                    'initial_states_goal.png')
        
        # Trajectories

        return None 
    
    def _generate(
            self,
            n_episodes: int,
            xyz_range_outer: npt.NDArray[np.float64],
            xyz_range_inner: npt.NDArray[np.float64] | None,
            sub_folder: str = 'training_validation') -> Tuple[List, List]:
        """
        Generate data from env base implementation.

        Parameters
        ----------
        xyz_range_outer : np.ndarray
            Parameters to define a rectangular region in 3D space. The region
            is defined by the min and max values for each axis.
        xyz_range_inner : np.ndarray | None
            Parameters to define a rectangular region in 3D space. The region
            is defined by the min and max values for each axis. This region is
            inside the outer region. It is used to exclude samples from the 
            defined inner region. If None then no inner region is defined and 
            all samples are taken from the outer region.
        sub_folder : str, optional
            Sub folder to save the visualisation of the data generation. The 
            default is 'training_validation'.
        """
        train_init_states = self._generate_initial_state(
            n_initial_states=n_episodes,
            fixed_goal=self._config.fixed_goal,
            xyz_range_outer=xyz_range_outer,
            xyz_range_inner=xyz_range_inner,
        )
        all_traj_successful = False

        train_data = []
        current_init_states = train_init_states.copy()
        counter = 0
        unsuccessful_counter = 0
        while not all_traj_successful:
            # Generate training and validation data based on the initial states
            train_data_curr, failed_idx = self._generate_one_ic_batch(
                initial_states_batch=current_init_states,
                episode_counter_start=counter,
                unsuccessful_counter_start=unsuccessful_counter,
                sub_folder=sub_folder)
            # Only successful episodes are returned
            train_data.extend(train_data_curr)
            if len(failed_idx) == 0:
                all_traj_successful = True
            else:
                logger.info(f'{len(failed_idx)} failed episodes. ')
                logger.info(f'Idx of failed episodes: {failed_idx}')
                logger.info('Resampling initial states for failed episodes.')

                # Update unsuccessful counter
                unsuccessful_counter += len(failed_idx)

                # Mask to remove failed episodes
                keep_mask = np.ones(train_init_states.shape[0], dtype=bool)
                keep_mask[failed_idx] = False

                # Mask initial states
                train_init_states = train_init_states[keep_mask]

                # Generate new initial states for failed episodes
                current_init_states = self._generate_initial_state(
                    n_initial_states=len(failed_idx),
                    fixed_goal=self._config.fixed_goal,
                    xyz_range_outer=xyz_range_outer,
                    xyz_range_inner=xyz_range_inner
                )

                # Append new initial states to the existing ones
                train_init_states = np.concatenate(
                    (train_init_states, current_init_states), axis=0)
                
                # Update counter
                counter += len(train_data_curr)
        
        return train_data, train_init_states
    
    def _generate_one_ic_batch(
            self,
            initial_states_batch: np.ndarray,
            episode_counter_start: int,
            unsuccessful_counter_start: int,
            sub_folder: str = 'training_validation') -> Tuple[List, List]:
        replay_buffer = []
        episode_counter = episode_counter_start
        initial_state_selection_counter = 0
        unsuccessful_counter = unsuccessful_counter_start
        max_episodes = initial_states_batch.shape[0]
        success_mem = list()

        # Video path
        video_path_folder = self.visualisation_folder / 'videos'
        if not video_path_folder.exists():
            video_path_folder.mkdir()
        
        video_path_folder = video_path_folder / sub_folder
        if not video_path_folder.exists():
            video_path_folder.mkdir()

        unsuccessful_video_path_folder = (video_path_folder / 'failed')

        for _ in range(max_episodes):
            initial_state = initial_states_batch[initial_state_selection_counter]
            data_dict, episode_done = self._generate_one_episode(
                initial_state=initial_state,
                episode_counter=episode_counter,
                video_path_folder=video_path_folder,
                unsuccessful_video_path_folder=unsuccessful_video_path_folder,
                unsuccessful_counter=unsuccessful_counter
            )
            
            success_mem.append(int(episode_done))

            # ONLY append successful episodes
            if episode_done:
                replay_buffer.append(data_dict)
                # Episode counter only increases for successful episodes
                episode_counter += 1
            else:
                unsuccessful_counter += 1
            
            # Always increment the initial state selection counter
            initial_state_selection_counter += 1
        
        failed_episodes_idx = [i for i, x in enumerate(success_mem) if x == 0]
        
        return replay_buffer, failed_episodes_idx

    def _generate_one_episode(
            self,
            initial_state: np.ndarray,
            episode_counter: int,
            video_path_folder: Path,
            unsuccessful_video_path_folder: Path,
            unsuccessful_counter: int,
        ) -> tuple[dict, int]:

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
            'env_cls': type(self._env),
            'partially_observable': False,
            # First three entries are the object position
            # Next three entries are the target position
            'rand_vec': initial_state,
        }
        pkl = pickle.dumps(is_data)
        task = Task(env_name=self._env_name, data=pkl)

        self._env.set_task(task)
        obs, _ = self._env.reset()

        while sub_count < 500 and not episode_done:
            action = self._policy.get_action(obs)
            next_obs, _, _, _, info = self._env.step(action)

            img = self._env.render()
            video_writer.write(img)

            if self._config.save_img:
                save_img = img
            else:
                save_img = -1

            ep_step_data = {
                'obs': obs,
                'action': action,
                'success': int(info["success"]),
                'img': save_img,}
            episode.append(ep_step_data)

            if int(info["success"]) == 1:
                episode_done = True
            obs = next_obs
            sub_count += 1
        
        success = int(info["success"])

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

        # If episode is unsuccessful, save it in a separate folder by copying
        if success == 0:
            # First need to create the folder
            if not unsuccessful_video_path_folder.exists():
                unsuccessful_video_path_folder.mkdir()
            shutil.copy(
                video_path_folder / f'episode_{episode_counter}.avi',
                (unsuccessful_video_path_folder / 
                 f'episode_failed_{unsuccessful_counter}_'
                 f'attempt_{episode_counter}.avi')
            )

        data_dict = dict()
        for key in episode[0].keys():
            data_dict[key] = np.stack(
                [step_data[key] for step_data in episode])
   
        return data_dict, success
    
    def _generate_initial_state(
            self,
            n_initial_states: int,
            fixed_goal: npt.NDArray[np.float64]| None,
            xyz_range_outer: npt.NDArray[np.float64],
            xyz_range_inner: npt.NDArray[np.float64] | None = None
        ) -> npt.NDArray[np.float64]:
        """
        Generate initial states base implementation.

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
            Initial states base implementation.
        """
        obj_idx = self._config.object_idx_slice
        # Need to sample a different seed for each Box object, otherwise the
        # same seed is used for all Box objects and the samples are the same.
        outer_reg_obj_seed = int(self._config.seed 
                                 + self._rng.integers(1000000))
        outer_region_obj = Box(
            low=xyz_range_outer[obj_idx, 0],
            high=xyz_range_outer[obj_idx, 1],
            dtype=np.float64,
            seed=outer_reg_obj_seed,
        )
        
        obj_angle_idx = self._config.object_angle_idx_slice
        if obj_angle_idx is not None:
            outer_reg_obj_angle_seed = int(self._config.seed 
                                           + self._rng.integers(1000000))
            outer_region_obj_angle = Box(
                low=xyz_range_outer[obj_angle_idx, 0],
                high=xyz_range_outer[obj_angle_idx, 1],
                dtype=np.float64,
                seed=outer_reg_obj_angle_seed,
            )

        goal_idx = self._config.goal_idx_slice
        outer_reg_goal_seed = int(self._config.seed 
                                  + self._rng.integers(1000000))
        outer_region_goal = Box(
            low=xyz_range_outer[goal_idx, 0],
            high=xyz_range_outer[goal_idx, 1],
            dtype=np.float64,
            seed=outer_reg_goal_seed,
        )

        if xyz_range_inner is not None:
            inner_reg_obj_seed = int(self._config.seed 
                                     + self._rng.integers(1000000))
            inner_region_obj = Box(
                low=xyz_range_inner[obj_idx, 0],
                high=xyz_range_inner[obj_idx, 1],
                dtype=np.float64,
                seed=inner_reg_obj_seed,
            )
            logger.info('Sampling initial state with inner region defined.')

            inner_reg_goal_seed = int(self._config.seed + self._rng.integers(1000000))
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
            
            # Sample initial object orientation angle 
            # No inner region for object angle
            test_obj_angle = outer_region_obj_angle.sample()
            test_obj_initial_state = np.concatenate(
                (test_obj_initial_state, test_obj_angle))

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