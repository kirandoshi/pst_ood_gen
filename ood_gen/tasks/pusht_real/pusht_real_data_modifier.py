import os
import h5py
from typing import Any
import logging
import pickle
import numpy as np
from tqdm import tqdm
from matplotlib import pyplot as plt
from scipy.spatial.transform import Rotation as R

from ood_gen.base_dataset_operator import BaseDatasetOperator
from ood_gen.tasks.pusht_real.pusht_real_generator_config import (
    PushTRealDatasetGeneratorConfiguration)
from ood_gen.tasks.pusht_real.pusht_real_parser import PushTRealParser
from ood_gen.configuration import PushTRealDatasetConfig
from ood_gen.utils.write_parameter_dict_to_str import (
    write_parameter_dict_to_str)
from ood_gen.utils.utils import load_dict_of_arrays_from_hdf5

from ood_gen.diffusion_policy_additional.replay_buffer import (
    ReplayBuffer)
from ood_gen.models.diffusion_policy.normalizer import LinearNormalizer
from ood_gen.diffusion_policy_additional.sampler import (
    SequenceSampler)

logger = logging.getLogger(__name__)

class PushTRealDatasetFormatModifier(BaseDatasetOperator):
    """
    Takes a dataset in the original format for the PushT Real, which is the 
    format dictated by the aloha data collection procedure, which is a folder
    of hdf5 files, where each hdf5 file contains a single episode. Each episode
    has the following datasets:
    - observations: dict of numpy arrays, each of shape (T, sub_obs_dim)
    - actions: numpy array of shape (T, action_dim)
    - actions_js: numpy array of shape (T, action_dim)
    - compress_len: ?? (not used)

    The observations dict contains a key for each observation type, and a 
    obs_concat key which is the concatenation of most of the keys (excluding
    images). In this class we only retain the obs_concat key, and rename it
    to obs. The actions dataset is retained as is. Other datasets are ignored.
    """
    def __init__(
            self, 
            config: PushTRealDatasetGeneratorConfiguration
        ) -> None:
        task_name = 'pusht_real'
        super().__init__(config, task_name)
        self._config: PushTRealDatasetGeneratorConfiguration
        # Need a parser to get the initial object positions
        # Get a default dataset config for the parser
        # It can be default, because we only need the parser to parse the data
        # and not transform it
        default_dataset_config = PushTRealDatasetConfig()
        # If fitting and saving normaliser is required, set up the parser
        if self._config.fit_and_save_normaliser:
            default_dataset_config.ee_pose_used = self._config.ee_pose_used
            default_dataset_config.ee_centric_frame = (
                self._config.ee_centric_frame
            )
            default_dataset_config.clipped_static_point_vector = (
                self._config.clipped_static_point_vector
            )
            default_dataset_config.clipped_region = self._config.clipped_region

            self._obs_key = 'obs'
            self._action_key = 'action'
            self._anchor_idx = self._config.n_obs_steps - 1

        self._parser = PushTRealParser(default_dataset_config)

        # Set to trajectory parsing mode if fitting per trajectory
        if self._config.fit_per_trajectory_normaliser:
            self._parser.set_parse_trajectory_data(True)
        
        self._initial_object_data = {
            'obj_pos': [],
            'obj_ori': []
        }

    def _load_data(self) -> list[dict[str, Any]]:
        """
        Overwrite the parent class method to load the data.
        """
        # Need to load from a folder of hdf5 files, each containing a single
        # episode.

        # Get all the hdf5 files in the folder
        data_files = [f for f in os.listdir(self._load_folder) 
                      if f.endswith('.hdf5') or f.endswith('.h5')]
        # Make sure they are sorted by number if the filenames
        # contain numbers
        data_files.sort(key=lambda f: int(''.join(filter(str.isdigit, f))) or 0)

        # Open the files and load the data
        episodes = []
        for file in data_files:
            with h5py.File(self._load_folder / file, 'r') as f:
                episode_data = load_dict_of_arrays_from_hdf5(f)
                # Add the episode data to the list
                episodes.append(episode_data)
        
        return episodes
    
    def _filter_and_add_to_replay_buffer(
            self,
            replay_buffer: ReplayBuffer,
            episodes: list[dict[str, Any]]) -> ReplayBuffer:
        """
        Loop through the episodes, filter the data and add to the replay buffer.
        The filtering consists of: 
        - Retaining only the relevant keys and renaming them to standard names.
        - Ensuring that the initial state conditions are fulfilled, if 
          specified in the config.

        Parameters
        ----------
        replay_buffer : ReplayBuffer
            Replay buffer to which the data should be added.
        episodes : list[dict[str, Any]]
            List of episodes, where each episode is a dictionary containing the
            data for that episode.

        Returns
        -------
        replay_buffer : ReplayBuffer
            Replay buffer with the added data.
        """
        if self._config.filter_initial_state_conditions:
            filter_count = 0

        for episode in episodes:
            loaded_obs_data = episode['observations']
            # Retain only the relevant keys and rename them
            relevant_obs_keys = ['obs_concat'] # Already concatenated
            rename_keys = ['obs']
            
            data_dict = {}
            # Add the action key
            data_dict['action'] = episode['action']

            # Add the relevant observation keys to the data dict
            # This structure allows for nested keys in the obs dict to be 
            # accessed, but this was only added before all obs were concatenated
            # into a single key, so it is not really needed now. But it is kept
            # for future reference.
            for key, rename_key in zip(relevant_obs_keys, rename_keys):
                if '/' in key:
                    # Handle nested keys
                    top_key, sub_key = key.split('/', 1)
                    data_dict[rename_key] = loaded_obs_data[top_key][sub_key]
                else:
                    data_dict[rename_key] = loaded_obs_data[key]
            
            # Filter based on initial state conditions if specified
            if self._config.filter_initial_state_conditions:
                if self._filter_episode_initial_state(data_dict):
                    # Returns True if it needs to be filtered out
                    filter_count += 1
                    # Skip this episode
                    continue
            
            # Process initial state data for logging
            self._handle_initial_state(data_dict)

            # Add the data to the replay buffer
            replay_buffer.add_episode(data_dict, compressors='disk')
        
        if self._config.filter_initial_state_conditions:
            logger.info(
                f'Filtered out {filter_count} episodes based on initial state '
                'conditions.')
            logger.info(f'Remaining episodes: {len(episodes) - filter_count}')

        return replay_buffer
    
    def _filter_episode_initial_state(
            self,
            episode: dict[str, Any]) -> bool:
        """
        Checks if the initial state of the episode satisfies the conditions
        specified in the config.

        Parameters
        ----------
        episode : dict[str, Any]
            Episode data.
        Returns
        -------
        bool
            False if the episode satisfies the initial state conditions, True 
            otherwise.
        """
        # Get the observation at the first timestep
        initial_obs = episode['obs'][0]
        # Parse the first obs
        parsed_obs = self._parser.get_parsed_obs(initial_obs)
        # Get the object position
        object_position = parsed_obs['obj_pos'] # (3,)

        # Check if the object position is within the in-distribution interval 
        # in the x and y axes
        in_dist_interval = self._config.in_dist_interval

        for i in range(2): # x and y axes
            if not (in_dist_interval[i][0] <= object_position[i] <= 
                    in_dist_interval[i][1]):
                return True # Out of distribution
            
        return False # In distribution
    
    def _handle_initial_state(
            self,
            episode: dict[str, Any]) -> None:
        """
        Processes the initial state of the episode for logging.

        Parameters
        ----------
        episode : dict[str, Any]
            Episode data.
        """
        # Get the observation at the first timestep
        initial_obs = episode['obs'][0]
        # Parse the first obs
        parsed_obs = self._parser.get_parsed_obs(initial_obs)
        # Get the object position
        object_position = parsed_obs['obj_pos'] # (3,)

        self._initial_object_data['obj_pos'].append(object_position)

        # Get the object orientation
        object_orientation = parsed_obs['obj_orient'] # (4,)
        self._initial_object_data['obj_ori'].append(object_orientation)
        
        return None
    
    def _plot_initial_state_distribution(self) -> None:
        """
        Plots the distribution of the initial object pose.
        """
        # Positions
        positions = np.array(self._initial_object_data['obj_pos']) # (N, 3)

        # Orientations
        orientations = np.array(self._initial_object_data['obj_ori']) # (N, 4)
        # Convert quaternions to euler angles for better visualisation
        r = R.from_quat(orientations, scalar_first=True)
        euler_angles = r.as_euler('xyz', degrees=True) # (N, 3)

        # Create figure with two subplots side by side
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Left subplot: Position distribution
        ax1.scatter(positions[:, 0], positions[:, 1], alpha=0.5)
        ax1.set_xlabel('Object X Position (m)')
        ax1.set_ylabel('Object Y Position (m)')
        ax1.set_title('Initial Object Position Distribution')
        ax1.axis('equal')
        ax1.grid(True)

        # Right subplot: Yaw angle distribution
        ax2.hist(euler_angles[:, 2], bins=30, alpha=0.7)
        ax2.set_xlabel('Initial Object Yaw Angle (degrees)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Initial Object Yaw Angle Distribution')
        ax2.grid(True)

        plt.tight_layout()

        plot_path = self._save_folder / (
            self._time_stamp + '_initial_object_distribution.png')
        plt.savefig(plot_path)
        plt.close()

        return None
    
    def _generate_test_initial_states(
            self,
            n_initial_states_in_dist: int,
            n_initial_states_out_dist: int,
            rng: np.random.Generator,
            in_dist_interval: list[list[float]],
            out_dist_interval: list[list[float]],
        ) -> dict[str, np.ndarray]:
        """
        Generates test initial object positions within the specified intervals.

        In-dist interval is a list of lists, where each sublist specifies the
        min and max values for the corresponding axis. The axis order is x, y, 
        theta (z is not sampled, as the object is on the table).
        """

        # Sample in-distribution initial states
        in_dist_positions = []
        for _ in range(n_initial_states_in_dist):
            x = rng.uniform(in_dist_interval[0][0], in_dist_interval[0][1])
            y = rng.uniform(in_dist_interval[1][0], in_dist_interval[1][1])
            theta = rng.uniform(in_dist_interval[2][0], in_dist_interval[2][1]) 
            in_dist_positions.append([x, y, theta])
        
        in_dist_positions = np.array(in_dist_positions) # (N, 3)

        # Sample out-of-distribution initial states
        # The states must be outside the in-distribution interval
        out_dist_positions = []

        # Warn that theta sampling does not exclude in-distribution values in
        # case the out-distribution interval overlaps with the in-distribution
        # interval
        if (out_dist_interval[2][0] != in_dist_interval[2][1] and
            out_dist_interval[2][1] != in_dist_interval[2][0]):
            logger.warning(
                'The out-distribution interval for theta is unequal to the '
                'in-distribution interval. The sampling does not exclude '
                'in-distribution values for theta.'
            )
        for _ in range(n_initial_states_out_dist):
            while True:
                x = rng.uniform(out_dist_interval[0][0], out_dist_interval[0][1])
                y = rng.uniform(out_dist_interval[1][0], out_dist_interval[1][1])
                theta = rng.uniform(out_dist_interval[2][0], out_dist_interval[2][1]) 
                # Check if the sampled position is outside the in-distribution
                if not (in_dist_interval[0][0] <= x <= in_dist_interval[0][1] and
                        in_dist_interval[1][0] <= y <= in_dist_interval[1][1] ):
                    out_dist_positions.append([x, y, theta])
                    break
        out_dist_positions = np.array(out_dist_positions) # (N, 3)

        return {
            'in_dist': in_dist_positions,
            'out_dist': out_dist_positions
        }

    def generate_and_save_data(self) -> None:
        """
        Overwrite the parent class method to generate and save the data.
        """
        # Load the data
        episodes = self._load_data()

        # New file paths
        new_data_file_name = self._time_stamp + '_demonstration_data.zarr'
        new_data_file_path = self._save_folder / new_data_file_name

        # Create a replay buffer instance
        replay_buffer = ReplayBuffer.create_from_path(
            new_data_file_path, mode='w'
        )

        # Filter the data and add to the replay buffer
        replay_buffer = self._filter_and_add_to_replay_buffer(
            replay_buffer, episodes)
        
        # Create test initial states
        rng = np.random.default_rng(seed=self._config.n_test_init_states_seed)
        test_initial_states = self._generate_test_initial_states(
            n_initial_states_in_dist=self._config.n_test_id_initial_states,
            n_initial_states_out_dist=self._config.n_test_ood_initial_states,
            rng=rng,
            in_dist_interval=self._config.in_dist_interval,
            out_dist_interval=self._config.out_dist_interval
        )
        # Save the test initial states as csv 
        test_init_states_path_id = (self._save_folder
            / (self._time_stamp + '_test_initial_states_id.csv'))
        np.savetxt(test_init_states_path_id, 
                   test_initial_states['in_dist'], 
                   delimiter=',', 
                   header='x,y,theta', 
                   comments='')
        test_init_states_path_ood = (self._save_folder
            / (self._time_stamp + '_test_initial_states_ood.csv'))
        np.savetxt(test_init_states_path_ood, 
                   test_initial_states['out_dist'], 
                   delimiter=',', 
                   header='x,y,theta', 
                   comments='')
        
        # Fit a normaliser and save the state dict
        # Normalisation stats file names
        norm_stats_path_pkl = (self._save_folder
            / (self._time_stamp + '_normalisation_stats.pkl'))
        norm_stats_path_txt = (self._save_folder
            / (self._time_stamp + '_normalisation_stats.txt'))

        # Fit the normalisers, will fit both limit and gaussian normalisers
        # The data will be parsed according to the parser settings (i.e. the
        # correct transformations will be applied)
        normaliser_objects = self._fit_normalisers(replay_buffer)
        limits_normaliser = normaliser_objects['limits']
        gaussian_normaliser = normaliser_objects['gaussian']
        normalisers = {
            'limits': limits_normaliser.state_dict(),
            'gaussian': gaussian_normaliser.state_dict()
        }

        # Save the normalisation statistics
        with open(norm_stats_path_pkl, 'wb') as f:
            pickle.dump(normalisers, f)
        
        # Save the normalisation statistics as text
        with open(norm_stats_path_txt, 'w') as f:
            f.write('Limits normalisation statistics:\n')
            f.write(write_parameter_dict_to_str(limits_normaliser.params_dict))
            f.write('\n')
            f.write('Gaussian normalisation statistics:\n')
            f.write(
                write_parameter_dict_to_str(gaussian_normaliser.params_dict))
        
        # Plot and save the initial state distribution
        self._plot_initial_state_distribution()

        # Save the config
        self._save_config()

        return None
    
    def _setup_sampler(
            self,
            replay_buffer: ReplayBuffer,
        ) -> SequenceSampler | None:
        """
        Sets up the sampler for the dataset.
        """
        # Check that traj dset specific config entries are not None
        if self._config.horizon is None:
            raise ValueError('.horizon must be set in '
                             f'{type(self._config).__name__}.')
        if self._config.pad_before is None:
            raise ValueError('.pad_before must be set in '
                             f'{type(self._config).__name__}.')
        if self._config.pad_after is None:
            raise ValueError('.pad_after must be set in '
                             f'{type(self._config).__name__}.')
        
        # No train/validation mask is applied, the sampler is used to compute
        # the normalisation statistics over all data
        sampler = SequenceSampler(
            replay_buffer=replay_buffer,
            sequence_length=self._config.horizon,
            pad_before=self._config.pad_before,
            pad_after=self._config.pad_after)
        
        return sampler
    
    def _fit_normalisers(
            self,
            replay_buffer: ReplayBuffer
        ) -> dict[str, LinearNormalizer]:
        """
        Fits multiple "LinearNormalizer" to the data in the dataset.

        The normaliser is fitted according to the configuration settings, 
        the normalisation_mode and fit_per_trajectory_normaliser values need to
        be set, and the parser has to be configured correctly. But it fits a 
        limit normaliser and a gaussian normaliser. The main computational 
        burden is in transforming the data using the parser.

        Need to loop over all data samples if fit_per_trajectory_normaliser is
        set to True. This is very slow but is required to fit per-trajectory
        normalisers. Otherwise, the anchor_idx is not taken into account 
        properly for trajectory data.

        Parameters
        ----------
        parser : BaseParser
            Parser to use for parsing the data.
        """
        logger.info('Fitting normalisers to the dataset...')
        if self._config.fit_per_trajectory_normaliser:
            # Get the sampler
            sampler = self._setup_sampler(replay_buffer)
            all_data = {
                'obs': [],
                'action': []
            }
            for i in tqdm(range(len(sampler)), 
                                desc='Processing samples for normaliser '
                                     'fitting'):
                sample = sampler.sample_sequence(i)
                data = self._sample_to_data(sample)
                all_data['obs'].append(data['obs'])
                all_data['action'].append(data['action'])

            # Stack 
            all_data['obs'] = np.concatenate(all_data['obs'], axis=0)
            all_data['action'] = np.concatenate(all_data['action'], axis=0)
        else:
            all_data = self._sample_to_data(replay_buffer)
        
        # Fit the normalisers
        normalisers = {}
        # Limits normaliser
        limits_normaliser = LinearNormalizer()
        limits_normaliser.fit(all_data, last_n_dims=1, mode='limits')
        normalisers['limits'] = limits_normaliser
        # Gaussian normaliser
        gaussian_normaliser = LinearNormalizer()
        gaussian_normaliser.fit(all_data, last_n_dims=1, mode='gaussian')
        normalisers['gaussian'] = gaussian_normaliser
        
        return normalisers
    
    def _sample_to_data(self, sample):
        obs_parsed = self._parser.get_policy_adjusted_obs(
            sample[self._obs_key], anchor_idx=self._anchor_idx) # T, D_o
    
        action_parsed = self._parser.transform_action_env_policy(
            sample[self._action_key],
            sample[self._obs_key],
            anchor_idx=self._anchor_idx) # T, D_a
        data = {
            'obs': obs_parsed,
            'action': action_parsed,
        }
        return data
        

##############################################################################
# A hard-coded modifier to add a target fixed orientation quaternion to already
# existing recorded data. Not in the config because it is a one-off modification.
##############################################################################
TARGET_GOAL_ORIENTATION_QUATERNION = [0.7071, 0.0, 0.0, -0.7071] # w, x, y, z

class PushTRealAddGoalOrientationModifier(PushTRealDatasetFormatModifier):
    """
    A hard-coded modifier to add a target fixed orientation quaternion to 
    already existing recorded data. The target orientation is set to a fixed
    value specified in the config.
    """
    def __init__(
            self, 
            config: PushTRealDatasetGeneratorConfiguration
        ) -> None:
        super().__init__(config)
        self._target_goal_orientation = TARGET_GOAL_ORIENTATION_QUATERNION
        if self._target_goal_orientation is None:
            raise ValueError(
                'config.target_goal_orientation must be set for '
                f'{type(self).__name__}.'
            )
        if len(self._target_goal_orientation) != 4:
            raise ValueError(
                'config.target_goal_orientation must be a quaternion of '
                'length 4.'
            )
    
    def _filter_and_add_to_replay_buffer(
            self,
            replay_buffer: ReplayBuffer,
            episodes: list[dict[str, Any]]) -> ReplayBuffer:
        """
        Overwrite the parent class method to add the goal orientation to the
        observations.
        """
        if self._config.filter_initial_state_conditions:
            filter_count = 0

        for episode in episodes:
            loaded_obs_data = episode['observations']
            # Retain only the relevant keys and rename them
            relevant_obs_keys = ['obs_concat'] # Already concatenated
            rename_keys = ['obs']
            
            data_dict = {}
            # Add the action key
            data_dict['action'] = episode['action']

            # Add the relevant observation keys to the data dict
            data_dict['obs'] = loaded_obs_data['obs_concat'] # (T, D_o)

            # Create the goal orientation array to be concatenated
            T = data_dict['obs'].shape[0]
            goal_orientations = np.tile(
                np.array(self._target_goal_orientation).reshape(1, 4), 
                (T, 1)
            ) # (T, 4)

            data_dict['obs'] = np.hstack((
                data_dict['obs'], goal_orientations
            )) # (T, D_o + 4)
            
            # Filter based on initial state conditions if specified
            if self._config.filter_initial_state_conditions:
                if self._filter_episode_initial_state(data_dict):
                    # Returns True if it needs to be filtered out
                    filter_count += 1
                    # Skip this episode
                    continue
            
            # Process initial state data for logging
            self._handle_initial_state(data_dict)

            # Add the data to the replay buffer
            replay_buffer.add_episode(data_dict, compressors='disk')
        
        if self._config.filter_initial_state_conditions:
            logger.info(
                f'Filtered out {filter_count} episodes based on initial state '
                'conditions.')
            logger.info(f'Remaining episodes: {len(episodes) - filter_count}')

        return replay_buffer

class PushTRealCreateInitialStates(PushTRealDatasetFormatModifier):
    """
    Overwrite the parent class to only generate and save the initial object
    positions which can be used to record a dataset with those initial states.
    """
    
    def generate_and_save_data(self) -> None:
        """
        Overwrite the parent class method to generate and save only the
        initial object positions from the dataset.
        """
        # Create test initial states
        rng = np.random.default_rng(seed=self._config.n_test_init_states_seed)
        test_initial_states = self._generate_test_initial_states(
            n_initial_states_in_dist=self._config.n_test_id_initial_states,
            n_initial_states_out_dist=0, # Only in-distribution states
            rng=rng,
            in_dist_interval=self._config.in_dist_interval,
            out_dist_interval=self._config.out_dist_interval
        )
        # Save the test initial states as csv 
        test_init_states_path_id = (self._save_folder
            / (self._time_stamp + '_test_initial_states_id.csv'))
        np.savetxt(test_init_states_path_id, 
                   test_initial_states['in_dist'], 
                   delimiter=',', 
                   header='x,y,theta', 
                   comments='')
        # Save the config
        self._save_config()