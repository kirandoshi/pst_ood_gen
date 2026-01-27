from dataclasses import asdict
import shutil
import pickle
import logging

import numpy as np
import numpy.typing as npt
import h5py

from ood_gen.base_dataset_operator import BaseDatasetOperator
from ood_gen.utils.write_parameter_dict_to_str import (
    write_parameter_dict_to_str)
from ood_gen.utils.utils import get_project_root, get_time_stamp_str
from ood_gen.diffusion_policy_additional.replay_buffer import (
    ReplayBuffer)
from ood_gen.models.diffusion_policy.normalizer import LinearNormalizer
from ood_gen.tasks.pusht.pusht_parser import PushtParser

from .pusht_data_generator_config import PushTDatasetGenConfig
from .pusht_parser import PushtParser
from .pusht_generator_config_cleanser import PushTDataGenConfigurationCleanser

logger = logging.getLogger(__name__)

class PushTDatasetModifier(BaseDatasetOperator):

    def __init__(self,
                 config: PushTDatasetGenConfig) -> None:
        super().__init__(config, 'pusht')

        # Set the config type
        self._config: PushTDatasetGenConfig
        
        # Set the parser
        self.parser = PushtParser(config)

        self._debug = False

        # Set new dataset id
        if config.custom_dataset_id is not None:
            self.dataset_id = config.custom_dataset_id
        else:
            self.dataset_id = get_time_stamp_str() 
        
        if self._config.legacy_load_data:
            # Modify the parser depending on the config
            self.parser.set_legacy_obs(True)
            # Set goal position in parser for legacy data
            self._compute_goal_pos_W()
            self.parser.set_legacy_goal_pos(self._goal_pos_W)

        return None

    def _set_cleanser(self) -> None:
        self._cleanser = PushTDataGenConfigurationCleanser()
        return None
    
    def _cleanse_config(self) -> None:
        """
        Cleanse the configuration.

        Ensure that config has same values as the config it is based on
        Values which must be none in the dataset generation process are the 
        values which are modified in the data modifier process and thus 
        cannot be the same as the original config.
        """
        
        exclude_keys = self._cleanser.new_dataset_none_values
        # Also ignore the values which control the data modification process
        exclude_keys.extend(self._cleanser.modify_dataset_ignore_values)
        # Also ignore the values which control the modification of the test
        # initial states
        if self._config.modify_test_initial_states:
            exclude_keys.extend(
                self._cleanser.modify_test_initial_states_ignore_values)

        self._check_config(self._config, exclude_keys)
        return None
    
    def _compute_goal_pos_W(self) -> None:
        """
        Compute the origin of the end-effector.
        """
        if self._config.window_size_centre:
            centre = self._config.window_size_check_value // 2
            self._goal_pos_W = np.array([centre, centre])
        else:
            self._goal_pos_W = np.array([0, 0])
        
        if self._config.static_point_is_origin:
            if self._config.window_size_centre:
                centre = self._config.window_size_check_value // 2
                self._goal_pos_W = np.array([centre, centre])
        else:
            assert self._config.static_point is not None, \
                'No fixed point provided in config but static point is'\
                ' not default.'
            self._goal_pos_W = self._config.static_point
        return None
    
    def _load_data(self, **kwargs) -> tuple[dict[str, npt.NDArray[np.float64]],
                                  dict[str, npt.NDArray[np.float64]]]:
        """
        Handle which load data function to use.
        """
        if self._config.legacy_load_data:
            return self._load_data_legacy()
        else:
            return super()._load_data(**kwargs)

    def _load_data_legacy(
            self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Loads the data from the disk.
        """         
        # Load data from disk
        project_root = get_project_root()
        file_name = (self._config.load_data_time_stamp + '_demonstration_data' 
                     + '.hdf5')
        data_path = self._load_folder / file_name
        action_dict = {}
        keypoint_dict = {}
        state_dict = {}
        obs_dict = {}
        with h5py.File(data_path, 'r') as f:
            # Need to sort the episodes by their number, else the order is
            # episode_0, episode_1, episode_10, episode_11, ..., episode_2, ...
            # which is not what we want
            # The lambda function extracts the episode number from the string 
            # and converts it to an integer, this is then used to sort the
            # dict keys
            for i, episode in enumerate(
                    sorted(f, key=lambda entry: int(entry.split("_")[-1]))):
                action_dict[episode] = f[episode]['action'][:]
                
                # Combine keypoint and state
                obs_dict[episode] = dict()
                obs_dict[episode]['keypoint'] = f[episode]['keypoint'][:]
                obs_dict[episode]['state'] = f[episode]['state'][:]

        return obs_dict, action_dict
    
    def _modify_data(
            self,
            obs_dict: dict[str, npt.NDArray[np.float64]],
            action_dict: dict[str, npt.NDArray[np.float64]]) -> None:
        """
        Modify the data according to the config.
        """
        # Container for the modified data
        modified_obs_dict = {}
        modified_action_dict = {}

        # Loop over all episodes
        for episode, obs_data, action_data in zip(
                obs_dict.keys(), obs_dict.values(), action_dict.values()):
            
            # Get new obs data using the parser
            new_obs_data = self.parser.get_policy_adjusted_obs(obs_data)

            # Store the new obs data
            modified_obs_dict[episode] = new_obs_data

            # Get new action data using the parser
            new_action_data = self.parser.transform_action_env_policy(
                action_data,
                obs_data)
            
            # Store the new action data
            modified_action_dict[episode] = new_action_data

        return modified_obs_dict, modified_action_dict
    
    def generate_and_save_data(self) -> None:
        """
        Generate and save the modified action space. Only need to load the 
        action data and modify it. Other files can be copied from the original
        and renamed. The new action data is saved into the copied hdf5 file.
        """
        #####################################
        # Training and validation data
        #####################################
        obs_dict, action_dict = self._load_data()

        modified_obs_dict, modified_action_dict = self._modify_data(
            obs_dict=obs_dict, action_dict=action_dict)
        
        if self._debug:
            # Don't save the data
            return None

        # Save the modified data
        new_data_file_name = self.dataset_id + '_demonstration_data.hdf5'
        new_data_file_path = self._save_folder / new_data_file_name 
        
        dataset_sample_path = (self._save_folder 
                               / (self.dataset_id + '_dataset_sample.txt'))
        
        # Save sample file
        save_idx = 2
        with open(dataset_sample_path, 'w') as f:
            with np.printoptions(precision=4, threshold=1000000):
                for i in range(save_idx):
                    episode = f'episode_{i:04d}'
                    action = modified_action_dict[episode]
                    obs = modified_obs_dict[episode]
                    f.write(f'Episode: {episode}\n')
                    f.write(f'Observation:\n{obs}\n')
                    f.write(f'Action:\n{action}\n')
                    f.write('\n')
                del i, episode, action, obs

        # Normalisation stats file names
        norm_stats_path_pkl = (self._save_folder
                               / (self.dataset_id + '_normalisation_stats.pkl'))
        norm_stats_path_txt = (self._save_folder
                               / (self.dataset_id + '_normalisation_stats.txt'))
        
        # Container to collect data to compute normalisation stats
        norm_container_obs = []
        norm_container_action = []
        
        with h5py.File(new_data_file_path, 'w') as f:
            for episode, obs_data, action_data in zip(
                    modified_obs_dict.keys(), modified_obs_dict.values(),
                    modified_action_dict.values()):
                episode_group = f.create_group(episode)
                episode_group.create_dataset('obs', data=obs_data)
                episode_group.create_dataset('action', data=action_data)
                norm_container_obs.extend(obs_data)
                norm_container_action.extend(action_data)
        
        # Compute normalisation stats
        obs_mean = np.mean(norm_container_obs, axis=0)
        obs_std = np.std(norm_container_obs, axis=0)
        action_mean = np.mean(norm_container_action, axis=0)
        action_std = np.std(norm_container_action, axis=0)

        # Save normalisation stats
        with open(norm_stats_path_pkl, 'wb') as f:
            pickle.dump({'obs_mean': obs_mean, 
                         'obs_std': obs_std,
                         'action_mean': action_mean, 
                         'action_std': action_std}, 
                        f)
        with open(norm_stats_path_txt, 'w') as f:
            f.write(self._write_array_to_txt_str(obs_mean, 'obs_mean'))
            f.write(self._write_array_to_txt_str(obs_std, 'obs_std'))
            f.write(self._write_array_to_txt_str(action_mean, 'action_mean'))
            f.write(self._write_array_to_txt_str(action_std, 'action_std'))

        #####################################
        # Test data
        #####################################
        test_obs_dict, test_action_dict = self._load_data(
            load_test_data=True, load_training_data=False)
        
        modified_test_obs_dict, modified_test_action_dict = self._modify_data(
            obs_dict=test_obs_dict, action_dict=test_action_dict)
        
        # Save the modified test data
        new_test_data_file_name = (self.dataset_id
                                      + '_test_demonstration_data.hdf5')
        new_test_data_file_path = self._save_folder / new_test_data_file_name

        # Container to collect data to compute normalisation stats
        norm_container_test_obs = []
        norm_container_test_action = []

        with h5py.File(new_test_data_file_path, 'w') as f:
            for episode, obs_data, action_data in zip(
                    modified_test_obs_dict.keys(), 
                    modified_test_obs_dict.values(),
                    modified_test_action_dict.values()):
                episode_group = f.create_group(episode)
                episode_group.create_dataset('obs', data=obs_data)
                episode_group.create_dataset('action', data=action_data)
                norm_container_test_obs.extend(obs_data)
                norm_container_test_action.extend(action_data)
                norm_container_obs.extend(obs_data)
                norm_container_action.extend(action_data)
            
        # Compute normalisation stats
        # Only compute the stats for the combined datasets
        obs_mean_combined = np.mean(norm_container_obs, axis=0)
        obs_std_combined = np.std(norm_container_obs, axis=0)
        action_mean_combined = np.mean(norm_container_action, axis=0)
        action_std_combined = np.std(norm_container_action, axis=0)

        # Save normalisation stats
        norm_stats_path_combined_pkl = (
            self._save_folder 
            / (self.dataset_id + '_normalisation_stats_combined.pkl'))
        norm_stats_path_combined_txt = (
            self._save_folder
            / (self.dataset_id + '_normalisation_stats_combined.txt'))
        
        with open(norm_stats_path_combined_pkl, 'wb') as f:
            pickle.dump({'obs_mean': obs_mean_combined, 
                         'obs_std': obs_std_combined,
                         'action_mean': action_mean_combined, 
                         'action_std': action_std_combined}, 
                        f)
        with open(norm_stats_path_combined_txt, 'w') as f:
            f.write(
                self._write_array_to_txt_str(obs_mean_combined, 'obs_mean'))
            f.write(
                self._write_array_to_txt_str(obs_std_combined, 'obs_std'))
            f.write(
                self._write_array_to_txt_str(action_mean_combined, 
                                             'action_mean'))
            f.write(
                self._write_array_to_txt_str(action_std_combined, 'action_std'))
            
        #####################################
        # Copy the initial states files
        #####################################
        
        # Copy trainval
        self._initial_states_copy_util(file_name_postfix='trainval')
        # Copy Val no traj
        self._initial_states_copy_util(file_name_postfix='val_no_expert')
        # Copy OOD
        if self._config.n_ood_datasets == 1:
            self._initial_states_copy_util(file_name_postfix='test')
        else:
            for i in range(self._config.n_ood_datasets):
                self._initial_states_copy_util(file_name_postfix=f'test_{i}')

        # Save the config
        self._save_config()

        # Save the config changes as text file
        self._save_config_changes()
            
        return None
    
    def _initial_states_copy_util(
            self,
            file_name_postfix: str,) -> None:
        old_file_name = (self._config.load_data_time_stamp 
                         + '_initial_states_'
                         + file_name_postfix
                         + '.csv')
        old_file_path = self._load_folder / old_file_name
        new_file_name = (self.dataset_id
                         + '_initial_states_'
                         + file_name_postfix
                         + '.csv')
        new_file_path = self._save_folder / new_file_name
        
        # Only copy if the file exists
        if old_file_path.exists():
            shutil.copy(old_file_path, new_file_path)
        else:
            logging.info(f'The file {old_file_path} does not exist. '
                  'The file will not be copied.')

        return None

    def _write_array_to_txt_str(
            self,
            array: npt.NDArray[np.float64],
            name: str,) -> str:
        """
        """
        txt_str = f'{name}: ['
        for val in array:
            txt_str += f'{val:.16f}, '
        txt_str = txt_str[:-2] + ']\n'

        return txt_str        
    
class PushTTestInitialStateModifier(PushTDatasetModifier):
    """
    Takes any other dataset and adds additional initial states to it in the 
    same format as the original dataset.

    Currently can only add additional initial states to the test set.
    """

    def __init__(self, 
                 config: 'PushTDatasetGenConfig') -> None:
        super().__init__(config)

        self.rng = np.random.default_rng(seed=config.seed)

        self._compute_origin()

        return None
    
    def generate_and_save_data(self) -> None:
        # Load the initial states ood files
        project_root = get_project_root()
        initial_states = {}
        len_old_test_episodes = None
        if self._config.n_ood_datasets == 1:
            is_file_name = (self._config.load_data_time_stamp 
                            + '_initial_states_test' + '.csv')
            is_file_path = self._load_folder / is_file_name
            initial_states[0] = np.loadtxt(is_file_path, delimiter=',')
            len_old_test_episodes = len(initial_states[0])
        else:
            for i in range(self._config.n_ood_datasets):
                is_file_name = (self._config.load_data_time_stamp 
                                + '_initial_states_test' + f'_{i}' + '.csv')
                is_file_path = self._load_folder / is_file_name
                initial_states[i] = np.loadtxt(is_file_path, delimiter=',')
                if len_old_test_episodes is None:
                    len_old_test_episodes = len(initial_states[i])
                else:
                    assert len_old_test_episodes == len(initial_states[i]), (
                        'All test episodes must have the same length.')
        
        # Add additional initial states with no expert demonstrations
        n_add_is = (self._config.n_test_episodes 
                    + self._config.n_test_episodes_with_expert
                    - len_old_test_episodes)
        if n_add_is < 1:
            logger.info('No additional test episodes based on config.')
        
        for key, is_data in initial_states.items():
            lower_b = self._config.out_dist_interval[key]
            upper_b = self._config.out_dist_interval[key + 1]
            new_is = self._generate_initial_state(
                n_add_is, 
                block_init_pos_range=[lower_b, upper_b])
            initial_states[key] = np.concatenate((is_data, new_is), axis=0)

        # Save the new initial states
        if self._config.n_ood_datasets == 1:
            is_file_name = (self.dataset_id + '_initial_states_test' + '.csv')
            is_file_path = (self._save_folder / is_file_name)
            np.savetxt(is_file_path, initial_states[0], delimiter=',')
        else:
            for key, is_data in initial_states.items():
                is_file_name = (self.dataset_id + '_initial_states_test' +
                                f'_{key}' + '.csv')
                is_file_path = (self._save_folder / is_file_name)
                np.savetxt(is_file_path, is_data, delimiter=',')
    
        
        # Copy trainval initial states file
        self._initial_states_copy_util(file_name_postfix='trainval')

        # Copy val no expert initial states file
        self._initial_states_copy_util(file_name_postfix='val_no_expert')

        # Copy the original training and validation data hdf5 file
        self._dataset_copy_util(file_name_postfix='')

        # Copy the original test data hdf5 file (if it exists)
        self._dataset_copy_util(file_name_prefix='test')

        # Save the config
        self._save_config()

        # Save the config changes as text file
        self._save_config_changes()

        return None

    def _dataset_copy_util(
            self,
            file_name_postfix: str = '',
            file_name_prefix: str = '') -> None:
        if not file_name_postfix == '':
            file_name_postfix = '_' + file_name_postfix

        if not file_name_prefix == '':
            file_name_prefix = '_' + file_name_prefix

        old_file_name = (self._config.load_data_time_stamp 
                         + file_name_prefix
                         + '_demonstration_data'
                         + file_name_postfix
                         + '.hdf5')
        old_file_path = self._load_folder / old_file_name
        new_file_name = (self.dataset_id
                         + file_name_prefix
                         + '_demonstration_data'
                         + file_name_postfix
                         + '.hdf5')
        new_file_path = self._save_folder / new_file_name

        # Only copy if the file exists
        if old_file_path.exists():
            shutil.copy(old_file_path, new_file_path)
        else:
            logging.info(f'The file {old_file_path} does not exist. '
                  'The file will not be copied.')
        
        return None      
    
    def _generate_initial_state(
            self, 
            n_initial_states: int,
            block_init_pos_range: np.ndarray,
            agent_init_pos_range: np.ndarray = None,) -> np.ndarray:
        """
        Generate initial state for the environment.
        """
        if self._config.agent_rnd_init_pos:
            agent_pos = self._sample_circle(
                n_initial_states, 
                r_max=agent_init_pos_range[1], 
                r_min=agent_init_pos_range[0], 
                centroid=self.origin)
        else:
            agent_pos = np.tile(self.origin, (n_initial_states, 1))           

        block_pos = self._sample_circle(
            n_initial_states, 
            r_max=block_init_pos_range[1], 
            r_min=block_init_pos_range[0], 
            centroid=self.origin)
        
        
        block_o = (self.rng.uniform(size=(n_initial_states, 1))
                       * 2 * np.pi - np.pi)
        
        return np.concatenate([agent_pos, block_pos, block_o], axis=1)
    
    def _sample_circle(
            self, 
            n_samples: int, 
            r_max: float, 
            r_min: float = 0.0,
            centroid: np.ndarray = None) -> np.ndarray:
        """
        Sample points on a circle or annulus in 2D.

        Parameters
        ----------
        n_samples : int
            Number of samples to generate.
        r_max : float
            Outer radius.
        r_min : float, optional
            Inner radius. If not provided, the inner radius is 0 (circle).
        centroid : np.ndarray, optional
            Centroid of the circle. If not provided, the centroid is [0, 0].
        
        Returns
        -------
        np.ndarray
            Array of shape (n_samples, 2) containing the coordinates of the 
            samples.
        """
        if centroid is None:
            centroid = np.array([0, 0])
        
        r = self.rng.uniform(low=0, high=1, size=n_samples)
        r = np.sqrt(r * (r_max**2 - r_min**2) + r_min**2)
        theta = self.rng.uniform(low=0, high=2*np.pi, size=n_samples)

        # Convert to cartesian coordinates and integer as pixel coordinates
        x = (r * np.cos(theta)).astype(int) + centroid[0]
        y = (r * np.sin(theta)).astype(int) + centroid[1]

        return np.stack([x, y], axis=1)
    
    def _compute_origin(self) -> None:
        """
        Compute the origin of the end-effector.
        """
        if self._config.window_size_centre:
            centre = self._config.window_size_check_value // 2
            self.origin = np.array([centre, centre])
        else:
            self.origin = np.array([0, 0])
        return None

class PushTFormatModifier(PushTDatasetModifier):
    """
    Takes a dataset in the original format and modifies it to the ReplayBuffer 
    format used by the DiffusionPolicy dataloader.

    Two things are done:
    - The dataset is changed from hdf5 to a zarr format. Also the keys are 
        inverted, i.e. the episode and the content of the episode are inverted. 
    - Second, the normalisation statistics are calculated using the Normalizer
        class and are saved as an object. Both gaussian and limit normalisation
        statistics are saved.
    """
    def __init__(self,
                 config: PushTDatasetGenConfig) -> None:
        # Initialise the base class
        super().__init__(config)
        
        return None
    
    def _update_data_format_from_legacy(
            self,
            obs_dict: dict[str, npt.NDArray[np.float64]],
            action_dict: dict[str, npt.NDArray[np.float64]]) -> None:
        """
        Modify the data according to the config. It takes the data in the legacy
        """
        # Container for the modified data
        modified_obs_dict = {}
        modified_action_dict = {}

        # Loop over all episodes
        for episode, obs_data, action_data in zip(
                obs_dict.keys(), obs_dict.values(), action_dict.values()):
            
            # Get parsed obs using the parser
            new_obs_data = self.parser.get_parsed_obs(obs_data)

            # Invert parsed obs back into arrays
            update_from_legacy_format_data = self.parser.get_inverse_parsed_obs(
                new_obs_data)

            # Store the new obs data
            modified_obs_dict[episode] = update_from_legacy_format_data
            
            # Action data is not modified
            modified_action_dict[episode] = action_data

        return modified_obs_dict, modified_action_dict
    
    def _load_data(
        self,
        **kwargs) -> tuple[dict[str, npt.NDArray[np.float64]],
                           dict[str, npt.NDArray[np.float64]]]:
        """
        Handle which load data function to use.
        """
        if self._config.legacy_load_data:
            obs_dict, action_dict = self._load_data_legacy()

            # Transform data into the correct format
            obs_dict, action_dict = self._update_data_format_from_legacy(
                obs_dict, action_dict)
        else:
            obs_dict, action_dict = super(
                PushTDatasetModifier, self)._load_data(**kwargs)
            
        return obs_dict, action_dict
    
    def generate_and_save_data(self) -> None:
        """
        Overwrite the base class method to generate and save the data in the
        correct format.
        """
        #####################################
        # Training and validation data
        #####################################
        # Load the data
        obs_dict, action_dict = self._load_data()

        # New file paths
        new_data_file_name = (self.dataset_id + '_demonstration_data' + '.zarr')
        new_data_file_path = self._save_folder / new_data_file_name
        
        dataset_sample_path = (self._save_folder 
                               / (self.dataset_id + '_dataset_sample.txt'))
        
        # Create a replay buffer instance
        replay_buffer = ReplayBuffer.create_from_path(new_data_file_path, 
                                                      mode='w')
        
        # Save sample file
        save_idx = 2
        with open(dataset_sample_path, 'w') as f:
            with np.printoptions(precision=4, threshold=1000000):
                for i in range(save_idx):
                    episode = f'episode_{i:04d}'
                    action = action_dict[episode]
                    obs = obs_dict[episode]
                    f.write(f'Episode: {episode}\n')
                    f.write(f'Observation:\n{obs}\n')
                    f.write(f'Action:\n{action}\n')
                    f.write('\n')
                del i, episode, action, obs
        
        # Copy the data into the replay buffer
        eps_list = []
        for episode, obs_data, action_data in zip(
                obs_dict.keys(), obs_dict.values(), action_dict.values()):
            eps_list.append((episode, obs_data, action_data))
        # Sort the eps list 
        # eps_list.sort(key=lambda entry: int(entry.split("_")[-1]))
        eps_list.sort(key=lambda entry: int(entry[0].split("_")[-1]))
        
        for _, obs_data, action_data in eps_list:
            data_dict = {
                'obs': obs_data,
                'action': action_data,
            }
            # Data is automatically saved
            replay_buffer.add_episode(data_dict, compressors='disk')

        # Fit a normalizer and save the state dict
        # Normalisation stats file names
        norm_stats_path_pkl = (self._save_folder 
                               / (self.dataset_id + '_normalisation_stats.pkl'))
        norm_stats_path_txt = (self._save_folder
                               / (self.dataset_id + '_normalisation_stats.txt'))
        
        # Get data in the correct format for the normalizer
        replay_data = dict()
        replay_data['obs'] = replay_buffer['obs']
        replay_data['action'] = replay_buffer['action']

        # Fit the normalizers
        normalisers = dict()
        # Limits normalizer
        limits_normalizer = LinearNormalizer()
        limits_normalizer.fit(replay_data, last_n_dims=1, mode='limits')
        normalisers['limits'] = limits_normalizer.state_dict()
        # Gaussian normalizer
        gaussian_normalizer = LinearNormalizer()
        gaussian_normalizer.fit(replay_data, last_n_dims=1, mode='gaussian')
        normalisers['gaussian'] = gaussian_normalizer.state_dict()

        # Save the normalisation statistics
        with open(norm_stats_path_pkl, 'wb') as f:
            pickle.dump(normalisers, f)

        with open(norm_stats_path_txt, 'w') as f:
            f.write('Limits Normalization Statistics:\n')
            f.write(write_parameter_dict_to_str(limits_normalizer.params_dict))
            f.write('\n')
            f.write('Gaussian Normalization Statistics:\n')
            f.write(write_parameter_dict_to_str(gaussian_normalizer.params_dict))

        #####################################
        # Test data
        #####################################

        test_obs_dict, test_action_dict = self._load_data(
            load_test_data=True, load_training_data=False)
        
        # New file paths
        new_test_data_file_name = (self.dataset_id + '_test_demonstration_data' 
                                   + '.zarr')
        new_test_data_file_path = self._save_folder / new_test_data_file_name

        # Create a replay buffer instance
        replay_buffer_test = ReplayBuffer.create_from_path(
            new_test_data_file_path, mode='w')
        
        # Copy the data into the replay buffer
        eps_list = []
        for episode, obs_data, action_data in zip(
                test_obs_dict.keys(), test_obs_dict.values(),
                test_action_dict.values()):
            eps_list.append((episode, obs_data, action_data))
        # Sort the eps list
        # eps_list.sort(key=lambda entry: int(entry.split("_")[-1]))
        eps_list.sort(key=lambda entry: int(entry[0].split("_")[-1]))

        for _, obs_data, action_data in eps_list:
            data_dict = {
                'obs': obs_data,
                'action': action_data,
            }
            # Data is automatically saved
            replay_buffer_test.add_episode(data_dict, compressors='disk')
        
        # Fit a normalizer and save the state dict
        # Normalisation stats file names
        norm_stats_path_pkl = (
            self._save_folder 
            / (self.dataset_id + '_test_normalisation_stats.pkl'))
        norm_stats_path_txt = (
            self._save_folder
            / (self.dataset_id + '_test_normalisation_stats.txt'))
        
        # Get data in the correct format for the normalizer
        replay_data_test = dict()
        replay_data_test['obs'] = replay_buffer_test['obs']
        replay_data_test['action'] = replay_buffer_test['action']

        # Fit the normalizers
        normalisers = dict()
        # Limits normalizer
        limits_normalizer = LinearNormalizer()
        limits_normalizer.fit(replay_data_test, last_n_dims=1, mode='limits')
        normalisers['limits'] = limits_normalizer.state_dict()
        # Gaussian normalizer
        gaussian_normalizer = LinearNormalizer()
        gaussian_normalizer.fit(replay_data_test, last_n_dims=1, 
                                mode='gaussian')
        normalisers['gaussian'] = gaussian_normalizer.state_dict()

        # Save the normalisation statistics
        with open(norm_stats_path_pkl, 'wb') as f:
            pickle.dump(normalisers, f)
        
        with open(norm_stats_path_txt, 'w') as f:
            f.write('Limits Normalization Statistics:\n')
            f.write(write_parameter_dict_to_str(limits_normalizer.params_dict))
            f.write('\n')
            f.write('Gaussian Normalization Statistics:\n')
            f.write(
                write_parameter_dict_to_str(gaussian_normalizer.params_dict))

        #####################################
        # Copy the initial states files
        #####################################
        
        # Copy trainval
        self._initial_states_copy_util(file_name_postfix='trainval')
        # Copy Val no traj
        self._initial_states_copy_util(file_name_postfix='val_no_expert')
        # Copy OOD
        if self._config.n_ood_datasets == 1:
            self._initial_states_copy_util(file_name_postfix='test')
        else:
            for i in range(self._config.n_ood_datasets):
                self._initial_states_copy_util(file_name_postfix=f'test_{i}')

        # Save the config
        self._save_config()

        # Save the config changes as text file
        self._save_config_changes()

        return None