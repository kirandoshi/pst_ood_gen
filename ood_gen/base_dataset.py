from typing import List, Tuple
import logging
import pickle
import numpy as np
import numpy.typing as npt
from dataclasses import asdict
from pathlib import Path

from torch.utils.data import Dataset

from ood_gen.configuration import DatasetConfigProtocol
from ood_gen.utils.setup_normaliser import setup_normaliser
from ood_gen.models.diffusion_policy.normalizer import LinearNormalizer
from ood_gen.utils.utils import (get_project_root, DataclassType)
from ood_gen.utils.write_parameter_dict_to_str import (
    write_parameter_dict_to_str)
logger = logging.getLogger(__name__)

class OodGenDatasetBase(Dataset):
    """
    Base dataset class which contains common functions for all datasets.

    These common functions are:
    _check_config_against_dataset
        Check if the config matches the config with which the dataset was 
        generated.
    
    _normalize_data
        Normalize the data using the mean and std values provided in the config.
    
    _split_data [optional]
        Split the data into training and validation data in the case where 
        training and validation data are combined in one file.
    """
    def __init__(
            self,
            config: DatasetConfigProtocol | DataclassType,
            general_seed: int = 0) -> None:
        # Set the configuration
        self.config = config

        # Set a random number generator
        # Use general seed and not config seed because config seed is the one 
        # used to generate the dataset and is not otherwise used
        self._rng = np.random.default_rng(general_seed)
        self._general_seed = general_seed
        
        self._data_folder_name: str = None

        return None
    
    def _set_load_folder(self) -> None:
        """
        Set the folder from which to load the data.
        """
        # Only set if the load folder is not already set
        if self.__dict__.get('_load_folder') is not None:
            logger.info('Load folder already set.')
            return None
        
        # If the load_data_time_stamp is set, set the corresponding folder
        project_root = get_project_root()
        _load_folder = (project_root / 'data' / self._data_folder_name
                        / self.config.dataset_id)
        if _load_folder.exists():
            self._load_folder = _load_folder
        elif _load_folder.parent.exists():
            self._load_folder = _load_folder.parent
        else:
            raise ValueError('Data folder not found.')

        self._data_folder_name: str = None

        return None
    
    def get_load_folder(self) -> Path:
        """
        Returns the load folder.
        """
        return self._load_folder

    def _check_config_against_dataset(
            self,
            dataset_id: str,
            dataset_folder_name: str,
            exclude_keys: List = []) -> None:
        """
        Base config check function.

        Ensures that the dataset that is being specified with the dataset_id has
        the same settings when it was generated as the settings that are passed 
        in the config.

        Allowes certain keys to be excluded if necessary. Can be inherited to
        expand functionality.

        Parameters
        ----------
        dataset_id : str
            The id of the dataset which is being checked.
        dataset_folder_name : str
            The name of the folder in which the dataset is stored.
        exclude_keys : List, optional
            List of keys which should be excluded from the check, by default 
            empty ([]).
        """
        # Load the config which was used to generate the dataset
        file_name = (dataset_id + '_config.pkl')
        config_path = self._load_folder / file_name
        with open(config_path, 'rb') as f:
            dataset_generator_config = pickle.load(f)
        
        # Check if the settings are the same
        current_config_dict = asdict(self.config)

        for key, value in current_config_dict.items():
            if (key in dataset_generator_config.keys() and 
                    key not in exclude_keys):
                if not value == dataset_generator_config[key]:
                    raise ValueError('Config does not match the config with '
                                     'which the dataset was generated. '
                                     f'Key: {key}, '
                                     f'Config value: {value}, '
                                     f'Dataset generation value: '
                                     f'{dataset_generator_config[key]}.')

        return None
    
    def _split_data(
            self, 
            data: Tuple[npt.NDArray, npt.NDArray, npt.NDArray]) -> Tuple:
        """
        Basic function to split a dataset with combined training and validation
        data into training and validation data.
        
        Parameters
        ----------
        data : Tuple
            Tuple containing the observation, action and episode marker data.
        """
        obs, actions, ep_markers = data
        if self.config.phase == 'train':
            # All entries in the training dataset
            train_entries = ep_markers < self.config.n_training_episodes 

            # Subsample if specified
            if self.config.max_train_episodes is not None:
                if (self.config.max_train_episodes 
                        > self.config.n_training_episodes):
                    raise ValueError('Max train episodes cannot be larger than '
                                     'the number of training episodes.')
                # Only sample from the training episodes
                sampled_ep_markers = self._rng.choice(
                    self.config.n_training_episodes, 
                    size=self.config.max_train_episodes, 
                    replace=False)
                
                # Mask to get the entries which are sampled from the training
                # episodes
                train_entries = np.isin(ep_markers, sampled_ep_markers)

            obs = obs[train_entries]
            actions = actions[train_entries]
            ep_markers = ep_markers[train_entries]

            assert ep_markers[-1] < self.config.n_training_episodes, \
                'Last episode marker is not in the training set.'
        elif self.config.phase == 'validation':
            valid_entries = (ep_markers >= self.config.n_training_episodes) & \
                                (ep_markers < self.config.n_training_episodes + 
                                 self.config.n_validation_episodes)
            obs = obs[valid_entries]
            actions = actions[valid_entries]
            ep_markers = ep_markers[valid_entries]

            assert ep_markers[0] >= self.config.n_training_episodes, \
                'First episode marker is not in the validation set.'
            assert ep_markers[-1] < self.config.n_training_episodes + \
                     self.config.n_validation_episodes, \
                'Last episode marker is not in the validation set.'
            assert ep_markers[-1] == self.config.n_training_episodes + \
                        self.config.n_validation_episodes - 1, \
                'Last episode marker does not match the correct number of ' \
                'validation episodes.' \
                f'Last episode marker: {ep_markers[-1]}, ' \
                f'Correct number of validation episodes: ' \
                f"""{(self.config.n_training_episodes              
                    + self.config.n_validation_episodes 
                    - 1)}."""
        elif self.config.phase == 'test':
            obs = None
            actions = None
            ep_markers = None
        else:
            raise ValueError('Phase must be either "train", "validataion" or '
                             '"test".')
        
        if obs is not None:
            self.dataset_len = obs.shape[0]
        else:
            self.dataset_len = 0

        return obs, actions, ep_markers
    
    def _setup_normaliser(
            self,
            dataset_id: str,
            dataset_folder_name: str
    ) -> None:
        """
        Normalisation data can either be provided in the config, be loaded 
        from the dataset folder as a pickle file or fitted to the currently 
        loaded dataset. If no option is provided, the data is not normalised.

        If provided in config and as a load file, the data from the config is 
        used in the legacy mode and an error is raised in the new mode.
        """
        if self.config.fit_normaliser_at_runtime:
            assert self.config.load_obs_norm_stats is False, (
                'Normalisation statistics cannot be loaded from file and '
                'fitted at runtime.')
            assert self.config.load_action_norm_stats is False, (
                'Normalisation statistics cannot be loaded from file and '
                'fitted at runtime.')
            normaliser = self._fit_normaliser()
        else:                
            normaliser = setup_normaliser(
                self.config, dataset_id, self._load_folder, logger)
        
        self._normaliser = normaliser

        # Print the normaliser statistics
        self._print_normaliser_stats()
        
        return None
    
    def _fit_normaliser(self) -> LinearNormalizer:
        """
        Needs to be implemented in the derived class.
        """
        raise NotImplementedError('The _fit_normaliser method needs to be '
                                  'implemented in the derived class.')
    
    def _print_normaliser_stats(self) -> None:
        """
        Print the normaliser statistics.
        """
        logger.info('Normaliser statistics:')
        logger.info('\n'
                    +write_parameter_dict_to_str(self._normaliser.params_dict))

        return None
    
    def get_normaliser(self) -> LinearNormalizer:
        """
        Returns the normaliser.
        """
        return self._normaliser
    
    def _normalize_data(
            self,
            obs: npt.NDArray, 
            actions: npt.NDArray,
            ep_markers: npt.NDArray,
            tolerance: float = 1e-2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Normalizes the data.

        Parameters
        ----------
        obs : npt.NDArray
            The observation data.
        actions : npt.NDArray
            The action data.
        ep_markers : npt.NDArray
            The episode marker data.
        tolerance : float, optional
            Tolerance for the check between the measured and set values, by
            default 1e-2.
        """
        normalize_obs = True
        normalize_actions = True

        if self.config.phase == 'test':
            # Skip all because the below values are none in test phase
            return obs, actions, ep_markers
        
        # Compare the normalisation statistics
        if self.config.normalisation_mode == 'gaussian':
            set_obs_norm_stat_1 = (
                self._normaliser.params_dict['obs']['input_stats']['mean']
                ).numpy()
            set_obs_norm_stat_2 = (
                self._normaliser.params_dict['obs']['input_stats']['std']
                ).numpy()
            
            # First check if it is set to a unitary zero mean one std 
            if (set_obs_norm_stat_1.shape[0] == 1 
                    and set_obs_norm_stat_2.shape[0] == 1):
                if set_obs_norm_stat_1 == 0 and set_obs_norm_stat_2 == 1:
                    normalize_obs = False
            
            set_action_norm_stat_1 = (
                self._normaliser.params_dict['action']['input_stats']['mean']
                ).numpy()
            set_action_norm_stat_2 = (
                self._normaliser.params_dict['action']['input_stats']['std']
                ).numpy()
            
            # First check if it is set to a unitary zero mean one std
            if (set_action_norm_stat_1.shape[0] == 1 
                    and set_action_norm_stat_2.shape[0] == 1):
                if set_action_norm_stat_1 == 0 and set_action_norm_stat_2 == 1:
                    normalize_actions = False
            
        elif self.config.normalisation_mode == 'limits':
            set_obs_norm_stat_1 = (
                self._normaliser.params_dict['obs']['input_stats']['min']
                ).numpy()
            set_obs_norm_stat_2 = (
                self._normaliser.params_dict['obs']['input_stats']['max']
                ).numpy()

            # First check if it is set to a -1 to 1 normalisation
            if (set_obs_norm_stat_1.shape[0] == 1 
                    and set_obs_norm_stat_2.shape[0] == 1):
                if set_obs_norm_stat_1 == -1 and set_obs_norm_stat_2 == 1:
                    normalize_obs = False
            
            set_action_norm_stat_1 = (
                self._normaliser.params_dict['action']['input_stats']['min']
                ).numpy()
            set_action_norm_stat_2 = (
                self._normaliser.params_dict['action']['input_stats']['max']
                ).numpy()
            
            # First check if it is set to a -1 to 1 normalisation
            if (set_action_norm_stat_1.shape[0] == 1 
                    and set_action_norm_stat_2.shape[0] == 1):
                if set_action_norm_stat_1 == -1 and set_action_norm_stat_2 == 1:
                    normalize_actions = False
        else:
            raise ValueError('Normalisation mode not supported.')
        
        # Only do checks if normalisation is enabled
        if normalize_obs:
            # First check the size of the given mean and std values
            obs_size = obs.shape[1]
            # Statistic to check depends on the normalisation mode
            if self.config.normalisation_mode == 'gaussian':
                measured_obs_stat_1 = np.mean(obs, axis=0)
                measured_obs_stat_2 = np.std(obs, axis=0)
                stat_1_name = 'mean'
                stat_2_name = 'std'
            elif self.config.normalisation_mode == 'limits':
                measured_obs_stat_1 = np.min(obs, axis=0)
                measured_obs_stat_2 = np.max(obs, axis=0)
                stat_1_name = 'min'
                stat_2_name = 'max'
            else:
                raise ValueError('Normalisation mode not supported.')
            
            # Allow either equal size or size of mean and std values being 1
            if set_obs_norm_stat_1.shape[0] == 1:
                set_obs_norm_stat_1 = np.repeat(set_obs_norm_stat_1, obs_size)
            elif set_obs_norm_stat_1.shape[0] != obs_size:
                raise ValueError(f'Size of set observation {stat_1_name} does '
                                    'not match observation size. '
                                    f'Set observation {stat_1_name} size: '
                                    f'{set_obs_norm_stat_1.shape[0]}, '
                                    f'Observation size: {obs_size}.')
            
            if set_obs_norm_stat_2.shape[0] == 1:
                set_obs_norm_stat_2 = np.repeat(set_obs_norm_stat_2, obs_size)
            elif set_obs_norm_stat_2.shape[0] != obs_size:
                raise ValueError(f'Size of set observation {stat_2_name} does '
                                    'not match observation size. '
                                    f'Set observation {stat_2_name} size: '
                                    f'{set_obs_norm_stat_2.shape[0]}, '
                                    f'Observation size: {obs_size}.')

            # Compare measured and set values 
            if not np.allclose(measured_obs_stat_1, 
                               set_obs_norm_stat_1, 
                               atol=tolerance):
                logger.warning(f'Measured observation {stat_1_name} '
                               'significantly differs from set value.')
                logger.warning(f'Measured observation {stat_1_name}: '
                               f'{measured_obs_stat_1}')
                logger.warning(f'Set observation {stat_1_name}: '
                               f'{set_obs_norm_stat_1}')
                logger.warning(f'Difference: '
                               f'{measured_obs_stat_1 - set_obs_norm_stat_1}')
            
            if not np.allclose(measured_obs_stat_2,
                               set_obs_norm_stat_2,
                               atol=tolerance):
                logger.warning(f'Measured observation {stat_2_name} '
                                'significantly differs from set value.')
                logger.warning(f'Measured observation {stat_2_name}: '
                               f'{measured_obs_stat_2}')
                logger.warning(f'Set observation {stat_2_name}: '
                               f'{set_obs_norm_stat_2}')
                logger.warning(f'Difference: '
                               f'{measured_obs_stat_2 - set_obs_norm_stat_2}')

        if normalize_actions:
            # First check the size of the given mean and std values
            action_size = actions.shape[1]
            # Statistic to check depends on the normalisation mode
            if self.config.normalisation_mode == 'gaussian':
                measured_action_stat_1 = np.mean(actions, axis=0)
                measured_action_stat_2 = np.std(actions, axis=0)
                stat_1_name = 'mean'
                stat_2_name = 'std'
            elif self.config.normalisation_mode == 'limits':
                measured_action_stat_1 = np.min(actions, axis=0)
                measured_action_stat_2 = np.max(actions, axis=0)
                stat_1_name = 'min'
                stat_2_name = 'max'
            else:
                raise ValueError('Normalisation mode not supported.')
            
            # Allow either equal size or size of mean and std values being 1
            if set_action_norm_stat_1.shape[0] == 1:
                set_action_norm_stat_1 = np.repeat(set_action_norm_stat_1, 
                                                   action_size)
            elif set_action_norm_stat_1.shape[0] != action_size:
                raise ValueError(f'Size of set action {stat_1_name} does not '
                                'match action size. '
                                f'Set action {stat_1_name} size: '
                                f'{set_action_norm_stat_1.shape[0]}, '
                                f'Action size: {action_size}.')
            
            if set_action_norm_stat_2.shape[0] == 1:
                set_action_norm_stat_2 = np.repeat(set_action_norm_stat_2, 
                                                   action_size)
            elif set_action_norm_stat_2.shape[0] != action_size:
                raise ValueError(f'Size of set action {stat_2_name} does not '
                                'match action size. '
                                f'Set action {stat_2_name} size: '
                                f'{set_action_norm_stat_2.shape[0]}, '
                                f'Action size: {action_size}.')
            
            # Compare measured and set values
            if not np.allclose(measured_action_stat_1, 
                               set_action_norm_stat_1, 
                               atol=tolerance):
                logger.warning(f'Measured action {stat_1_name} significantly '
                               'differs from set value.')
                logger.warning(f'Measured action {stat_1_name}: '
                               f'{measured_action_stat_1}')
                logger.warning(f'Set action {stat_1_name}: '
                               f'{set_action_norm_stat_1}')
                logger.warning(f'Difference: '
                    f'{measured_action_stat_1 - set_action_norm_stat_1}')
                
            if not np.allclose(measured_action_stat_2,
                                 set_action_norm_stat_2,
                                 atol=tolerance):
                logger.warning(f'Measured action {stat_2_name} significantly '
                                'differs from set value.')
                logger.warning(f'Measured action {stat_2_name}: '
                                f'{measured_action_stat_2}')
                logger.warning(f'Set action {stat_2_name}: '
                                f'{set_action_norm_stat_2}')
                logger.warning(f'Difference: '
                f'{measured_action_stat_2 - set_action_norm_stat_2}')
        
        normalised_data = self._normaliser.normalize(
            {'obs': obs, 'action': actions})
        obs = (normalised_data['obs']).numpy()
        actions = (normalised_data['action']).numpy()

        self.final_obs_mean = np.mean(obs, axis=0)
        self.final_obs_std = np.std(obs, axis=0)
        self.final_obs_min = np.min(obs, axis=0)
        self.final_obs_max = np.max(obs, axis=0)
        self.final_action_mean = np.mean(actions, axis=0)
        self.final_action_std = np.std(actions, axis=0)
        self.final_action_min = np.min(actions, axis=0)
        self.final_action_max = np.max(actions, axis=0)

        # Log final data statistics
        logger.info('Final data statistics:')
        if self.config.normalisation_mode == 'gaussian':
            logger.info('Obs Mean:')
            logger.info(self.final_obs_mean)
            logger.info('Obs Std:')
            logger.info(self.final_obs_std)
            logger.info('Action Mean:')
            logger.info(self.final_action_mean)
            logger.info('Action Std:')
            logger.info(self.final_action_std)
        elif self.config.normalisation_mode == 'limits':
            logger.info('Obs Min:')
            logger.info(self.final_obs_min)
            logger.info('Obs Max:')
            logger.info(self.final_obs_max)
            logger.info('Action Min:')
            logger.info(self.final_action_min)
            logger.info('Action Max:')
            logger.info(self.final_action_max)
        else:
            raise ValueError('Normalisation mode not supported.')
        
        return obs, actions, ep_markers