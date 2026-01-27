import pickle
import logging
from dataclasses import asdict, dataclass

import h5py
import numpy as np
import numpy.typing as npt

from ood_gen.utils.utils import get_project_root, get_time_stamp_str

logger = logging.getLogger(__name__)

class BaseDatasetOperator:
    """
    Base class for all dataset generators and modifiers. 

    Mainly handles file operations and configuration handling.
    """
    def __init__(
            self,
            config: dataclass,
            task_name: str) -> None:
        """
        Parameters
        ----------
        config : dataclass
            Configuration for the data generation.
        """
        # All dataset operators have a config and required it to be set
        self._config = config

        # Potentially a dataset is loaded - in that case a previous config is
        # available
        self._prev_config = None

        # Set the task specific data folder name
        self._data_folder_name = task_name

        # Set the folder from which to load the data
        self._set_load_folder()

        # All dataset operators have a cleanser
        self._set_cleanser()

        # Cleanse the configuration
        # Default implementation is to do nothing
        # Subclasses can override this method to cleanse the configuration
        self._cleanse_config()

        # Set the folder in which to save the data
        self._set_save_folder()

        return None

    def _set_load_folder(self) -> None:
        """
        Set the folder from which to load the data.
        """
        # Only set the class variable if the configured object requires data
        # loading
        if self._config.load_data_time_stamp is None:
            logger.info('No data will be loaded.')
            return None
        
        # Only set if the load folder is not already set
        if self.__dict__.get('_load_folder') is not None:
            logger.info('Load folder already set.')
            return None
        
        # If the load_data_time_stamp is set, set the corresponding folder
        project_root = get_project_root()
        _load_folder = (project_root / 'data' / self._data_folder_name
                        / self._config.load_data_time_stamp)
        if _load_folder.exists():
            self._load_folder = _load_folder
        elif _load_folder.parent.exists():
            self._load_folder = _load_folder.parent
        else:
            raise ValueError('Data folder not found.')

        return None

    def _set_save_folder(self) -> None:
        """
        Set the folder in which to save the data.
        """
        # Only set the save folder if it is not already set
        if self.__dict__.get('_save_folder') is not None:
            logger.info('Save folder already set.')
            return None

        project_root = get_project_root()
        if self._config.custom_dataset_id is not None:
            time_stamp = self._config.custom_dataset_id
        else:
            time_stamp = get_time_stamp_str()
        self._save_folder = (project_root / 'data' / self._data_folder_name 
                             / time_stamp)
        if not self._save_folder.exists():
            self._save_folder.mkdir()

        self._time_stamp = time_stamp

        return None

    def _cleanse_config(self) -> None:
        """
        Cleanse the configuration.

        Default implementation is to do nothing.
        """
        return None

    def _set_cleanser(self) -> None:
        """
        Set the cleanser to use for cleansing the configuration.

        Default implementation is to use a dummy.

        Subclasses can override this method to use a different cleanser.
        """
        self._cleanser = None
        return None

    def _check_config(
        self,
        config: dataclass,
        exclude_keys: list = []) -> None:
        """
        Check that config matches the config with which the dataset was
        generated for the config values which are not allowed to change.

        The config values which must change are excluded from the check.

        Also save the config with which the dataset was generated to the object.
        """
        # Ensure that the config value of dataset to modify is set
        assert config.load_data_time_stamp is not None, \
            ('The config value for the dataset to modify is not set. '
             'If no new dataset is to be generated, the load_data_time_stamp '
             'value must be set.')

        cfg_load_file_name = (config.load_data_time_stamp + '_config.pkl')
        config_path = self._load_folder / cfg_load_file_name

        with open(config_path, 'rb') as f:
            dataset_generator_config = pickle.load(f)

        # Check if the settings are the same
        current_config_dict = asdict(config)

        for key, value in current_config_dict.items():
            if key in dataset_generator_config.keys():
                if key in exclude_keys:
                    continue
                if not value == dataset_generator_config[key]:
                    raise ValueError('Config does not match the config with '
                                     'which the dataset was generated. '
                                     f'Key: {key}, '
                                     f'Config value: {value}, '
                                     f'Dataset generation value: '
                                     f'{dataset_generator_config[key]}.')

        self._prev_config = dataset_generator_config

        return None

    def _save_config(self) -> None:
        dict_config = asdict(self._config)

        # Save config as text file
        save_path = self._save_folder / (self._time_stamp + '_config.txt')
        with open(save_path, 'w') as f:
            for key, value in dict_config.items():
                f.write(f'{key}: {value}\n')

        # Save config as dict
        save_path = self._save_folder / (self._time_stamp + '_config.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump(dict_config, f)

        return None

    def _load_data(
            self,
            load_training_data: bool = True,
            load_test_data: bool = False,
            **kwargs) -> tuple[dict[str, npt.NDArray[np.float64]],
                               dict[str, npt.NDArray[np.float64]]]:
        """
        Load the data from the dataset.

        Training data always needs to exist - therefore if it does not exist, an
        error is raised.

        Test data is optional - if it does not exist, a warning is raised.
        """
        # Load data from disk
        assert not (load_training_data and load_test_data), \
            'Only one of load_training_data and load_test_data can be True.'
        if load_training_data:
            file_name = (self._config.load_data_time_stamp +
                        '_demonstration_data.hdf5')
        elif load_test_data:
            file_name = (self._config.load_data_time_stamp +
                        '_test_demonstration_data.hdf5')
        else:
            raise ValueError('Either load_training_data or load_test_data '
                             'must be True.')

        file_path = self._load_folder / file_name

        # Check if the file exists
        if load_training_data:
            assert file_path.exists(), \
                f'The file {file_path} does not exist.'
        elif load_test_data:
            if not file_path.exists():
                logger.warning(f'Test data file {file_path} does not exist.')
                return []
        else:
            raise ValueError('Either load_training_data or load_test_data '
                             'must be True.')

        obs_dict = {}
        action_dict = {}

        with h5py.File(file_path, 'r') as f:
            for episode in f:
                action_dict[episode] = f[episode]['action'][:]
                obs_dict[episode] = f[episode]['obs'][:]

        return obs_dict, action_dict

    def _save_config_changes(
            self) -> None:
        """
        Save the changes in the config.
        """
        # Get the changes in the config
        config_changes = self._config_changes(self._config, self._prev_config)
        new_values = config_changes['new_values']
        prev_values = config_changes['prev_values']

        # Save the changes
        save_path = (self._save_folder
                     / (self._time_stamp + '_config_changes.txt'))
        with open(save_path, 'w') as f:
            f.write('Config changes:\n')
            for key, value in new_values.items():
                f.write(f'Key: {key}, New value: {value}, '
                        f'Previous value: {prev_values[key]}\n')

        return None

    def _config_changes(
            self,
            config: dataclass,
            prev_config: dict) -> dict:
        """
        Get the changes in the config.
        """
        config_dict = asdict(config)
        prev_config_dict = prev_config

        new_values = dict()
        prev_values = dict()

        for key, value in config_dict.items():
            if key not in prev_config_dict.keys():
                new_values[key] = value
                prev_values[key] = None
                continue
            if value != prev_config_dict[key]:
                new_values[key] = value
                prev_values[key] = prev_config_dict[key]

        return {'new_values': new_values, 'prev_values': prev_values}