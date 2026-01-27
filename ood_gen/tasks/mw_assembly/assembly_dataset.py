from typing import Tuple
import logging
import numpy as np
import h5py

import torch

from ood_gen.configuration import DatasetConfigProtocol
from ood_gen.base_dataset import OodGenDatasetBase
from .assembly_generator_configuration_cleanser \
    import AssemblyDatasetConfigurationCleanser

logger = logging.getLogger(__name__)

class AssemblyDataset(OodGenDatasetBase):
    """
    Dataset class for the assembly task.
    """
    def __init__(
            self, 
            config: DatasetConfigProtocol,
            **kwargs) -> None:
        # Call the base class init
        super().__init__(config, **kwargs)

        self._data_folder_name = 'mw_assembly'

        # Set folder from which to load the data
        self._set_load_folder()

        # Check if the config matches the config with which the dataset was
        # generated
        excluded_keys = AssemblyDatasetConfigurationCleanser(
            ).new_training_evaluation_excluded_values
        self._check_config_against_dataset(
            self.config.dataset_id, self._data_folder_name, excluded_keys)
        
        # Load the data
        data = self._load_data()

        # Split the data
        obs, actions, ep_markers = self._split_data(data)

        # Normalize the data
        self._setup_normaliser(
            self.config.dataset_id,
            self._data_folder_name)
        
        obs, actions, ep_markers = self._normalize_data(obs, actions, 
                                                        ep_markers)
        
        # Set the data
        self.obs = obs
        self.actions = actions
        self.ep_markers = ep_markers

        return None
    
    def _load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Loads the data from the disk.

        Assumes that the data is stored in the following format:
        - Each episode is stored in a group with the name 'episode_{i}'
        - Each group contains the following datasets:
            - 'state': The state of the environment at each timestep
            - 'action': The action taken at each timestep
        
        The data is stored in a hdf5 file.
        The state and the action dicts have values which can be directly used 
        for training (except for the normalisation).
        """         
        # Load data from disk
        file_name = (self.config.dataset_id + '_demonstration_data' + '.hdf5')
        data_path = self._load_folder / file_name
        with h5py.File(data_path, 'r') as f:
            # Safe guard to ensure the data is loaded in the correct order
            # The data should be stored in the {i:3d} format, thus as lon as
            # we have less than 1000 episodes, the order should be correct 
            # without sorting
            
            # The lambda function extracts the episode number from the string 
            # and converts it to an integer, this is then used to sort the
            # dict keys
            for i, episode in enumerate(sorted(f, key=lambda entry: int(entry.split("_")[-1]))):
                if i == 0:
                    states = f[episode]['obs'][:]
                    actions = f[episode]['action'][:]
                    ep_markers = np.zeros(states.shape[0])
                else:
                    states = np.concatenate((states, f[episode]['obs'][:]))
                    actions = np.concatenate((actions, f[episode]['action'][:]))
                    ep_markers = np.concatenate(
                        (ep_markers, 
                         (np.ones(f[episode]['obs'].shape[0])) 
                          * i))

        return states, actions, ep_markers
    
    def __len__(self) -> int:
        """
        Returns the length of the dataset. Required by PyTorch.
        """
        # Length is the number of episodes times steps per episode
        return self.dataset_len
    
    def __getitem__(
            self,
            index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns the observation and action data at the given index. Required by 
        PyTorch.
        """
        obs = torch.tensor(self.obs[index], dtype=torch.float32)
        action = torch.tensor(self.actions[index], dtype=torch.float32)

        return (obs, action)