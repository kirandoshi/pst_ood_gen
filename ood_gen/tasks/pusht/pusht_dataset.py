import logging

import numpy as np
import h5py
import torch

from ood_gen.base_dataset import OodGenDatasetBase
from ood_gen.configuration import PushTDatasetConfig

logger = logging.getLogger(__name__)

class PushTDataset(OodGenDatasetBase):
    """
    Dataset class for the assembly task.
    """
    def __init__(
            self,
            config: PushTDatasetConfig,
            **kwargs) -> None:
        # Call the base class init
        super().__init__(config, **kwargs)

        self._data_folder_name = 'pusht'

        # Set folder from which to load the data
        self._set_load_folder()

        # Check if the config matches the config with which the dataset was
        # generated
        excluded_keys = []
        self._check_config_against_dataset(
            self.config.dataset_id, self._data_folder_name, excluded_keys)
        
        # Load the data
        if self.config.legacy_data_loading:
            data = self._load_data_legacy()
        else:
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

    def _load_data(self) -> tuple[np.ndarray, np.ndarray]:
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
            # Need to sort the episodes by their number, else the order is
            # episode_0, episode_1, episode_10, episode_11, ..., episode_2, ...
            # which is not what we want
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
    
    def _load_data_legacy(self) -> tuple[np.ndarray, np.ndarray]:
        """
        LEGACY FUNCTION
        Keeps the old way of loading the data for backwards compatibility.
        The flag self.legacy_data_loading has to be set to True to use this
        function.
        In the config it is set to True by default, as older configs do not
        set this value.

        Loads the data from the disk.

        In the legacy version some logic for making the data in hdf5 files 
        compatible with the format to be used in training was implemented in 
        this function. This is not the case anymore, as the data is now stored
        in the correct format. The creation of these files is done by 
        modification logic.
        """         
        # Load data from disk
        file_name = (self.config.dataset_id + '_demonstration_data' + '.hdf5')
        data_path = self._load_folder / file_name
        with h5py.File(data_path, 'r') as f:
            # Need to sort the episodes by their number, else the order is
            # episode_0, episode_1, episode_10, episode_11, ..., episode_2, ...
            # which is not what we want
            # The lambda function extracts the episode number from the string 
            # and converts it to an integer, this is then used to sort the
            # dict keys
            for i, episode in enumerate(sorted(f, key=lambda entry: int(entry.split("_")[-1]))):
                if i == 0:
                    keypoint = f[episode]['keypoint'][:].reshape(-1, 1, 18).squeeze()
                    state = f[episode]['state'][:]
                    state = self._resolve_state_legacy(state)
                    goal_vector = f[episode].get('goal_vector', None)
                        
                    if self.config.no_keypoint:
                        obs = state
                    else:
                        obs = np.concatenate((keypoint, state), axis=1)
                    if self.config.normalised_static_point_vector and goal_vector is not None:
                        obs = np.concatenate((obs, goal_vector), axis=1)
                    actions = f[episode]['action'][:]
                    ep_markers = np.zeros(obs.shape[0])
                else:
                    keypoint = f[episode]['keypoint'][:].reshape(-1, 1, 18).squeeze()
                    state = f[episode]['state'][:]
                    state = self._resolve_state_legacy(state)
                    goal_vector = f[episode].get('goal_vector', None)

                    # Concatenate obs components depending on settings
                    if self.config.no_keypoint:
                        curr_obs = state
                    else:
                        curr_obs = np.concatenate((keypoint, state), axis=1)

                    if self.config.normalised_static_point_vector and goal_vector is not None:
                        curr_obs = np.concatenate((curr_obs, goal_vector), axis=1)

                    # Add to obs vector
                    obs = np.concatenate((obs, curr_obs), axis=0)

                    actions = np.concatenate((actions, f[episode]['action'][:]))
                    ep_markers = np.concatenate(
                        (ep_markers, 
                         (np.ones(f[episode][self.obs_type].shape[0])) 
                          * i))

        return obs, actions, ep_markers
    
    def _resolve_state_legacy(self,
            state: np.ndarray) -> np.ndarray:
        """
        Resolves the state into the correct format.
        """
        if self.config.include_obj_pos_in_obs and self.config.include_obj_ori_in_obs:
            state = state
        elif self.config.include_obj_pos_in_obs:
            state = state[:, :4]
        elif self.config.include_obj_ori_in_obs:
            agent_pos = state[:, :2]
            obj_ori = state[:, 4]
            state = np.concatenate((agent_pos, obj_ori.reshape(-1, 1)), axis=1)
        else:
            state = state[:, :2]

        return state
    
    def __len__(self) -> int:
        """
        Returns the length of the dataset. Required by PyTorch.
        """
        # Length is the number of episodes times steps per episode
        return self.dataset_len
    
    def __getitem__(
            self,
            index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns the observation and action data at the given index. Required by 
        PyTorch.
        """
        obs = torch.tensor(self.obs[index], dtype=torch.float32)
        action = torch.tensor(self.actions[index], dtype=torch.float32)

        return (obs, action)