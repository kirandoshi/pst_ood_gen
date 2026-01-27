import torch
import logging
import numpy as np

from ood_gen.diffusion_policy_additional.utils import dict_apply
from ood_gen.diffusion_policy_additional.replay_buffer import (
    ReplayBuffer)
from ood_gen.diffusion_policy_additional.sampler import (
    SequenceSampler, downsample_mask, get_val_mask_non_random)
from ood_gen.base_dataset import OodGenDatasetBase
from ood_gen.configuration import PushTDatasetConfig
from ood_gen.tasks.pusht.pusht_parser import PushtParser
from ood_gen.models.diffusion_policy.normalizer import LinearNormalizer

logger = logging.getLogger(__name__)

class PushTTrajectoryDataset(OodGenDatasetBase):
    def __init__(self, 
            config: PushTDatasetConfig,
            **kwargs
            ):
        super().__init__(config, **kwargs)

        ######################################################
        # Modifications OODGen
        self._data_folder_name = 'pusht'

        obs_key = 'obs'
        action_key = 'action'

        # Make dataset path
        self._set_load_folder()
        file_name = (self.config.dataset_id + '_demonstration_data' + '.zarr')
        data_path = (self._load_folder / file_name)
        zarr_path = data_path
        ######################################################

        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, keys=[obs_key, action_key])
        
        ######################################################
        # Modifications OODGen
        # Compute validation ratio
        n_training_eps = config.n_training_episodes
        n_validation_eps = config.n_validation_episodes
        seed = self._general_seed
        ######################################################

        val_mask = get_val_mask_non_random(
            n_training_episodes=n_training_eps,
            n_validation_episodes=n_validation_eps)

        train_mask = ~val_mask
        if config.max_train_episodes is not None:
            train_mask = downsample_mask(
                mask=train_mask, 
                max_n=config.max_train_episodes, 
                seed=seed)
            logger.info(f'Downsampled training data to {np.sum(train_mask)} '
                        f'episodes.')
        else:
            logger.info(f'Not downsampling - using all training data.')
        
        ######################################################
        # Modifications OODGen
        # Select if train / validation / test
        if config.phase == 'train':
            current_mask = train_mask
        elif config.phase == 'validation':
            # When subsampling we don't want to increase the number
            # of validation episodes - therefore we used the fixed validation
            # mask and not the negative of the training mask.
            current_mask = val_mask
        elif config.phase == 'test':
            current_mask = None
        else:
            raise ValueError('Phase must be either "train", "validataion" or '
                             '"test".')

        if current_mask is None:
            self.sampler = None
        else:
            self.sampler = SequenceSampler(
                replay_buffer=self.replay_buffer, 
                sequence_length=config.horizon,
                pad_before=config.pad_before, 
                pad_after=config.pad_after,
                episode_mask=current_mask
                )
        
        self.obs_key = obs_key
        self.action_key = action_key
        self.current_mask = current_mask
        self.horizon = config.horizon
        self.pad_before = config.pad_before
        self.pad_after = config.pad_after

        # Check that traj dset specific config is not none
        assert self.horizon is not None, ('horizon not set in '
                                          'PushTDatasetConfig is not set!')
        assert self.pad_before is not None, ('pad_before not set in '
                                             'PushTDatasetConfig is not set!')
        assert self.pad_after is not None, ('pad_after not set in '
                                            'PushTDatasetConfig is not set!')

        ######################################################
        # Modifications OODGen
        ######################################################
        self.config = config

        # Set the anchor index
        self._anchor_idx = self.config.n_obs_steps - 1

        # Check if the config matches the config with which the dataset was
        # generated
        # Ignore as we are setting this at runtime
        excluded_keys = ['delta_action', 'ee_pose_used', 'ee_centric_frame',
                         'clipped_static_point_vector', 'clipped_region']
        self._check_config_against_dataset(
            self.config.dataset_id, self._data_folder_name, excluded_keys)
        
        self._parser = PushtParser(config)
        
        # Load the normalisation statistics
        self._setup_normaliser(
            self.config.dataset_id,
            self._data_folder_name)
        
        # Set parser to trajectory mode after normalisation
        self._parser.set_parse_trajectory_data(True)
        
    
    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer[self.action_key])
    
    def __len__(self) -> int:
        return len(self.sampler)
    
    def _fit_normaliser(self) -> LinearNormalizer:
        # TODO: This doesn't normalise over trajectories but over individual
        # transformed time-steps. This likely needs to be changed.
        data = self._sample_to_data(self.replay_buffer)
        normaliser = LinearNormalizer()
        normaliser.fit(data=data, last_n_dims=1, 
                       mode=self.config.normalisation_mode)
        return normaliser

    def _sample_to_data(self, sample):
        obs_parsed = self._parser.get_policy_adjusted_obs(
            sample[self.obs_key], anchor_idx=self._anchor_idx) # T, D_o
    
        action_parsed = self._parser.transform_action_env_policy(
            sample[self.action_key],
            sample[self.obs_key],
            anchor_idx=self._anchor_idx) # T, D_a
        data = {
            'obs': obs_parsed,
            'action': action_parsed,
        }
        return data

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        assert self._parser.get_parse_trajectory_data(), (
            'Parser must be set to parse trajectory data.')
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)

        torch_data = dict_apply(data, torch.from_numpy)
        
        obs = torch_data['obs']
        action = torch_data['action']
        return (obs, action)