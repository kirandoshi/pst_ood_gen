from typing import Tuple
import logging
import numpy.typing as npt
import numpy as np
from tqdm import tqdm
import torch

from ood_gen.configuration import DatasetConfigProtocol
from ood_gen.utils.utils import get_project_root
from ood_gen.base_dataset import OodGenDatasetBase
from ood_gen.diffusion_policy_additional.replay_buffer import (
    ReplayBuffer)
from ood_gen.diffusion_policy_additional.utils import dict_apply
from ood_gen.diffusion_policy_additional.sampler import (
    SequenceSampler, get_val_mask_non_random, downsample_mask, 
    get_val_mask_random_crl_impl)
from ood_gen.models.diffusion_policy.normalizer import LinearNormalizer
from ood_gen.parser import BaseParser

logger = logging.getLogger(__name__)


class OodGenTrajectoryDatasetBase(OodGenDatasetBase):
    """
    Base dataset class which contains common functions for all trajectory 
    datasets which are used to train models that predict action trajectories
    based on observation trajectories.

    The data in this dataset is not normalised - this is handled by the policy
    class interface to the model.
    """
    def __init__(
            self,
            config: DatasetConfigProtocol,
            set_mask: npt.ArrayLike | None = None,
            **kwargs) -> None:
        """
        Parameters
        ----------
        config : DatasetConfigProtocol
            The configuration for the dataset.
        set_mask : npt.ArrayLike | None, optional
            If not None, the mask to use for splitting the data into training
            and validation sets. If None, the mask needs to be generated using
            _split_data_mask. By default None.
        """
        
        # Call the base class init
        super().__init__(config, **kwargs)

        self._obs_key = 'obs'
        self._action_key = 'action'

        self._parser: BaseParser
        self.sampler : SequenceSampler
        
        if set_mask is not None:
            self._current_mask = set_mask
        else:
            self._current_mask = None
        
        # Set the get item function depending on whether the data transformation
        # is done on-the-fly or precomputed
        # This works because both approaches lead to the same data being 
        # returned
        if self.config.pre_compute_transformed_data:
            self._get_item_fn = self._get_item_pre_computed_data
        else:
            self._get_item_fn = self._get_item_transformations_on_the_fly


        return None
    
    def _load_data(self) -> ReplayBuffer:
        """
        Loads the data from the disk using the ReplayBuffer class.
        """         
        # Load data from disk
        file_name = (self.config.dataset_id + '_demonstration_data' + '.zarr')
        data_path = self._load_folder / file_name
        
        replay_buffer = ReplayBuffer.copy_from_path(
            data_path, keys=[self._obs_key, self._action_key])
        
        return replay_buffer
    
    def _get_item_pre_computed_data(
            self,
            index: int
        ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns the observation and action data at the given index.
        
        This uses pre-computed transformed data stored in self._all_data.
        """
        torch_data = self._all_data[index]

        obs = torch_data['obs']
        action = torch_data['action']

        return (obs, action)

    def _get_item_transformations_on_the_fly(
            self,
            index: int
        ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns the observation and action data at the given index. 
        
        This applies transformations on-the-fly. This will be slow when the 
        transformations are complex.
        """
        sample = self.sampler.sample_sequence(index)
        data = self._sample_to_data(sample)

        torch_data = dict_apply(data, torch.from_numpy)
        
        obs = torch_data['obs']
        action = torch_data['action']

        return (obs, action)
    
    def _setup_sampler(self) -> SequenceSampler | None:
        """
        Sets up the sampler for the dataset.
        """
        # Check that traj dset specific config entries are not None
        if self.config.horizon is None:
            raise ValueError('.horizon must be set in '
                             f'{type(self.config).__name__}.')
        if self.config.pad_before is None:
            raise ValueError('.pad_before must be set in '
                             f'{type(self.config).__name__}.')
        if self.config.pad_after is None:
            raise ValueError('.pad_after must be set in '
                             f'{type(self.config).__name__}.')
        
        assert hasattr(self, '_current_mask'), (
            'The mask variable needs to exist.')
        
        if self._current_mask is None:
            sampler = None
        else:
            sampler = SequenceSampler(
                replay_buffer=self.replay_buffer,
                sequence_length=self.config.horizon,
                pad_before=self.config.pad_before,
                pad_after=self.config.pad_after,
                episode_mask=self._current_mask)
        
        return sampler
    
    def _transform_all_data(self) -> None:
        """
        Transforms all data in the replay buffer using the sampler and parser.

        Stores the transformed data as a list of dictionaries in
        self._all_data. This shifts the computation cost from training time to
        dataset setup time. As long as the dataset fits in memory this is
        preferred. The data is saved as a list of dictionaries of torch tensors.
        """
        all_data = []
        for i in tqdm(range(len(self.sampler)), 
                      desc='Pre-computing transformed data'):
            sample = self.sampler.sample_sequence(i)
            data = self._sample_to_data(sample)
            torch_data = dict_apply(data, torch.from_numpy)
            all_data.append(torch_data)

        self._all_data = all_data

        return None
    
    def _split_data_mask(
            self,
            random: bool = False,
            random_seed: int | None = None) -> npt.ArrayLike:
        """
        Splits the data into training and validation sets.

        If random is False, uses a fixed split (first n_training_episodes for
        training, next n_validation_episodes for validation).
        If random is True, uses a random split based on the provided seed.
        If n_validation_episodes is 0, uses all data for training.

        Parameters
        ----------
        random : bool, optional
            Whether to use a random split, by default False
        random_seed : int | None, optional
            The seed to use for the random split, by default None
        """
        if random:
            val_mask = get_val_mask_random_crl_impl(
                n_training_episodes=self.config.n_training_episodes, 
                n_validation_episodes=self.config.n_validation_episodes,
                rng=np.random.default_rng(seed=random_seed))
        else:
            val_mask = get_val_mask_non_random(
                n_training_episodes=self.config.n_training_episodes, 
                n_validation_episodes=self.config.n_validation_episodes)
        
        train_mask = ~val_mask

        if self.config.max_train_episodes is not None:
            train_mask = downsample_mask(
                mask=train_mask, 
                max_n=self.config.max_train_episodes, 
                seed=self._general_seed)
            logger.info(f'Downsampled training data to {np.sum(train_mask)} '
                        f'episodes.')
        else:
            logger.info(f'Not downsampling - using all training data.')
        
        if self.config.phase == 'train':
            current_mask = train_mask
        elif self.config.phase == 'validation':
            # When subsampling we don't want to increase the number
            # of validation episodes - therefore we used the fixed validation
            # mask and not the negative of the training mask.
            current_mask = val_mask
        elif self.config.phase == 'test':
            current_mask = None
        else:
            raise ValueError(f'Unknown phase: {self.config.phase}. '
                             'Phase must be either "train", "validation" or '
                             '"test".')
        
        return current_mask
    
    def _fit_normaliser(self) -> LinearNormalizer:
        # TODO: This doesn't normalise over trajectories but over individual
        # transformed time-steps. This likely needs to be changed.
        if self.config.fit_per_trajectory_normaliser:
            all_data = {
                'obs': [],
                'action': []
            }
            for i in range(len(self.sampler)):
                sample = self.sampler.sample_sequence(
                    i)
                data = self._sample_to_data(sample)
                all_data['obs'].append(data['obs'])
                all_data['action'].append(data['action'])
            # Stack 
            all_data['obs'] = np.concatenate(all_data['obs'], axis=0)
            all_data['action'] = np.concatenate(all_data['action'], axis=0)
            normaliser = LinearNormalizer()
            normaliser.fit(
                data=all_data, last_n_dims=1, 
                mode=self.config.normalisation_mode
                )
        else:
            data = self._sample_to_data(self.replay_buffer)
            normaliser = LinearNormalizer()
            normaliser.fit(data=data, last_n_dims=1, 
                        mode=self.config.normalisation_mode)
        return normaliser
    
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
    
    def _sample_to_unadjusted_data(self, sample):
        obs = sample[self._obs_key]  # T, D_o
        action = sample[self._action_key]  # T, D_a
        data = {
            'obs': obs,
            'action': action,
        }
        return data

    def __len__(self) -> int:
        """
        Returns the length of the dataset. Required by PyTorch.
        """
        return len(self.sampler)

    def __getitem__(
            self,
            index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns the observation and action data at the given index. 
        
        Required by PyTorch. Uses the selected get item function.
        """
        return self._get_item_fn(index)
    
    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer[self.action_key])
    
    def get_data_split_mask(self) -> npt.ArrayLike | None:
        """
        Returns the mask used to split the data into training and validation
        sets. The mask which is returned is the one which was used to create the
        current dataset instance (i.e. if the dataset is a training dataset,
        the training mask is returned).
        """
        return self._current_mask
