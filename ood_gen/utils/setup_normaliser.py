import logging
import pickle
from pathlib import Path

import numpy.typing as npt
import numpy as np
import torch

from ood_gen.models.diffusion_policy.normalizer import (LinearNormalizer, 
    SingleFieldLinearNormalizer)
from ood_gen.configuration import DatasetConfigProtocol

def setup_normaliser(
            dataset_config: DatasetConfigProtocol,
            dataset_id: str,
            dataset_folder_path: Path,
            logger: logging.Logger) -> LinearNormalizer:
    """
    Normalisation data can either be provided in the config or be loaded 
    from the dataset folder as a pickle file. If neither is provided, the
    data is not normalised and the flag can be used to check this.
    If both are provided, the data from the config is used.

    Parameters
    ----------
    dataset_config : DataclassType
        The dataset configuration object.
    dataset_id : str
        The dataset id.
    dataset_folder_path : Path
        The path to the dataset folder.
    logger : logging.Logger
        The logger object to log messages.
    """
    # Set all to False
    load_obs_stats_from_config = False
    load_obs_stats_from_file = False
    load_action_stats_from_config = False
    load_action_stats_from_file = False
    directly_load_normaliser_obj = False
    legacy_keys_present = False

    if (dataset_config.load_obs_norm_stats
            or dataset_config.load_action_norm_stats):
        # Check if the file exists
        file_name = (dataset_id + '_normalisation_stats.pkl')
        stats_path = (dataset_folder_path / file_name)
        if not stats_path.exists():
            raise FileNotFoundError('Normalisation statistics file not '
                                    'found even though load_obs_norm_stats '
                                    'or load_action_norm_stats is set to '
                                    'True.')
        # File exists, so set to True for now
        if dataset_config.load_obs_norm_stats:
            load_obs_stats_from_file = True
        if dataset_config.load_action_norm_stats:
            load_action_stats_from_file = True

        # Load the data
        with open(stats_path, 'rb') as f:
            stats_dict = pickle.load(f)

        if dataset_config.normalisation_mode in stats_dict.keys():
            param_dict_for_lin_normaliser = stats_dict[
                dataset_config.normalisation_mode]
            directly_load_normaliser_obj = True
        else:
            legacy_keys = ['obs_mean', 'obs_std', 'action_mean',
                            'action_std']
            legacy_keys_present = all([key in stats_dict.keys()
                                        for key in legacy_keys])
        if not (legacy_keys_present or directly_load_normaliser_obj):
            raise ValueError('Neither the dumped parameter dict for '
                            'LinearNormalizer nor the legacy keys are '
                            'present in the normalisation stats file, .'
                            'even though load_obs_norm_stats or '
                            'load_action_norm_stats is set to True.'
                            f'Keys present: {stats_dict.keys()}')

    normaliser = LinearNormalizer()
    if not directly_load_normaliser_obj and legacy_keys_present:
        # Legacy normalisation
        assert dataset_config.normalisation_mode == 'gaussian', (
            'Legacy normalisation only supports gaussian normalisation.')

        # Check if the normalisation data is provided in the config
        load_obs_stats_from_config = (
            dataset_config.obs_norm_mean is not None
            and dataset_config.obs_norm_std is not None)
        load_action_stats_from_config = (
            dataset_config.action_norm_mean is not None
            and dataset_config.action_norm_std is not None)

        # Check if both are provided
        if load_obs_stats_from_config and load_obs_stats_from_file:
            logger.warning('Normalisation data is provided in the config and '
                        'in a file. Using the data from the config.')
            load_obs_stats_from_file = False
        if load_action_stats_from_config and load_action_stats_from_file:
            logger.warning('Normalisation data is provided in the config and '
                        'in a file. Using the data from the config.')
            load_action_stats_from_file = False

        # Set the values
        if load_obs_stats_from_config:
            return_obs_norm_mean = np.array(dataset_config.obs_norm_mean)
            return_obs_norm_std = np.array(dataset_config.obs_norm_std)
        elif load_obs_stats_from_file:
            return_obs_norm_mean = stats_dict['obs_mean']
            return_obs_norm_std = stats_dict['obs_std']
        else:
            logger.warning('No normalisation data provided for observations. '
                            'Not normalising.')
            return_obs_norm_mean = None
            return_obs_norm_std = None

        if load_action_stats_from_config:
            return_action_norm_mean = np.array(dataset_config.action_norm_mean)
            return_action_norm_std = np.array(dataset_config.action_norm_std)
        elif load_action_stats_from_file:
            return_action_norm_mean = stats_dict['action_mean']
            return_action_norm_std = stats_dict['action_std']
        else:
            logger.warning('No normalisation data provided for actions. '
                            'Not normalising.')
            return_action_norm_mean = None
            return_action_norm_std = None

        # Save the values in a normalizer object
        if return_obs_norm_mean is None or return_obs_norm_std is None:
            pass
        else:
            obs_normalizer = SingleFieldLinearNormalizer.create_manual(
                    **_fit_gaussian_from_stats(return_obs_norm_mean,
                                            return_obs_norm_std))
            normaliser['obs'] = obs_normalizer
        if (return_action_norm_mean is None
                or return_action_norm_std is None):
            pass
        else:
            action_normalizer = SingleFieldLinearNormalizer.create_manual(
                    **_fit_gaussian_from_stats(return_action_norm_mean,
                                    return_action_norm_std)
                    )
            normaliser['action'] = action_normalizer

    elif directly_load_normaliser_obj:
        # Check if the normalisation data is provided in the config
        # Which stats depends on the normalisation mode
        if dataset_config.normalisation_mode == 'gaussian':
            load_obs_stats_from_config = (
                dataset_config.obs_norm_mean is not None
                and dataset_config.obs_norm_std is not None)
            load_action_stats_from_config = (
                dataset_config.action_norm_mean is not None
                and dataset_config.action_norm_std is not None)
        elif dataset_config.normalisation_mode == 'limits':
            load_obs_stats_from_config = (
                dataset_config.obs_norm_min is not None
                and dataset_config.obs_norm_max is not None)
            load_action_stats_from_config = (
                dataset_config.action_norm_min is not None
                and dataset_config.action_norm_max is not None)
        else:
            raise ValueError('Normalisation mode not recognised.')

        # Check if both are provided
        if load_obs_stats_from_config and load_obs_stats_from_file:
            raise ValueError('Normalisation data is provided in the config '
                                'and the config requires loading the '
                                'normaliser from a file. Having both is not '
                                'supported.')
        if load_action_stats_from_config and load_action_stats_from_file:
            raise ValueError('Normalisation data is provided in the config '
                                'and the config requires loading the '
                                'normaliser from a file. Having both is not '
                                'supported.')

        # Load the normalizer object
        if load_obs_stats_from_file or load_action_stats_from_file:
            normaliser.load_state_dict(param_dict_for_lin_normaliser)

        # Overwrite the values if provided in the config
        if load_obs_stats_from_config:
            if dataset_config.normalisation_mode == 'gaussian':
                obs_stats = _fit_gaussian_from_stats(
                    np.array(dataset_config.obs_norm_mean),
                    np.array(dataset_config.obs_norm_std))
            elif dataset_config.normalisation_mode == 'limits':
                obs_stats = _fit_limits_from_stats(
                    np.array(dataset_config.obs_norm_min),
                    np.array(dataset_config.obs_norm_max))
            obs_normalizer = SingleFieldLinearNormalizer.create_manual(
                **obs_stats)
            normaliser['obs'] = obs_normalizer

        if load_action_stats_from_config:
            if dataset_config.normalisation_mode == 'gaussian':
                action_stats = _fit_gaussian_from_stats(
                    np.array(dataset_config.action_norm_mean),
                    np.array(dataset_config.action_norm_std))
            elif dataset_config.normalisation_mode == 'limits':
                action_stats = _fit_limits_from_stats(
                    np.array(dataset_config.action_norm_min),
                    np.array(dataset_config.action_norm_max))
            action_normalizer = SingleFieldLinearNormalizer.create_manual(
                **action_stats)
            normaliser['action'] = action_normalizer

        # Expect that both obs and action are set
        assert 'obs' in normaliser.params_dict.keys(), (
            "Obs normalisation wasn't able to be set although loaded - "
            "Error occured.")
        assert 'action' in normaliser.params_dict.keys(), (
            "Action normalisation wasn't able to be set although loaded - "
            "Error occured.")

    else:
        # Normalisation not saved in file - get from config
        # Check if the normalisation data is provided in the config
        # Which stats depends on the normalisation mode
        if dataset_config.normalisation_mode == 'gaussian':
            load_obs_stats_from_config = (
                dataset_config.obs_norm_mean is not None
                and dataset_config.obs_norm_std is not None)
            load_action_stats_from_config = (
                dataset_config.action_norm_mean is not None
                and dataset_config.action_norm_std is not None)
        elif dataset_config.normalisation_mode == 'limits':
            load_obs_stats_from_config = (
                dataset_config.obs_norm_min is not None
                and dataset_config.obs_norm_max is not None)
            load_action_stats_from_config = (
                dataset_config.action_norm_min is not None
                and dataset_config.action_norm_max is not None)
        else:
            raise ValueError('Normalisation mode not recognised.')

        if load_obs_stats_from_config:
            if dataset_config.normalisation_mode == 'gaussian':
                obs_stats = _fit_gaussian_from_stats(
                    np.array(dataset_config.obs_norm_mean),
                    np.array(dataset_config.obs_norm_std))
            elif dataset_config.normalisation_mode == 'limits':
                obs_stats = _fit_limits_from_stats(
                    np.array(dataset_config.obs_norm_min),
                    np.array(dataset_config.obs_norm_max))
            obs_normalizer = SingleFieldLinearNormalizer.create_manual(
                **obs_stats)
            normaliser['obs'] = obs_normalizer

        if load_action_stats_from_config:
            if dataset_config.normalisation_mode == 'gaussian':
                action_stats = _fit_gaussian_from_stats(
                    np.array(dataset_config.action_norm_mean),
                    np.array(dataset_config.action_norm_std))
            elif dataset_config.normalisation_mode == 'limits':
                action_stats = _fit_limits_from_stats(
                    np.array(dataset_config.action_norm_min),
                    np.array(dataset_config.action_norm_max))
            action_normalizer = SingleFieldLinearNormalizer.create_manual(
                **action_stats)
            normaliser['action'] = action_normalizer

    if 'obs' not in normaliser.params_dict.keys():
        logger.warning('No normalisation data provided for observations. '
                        'Not normalising.')
        # Add the indentity normaliser
        normaliser['obs'] = SingleFieldLinearNormalizer.create_identity()
    if 'action' not in normaliser.params_dict.keys():
        logger.warning('No normalisation data provided for actions. '
                        'Not normalising.')
        # Add the indentity normaliser
        normaliser['action'] = SingleFieldLinearNormalizer.create_identity()
    
    normaliser.set_params_dtype(torch.float32)

    return normaliser

def _fit_gaussian_from_stats(
        mean: npt.NDArray[np.float64],
        std: npt.NDArray[np.float64],) -> dict[str, npt.NDArray[np.float64]]:
    """
    Take mean and std and produce scale and offset values for gaussian 
    normalisation.
    """
    range_eps = 1e-4
    ignore_dim = std < range_eps
    with np.errstate(divide='ignore'):
        scale = np.where(ignore_dim, 1, 1 / std)
    offset = -mean * scale

    return {
        'scale': scale,
        'offset': offset,
        'input_stats_dict': {
            'mean': mean,
            'std': std,
        }
    }

def _fit_limits_from_stats(
        min_val: npt.NDArray[np.float64],
        max_val: npt.NDArray[np.float64],
        set_max=1.,
        set_min=-1.) -> dict[str, npt.NDArray[np.float64]]:
    """
    Take min and max values and produce scale and offset values for min-max 
    normalisation.
    """
    range_eps = 1e-4
    input_range = max_val - min_val
    ignore_dim = input_range < range_eps
    with np.errstate(divide='ignore'):
        scale = np.where(ignore_dim, 1, (set_max - set_min) / input_range)
    offset = np.where(ignore_dim, 0, set_min - min_val * scale)

    return {
        'scale': scale,
        'offset': offset,
        'input_stats_dict': {
            'min': min_val,
            'max': max_val,
        }
    }