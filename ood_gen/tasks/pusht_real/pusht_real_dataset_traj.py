import logging

from ood_gen.configuration import DatasetConfigProtocol
from ood_gen.base_dataset_traj import OodGenTrajectoryDatasetBase
from ood_gen.tasks.pusht_real.pusht_real_parser import PushTRealParser

logger = logging.getLogger(__name__)

class PushTRealTrajectoryDataset(OodGenTrajectoryDatasetBase):
    """
    Dataset class for the PushT Real task for models which predict action
    trajectories based on obs trajectories.

    The data in this dataset is not normalised - this is handled by the policy
    class interface to the model.
    """
    def __init__(
            self,
            config: DatasetConfigProtocol,
            block_pre_compute: bool = False,
            **kwargs) -> None:
        """
        Parameters
        ----------
        config : DatasetConfigProtocol
            The dataset configuration.
        block_pre_compute : bool, optional
            Whether to block pre-computation of transformed data, by default
            False, but mainly used when the dataset is being initialised for
            evaluation purposes.
        **kwargs
            Additional keyword arguments for the base class.
        """
        
        # Call the base class init
        super().__init__(config, **kwargs)

        self._data_folder_name = 'pusht_real'

        # Set folder from which to load the data
        self._set_load_folder()

        # Check if the config matches the config with which the dataset was
        # generated
        excluded_keys = []
    
        self._check_config_against_dataset(
            self.config.dataset_id, self._data_folder_name, excluded_keys)
        
        # Set the anchor index
        self._anchor_idx = self.config.n_obs_steps - 1

        # Setup the parser
        self._parser = PushTRealParser(config)
        
        # Load the data
        self.replay_buffer = self._load_data()

        # Get the splitting mask
        # Use the same random seed to ensure that the split is always the same
        if self._current_mask is None:
            current_mask = self._split_data_mask(random=True, random_seed=42)
            self._current_mask = current_mask

        # Setup the sampler
        self.sampler = self._setup_sampler()

        # Setup the normaliser
        self._setup_normaliser(
            self.config.dataset_id,
            self._data_folder_name)
        
        # Set parser to trajectory mode after normalisation
        self._parser.set_parse_trajectory_data(True)

        # Pre-compute the transformations for all data points if configured
        if self.config.pre_compute_transformed_data and block_pre_compute:
            logger.info("Skipping pre-computing transformation even though "
                        "configured to do so, because block_pre_compute is set "
                        "to True. This is likely because the dataset is being "
                        "initialized for evaluation.")
        if self.config.pre_compute_transformed_data and not block_pre_compute:
            logger.info("Pre-computing transformed data for all dataset "
                        "samples...")
            self._transform_all_data()

        return None