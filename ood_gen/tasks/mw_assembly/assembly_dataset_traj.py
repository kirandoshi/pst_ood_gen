import logging

from ood_gen.configuration import DatasetConfigProtocol
from ood_gen.base_dataset_traj import OodGenTrajectoryDatasetBase
from .assembly_generator_configuration_cleanser \
    import AssemblyDatasetConfigurationCleanser
from .assembly_parser import AssemblyEnvParser

logger = logging.getLogger(__name__)


class AssemblyTrajectoryDataset(OodGenTrajectoryDatasetBase):
    """
    Dataset class for the Assembly task for models which predict action
    trajectories based on obs trajectories.

    The data in this dataset is not normalised - this is handled by the policy
    class interface to the model.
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
        excluded_keys += AssemblyDatasetConfigurationCleanser(
            ).trajectory_dataset_ignore_values
    
        self._check_config_against_dataset(
            self.config.dataset_id, self._data_folder_name, excluded_keys)
        
        # Set the anchor index
        self._anchor_idx = self.config.n_obs_steps - 1

        # Setup the parser
        self._parser = AssemblyEnvParser(config)
        
        # Load the data
        self.replay_buffer = self._load_data()

        # Get the splitting mask
        current_mask = self._split_data_mask()
        self._current_mask = current_mask

        # Setup the sampler
        self.sampler = self._setup_sampler()

        # Setup the normaliser
        self._setup_normaliser(
            self.config.dataset_id,
            self._data_folder_name)
        
        # Set parser to trajectory mode after normalisation
        self._parser.set_parse_trajectory_data(True)

        return None
