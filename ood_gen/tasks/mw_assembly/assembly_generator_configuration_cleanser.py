from ood_gen.tasks.mw_base_task.base_dataset_configuration_cleanser import \
    BaseDatasetConfigurationCleanser

class AssemblyDatasetConfigurationCleanser(BaseDatasetConfigurationCleanser):
    """
    Ensure that values in the configuration which are not relevant for the data
    generation process are set to None. Inherits from the
    BaseDatasetConfigurationClenser class.
    """
    def __init__(self) -> None:

        super().__init__()

        # Parsing is done in the dataset class, thus the loaded dataset will
        # have other values set
        self.trajectory_dataset_ignore_values = [
            'delta_action', 
            'ee_pose_used', 
            'ee_centric_frame',
            'clipped_static_point_vector', 
            'clipped_region',
            'clipped_dims']

        return None