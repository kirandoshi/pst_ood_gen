from .data_generator_config import PickPlaceDatasetGeneratorConfiguration

class PickPlaceDatasetConfigurationClenser():
    """
    Ensure that values in the configuration which are not relevant for the data
    generation process are set to None.
    """
    def __init__(self) -> None:

        # Define config values which need to be set to None in the data 
        # generator for new data generation.

        self.new_dataset_none_values = [
            'load_data_time_stamp',
            'ee_pose_used',
            'ee_centric_frame',
            'clipped_static_point_vector',
            'clipped_region',
        ]

        self.modify_dataset_ignore_values = [
            'generate_new_dataset',
        ]

        self.new_training_evaluation_excluded_values = [
            'camera_name',
            'render_mode',
        ]

        # Parsing is done in the dataset class, thus the loaded dataset will
        # have other values set
        self.trajectory_dataset_ignore_values = [
            'delta_action', 
            'ee_pose_used', 
            'ee_centric_frame',
            'clipped_static_point_vector', 
            'clipped_region']

        return None

    def clense_generator_config(
            self,
            config: PickPlaceDatasetGeneratorConfiguration
        ) -> PickPlaceDatasetGeneratorConfiguration:
        """
        Clense the configuration.
        """
        for value in self.new_dataset_none_values:
            assert hasattr(config, value), f'Config value {value} not found.'
            setattr(config, value, None)

        return config