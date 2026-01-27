from .pusht_data_generator_config import PushTDatasetGenConfig

class PushTDataGenConfigurationCleanser():
    """
    Ensure that values in the configuration which are not relevant for the data
    generation process are set to None.
    """
    def __init__(self) -> None:

        # Define config values which need to be set to None in the data 
        # generator for new data generation.

        self.new_dataset_none_values = [
            'load_data_time_stamp',
            'add_data_seed',
            'ee_pose_used',
            'ee_centric_frame',
            'clipped_static_point_vector',
            'clipped_region',
            'delta_action',
            'legacy_load_data',
            'static_point_is_origin',
            'static_point',
        ]

        self.modify_dataset_ignore_values = [
            'generate_new_dataset',
            'modify_test_initial_states',
            'copy_to_replay_buffer_format',
        ]

        self.modify_test_initial_states_ignore_values = [
            'modify_test_initial_states',
            'n_test_episodes',
            'n_validation_episodes_no_expert',
        ]

        self.additional_demonstration_data_ignore_values = [
            'add_new_demonstration_data',
            'load_data_time_stamp',
            'generate_new_dataset',
            'n_training_episodes',
            'n_validation_episodes',
            'n_test_episodes_with_expert',
            'add_data_seed'
        ]

        self.additional_demonstration_data_none_values = [
            'ee_pose_used',
            'ee_centric_frame',
            'clipped_static_point_vector',
            'clipped_region',
            'delta_action',
            'legacy_load_data',
            'static_point_is_origin',
            'static_point',
        ]

        self.new_training_evaluation_excluded_values = [
            'camera_name',
            'render_mode',
        ]

        return None

    def clense_generator_config(
            self,
            config: PushTDatasetGenConfig) -> PushTDatasetGenConfig:
        """
        Clense the configuration.
        """
        for value in self.new_dataset_none_values:
            assert hasattr(config, value), f'Config value {value} not found.'
            setattr(config, value, None)

        return config
    
    def cleanse_generator_config_set_array(
            self,
            config: PushTDatasetGenConfig,
            none_values: list) -> PushTDatasetGenConfig:
        """
        Clense the configuration according to the none_values list.
        """ 
        for value in none_values:
            assert hasattr(config, value), f'Config value {value} not found.'
            setattr(config, value, None)
        
        return config