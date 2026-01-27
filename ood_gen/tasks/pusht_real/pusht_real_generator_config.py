from dataclasses import dataclass, field

@dataclass
class PushTRealDatasetGeneratorConfiguration:
    generate_new_dataset: bool = False # Datasets are recorded for this task, not generated
    generate_initial_states: bool = False # Can set this to true and copy_to_replay_buffer_format to False to generate initial states
    load_data_time_stamp: str = '20251107_181500'
    copy_to_replay_buffer_format: bool = True # Main use is to convert to replay buffer format
    custom_dataset_id: str | None = None
    filter_initial_state_conditions: bool = True
    in_dist_interval: list = field(default_factory=\
        lambda: [[0.31, 0.61], [-0.15, 0.15], [-180, 180]]) #  x, y, theta
    out_dist_interval: list = field(default_factory=\
        lambda: [[0.20, 0.71], [-0.225, 0.225], [-180, 180]]) # x, y, theta
    n_test_id_initial_states: int = 50
    n_test_ood_initial_states: int = 50
    n_test_init_states_seed: int = 1
    fit_and_save_normaliser: bool = True
    # Needed if fit_and_save_normaliser is True
    ee_pose_used: bool = True
    ee_centric_frame: bool = False
    clipped_static_point_vector: bool = False
    clipped_region: float | None = None
    # Trajectory data specific config entries
    fit_per_trajectory_normaliser: bool = True
    # Needed if fit per trajectory normaliser is True
    horizon: int = 16
    pad_before: int = 1
    pad_after: int = 7
    n_obs_steps: int = 2