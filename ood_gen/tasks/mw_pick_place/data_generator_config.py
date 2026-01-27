from dataclasses import dataclass, field

@dataclass
class PickPlaceDatasetGeneratorConfiguration:
    seed: int = 0
    generate_new_dataset: bool = True
    copy_to_replay_buffer_format: bool = False
    # load_data_time_stamp: str = '20240908_213843'
    load_data_time_stamp: str = None
    custom_dataset_id: str = None
    in_dist_interval: list = field(default_factory=\
        lambda: [[-0.15, 0.15], [0.48, 0.62], [0.02, 0.02],  # Object position
                 [0., 0.], [0.55, 0.55], [0.2, 0.2]]) # Goal position
    out_dist_interval: list = field(default_factory=\
        lambda: [[-0.465, 0.465], [0.4, 0.7], [0.02, 0.02],  # Object position
                 [0., 0.], [0.55, 0.55], [0.2, 0.2]]) # Goal position
    object_idx_slice: slice = slice(0, 3)
    goal_idx_slice: slice = slice(3, 6)
    object_angle_idx_slice: slice | None = None
    generate_test_trajectories: bool = False
    n_training_episodes: int = 100
    n_validation_episodes: int = 30
    n_validation_episodes_no_trajectories: int = 70
    # fixed_goal: list = None
    fixed_goal: list = field(default_factory=lambda: [0.0, 0.55, 0.2])
    # Correct amount would be n_training * 9.549
    n_test_episodes: int = 450
    camera_name: str = 'topview' # Options: 'topview', 'corner', 'corner2', 'corner3', 'behindGripper', 'gripperPOV'
    render_mode: str = 'rgb_array' # Options: 'human', 'rgb_array', 'depth_array'
    ee_pose_used: bool = True
    ee_centric_frame: bool = False
    clipped_static_point_vector: bool = False
    clipped_region: float = None # Good value: 0.1