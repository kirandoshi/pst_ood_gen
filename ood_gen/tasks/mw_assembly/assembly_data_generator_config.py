from dataclasses import dataclass, field

@dataclass
class AssemblyDatasetGeneratorConfiguration:
    seed: int = 0
    generate_new_dataset: bool = True
    copy_to_replay_buffer_format: bool = False
    # load_data_time_stamp: str = '20240912_175342'
    load_data_time_stamp: str = None
    custom_dataset_id: str = None
    save_img: bool = False
    in_dist_interval: list = field(default_factory=\
        lambda: [[-0.15, 0.15], [0.43, 0.67], [0.02, 0.02],  # Object position
                 [0.0, 6.28319], # Object angle
                 [0.1, 0.1], [0.8, 0.8], [0.05, 0.05]]) # Goal position
    out_dist_interval: list = field(default_factory=\
        lambda: [[-0.465, 0.465], [0.38, 0.72], [0.02, 0.02],  # Object position
                 [0.0, 6.28319], # Object angle
                 [0.1, 0.1], [0.8, 0.8], [0.05, 0.05]]) # Goal position
    object_idx_slice: slice = slice(0, 3)
    object_angle_idx_slice: slice = slice(3, 4)
    goal_idx_slice: slice = slice(4, 7)
    generate_test_trajectories: bool = True
    n_training_episodes: int = 200
    n_validation_episodes: int = 100
    n_validation_episodes_no_trajectories: int = 0
    # fixed_goal: list = None
    fixed_goal: list = field(default_factory=lambda: [0.1, 0.8, 0.05])
    # Correct amount would be n_training * A_out_dist / A_in_dist 
    n_test_episodes: int = 450
    camera_name: str = 'topview' # Options: 'topview', 'corner', 'corner2', 'corner3', 'behindGripper', 'infrontGripper', 'gripperPOV'
    render_mode: str = 'rgb_array' # Options: 'human', 'rgb_array', 'depth_array'
    ee_pose_used: bool = None
    ee_centric_frame: bool = None
    clipped_static_point_vector: bool = None
    clipped_region: float = None # Good value: 0.1
    clipped_dims: list = None # Good choice: field(default_factory=lambda: [0, 1])