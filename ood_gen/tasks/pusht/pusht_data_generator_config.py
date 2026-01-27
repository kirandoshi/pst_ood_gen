from dataclasses import dataclass, field


@dataclass
class PushTDatasetGenConfig:
    seed: int = 0
    generate_new_dataset: bool = True
    load_data_time_stamp: str = None
    add_new_demonstration_data: bool = False
    add_data_seed: int = None
    custom_dataset_id: str = None
    in_dist_interval: list = field(default_factory=lambda: [32, 180])
    out_dist_interval: list = field(default_factory=lambda: [180, 534])
    n_ood_datasets: int = 1
    window_size_centre: bool = True
    window_size_check_value: int = 1280
    render_size: int = 96
    control_hz: int = 10
    point_goal: bool = True
    agent_rnd_init_pos: bool = False
    goal_radius: float = 5
    delta_action: bool = None
    ee_pose_used: bool = None
    ee_centric_frame: bool = None
    clipped_static_point_vector: bool = None
    clipped_region: float = None # 150
    static_point_is_origin: bool = None
    # static_point: list = field(default_factory=lambda: [0.5, 0.5])
    static_point: list = None
    n_training_episodes: int = 200
    n_validation_episodes: int = 20
    n_validation_episodes_no_expert: int = 80
    n_test_episodes: int = 400
    n_test_episodes_with_expert: int = 100
    modify_test_initial_states: bool = False
    copy_to_replay_buffer_format: bool = False
    legacy_load_data: bool = False
    # Legacy values
    object_centric_frame: bool = None
    object_centric_keypoint: bool = None
    object_as_keypoints: bool = None
    object_pose_used: bool = None
    normalised_static_point_vector: bool = None