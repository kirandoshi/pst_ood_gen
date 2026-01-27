from typing import Protocol

class GeneratorConfiguration(Protocol):
    seed: int
    generate_new_dataset: bool
    load_data_time_stamp: str | None
    custom_dataset_id: str | None
    save_img: bool
    in_dist_interval: list[list[float]]
    out_dist_interval: list[list[float]]
    object_idx_slice: slice
    object_angle_idx_slice: slice | None
    goal_idx_slice: slice
    generate_test_trajectories: bool
    n_training_episodes: int
    n_validation_episodes: int
    n_validation_episodes_no_trajectories: int
    fixed_goal: list[float] | None
    n_test_episodes: int
    camera_name: str
    render_mode: str
    ee_pose_used: bool
    ee_centric_frame: bool
    clipped_static_point_vector: bool
    clipped_region: float
    clipped_dims: list[int] | None