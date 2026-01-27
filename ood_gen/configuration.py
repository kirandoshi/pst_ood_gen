import logging
from enum import Enum
from typing import Dict, Any, Protocol
from dataclasses import dataclass, field, asdict, replace, is_dataclass

import torch

logger = logging.getLogger(__name__)


class Configuration():
    """
    Manages all configs. 
    """
    # Versioning for backwards compatibility with older pickled configs
    CURRENT_VERSION = 6

    def __init__(self, 
                 cfg: Dict[str, Any],
                 experiment_id: str,
                 saving_dirs: Dict[str, str]) -> None:

        self._version = Configuration.CURRENT_VERSION
        logger.info('INIT: Setting up configs.')

        # =================================================================
        # Model type configuration
        self.model_type = ModelType[cfg.get('model_type', 'MLP')]

        # =================================================================
        # Model to dataset copy over entries
        mod_2_dset_copy_over = {}

        # =================================================================
        # Model configuration
        if self.model_type == ModelType.MLP:
            # Config is either provided with key 'mlp' or 'model'
            mlp_config = cfg.get('mlp', None)
            model_config = cfg.get('model', None)

            mlp_config = cfg.get('mlp', None)
            if mlp_config is not None:
                self.model_cfg = MLPConfig(**mlp_config)
            elif model_config is not None:
                self.model_cfg = MLPConfig(**model_config)
            else:
                self.model_cfg = MLPConfig()
                
        elif self.model_type == ModelType.DIFFUSION_TRANSFORMER:
            if self.model_type == ModelType.DIFFUSION_TRANSFORMER:
                model_config_class = TransformerForDiffusionConfig
            else:
                raise ValueError(f'Model type {self.model_type} not supported.')
            
            model_config = cfg.get('model', None)
            if model_config is None:
                self.model_cfg = model_config_class()
            else:
                self.model_cfg = model_config_class(**model_config)
            # Get copy over entries
            mod_2_dset_copy_over['n_obs_steps'] = self.model_cfg.n_obs_steps
            mod_2_dset_copy_over['n_action_steps'] = (
                self.model_cfg.n_action_steps)
        else:
            raise ValueError(f'Model type {self.model_type} not supported.')

        # =================================================================
        # Model optimizer configuration
        model_optimizer_cfg = cfg.get('model_optimizer', None)
        if model_optimizer_cfg is None:
            self.model_optimizer_cfg = ModelOptimizerConfig()
        else:
            # Unpacking the cfg dict has the same reasoning as above 
            self.model_optimizer_cfg = ModelOptimizerConfig(
                **model_optimizer_cfg)
            
        # =================================================================
        # Optimizer learning rate scheduler configuration
        lr_scheduler_cfg = cfg.get('lr_scheduler', None)
        if lr_scheduler_cfg is None:
            self.lr_scheduler_cfg = LRSchedulerConfig()
        else:
            self.lr_scheduler_cfg = LRSchedulerConfig(**lr_scheduler_cfg)
        
        # =================================================================
        # Config for the model to use exponential moving average
        ema_cfg = cfg.get('ema', None)
        if ema_cfg is None:
            self.ema_cfg = None
        else:
            self.ema_cfg = EMAModelConfig(**ema_cfg)
        
        # =================================================================
        # Config for the noise scheduler for Diffusion models
        noise_scheduler_cfg = cfg.get('noise_scheduler', None)

        if noise_scheduler_cfg is None:
            self.noise_scheduler_cfg = None
        else:
            ns_type = noise_scheduler_cfg.get('type', 'DDPM')
            if ns_type == 'DDPM':
                self.noise_scheduler_cfg = NoiseSchedulerDDPMConfig(
                    **noise_scheduler_cfg)
            elif ns_type == 'DDIM':
                self.noise_scheduler_cfg = NoiseSchedulerDDIMConfig(
                    **noise_scheduler_cfg)
            else:
                raise ValueError(f'Noise scheduler type {ns_type} not supported.')

        # =================================================================
        # General settings
        general_cfg = cfg.get('general', None)
        if general_cfg is None:
            self.general_cfg = GeneralConfig()
        else:
            self.general_cfg = GeneralConfig(**general_cfg)
        
        self.task = Task[cfg.get('task', 'PUSH_T')]

        self.device = self._setup_device()

        # =================================================================
        # Handle saving directories
        self.experiment_id = experiment_id
        self._setup_saving_dirs(saving_dirs)

        # =================================================================
        # Dataset configuration
        dataset_cfg = cfg.get('dataset', None)
        if dataset_cfg is None:
            self.train_dataset_cfg = self._get_dataset_cfg(
                **mod_2_dset_copy_over)
            self.validation_dataset_cfg = self._get_dataset_cfg(
                phase='validation',
                **mod_2_dset_copy_over)
            self.test_dataset_cfg = self._get_dataset_cfg(
                phase='test',
                **mod_2_dset_copy_over)
        else:
            self.train_dataset_cfg = self._get_dataset_cfg(
                **dataset_cfg, **mod_2_dset_copy_over)
            self.validation_dataset_cfg = self._get_dataset_cfg(
                phase='validation', **dataset_cfg, **mod_2_dset_copy_over)
            self.test_dataset_cfg = self._get_dataset_cfg(
                phase='test', **dataset_cfg, **mod_2_dset_copy_over)
        
        # =================================================================
        # Setup the mapping which can be used to map this config to a 
        # dictionary type
        self._setup_name_mapping()

        # =================================================================
        # Setup dict which maps task to dataset name str
        self._setup_task_to_dataset_name()

        self._config_initialized = True

        logger.info('DONE: Setting up configs.')

        return None
    
    def __setstate__(self, state: Dict) -> None:
        """
        Deserialise object and handle versioning for backwards compatibility
        with older experiments which used an older version of the config.
        """
        self.__dict__.update(state)

        # Handle versioning
        # Difference between version 2 and version 3 is that the versioning 
        # was introduced. 
        if not hasattr(self, '_version'):
            self._version = 2
        
        if not hasattr(self, 'model_type'):
            self._version = 1

        # Version 1 was built for MLP only. Version 2 introduced the
        # Diffusion Transformer model type. Thus set the values which were
        # not present in version 1 to None.
        if self._version == 1:
            if not hasattr(self, 'noise_scheduler_cfg'):
                self.noise_scheduler_cfg = None
            
            if not hasattr(self, 'ema_cfg'):
                self.ema_cfg = None
            
            if not hasattr(self, 'model_type'):
                self.model_type = ModelType.MLP
            
            # MLP config type was renamed to model config (to be more general)
            # Reassign the values
            if not hasattr(self, 'model_cfg') and hasattr(self, 'mlp_cfg'):
                mlp_cfg = self.mlp_cfg
                self.model_cfg = mlp_cfg
                # Delete the mlp_cfg attribute
                delattr(self, 'mlp_cfg')
            
            if not hasattr (self, 'task_to_dataset_name'):
                self._setup_task_to_dataset_name()
            
            # Update the version
            self._version = 3
        elif self._version == 2:
            self._version = 3
        elif self._version == 4:
            # In version 5, we added type field to noise scheduler configs
            if self.noise_scheduler_cfg is not None:
                if not hasattr(self.noise_scheduler_cfg, 'type'):
                    # Default to DDPM (as that was the only option before)
                    self.noise_scheduler_cfg.type = 'DDPM'
            self._version = 5
        else:
            pass

        return None

    def _setup_saving_dirs(self, dirs: Dict) -> None:
        self.experiment_dir = dirs['experiment_dir']
        self.checkpoint_dir = dirs['checkpoint_dir']
        self.experiment_plot_dir = dirs['experiment_plot_dir']
        self.resume_from_checkpoint_path = dirs['resume_from_checkpoint_path']
    
    def _get_dataset_cfg(self, phase: str = 'train', **kwargs) -> Any:
        # Don't need a default value, because Task has to have the right value
        if self.task == Task.PUSH_T:
            dataset_cfg = PushTDatasetConfig(phase=phase, **kwargs)
        elif self.task == Task.PICK_PLACE:
            dataset_cfg = PickPlaceDatasetConfig(phase=phase, **kwargs)
        elif self.task == Task.ASSEMBLY:
            dataset_cfg = AssemblyDatasetConfig(phase=phase, **kwargs)
        elif self.task == Task.PUSH_T_REAL:
            dataset_cfg = PushTRealDatasetConfig(phase=phase, **kwargs)
        else:
            raise ValueError(f'The task {self.task} has no dataset config.')
        return dataset_cfg

    def _setup_device(self) -> torch.device:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return device
    
    def _setup_name_mapping(self) -> None:
        self.name_mapping = {
            'general': 'general_cfg',
            'mlp': 'mlp_cfg',
            'model': 'model_cfg',
            'model_optimizer': 'model_optimizer_cfg',
            'lr_scheduler': 'lr_scheduler_cfg',
            'experiment_id': 'experiment_id',
            'experiment_dir': 'experiment_dir',
            'checkpoint_dir': 'checkpoint_dir',
            'experiment_plot_dir': 'experiment_plot_dir',
            'resume_from_checkpoint_path': 'resume_from_checkpoint_path',
            'task': 'task',
            'device': 'device',
            'train_dataset': 'train_dataset_cfg',
            'validation_dataset': 'validation_dataset_cfg',
            'ema': 'ema_cfg',
            'noise_scheduler': 'noise_scheduler_cfg'
        }
    
    def _setup_task_to_dataset_name(self) -> None:
        self.task_to_dataset_name = {
            Task.PUSH_T: 'pusht',
            Task.PICK_PLACE: 'mw_pick_place',
            Task.ASSEMBLY: 'mw_assembly',
            Task.PUSH_T_REAL: 'pusht_real'
        }

        assert self.task in self.task_to_dataset_name.keys(), \
            f'Task {self.task} not found in task to dataset name mapping.'
        
        return None
    
    def _set_class_attributes(self, **kwargs) -> None:
        """
        This method sets the class attributes from the passed kwargs. This is 
        used to set the attributes from the config dict.

        Parameters
        ----------
        **kwargs
            The kwargs to set the class attributes from.
        """
        for key, value in kwargs.items():
            setattr(self, key, value)
        return None
    
    def __repr__(self) -> str:
        return f'Config: {self.get_as_dict()}'
    
    def get_as_dict(self) -> Dict:
        """
        Loops through the dict which defines the mapping from config to dict and
        builds the return dict accordingly. This dict is returned.

        Returns
        -------
        Dict
            The config as dict.
        """
        out_dict = {}
        for key, value in self.name_mapping.items():
            if hasattr(self, value):
                value = getattr(self, value)
            else:
                continue
            if is_dataclass(value):
                out_dict[key] = asdict(value)
            else:
                out_dict[key] = value
        return out_dict
    
    def update_from_dict(self, update: Any) -> None:
        """
        Iterates through the passed update dict and updates the stored config 
        accodringly. For dataclass members it uses the replace function to only 
        update the passed keys. For other members it just overwrites the
        value.

        Parameters
        ----------
        update : wandb.config
            The update object. The keys have to match the keys in the
            to_dict_mapping dict. This object has similar properties to a dict.

        """
        for key, value in update.items():
            if key in self.name_mapping.keys():
                current_class_value = getattr(self, self.name_mapping[key])
                if is_dataclass(current_class_value):
                    updated_class_value = replace(current_class_value, **value)
                    setattr(self, self.name_mapping[key], updated_class_value)
                else:
                    setattr(self, self.name_mapping[key], value)
            else:
                logger.warn(f'Key {key} from update dict not found in config.'
                            ' Skipping.')
        return None


class Task(Enum):
    PUSH_T = 1
    PICK_PLACE = 2
    ASSEMBLY = 3
    PUSH_T_REAL = 4

class ModelType(Enum):
    MLP = 1
    DIFFUSION_TRANSFORMER = 2

@dataclass
class GeneralConfig:
    seed: int = 0
    n_epochs: int = 15
    batch_size: int = 512
    resume_from_checkpoint: bool = False
    dataloader_num_workers: int = 0
    additonal_evaluation_frequency: int = 1
    checkpoint_load_frequency: int = -1

    def __post_init__(self):
        if self.checkpoint_load_frequency == -1:
            freq = self.n_epochs // 6
            self.checkpoint_load_frequency = freq if not freq == 0 else 1

@dataclass
class MLPConfig:
    input_dim: int = 3
    output_dim: int = 2
    hidden_dim: int = 32
    num_layers: int = 2
    dropout_prob: float = None

@dataclass
class TransformerForDiffusionConfig:
    input_dim: int = 0
    output_dim: int = 0
    obs_dim: int = 0
    action_dim: int = 0
    horizon: int = 5
    n_obs_steps: int = 0
    n_action_steps: int = 8
    cond_dim: int = 0
    n_layer: int = 0
    n_head: int = 0
    n_emb: int = 0
    p_drop_emb: float = 0.1
    p_drop_attn: float = 0.1
    causal_attn: bool = False
    time_as_cond: bool = True
    obs_as_cond: bool = True
    n_cond_layers: int = 0
    num_inference_steps: int = 100
    use_ema: bool = True
    gradient_accumulate_every: int = 1
    pred_action_steps_only: bool = False

@dataclass
class DatasetConfigProtocol(Protocol):
    phase: str # 'train', 'validation', 'test'
    wandb_project: str 
    dataset_id: str
    n_training_episodes: int 
    n_validation_episodes: int
    load_obs_norm_stats: bool
    load_action_norm_stats: bool
    fit_normaliser_at_runtime: bool
    normalisation_mode: str # 'gaussian' or 'limits'
    ee_pose_used: bool
    ee_orientation_used: bool
    ee_centric_frame: bool
    clipped_static_point_vector: bool
    clipped_region: float
    fit_per_trajectory_normaliser: bool = False
    pre_compute_transformed_data: bool = False
    max_train_episodes: int | None = None
    obs_norm_mean: list = None
    obs_norm_std: list = None
    obs_norm_min: list = None
    obs_norm_max: list = None
    action_norm_mean: list = None
    action_norm_std: list = None
    action_norm_min: list = None
    action_norm_max: list = None
    # Traj Dset specific
    horizon: int = None
    pad_before: int = None
    pad_after: int = None
    n_obs_steps: int | None = None
    n_action_steps: int | None = None

@dataclass
class OneBoxDatasetConfig:
    phase: str = 'train'
    n_episodes: int = 50
    wandb_project: str = None
    seed: int = 0
    dataset_id: str = '20231215_143150'
    bool_indicator: bool = False
    # Traj Dset specific
    n_obs_steps: int | None = None
    n_action_steps: int | None = None

@dataclass
class OneBoxTrajectoryDatasetConfig:
    phase: str = 'train'
    dataset_id: str = '20240124_101445'
    wandb_project: str = None
    n_episodes: int = 50
    seed: int = 0
    stages: int = 2
    n_delta_steps: int = 5
    origin_shift: bool = False
    delta_action: bool = True
    # Below relevant for evaluation
    n_ood_datasets: int = 2
    in_dist_interval: list = field(default_factory=lambda: [0.0, 1.0])
    out_dist_interval: list = field(default_factory=lambda: [1.0, 1.5, 2.0])
    # Traj Dset specific
    n_obs_steps: int | None = None
    n_action_steps: int | None = None

@dataclass
class BoxLRDatasetConfig:
    phase: str = 'train'
    dataset_id: str = '20240208_150126'
    wandb_project: str = None
    n_episodes: int = 50
    seed: int = 0
    stages: int = 2
    n_delta_steps: int = 5
    origin_shift: bool = False
    delta_action: bool = True
    # Below relevant for evaluation
    n_ood_datasets: int = 4
    in_dist_hight: list = field(default_factory=lambda: [0.0, 0.0])
    out_dist_hight: list = field(default_factory=lambda: [0.0, 0.1, 0.2, 0.5, 1.0])
    dist_width: float = 1.0
    # Traj Dset specific
    n_obs_steps: int | None = None
    n_action_steps: int | None = None

@dataclass
class TwoBlockDatasetConfig:
    phase: str = 'train'
    dataset_id: str = '20240124_101445'
    wandb_project: str = None
    n_episodes: int = 50
    seed: int = 0
    stages: int = 2
    n_delta_steps: int = 5
    origin_shift: bool = False
    delta_action: bool = True
    # Below relevant for evaluation
    n_ood_datasets: int = 2
    n_boxes: int = 2
    in_dist_interval: list = field(default_factory=lambda: [0.0, 1.0])
    out_dist_interval: list = field(default_factory=lambda: [1.0, 1.5, 2.0])
    to_origin: bool = False
    additional_boxes_in_dist: bool = False
    delta_action_type: str = 'absolute'
    delta_action_step_size: float = 0.15
    # Traj Dset specific
    n_obs_steps: int | None = None
    n_action_steps: int | None = None

@dataclass
class OneBlockTCNBlockDatasetConfig:
    phase: str = 'train'
    dataset_id: str = '20240124_101445'
    wandb_project: str = 'block-to-centre-generalisation'
    n_episodes: int = 50
    seed: int = 0
    stages: int = 2
    n_delta_steps: int = 5
    origin_shift: bool = False
    normalised_goal_vector: bool = False
    delta_action: bool = True
    # Below relevant for evaluation
    n_ood_datasets: int = 2
    n_boxes: int = 2
    in_dist_interval: list = field(default_factory=lambda: [0.0, 1.0])
    out_dist_interval: list = field(default_factory=lambda: [1.0, 1.5, 2.0])
    to_origin: bool = False
    additional_boxes_in_dist: bool = False
    n_boxes: int = 2
    add_boxes_stay_at_origin: bool = False
    delta_action_type: str = 'absolute'
    delta_action_step_size: float = 0.15
    n_obs_steps: int | None = None
    n_action_steps: int | None = None

@dataclass
class PushTDatasetConfig:
    phase: str = 'train'
    dataset_id: str = '20240124_101445'
    wandb_project: str = 'pusht-generalisation'
    seed: int = 0
    render_size: int = 96
    control_hz: int = 10
    rec_fps: int = 20
    rec_crf: int = 14
    point_goal: bool = True
    goal_radius: float = 5
    n_training_episodes: int = 200
    max_train_episodes: int | None = None
    n_validation_episodes: int = 30
    n_validation_episodes_no_expert: int = 70
    n_test_episodes: int = 100
    delta_action: bool = False
    ee_pose_used: bool = True
    ee_orientation_used: bool = False
    ee_centric_frame: bool = False
    clipped_static_point_vector: bool = False
    clipped_region: float = None # 150
    clipped_static_point_vector: bool = False
    static_point_is_origin: bool = True
    static_point: list = None
    window_size_check_value: int = 1024
    in_dist_interval: list = field(default_factory=lambda: [32, 150])
    out_dist_interval: list = field(default_factory=lambda: [150, 214, 278, 342, 406])
    # obs_norm_mean: list = field(default_factory=lambda: (np.ones(20)*512).tolist())
    obs_norm_mean: list = None
    obs_norm_std: list = None
    obs_norm_min: list = None
    obs_norm_max: list = None
    action_norm_mean: list = None
    action_norm_std: list = None
    action_norm_min: list = None
    action_norm_max: list = None
    normalisation_mode: str = "gaussian" # 'gaussian' or 'limits'
    fit_per_trajectory_normaliser: bool = False
    pre_compute_transformed_data: bool = False
    load_obs_norm_stats: bool = True
    load_action_norm_stats: bool = True
    fit_normaliser_at_runtime: bool = False
    n_ood_datasets: int = 4
    legacy_data_loading: bool = False
    # Traj Dset specific
    horizon: int = None
    pad_before: int = None
    pad_after: int = None
    n_obs_steps: int | None = None
    n_action_steps: int | None = None
    # Legacy values
    object_centric_frame: bool = None
    object_centric_keypoint: bool = None
    include_object_pos_in_obs: bool = None
    include_object_ori_in_obs: bool = None
    object_pose_used: bool = None
    no_keypoint: bool = None
    normalised_static_point_vector: bool = None

@dataclass
class PushTRealDatasetConfig:
    """
    Dataset config for PushTReal dataset.

    Non-self explanatory parameters are explained below.

    Parameters
    ----------
    fit_per_trajectory_normaliser : bool
        Whether to fit the normaliser to the data samples as is saved (False),
        or to fit it over the normaliser to the dataset where each trajectory 
        as would be passed during training is first sampled, then transformed
        according to the selected frame transformation and then stacked together
        to fit the normaliser (True).
    """
    phase: str = 'train' # 'train', 'validation', 'test'
    seed: int = 1
    wandb_project: str  = 'pusht-real'
    dataset_id: str = '20251009_160000'
    n_training_episodes: int = 5
    n_validation_episodes: int = 0
    n_test_episodes: int = 0
    n_validation_episodes_no_trajectories: int = 0
    load_obs_norm_stats: bool = True
    load_action_norm_stats: bool = True
    fit_normaliser_at_runtime: bool = False
    normalisation_mode: str = "gaussian" # 'gaussian' or 'limits'
    fit_per_trajectory_normaliser: bool = False
    pre_compute_transformed_data: bool = False
    ee_pose_used: bool = True
    ee_orientation_used: bool = True
    ee_centric_frame: bool = False
    clipped_static_point_vector: bool = False
    clipped_region: float = None
    max_train_episodes: int | None = None
    obs_norm_mean: list = None
    obs_norm_std: list = None
    obs_norm_min: list = None
    obs_norm_max: list = None
    action_norm_mean: list = None
    action_norm_std: list = None
    action_norm_min: list = None
    action_norm_max: list = None
    in_dist_interval: list = field(default_factory=\
        lambda: [[-0.15, 0.15], [0.48, 0.62], [0.02, 0.02],  # Object position
                 [-0.15, 0.15], [0.5, 0.6], [0.05, 0.3]])  # Goal position
    out_dist_interval: list = field(default_factory=\
        lambda: [[-0.465, 0.465], [0.4, 0.7], [0.02, 0.02],  # Object position
                 [-0.465, 0.465], [0.4, 0.7], [0.05, 0.3]])  # Goal position
    # Traj Dset specific
    horizon: int = None
    pad_before: int = None
    pad_after: int = None
    n_obs_steps: int | None = None
    n_action_steps: int | None = None

@dataclass
class PushTOriginalDatasetConfig:
    phase: str = 'train'
    dataset_id: str = '20241118_103530'
    wandb_project: str = 'pusht-original-baseline-test'
    seed: int = 0
    render_size: int = 96
    control_hz: int = 10
    rec_fps: int = 20
    rec_crf: int = 14
    point_goal: bool = True
    goal_radius: float = 5
    # n_training_episodes: int = 200
    # n_validation_episodes: int = 30
    val_ratio: float = 0.02
    n_validation_episodes_no_expert: int = 70
    n_test_episodes: int = 100
    delta_action: bool = False
    ee_pose_used: bool = True
    ee_orientation_used: bool = False
    ee_centric_frame: bool = False
    clipped_static_point_vector: bool = False
    clipped_region: float = None # 150
    clipped_static_point_vector: bool = False
    static_point_is_origin: bool = True
    static_point: list = None
    window_size_check_value: int = 1024
    in_dist_interval: list = field(default_factory=lambda: [32, 150])
    out_dist_interval: list = field(default_factory=lambda: [150, 214, 278, 342, 406])
    # obs_norm_mean: list = field(default_factory=lambda: (np.ones(20)*512).tolist())
    obs_norm_mean: list = None
    obs_norm_std: list = None
    action_norm_mean: list = None
    action_norm_std: list = None
    load_obs_norm_stats: bool = True
    load_action_norm_stats: bool = True
    n_ood_datasets: int = 4
    legacy_data_loading: bool = False
    # Traj Dset specific
    horizon: int = None
    pad_before: int = None
    pad_after: int = None
    max_train_episodes: int | None = None
    n_obs_steps: int | None = None
    n_action_steps: int | None = None

@dataclass
class PickPlaceDatasetConfig:
    phase: str = 'train'
    dataset_id: str = '20240828_150425'
    wandb_project: str = 'mw-pick-place-generalisation'
    seed: int = 0
    n_training_episodes: int = 100
    max_train_episodes: int | None = None
    n_validation_episodes: int = 30
    n_test_episodes: int = 450
    n_validation_episodes_no_trajectories: int = 70
    # When not None, use format: 
    # fixed_goal: list = field(default_factory=lambda: [0.0, 0.55, 0.2])
    fixed_goal: list = None 
    in_dist_interval: list = field(default_factory=\
        lambda: [[-0.15, 0.15], [0.48, 0.62], [0.02, 0.02],  # Object position
                 [-0.15, 0.15], [0.5, 0.6], [0.05, 0.3]])  # Goal position
    out_dist_interval: list = field(default_factory=\
        lambda: [[-0.465, 0.465], [0.4, 0.7], [0.02, 0.02],  # Object position
                 [-0.465, 0.465], [0.4, 0.7], [0.05, 0.3]])  # Goal position
    # A non None default for norm stats could be: 
    # list = field(default_factory=lambda: (np.zeros(11)).tolist())
    obs_norm_mean: list = None
    obs_norm_std: list = None
    obs_norm_min: list = None
    obs_norm_max: list = None
    action_norm_mean: list = None
    action_norm_std: list = None
    action_norm_min: list = None
    action_norm_max: list = None
    normalisation_mode: str = "gaussian" # 'gaussian' or 'limits'
    fit_per_trajectory_normaliser: bool = False
    load_obs_norm_stats: bool = True
    load_action_norm_stats: bool = True
    fit_normaliser_at_runtime: bool = False
    pre_compute_transformed_data: bool = False
    ee_pose_used: bool = True
    ee_orientation_used: bool = False
    ee_centric_frame: bool = False
    clipped_static_point_vector: bool = False
    clipped_region: float = None
    clipped_dims: list = None
    # Traj Dset specific
    horizon: int = None
    pad_before: int = None
    pad_after: int = None
    n_obs_steps: int | None = None
    n_action_steps: int | None = None
    # Used for evaluation
    camera_name: str = 'topview'
    render_mode: str = 'rgb_array'
    n_selected_ood_episodes_eval: int | None = None
    object_idx_slice: slice = slice(0, 3)
    goal_idx_slice: slice = slice(3, 6)

@dataclass
class AssemblyDatasetConfig:
    phase: str = 'train'
    dataset_id: str = None
    wandb_project: str = 'mw-assembly-generalisation'
    seed: int = 0
    n_training_episodes: int = 100
    max_train_episodes: int | None = None
    n_validation_episodes: int = 30
    n_test_episodes: int = 450
    n_validation_episodes_no_trajectories: int = 70
    # When not None, use format: 
    # fixed_goal: list = field(default_factory=lambda: [0.0, 0.55, 0.2])
    ee_orientation_fixed_in_env: bool = True
    fixed_goal: list = field(default_factory=lambda: [0.1, 0.8, 0.05])
    in_dist_interval: list = field(default_factory=\
        lambda: [[-0.05, 0.05], [0.48, 0.62], [0.02, 0.02],  # Object position
                 [0.1, 0.1], [0.8, 0.8], [0.05, 0.05]])  # Goal position
    out_dist_interval: list = field(default_factory=\
        lambda: [[-0.465, 0.465], [0.4, 0.7], [0.02, 0.02],  # Object position
                 [0.1, 0.1], [0.8, 0.8], [0.05, 0.05]])  # Goal position
    # A non None default for norm stats could be: 
    # list = field(default_factory=lambda: (np.zeros(11)).tolist())
    obs_norm_mean: list = None
    obs_norm_std: list = None
    obs_norm_min: list = None
    obs_norm_max: list = None
    action_norm_mean: list = None
    action_norm_std: list = None
    action_norm_min: list = None
    action_norm_max: list = None
    normalisation_mode: str = "gaussian" # 'gaussian' or 'limits'
    fit_per_trajectory_normaliser: bool = False
    load_obs_norm_stats: bool = True
    load_action_norm_stats: bool = True
    fit_normaliser_at_runtime: bool = False
    pre_compute_transformed_data: bool = False
    ee_pose_used: bool = True
    ee_orientation_used: bool = False
    ee_centric_frame: bool = False
    clipped_static_point_vector: bool = False
    clipped_region: float = None
    clipped_dims: list = None
    # Traj Dset specific
    horizon: int = None
    pad_before: int = None
    pad_after: int = None
    n_obs_steps: int | None = None
    n_action_steps: int | None = None
    # clipped_dims: list = field(default_factory=lambda: [0, 1])
    # Used for evaluation
    camera_name: str = 'topview'
    render_mode: str = 'rgb_array'
    n_selected_ood_episodes_eval: int | None = None
    object_idx_slice: slice = slice(0, 3)
    object_angle_idx_slice: slice | None = None # When not none, use slice(3, 4)
    goal_idx_slice: slice = slice(3, 6)

    # We need to ensure that the slice values are slice objects even if they
    # are passed as lists. This is because the slice object is the one which
    # is used to slice the numpy arrays.
    def __post_init__(self):
        if isinstance(self.object_idx_slice, list):
            self.object_idx_slice = slice(*self.object_idx_slice)
        if isinstance(self.object_angle_idx_slice, list):
            self.object_angle_idx_slice = slice(*self.object_angle_idx_slice)
        if isinstance(self.goal_idx_slice, list):
            self.goal_idx_slice = slice(*self.goal_idx_slice)
        return None

@dataclass
class ModelOptimizerConfig:
    name: str = 'Adam'
    lr: float = 1e-3
    weight_decay: float = 0.01
    betas: tuple[float, float]=(0.9,0.95)

@dataclass
class LRSchedulerConfig:
    name: str = 'StepLR'
    step_size: int = 10
    gamma: float = 0.95
    lr_warmup_steps: int = None

######################################################################
# Needed for diffusion policy only
######################################################################
@dataclass
class EMAModelConfig:
    update_after_step: int = 0
    inv_gamma: float = 1.0
    power: float = 0.75
    min_value: float = 0.0
    max_value: float = 0.9999

@dataclass
class NoiseSchedulerDDPMConfig:
    type: str = 'DDPM'
    num_train_timesteps: int = 100
    beta_start: float = 0.0001
    beta_end: float = 0.02
    beta_schedule: str = 'squaredcos_cap_v2'
    variance_type: str = 'fixed_small' # Yilun's paper uses fixed_small_log instead, but easy to cause Nan
    clip_sample: bool = True # required when predict_epsilon=False
    prediction_type: str = 'epsilon' # or sample

@dataclass
class NoiseSchedulerDDIMConfig:
    type: str = 'DDIM'
    num_train_timesteps: int = 100
    beta_start: float = 0.0001
    beta_end: float = 0.02
    # beta_schedule is important
    # this is the best we found
    beta_schedule: str = 'squaredcos_cap_v2'
    clip_sample: bool = True
    set_alpha_to_one: bool = True
    steps_offset: int = 0
    prediction_type: str = 'epsilon' # or sample