from copy import copy, deepcopy
import logging
from typing import Any
from pathlib import Path
from dataclasses import asdict

import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from ood_gen.configuration import Configuration, Task, ModelType
from ood_gen.evaluator import (BaseModelForEvaluation, MLPForEvaluation, 
                               DiffusionTransformerForEvaluation)
from ood_gen.models.mlp import MLP
from ood_gen.models.diffusion_policy.transformer_for_diffusion import (
    TransformerForDiffusion)
from ood_gen.policies.diffusion_transformer_policy import (
    DiffusionTransformerLowdimPolicy)
from ood_gen.utils.utils import get_project_root

logger = logging.getLogger(__name__)

def setup_evaluation_model(config: Configuration,
                           load_ckpt_path: Path) -> BaseModelForEvaluation:
    """
    Setup the evaluation model.
    """
    # Setup evaluation model depending on the model type
    if config.model_type == ModelType.MLP:
        model = MLP(config.model_cfg)
        eval_model = MLPForEvaluation(model, config, load_ckpt_path)
    elif config.model_type == ModelType.DIFFUSION_TRANSFORMER:
        # The torch transformer model
        low_model = TransformerForDiffusion(config.model_cfg)
        # Noise scheduler for diffusion 
        sched_cfg = asdict(config.noise_scheduler_cfg)
        # Pop type
        type_ns = sched_cfg.pop('type')
        if type_ns == 'DDPM':
            noise_scheduler = DDPMScheduler(**sched_cfg)
        elif type_ns == 'DDIM':
            noise_scheduler = DDIMScheduler(**sched_cfg)
        else:
            raise ValueError(f'Invalid noise scheduler type {type_ns}.')
        # Interface on doing diffusion with a transformer model
        model = DiffusionTransformerLowdimPolicy(
            model=low_model, noise_scheduler=noise_scheduler,
            config=config.model_cfg)         

        if config.model_cfg.use_ema:
            ema_model = deepcopy(model)
        else:
            ema_model = None
        eval_model = DiffusionTransformerForEvaluation(
            model, ema_model, config, load_ckpt_path)
    else:
        raise ValueError(f'Invalid model type {config.model_type}.')

    if (config.task == Task.PUSH_T
            or config.task == Task.PICK_PLACE
            or config.task == Task.ASSEMBLY
            or config.task == Task.PUSH_T_REAL):
        # dataset_folder_name = config.task_to_dataset_name[config.task]
        # normaliser = setup_normaliser(
        #         config.train_dataset_cfg,
        #         config.train_dataset_cfg.dataset_id,
        #         dataset_folder_name,
        #         logger)
        # Need dataset to get the normalisation object
        dataloaders = get_evaluation_dataloaders(config)
        # Get the normalisation statistics from the dataset
        normaliser = dataloaders['train'].dataset.get_normaliser()
        eval_model.set_normalizer(normaliser)
    else:
        raise ValueError(f'Invalid task {config.task}. Cannot set '
                         'normalisation statistics in evaluation model '
                         'setup.')
    
    eval_model.set_normalizer(normaliser)

    return eval_model


def get_evaluation_function(config: Configuration) -> Any:
    """
    Get the evaluation function.
    """
    # Import eval functions
    # Import eval function for tasks which need specific packages only in case
    # those tasks are used
    from .tasks.pusht.pusht_evaluate import push_t_eval
    from ood_gen.tasks.pusht_real.pusht_real_evaluate import pusht_real_eval

    # Select according to task
    if config.task == Task.PUSH_T:
        evaluation_function = push_t_eval
    elif config.task == Task.PICK_PLACE:
        from ood_gen.tasks.mw_pick_place.evaluate_pick_place import (
            pick_place_eval
        )
        evaluation_function = pick_place_eval
    elif config.task == Task.ASSEMBLY:
        from ood_gen.tasks.mw_assembly.assembly_evaluate import assembly_eval
        evaluation_function = assembly_eval
    elif config.task == Task.PUSH_T_REAL:
        evaluation_function = pusht_real_eval
    else:
        raise ValueError(f'The task {config.task} has no evaluation function.')

    return evaluation_function


def get_evaluation_dataloaders(config: Configuration) -> Any:
    """
    Get the evaluation dataloaders.
    """
    # Import dataset
    from ood_gen.tasks.pusht.pusht_dataset import PushTDataset
    from ood_gen.tasks.pusht.pusht_dataset_traj import PushTTrajectoryDataset
    from ood_gen.tasks.mw_pick_place.pick_place_dataset import PickPlaceDataset
    from ood_gen.tasks.mw_pick_place.pick_place_dataset_traj import (
        PickPlaceTrajectoryDataset)
    from ood_gen.tasks.mw_assembly.assembly_dataset import AssemblyDataset
    from ood_gen.tasks.mw_assembly.assembly_dataset_traj import (
        AssemblyTrajectoryDataset)
    from ood_gen.tasks.pusht_real.pusht_real_dataset_traj import (
        PushTRealTrajectoryDataset)
    # Select according to task
    if config.task == Task.PUSH_T_REAL:
        extra_kwargs = {}
        if config.model_type == ModelType.DIFFUSION_TRANSFORMER:
                DatasetClass = PushTRealTrajectoryDataset
                extra_kwargs['block_pre_compute'] = True
        else:
            raise ValueError(
                f'Invalid model type {config.model_type} for PUSH_T_REAL.'
            )
         
        train_config = copy(config.train_dataset_cfg)
        train_dataset = DatasetClass(
            train_config,
            **extra_kwargs,
            general_seed=config.general_cfg.seed
        )
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset, batch_size=config.general_cfg.batch_size,
            shuffle=False)
        
        # Load test dataset initial states if they exist
        # Initial states
        load_folder = train_dataset.get_load_folder()

        # Train / Validation data
        data_time_stamp = config.validation_dataset_cfg.dataset_id
        train_val_fname = f'{data_time_stamp}_test_initial_states_id.csv'
        train_val_is_path = load_folder / train_val_fname
        # Check if the file exists
        file_exists = train_val_is_path.exists()
        if not file_exists:
            train_val_is_path = None

        # OOD
        ood_fname = f'{data_time_stamp}_test_initial_states_ood.csv'
        ood_is_path = load_folder / ood_fname
        file_exists = ood_is_path.exists()
        if not file_exists:
            ood_is_path = None
            
        dataloaders = {'train': train_dataloader,
                       'train_validation_initial_states': train_val_is_path,
                       'ood_initial_states': ood_is_path,}
    elif (config.task == Task.PUSH_T
        #   or config.task == Task.PUSH_T_REAL
          or config.task == Task.PICK_PLACE
          or config.task == Task.ASSEMBLY):
        
        dataset_folder = config.task_to_dataset_name[config.task]

        if config.task == Task.PUSH_T:
            test_is_suffix = 'expert'
            if config.model_type == ModelType.MLP:
                DatasetClass = PushTDataset
            elif config.model_type == ModelType.DIFFUSION_TRANSFORMER:
                DatasetClass = PushTTrajectoryDataset
            else:
                raise ValueError(f'Invalid model type {config.model_type}.')
        elif config.task == Task.PUSH_T_REAL:
            test_is_suffix = 'traj'
            if config.model_type == ModelType.DIFFUSION_TRANSFORMER:
                DatasetClass = PushTRealTrajectoryDataset
            else:
                raise ValueError(
                    f'Invalid model type {config.model_type} for PUSH_T_REAL.'
                )
        elif config.task == Task.PICK_PLACE:
            test_is_suffix = 'traj'
            if config.model_type == ModelType.MLP:
                DatasetClass = PickPlaceDataset
            elif config.model_type == ModelType.DIFFUSION_TRANSFORMER:
                DatasetClass = PickPlaceTrajectoryDataset
            else:
                raise ValueError(f'Invalid model type {config.model_type}.')
        elif config.task == Task.ASSEMBLY:
            test_is_suffix = 'traj'
            if config.model_type == ModelType.MLP:
                DatasetClass = AssemblyDataset
            elif config.model_type == ModelType.DIFFUSION_TRANSFORMER:
                DatasetClass = AssemblyTrajectoryDataset
            else:
                raise ValueError(f'Invalid model type {config.model_type}.')
        else:
            raise ValueError(f'Something went wrong with the eval dataloader of'
                              ' task {config.task}.')
        # Validation
        validation_config = copy(config.validation_dataset_cfg)
        validation_dataset = DatasetClass(validation_config, 
                                          general_seed=config.general_cfg.seed)
        validation_dataloader = torch.utils.data.DataLoader(
            validation_dataset, batch_size=config.general_cfg.batch_size,
            shuffle=False)
        # Train
        train_config = copy(config.train_dataset_cfg)
        train_dataset = DatasetClass(train_config,
                                     general_seed=config.general_cfg.seed)
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset, batch_size=config.general_cfg.batch_size,
            shuffle=False)

        # Initial states
        load_folder = train_dataset.get_load_folder()

        # Train / Validation data
        data_time_stamp = config.validation_dataset_cfg.dataset_id
        project_root = get_project_root()
        train_val_fname = f'{data_time_stamp}_initial_states_trainval.csv'
        train_val_is_path = load_folder / train_val_fname

        # OOD
        ood_is_path = []
        if config.task == Task.PUSH_T:
            if config.test_dataset_cfg.n_ood_datasets == 1:
                ood_fname = f'{data_time_stamp}_initial_states_test.csv'
                ood_is_path.append(load_folder / ood_fname)
            else:
                # Push T can have multiple OOD datasets
                for i in range(config.test_dataset_cfg.n_ood_datasets):
                    ood_fname = f'{data_time_stamp}_initial_states_test_{i}.csv'
                    ood_is_path.append(load_folder / ood_fname)
        elif (config.task == Task.PICK_PLACE
              or config.task == Task.ASSEMBLY):
            ood_fname = f'{data_time_stamp}_initial_states_ood.csv'
            ood_is_path.append(load_folder / ood_fname)

        # Additional validation initial states
        additional_val_fname = (f'{data_time_stamp}_initial_states_val_no_'
                                + test_is_suffix + '.csv')
        additional_val_is_path = (load_folder
                                  / additional_val_fname)
        file_exists = additional_val_is_path.exists()
        if not file_exists:
            additional_val_is_path = None

        dataloaders = {'validation': validation_dataloader,
                       'train': train_dataloader,
                       'train_validation_initial_states': train_val_is_path,
                       'ood_initial_states': ood_is_path,
                       'val_no_expert_initial_states': additional_val_is_path}
        
    else:
        raise ValueError(f'The task {config.task} has no evaluation dataloader.')

    return dataloaders


def get_meta_evaluation_function(task: Task) -> Any:
    """
    Get the evaluation function.
    """
    # Import eval functions
    from ood_gen.tasks.pusht.pusht_meta_evaluate import push_t_meta_eval
    from ood_gen.tasks.mw_pick_place.meta_evaluate_pick_place import \
        pick_place_meta_eval
    from ood_gen.tasks.mw_assembly.assembly_meta_evaluate \
        import assembly_meta_eval
    # Select according to task
    if task == Task.PUSH_T:
        evaluation_function = push_t_meta_eval
    elif task == Task.PICK_PLACE:
        evaluation_function = pick_place_meta_eval
    elif task == Task.ASSEMBLY:
        evaluation_function = assembly_meta_eval
    else:
        raise ValueError(f'The task {task} has no meta evaluation function.')

    return evaluation_function