import logging
from typing import Tuple, Dict
from dataclasses import asdict
import copy
import numpy as np

import torch
from torch.utils.data import DataLoader
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from .models.mlp import MLP
from .models.diffusion_policy.transformer_for_diffusion import (
    TransformerForDiffusion)
from .models.diffusion_policy.ema_model import EMAModel
from .models.diffusion_policy.lr_scheduler import get_scheduler
from .policies.diffusion_transformer_policy import (
    DiffusionTransformerLowdimPolicy)
from .configuration import Configuration, Task, ModelType
from .trainers.mlp_trainer import MLPTrainer
from .trainers.diffusion_transformer_trainer import DiffusionTransformerTrainer
from .trainers.base_trainer import BaseTrainer

logger = logging.getLogger(__name__)

def setup_trainer_dataloader(
        config: Configuration) -> Tuple[BaseTrainer, Dict[str, DataLoader]]:
    """
    Setup the trainer by intanciating all components.
    """
    optional_params_trainer = {}

    if config.model_type == ModelType.MLP:
        model = MLP(config.model_cfg)
        trainer_type = MLPTrainer
        optimizer_parameters = model.parameters()
    elif config.model_type == ModelType.DIFFUSION_TRANSFORMER:
        # The actual torch model
        low_model = TransformerForDiffusion(config.model_cfg)
        # Noise scheduler needed for diffusion
        sched_cfg = asdict(config.noise_scheduler_cfg)
        # Pop type
        type_ns = sched_cfg.pop('type')
        if type_ns == 'DDPM':
            noise_scheduler = DDPMScheduler(
                **sched_cfg)
        elif type_ns == 'DDIM':
            noise_scheduler = DDIMScheduler(
                **sched_cfg)
        else:
            raise ValueError(f"Noise scheduler type "
                             f"{config.noise_scheduler_cfg.type} not supported.")
        # Interface on doing diffusion with a transformer model
        model = DiffusionTransformerLowdimPolicy(
            model=low_model, noise_scheduler=noise_scheduler,
            config=config.model_cfg) 
        
        # Trainer class
        trainer_type = DiffusionTransformerTrainer
        # Get the optimizer parameters
        optimizer_parameters = low_model.get_optim_groups(
            weight_decay=config.model_optimizer_cfg.weight_decay)
        # Ema can be passed as an optional parameter
        if config.model_cfg.use_ema:
            ema_model = copy.deepcopy(model)
            ema = EMAModel(model=ema_model,
                           **asdict(config.ema_cfg))

            optional_params_trainer['ema'] = ema
            optional_params_trainer['ema_model'] = ema_model
    else:
        raise ValueError(f"Something went wrong. Model type {config.model_type}"
                         " not supported in trainer model setup.")

    # setup the optimizer after moving model to appropriate device
    optim_cfg = config.model_optimizer_cfg
    optim_cfg_dict = asdict(optim_cfg)
    # Remove name from dict
    optim_cfg_dict.pop('name')
    optimizer = getattr(torch.optim, optim_cfg.name)(
        optimizer_parameters, 
        **optim_cfg_dict)
    
    # get the dataloaders
    (train_dataloader, validation_dataloader, 
     test_dataloader) = get_dataloader(config)
    
    dataloaders = {
        "train": train_dataloader,
        "validation": validation_dataloader,
        "test": test_dataloader,
    }

    # Set up the learning rate scheduler
    if config.model_type == ModelType.MLP:
        # Remove None values of the learning rate scheduler config
        # This is done as some learning rate schedulers do not need all the
        # parameters and will throw an error if they are passed
        lr_scheduler_cfg = config.lr_scheduler_cfg
        lr_scheduler_cfg = asdict(lr_scheduler_cfg)
        lr_scheduler_cfg = {k: v 
            for k, v in lr_scheduler_cfg.items() if v is not None}
        lr_scheduler = getattr(torch.optim.lr_scheduler, 
                            lr_scheduler_cfg.pop('name'))(
            optimizer, **lr_scheduler_cfg)
    elif config.model_type == ModelType.DIFFUSION_TRANSFORMER:
        lr_scheduler_cfg = config.lr_scheduler_cfg
        # Compute the number of training steps
        num_training_steps = (  (len(train_dataloader) 
                                 * config.general_cfg.n_epochs)
                              // config.model_cfg.gradient_accumulate_every)
        lr_scheduler = get_scheduler(
            name=lr_scheduler_cfg.name,
            optimizer=optimizer,
            num_warmup_steps=config.lr_scheduler_cfg.lr_warmup_steps,
            num_training_steps=num_training_steps,)
    else:
        raise ValueError(f"Something went wrong. Model type {config.model_type}"
                         " has no learning rate scheduler setup.")
    
    # Set up normalizer
    if config.model_type == ModelType.MLP:
        pass
    elif config.model_type == ModelType.DIFFUSION_TRANSFORMER:
        normaliser = train_dataloader.dataset.get_normaliser()
        model.set_normalizer(normaliser)
        if config.model_cfg.use_ema:
            optional_params_trainer['ema_model'].set_normalizer(normaliser)
    else:
        raise ValueError(f"Something went wrong. Model type {config.model_type}"
                         " has no normalizer setup.")
        
    # setup the trainer
    trainer = trainer_type(model=model, optimizer=optimizer,
                         config=config, train_dataloader=train_dataloader,
                         validation_dataloader=validation_dataloader,
                         test_dataloader=test_dataloader,
                         lr_scheduler=lr_scheduler,
                         **optional_params_trainer)

    return trainer, dataloaders

def get_dataloader(config: Configuration) -> Tuple[DataLoader, 
                                                   DataLoader, 
                                                   DataLoader]:
    """
    Gets the dataloaders for the passed task
    
    Parameters
    ----------
    config : ConfigurationManager
        The configuration manager object holding the configuration for the 
        task
    
    Returns
    -------
    Tuple[DataLoader, DataLoader, DataLoader]
        Tuple of three dataloader objects for train, validation and test sets
    """

    logging.info("INIT: Getting dataloaders.")
    if config.task == Task.PUSH_T:
        train_loader, validation_loader, test_loader = \
            get_dataloader_pusht(config)
    elif config.task == Task.PICK_PLACE:
        train_loader, validation_loader, test_loader = \
            get_dataloader_pick_place(config)
    elif config.task == Task.ASSEMBLY:
        train_loader, validation_loader, test_loader = \
            get_dataloader_assembly(config)
    elif config.task == Task.PUSH_T_REAL:
        train_loader, validation_loader, test_loader = \
            get_dataloader_pusht_real(config)
    else:
        raise ValueError(f"Task {config.task} does not exist. "
                         "See the class Task for supported tasks.")
    logging.info("DONE: Getting dataloaders.")
    return train_loader, validation_loader, test_loader

def get_dataloader_pusht(config: Configuration) -> \
        Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Sets up and gets the dataloaders for the pusht dataset.

    Parameters
    ----------
    config : ConfigurationManager
        The configuration manager object holding the configuration for the
        task
    
    Returns
    -------
    Tuple[DataLoader, DataLoader, DataLoader]
        Tuple of two dataloader objects for train and validation sets
    """

    from .tasks.pusht.pusht_dataset import PushTDataset
    from .tasks.pusht.pusht_dataset_traj import PushTTrajectoryDataset
    
    logging.info("INIT: Loading *PushT* datasets.")

    # Select dataset class depending on the algorithm
    if config.model_type == ModelType.MLP:
        dataset_cls = PushTDataset
    elif config.model_type == ModelType.DIFFUSION_TRANSFORMER:
        dataset_cls = PushTTrajectoryDataset
    else:
        raise ValueError(f"Model type {config.model_type} not supported for "
                         "PushT task.")

    train_dataset = dataset_cls(config.train_dataset_cfg,
                                general_seed=config.general_cfg.seed)
    validation_dataset = dataset_cls(config.validation_dataset_cfg,
                                     general_seed=config.general_cfg.seed)
    test_dataset = dataset_cls(config.test_dataset_cfg,
                               general_seed=config.general_cfg.seed)

    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.general_cfg.batch_size, 
        num_workers=config.general_cfg.dataloader_num_workers,
        shuffle=True)

    validation_loader = DataLoader(
        validation_dataset, 
        batch_size=config.general_cfg.batch_size, 
        num_workers=config.general_cfg.dataloader_num_workers)
    
    # No test loader for now
    test_loader = None
    
    logging.info("DONE: Loading *PushT* datasets.")

    return train_loader, validation_loader, test_loader

def get_dataloader_pick_place(config: Configuration) -> \
        Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Sets up and gets the dataloaders for the pusht dataset.

    Parameters
    ----------
    config : ConfigurationManager
        The configuration manager object holding the configuration for the
        task
    
    Returns
    -------
    Tuple[DataLoader, DataLoader, DataLoader]
        Tuple of two dataloader objects for train and validation sets
    """

    from .tasks.mw_pick_place.pick_place_dataset import PickPlaceDataset
    from .tasks.mw_pick_place.pick_place_dataset_traj import (
        PickPlaceTrajectoryDataset)
    
    logging.info("INIT: Loading *PickPlace* datasets.")

    # Select dataset class depending on the algorithm
    if config.model_type == ModelType.MLP:
        DatasetCls = PickPlaceDataset
    elif config.model_type == ModelType.DIFFUSION_TRANSFORMER:
        DatasetCls = PickPlaceTrajectoryDataset
    else:
        raise ValueError(f"Model type {config.model_type} not supported for "
                         "PickPlace task.")

    train_dataset = DatasetCls(config.train_dataset_cfg,
                               general_seed=config.general_cfg.seed)
    validation_dataset = DatasetCls(config.validation_dataset_cfg,
                                    general_seed=config.general_cfg.seed)
    # test_dataset = PickPlaceDataset(config.test_dataset_cfg)

    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.general_cfg.batch_size, 
        num_workers=config.general_cfg.dataloader_num_workers,
        shuffle=True)

    validation_loader = DataLoader(
        validation_dataset, 
        batch_size=config.general_cfg.batch_size, 
        num_workers=config.general_cfg.dataloader_num_workers)
    
    # No test loader for now
    test_loader = None
    
    logging.info("DONE: Loading *PickPlace* datasets.")

    return train_loader, validation_loader, test_loader

def get_dataloader_assembly(config: Configuration) -> \
        Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Sets up and gets the dataloaders for the assembly dataset.

    Parameters
    ----------
    config : ConfigurationManager
        The configuration manager object holding the configuration for the
        task
    
    Returns
    -------
    Tuple[DataLoader, DataLoader, DataLoader]
        Tuple of two dataloader objects for train and validation sets
    """

    from .tasks.mw_assembly.assembly_dataset import AssemblyDataset
    from .tasks.mw_assembly.assembly_dataset_traj import (
        AssemblyTrajectoryDataset)
    
    logging.info("INIT: Loading *Assembly* datasets.")

    # train_dataset = AssemblyDataset(config.train_dataset_cfg)
    # validation_dataset = AssemblyDataset(config.validation_dataset_cfg)
    # Select dataset class depending on the algorithm
    if config.model_type == ModelType.MLP:
        DatasetCls = AssemblyDataset
    elif config.model_type == ModelType.DIFFUSION_TRANSFORMER:
        DatasetCls = AssemblyTrajectoryDataset
    else: 
        raise ValueError(f"Model type {config.model_type} not supported for "
                         "Assembly task.")

    train_dataset = DatasetCls(config.train_dataset_cfg,
                               general_seed=config.general_cfg.seed)
    validation_dataset = DatasetCls(config.validation_dataset_cfg,
                                    general_seed=config.general_cfg.seed)
    # test_dataset = AssemblyDataset(config.test_dataset_cfg)

    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.general_cfg.batch_size, 
        num_workers=config.general_cfg.dataloader_num_workers,
        shuffle=True)

    validation_loader = DataLoader(
        validation_dataset, 
        batch_size=config.general_cfg.batch_size, 
        num_workers=config.general_cfg.dataloader_num_workers)
    
    # No test loader for now
    test_loader = None
    
    logging.info("DONE: Loading *Assembly* datasets.")

    return train_loader, validation_loader, test_loader

def get_dataloader_pusht_real(config: Configuration) -> \
        Tuple[DataLoader, DataLoader, DataLoader]:
    from .tasks.pusht_real.pusht_real_dataset_traj import (
        PushTRealTrajectoryDataset)
    
    logging.info("INIT: Loading *PushT Real* datasets.")

    # Select dataset class depending on the algorithm
    if config.model_type == ModelType.MLP:
        raise NotImplementedError("MLP not supported for PushT Real.")
    elif config.model_type == ModelType.DIFFUSION_TRANSFORMER:
        dataset_cls = PushTRealTrajectoryDataset

    train_dataset = dataset_cls(config.train_dataset_cfg,
                                general_seed=config.general_cfg.seed)
    # Get the sampled training mask for the validation set
    train_mask = train_dataset.get_data_split_mask()
    validation_dataset = dataset_cls(
        config.validation_dataset_cfg,
        general_seed=config.general_cfg.seed,
        set_mask=(np.logical_not(train_mask))
    )

    # Ensure that train and validation sets do not overlap
    validation_mask = validation_dataset.get_data_split_mask()
    assert np.all(np.logical_not(train_mask & validation_mask)), (
        "Train and validation sets overlap. There is a bug somewhere.")

    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.general_cfg.batch_size, 
        num_workers=config.general_cfg.dataloader_num_workers,
        shuffle=True)

    validation_loader = DataLoader(
        validation_dataset, 
        batch_size=config.general_cfg.batch_size, 
        num_workers=config.general_cfg.dataloader_num_workers)

    # No test loader for now
    test_loader = None

    logging.info("DONE: Loading *PushT Real* datasets.")

    return train_loader, validation_loader, test_loader