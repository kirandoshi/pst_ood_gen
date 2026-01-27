import logging
from typing import Any
from pathlib import Path

import torch
from torch import nn

from .configuration import Configuration
from .policies.diffusion_transformer_policy import (
    DiffusionTransformerLowdimPolicy)
from .models.mlp import MLP

from ood_gen.models.diffusion_policy.normalizer import LinearNormalizer

class BaseModelForEvaluation():
    """
    Base class for all evaluators.
    """

    def __init__(self, 
                 model: nn.Module,
                 config: Configuration,
                 load_ckpt_path: Path) -> None:
        """
        Initializes the evaluator.
        """
        self.config = config

        self.model = model

        self._setup_logging()

        ######################################################
        # Load model from final checkpoint

        # Keys to load
        # (backwards compatibility and new format keys)
        # Either append to the keys of the child class or define them here
        if not hasattr(self, 'type_keys_load_bc'):
            self.type_keys_load_bc = ['model_arch']
        else:
            self.type_keys_load_bc.append('model_arch')
        # Need to map the type keys to the actual members
        if not hasattr(self, 'type_key_to_member_bc'):
            self.type_key_to_member_bc = {'model_arch': 'model'}
        else:
            self.type_key_to_member_bc['model_arch'] = 'model'

        if not hasattr(self, 'state_dict_keys_load_bc'):
            self.state_dict_keys_load_bc = ['model']
        else:
            self.state_dict_keys_load_bc.append('model')

        if not hasattr(self, 'keys_load'):
            self.keys_load = ['model']
        else:
            self.keys_load.append('model')

        # Load from path
        if load_ckpt_path is not None and load_ckpt_path.exists():
            load_path = load_ckpt_path
            self._load_checkpoint(load_path)
        else:
            raise ValueError(f'Invalid checkpoint path {load_ckpt_path}.')

        # Save device 
        self.device = config.device

        self.model.to(self.device)

        self.logger.info(f'Running on device {self.device}')

        # Set model to evaluation mode
        self.model.eval()

        self.logger.info('Model set to evaluation mode.')

        # Set wandb run id
        self.wandb_run_id = None

        # Initialise normalisation parameters
        self.normaliser: LinearNormalizer | None = None
        self.normalise_input = False
        self.normalise_output = False

        return None
    
    def set_normalizer(self, normaliser: LinearNormalizer) -> None:
        """
        Set the normalizer. Raise error if called for a model that does not
        support this type of interface.
        """
        # Ensure normalizer is on the correct device
        normaliser.to(self.device)

        self.normaliser = normaliser

        if 'obs' in self.normaliser.params_dict.keys():
            self.normalise_input = True
            self.logger.info('Observation normalisation values set.')
        
        if 'action' in self.normaliser.params_dict.keys():
            self.normalise_output = True
            self.logger.info('Action normalisation values set.')

        return None
    
    def _normalise_input(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalise input.
        """
        if self.normalise_input:
            # Keep the original datatype
            datatype = x.dtype
            entry_dict = {'obs': x}
            out_dict = self.normaliser.normalize(entry_dict)
            x = out_dict['obs']
            # Ensure that the datatype is the same as before
            x = x.to(datatype)

        return x
    
    def _un_normalise_output(self, y: torch.Tensor) -> torch.Tensor:
        """
        Un-normalise output.
        """
        if self.normalise_output:
            # Keep the original datatype
            datatype = y.dtype
            entry_dict = {'action': y}
            out_dict = self.normaliser.unnormalize(entry_dict)
            y = out_dict['action']
            # Ensure that the datatype is the same as before
            y = y.to(datatype)
        
        return y
    
    def _normalise_output(self, y: torch.Tensor) -> torch.Tensor:
        """
        Normalise output.
        """
        if self.normalise_output:
            # Keep the original datatype
            datatype = y.dtype
            entry_dict = {'action': y}
            out_dict = self.normaliser.normalize(entry_dict)
            y = out_dict['action']
            # Ensure that the datatype is the same as before
            y = y.to(datatype)
        
        return y

    def _setup_logging(self) -> None:
        """
        Setup logging
        """
        self.logger = logging.getLogger(self.__class__.__name__)

        return None
    
    def _load_checkpoint(self, load_path: Path) -> None:
        """
        Load model checkpoint

        Parameters
        ----------
        load_path : Path
            Path to checkpoint file.
        """

        # Load checkpoint
        if load_path.is_file():
            # Technically unsafe, but we only load our own pickles here
            ckpt = torch.load(load_path, weights_only=False)
        else:
            raise FileNotFoundError(f'Checkpoint file {load_path} not found.')
        
        ######################################################
        # Check if the checkpoint was trained with the same
        # types of entries with state dicts to load
        entry_to_types = dict()
        
        # Access the following three entries in a way that is backwards
        # compatible with the old way of saving
        bc_entries = self.type_keys_load_bc
        bc_entries_to_self = self.type_key_to_member_bc
        all_bc_entries_in_ckpt = []

        for entry in bc_entries:
            if entry in ckpt:
                all_bc_entries_in_ckpt.append(True)
                current_model_type = bc_entries_to_self[entry]
                entry_to_types[current_model_type] = ckpt[entry]
            else:
                all_bc_entries_in_ckpt.append(False)
        
        # Check that if one of the entries is in the checkpoint, all of them are
        if any(all_bc_entries_in_ckpt) and not all(all_bc_entries_in_ckpt):
            error = ValueError(
                'If one of the entries model_arch, optimizer_type, or '
                'lr_scheduler_type is in the checkpoint, all of them have to '
                'be in the checkpoint.')
            error = ValueError(
                'If one of the entries are saved in the checkpoint in the '
                'backwards compatibility format, all of them must be there')
            self.logger.error(error)
            raise error
        
        # If all bc entries are not in the checkpoint, then the new format is
        # used
        if not any(all_bc_entries_in_ckpt):
            # Only get the types of the entries we want to load
            for entry in self.keys_load:
                entry_to_types[entry] = ckpt['types'][entry]

        for current_entry, current_value in entry_to_types.items():
            if current_value != type(self.__dict__[current_entry]).__name__:
                error = ValueError(
                    f'Checkpoint was trained with {current_entry} type '
                    f' {current_value} but is being loaded into '
                    f'{type(self.__dict__[current_entry]).__name__}.')
                self.logger.error(error)
                raise error

        ######################################################
        # Load epoch, model state, and optimizer state
        # Start at epoch + 1 because we need to start from the epoch after the 
        # one thas was saved
        self.start_epoch = ckpt['epoch'] + 1
        
        ######################################################
        # Load the state dicts into the members

        # Get the state dicts from the checkpoint
        entry_to_state_dicts = dict()

        # Access the following three entries in a way that is backwards
        # compatible with the old way of saving
        bc_entries = self.state_dict_keys_load_bc
        all_bc_entries_in_ckpt = []
        for entry in bc_entries:
            if entry in ckpt:
                all_bc_entries_in_ckpt.append(True)
                entry_to_state_dicts[entry] = ckpt[entry]
            else:
                all_bc_entries_in_ckpt.append(False)
        
        # Check that if one of the entries is in the checkpoint, all of them are
        if any(all_bc_entries_in_ckpt) and not all(all_bc_entries_in_ckpt):
            error = ValueError(
                'If one of the entries model, optimizer, or lr_scheduler is '
                'in the checkpoint, all of them have to be in the checkpoint.')
            error = ValueError(
                'If one of the entries are saved in the checkpoint in the '
                'backwards compatibility format, all of them must be there')
            self.logger.error(error)
            raise error
        
        # If all bc entries are not in the checkpoint, then the new format is
        # used
        if not any(all_bc_entries_in_ckpt):
            # Only get the types of the entries we want to load
            for entry in self.keys_load:
                entry_to_state_dicts[entry] = ckpt['state_dicts'][entry]
                
        # Load the state dicts into the members
        for current_entry, current_state_dict in entry_to_state_dicts.items():
            self.__dict__[current_entry].load_state_dict(current_state_dict)
        
        self.logger.info(f'DONE: Loading checkpoint from {load_path}')

        return None
    
    def store_wandb_run_id(self, run_id: str, wandb_active: bool) -> None:
        """
        Save wandb run id to class attribute.
        """
        if wandb_active:
            self.wandb_run_id = run_id
        else:
            self.wandb_run_id = None

        return None
    
    def evaluate(self, x: torch.Tensor) -> Any:
        """
        Evaluate the model.
        """
        raise NotImplementedError
    
class MLPForEvaluation(BaseModelForEvaluation):
    """
    MLP for evaluation.
    """

    def __init__(self, 
                 model: MLP,
                 config: Configuration,
                 load_ckpt_path: Path) -> None:
        """
        Initializes the evaluator.
        """
        super().__init__(model, config, load_ckpt_path)

        return None
    
    def evaluate(self, x: torch.Tensor) -> Any:
        """
        Evaluate the model.
        """
        # Normalise input
        x = self._normalise_input(x)
        # Forward pass
        y = self.model(x)
        # Un-normalise output
        y = self._un_normalise_output(y)
        return y    
    
class DiffusionTransformerForEvaluation(BaseModelForEvaluation):
    """
    Interface for the Diffusion Transformer policy. Basically a wrapper around
    the DiffusionTransformerLowdimPolicy.
    """

    def __init__(self,
                 model: DiffusionTransformerLowdimPolicy,
                 ema_model: DiffusionTransformerLowdimPolicy | None,
                 config: Configuration,
                 load_ckpt_path: Path) -> None:
        """
        Initializes the evaluator.
        """
        # Initialise child class specific members
        if config.model_cfg.use_ema:
            self.ema_model = ema_model

            self.keys_load = ['ema_model']

        # Call parent class init
        super().__init__(model, config, load_ckpt_path)

        if self.config.model_cfg.use_ema:
            # Prepare EMA model
            self.ema_model.to(self.device)

            self.logger.info(f'Running on device {self.device}')

            # Set model to evaluation mode
            self.ema_model.eval()

            self.logger.info('Model set to evaluation mode.')

            # Set which model to use
        
            self.model_to_use = self.ema_model
        else:
            self.model_to_use = self.model

        return None
    
    def evaluate(self, x: torch.Tensor) -> Any:
        """
        Evaluate the model.
        """
        # Make compatible
        obs = {'obs': x}
        with torch.no_grad():
            action_dict = self.model_to_use.predict_action(obs)
        
        return action_dict['action']
    
    def set_normalizer(self, normaliser: LinearNormalizer) -> None:
        # Call the parent class method
        super().set_normalizer(normaliser)
        
        # Also set in the wrapped policy

        # Ensure normalizer is on the correct device
        normaliser.to(self.device)

        self.model_to_use.set_normalizer(normaliser)

        return None