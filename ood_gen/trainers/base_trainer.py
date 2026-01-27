# Inspired by https://github.com/victoresque/pytorch-template
import logging
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from ood_gen.configuration import Configuration

class BaseTrainer:
    """
    Base class for all trainers
    """

    def __init__(self,
                 model: nn.Module,
                 optimizer: torch.optim,
                 config: Configuration,
                 lr_scheduler: torch.optim.lr_scheduler = None) -> None:
        # Save config
        self.config = config

        # Save model and optimizer
        self.model = model
        self.optimizer = optimizer

        # Save lr scheduler
        if lr_scheduler is not None:
            self.lr_scheduler = lr_scheduler
            self.with_lr_scheduler = True
        else:
            self.with_lr_scheduler = False

        # Save number of epochs and current epoch
        self.epochs = config.general_cfg.n_epochs

        self.start_epoch = 0

        # Save device
        self.device = config.device

        # Save checkpoint directory
        if config.checkpoint_dir.exists():
            self.checkpoint_dir = config.checkpoint_dir
        else:
            raise FileNotFoundError(f'Checkpoint directory'
                                    '{self.config.checkpoint_dir} not found.')

        # Setup logging
        self._setup_logging()

        # Handle checkpointing
        self.save_frequency = config.general_cfg.checkpoint_load_frequency

        if self.config.general_cfg.resume_from_checkpoint:
            self._load_checkpoint(self.config.resume_from_checkpoint_path)
            self.logger.info(f'Resuming training from epoch {self.start_epoch}')
            self.resumed_from_checkpoint = True
        else:
            self.logger.info('Starting training from scratch.')
            self.resumed_from_checkpoint = False

        # Set model to device
        self.model.to(self.device)

        self.logger.info(f'Running on device: {self.device}')

        # Set frequency of printing results to screen
        self.print_frequency = 5

        return None

    def _setup_logging(self) -> None:
        """
        Setup logging
        """
        self.logger = logging.getLogger(self.__class__.__name__)

    def _train_epoch(self, epoch: int) -> dict:
        """
        Training logic for an epoch

        Parameters
        ----------
        epoch : int
            Current training epoch.

        """

        raise NotImplementedError
    
    def _additional_evaluation_epoch(self, epoch: int) -> dict:
        """
        Perform additional evaluation logic for an epoch which can happen at 
        a different frequency than the training epochs.

        Base implementation returns an empty dictionary.

        Parameters
        ----------
        epoch : int
            Current training epoch.
        """
        return {}

    def train(self) -> None:
        """
        Full training logic
        """

        # If start epoch is larger than the max number of epochs,
        # then no training is necessary
        if self.start_epoch >= self.epochs:
            self.logger.info('Resuming from checkpoint at epoch/total epochs: '
                             f'[{self.start_epoch}/{self.epochs}]. No training '
                             'will be done.')
            return None

        # Loop over epochs
        for epoch in tqdm(range(self.start_epoch, self.epochs)):
            result = self._train_epoch(epoch)

            # save logged informations into log dict
            log = {}
            log.update(result)

            # print logged informations to the screen
            if ((epoch % self.print_frequency == 0) 
                    or (epoch == self.epochs - 1)):
                self.logger.info(f'Epoch: [{epoch + 1} | {self.epochs}]')
                for key, value in log.items():
                    self.logger.info(f'{key}: {value:.4f}')

            if (epoch % self.save_frequency == 0) and (epoch != 0):
                self._save_checkpoint(epoch)
            
            # Perform additional evaluation logic
            if ((epoch % self.config.general_cfg.additonal_evaluation_frequency
                        == 0) 
                    and (epoch != 0)):
                _ = self._additional_evaluation_epoch(epoch)

        self._save_checkpoint(epoch, is_final=True)

        return None

    def _save_checkpoint(self, epoch: int, is_final: bool = False) -> None:
        """
        Save model checkpoint

        Parameters
        ----------
        epoch : int
            Current training epoch.
        """
        # Check to see it dataset has a normalization transform
        # if hasattr(self.train_dataloader, 'normalization_transform'):
        ckpt = {}
        try:
            norm = self.train_dataloader.dataset.input_space_norm
            ckpt['normalization'] = norm
        except:
            pass

        # Save epoch and config
        ckpt.update({
            'epoch': epoch,
            'config': self.config,
            'state_dicts': dict(),
            'types': dict()})
        
        # Save all information of members which have state dicts and a function
        # to load state dicts
        for key, value in self.__dict__.items():
            if (hasattr(value, 'state_dict') 
                    and hasattr(value, 'load_state_dict')):
                ckpt['state_dicts'][key] = value.state_dict()
                ckpt['types'][key] = type(value).__name__

        # Modify name for final checkpoint
        if is_final:
            filename = self.checkpoint_dir / 'final_checkpoint.ckpt'
            final_path = Path(filename)
            if final_path.is_file():
                # If the file already exists, rename it
                final_path.rename(
                    final_path.parent /
                    f'final_checkpoint_loaded_at_epoch_{self.start_epoch}.ckpt')
        else:
            filename = self.checkpoint_dir / f'checkpoint_epoch_{epoch + 1}.ckpt'

        # Use torch method to save checkpoint 
        torch.save(ckpt, filename)
        self.logger.info(f'DONE: Saving checkpoint to {filename}')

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
        bc_entries = ['model_arch', 'optimizer_type', 'lr_scheduler_type']
        bc_entries_to_self = {'model_arch': 'model',
                              'optimizer_type': 'optimizer',
                              'lr_scheduler_type': 'lr_scheduler'}
        all_bc_entries_in_ckpt = []

        for entry in bc_entries:
            if entry in ckpt:
                all_bc_entries_in_ckpt.append(True)
                current_model_entry = bc_entries_to_self[entry]
                entry_to_types[current_model_entry] = ckpt[entry]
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
            entry_to_types = ckpt['types']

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
        bc_entries = ['model', 'optimizer', 'lr_scheduler']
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
            entry_to_state_dicts = ckpt['state_dicts']
                
        # Load the state dicts into the members
        for current_entry, current_state_dict in entry_to_state_dicts.items():
            self.__dict__[current_entry].load_state_dict(current_state_dict)

        ######################################################
        # Leave a note in the load location that the checkpoint was loaded
        with open(self.config.experiment_dir / 'changelog.txt', 'a') as f:
            now_string = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            if self.start_epoch < self.epochs:

                f.write('\n=================================================\n')
                f.write(
                    f'Loaded checkpoint from {load_path}\nat {now_string} '
                    f'and will resume training at epoch {self.start_epoch}.'
                )
            else:
                f.write('\n=================================================\n')
                f.write(f'Loaded checkpoint from {load_path}\nat {now_string} '
                        f'and training will not resume as loaded at epoch '
                        f'{self.start_epoch} out of {self.epochs}.')

        self.logger.info(f'DONE: Loading checkpoint from {load_path}')

        return None