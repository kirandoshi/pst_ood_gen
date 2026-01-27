import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

from ruamel.yaml import YAML
import torch
import wandb

from .configuration import Configuration, Task
from .utils.utils import get_project_root

logger = logging.getLogger(__name__)


class ExperimentManagerBase():
    """
    Handles the experiment.
    """
    def __init__(self, cfg: Dict, create_plot_dir: bool = True) -> None:
        # =================================================================
        # Handle experiment id 
        ## Get experiment_id from config if it exists 
        cfg_experiment_id = cfg.get('experiment_id', None)
        ## Get task from config
        task = Task[cfg.get('task', 'PUSH_T')]
        ## Set bool if experiment is resuming from a checkpoint
        self.resume_from_checkpoint = False
        ## Set experiment id, function sets self.resume_from_checkpoint
        ## if experiment_id is not None
        self.experiment_id = self._setup_experiment_id(cfg_experiment_id,
                                                       task)
        
        # =================================================================
        # Set up saving directories
        self._setup_saving_dirs(create_plot_dir)

        # =================================================================
        # Handle checkpoint loading path
        self.resume_from_checkpoint_path = self._setup_checkpoint_load_path()
        self.dirs.update({'resume_from_checkpoint_path': 
                          self.resume_from_checkpoint_path})

        # =================================================================
        # Set up the config from loaded pickle or from yaml
        self.config = self._setup_config(cfg)

        # =================================================================
        # A variable to keep track of wandb sweep parameters
        self.wandb_sweep_dict = {}

        # =================================================================
        # A variable to keep track if we are wandb is active and saving to 
        # server
        self.wandb_active = False

        return None
    
    def get_config(self) -> Configuration:
        return self.config
    
    def _setup_config(self, cfg: Dict[str, Any]) -> Configuration:
        # Loading from pickle
        if self.resume_from_checkpoint:
            if not self.resume_from_checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Checkpoint file {self.resume_from_checkpoint_path} does "
                     "not exist.")
            # Technically unsafe, but we only load our own pickles here
            ckpt = torch.load(self.resume_from_checkpoint_path, weights_only=False)
            config = ckpt['config']
            # Need ensure that config value which informs that the experiment
            # is resuming from a checkpoint is set to True
            n_epochs = None if cfg.get('general', None) is None else \
                cfg.get('general', None).get('n_epochs', None)
            config = self._modify_pickled_config(config,
                                                 n_epochs=n_epochs)
        else:
            # Loading from yaml
            config = Configuration(cfg, self.experiment_id, self.dirs)

        # Set tracking of initialisation
        self._config_initialised = True
        return config
    
    def _modify_pickled_config(self, 
                               config: Configuration,
                               n_epochs: int) -> Configuration:
        # Need to modify certain values which change when loading again
        # from a checkpoint
        config.general_cfg.resume_from_checkpoint = True
        config.resume_from_checkpoint_path = self.dirs[
            'resume_from_checkpoint_path']
        config.experiment_plot_dir = self.dirs['experiment_plot_dir']
        # Allow resuming from a checkpoint by increasing the number of epochs
        if n_epochs is not None:
            config.general_cfg.n_epochs = n_epochs
        return config
    
    def _setup_experiment_id(self, 
                             cfg_exp_id: str | None,
                             task: Task) -> str:
        self._current_time_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        if cfg_exp_id is not None:
            # If the experiment id is passed, it implicitly means that the 
            # experiment is resuming from a loaded checkpoint
            self.resume_from_checkpoint = True
            return cfg_exp_id
        else:
            # If no experiment id is passed, we create a new one
            return f'{task.name}_{self._current_time_str}'
    
    def _setup_saving_dirs(self, create_plot_dir: bool = True) -> None:
        # Create the experiment directory
        experiment_dir = get_project_root() / 'experiments' / self.experiment_id
        checkpoint_dir = experiment_dir / 'checkpoints'
        # Make the plots directory unique such that it is not overwritten
        experiment_plot_root_dir = experiment_dir / 'plots'
        experiment_plot_dir = experiment_plot_root_dir / self._current_time_str

        # If experiments dir does not exist, create all the directories
        # Else all of the directories should exist
        if not experiment_dir.exists():
            experiment_dir.mkdir(parents=True)
            checkpoint_dir.mkdir()
            experiment_plot_root_dir.mkdir()
        
        # Experiment plot dir is new every time
        if create_plot_dir:
            # For usecases where we don't want to create a plot dir
            experiment_plot_dir.mkdir()
        
        # Save the paths to class
        self.dirs = {
            'experiment_dir': experiment_dir,
            'checkpoint_dir': checkpoint_dir,
            'experiment_plot_dir': experiment_plot_dir,
        }

        self.checkpoint_dir = checkpoint_dir

        return None
    
    def _setup_checkpoint_load_path(self) -> Path | None:
        # We don't need a load path if we don't resume from a checkpoint
        if not self.resume_from_checkpoint:
            return None
        
        # If we resume from a checkpoint, we need to find the path

        # Check to see if the path if as part of a standard works
        load_path = self.checkpoint_dir / Path('final_checkpoint.ckpt')

        # Return the path and stop function logic here if exists
        if load_path.is_file():
            return load_path
        
        # Path doesn't exist, continue finding a valid path
        # Next: check if there is a saved model in the default dir 
        # If there are multiple models, take the one with the highest epoch
        # value
        # The first statement in the lambda function gets the int from the 
        # string, the if statement checks if the string is a number to avoid
        # errors here and assignes -1 to the file withouth a number such that 
        # it is sorted to the beginning of the list
        potential_load_files = self.checkpoint_dir.glob('*.ckpt')
        # Sorts the files by the epoch number 
        sorted_files = sorted(
            potential_load_files, 
            key=lambda file: 
                int(file.stem.split('_')[-1]) if 
                    (file.stem.split('_')[-1].isdigit()) else -1)
        potential_load_file = sorted_files[-1]

        # Return the path and stop function logic here if exists
        if potential_load_file.is_file():
            return potential_load_file
        else:
            raise ValueError(f'Neither {load_path} nor {potential_load_file} ',
                             'is a valid path. Configuration failed.')
    
    def get_final_checkpoint_path(self) -> Path | None:
        # Returns the path to the final checkpoint if it exists
        load_path = self.checkpoint_dir / Path('final_checkpoint.ckpt')

        if load_path.is_file():
            return load_path
        else:
            logger.warning(f'Final checkpoint {load_path} does not exist.')
            return None
    
    def update_config_from_wandb(self, cfg: Dict[str, Any]) -> None:
        """
        Updates the config from wandb. This is done after the config is
        initialised.

        Parameters
        ----------
        cfg : Dict[str, Any]
            The config dictionary from wandb.
        """
        self.config.update_from_dict(cfg)

        return None
    
    def update_wandb_sweep_tracker(self,
                                      sweep_dict: Dict[str, Any]) -> None:
        """
        Updates the sweep tracker with the sweep dictionary.
        """
        self.wandb_sweep_dict.update(sweep_dict)
        return None
    
    def save_wandb_run_id_to_file(
            self,
            entity: str,
            project: str, 
            id: str) -> None:
        """
        Saves the wandb run id to the experiment directory.
        """
        with open(self.dirs['experiment_dir'] / 'wandb_run_id.txt', 'w') as f:
            f.write(f'{entity}\n')
            f.write(f'{project}\n')
            f.write(f'{id}\n')
        
        if entity == '' or project == '':
            self.wandb_active = False
            logger.warning('WandB is not active. Entity or project is not set.')
        else:
            self.wandb_active = True
        return None
    
    def get_wandb_run_id(self) -> str:
        """
        Returns the wandb run id.
        """
        with open(self.dirs['experiment_dir'] / 'wandb_run_id.txt', 'r') as f:
            entity = f.readline().strip()
            project = f.readline().strip()
            id = f.readline().strip()
        
        if self._try_establish_wandb_run(f'{id}'):
            self.wandb_active = True
            return f'{id}'
        elif self._try_establish_wandb_run(f'{project}/{id}'):
            self.wandb_active = True
            return f'{project}/{id}'
        elif self._try_establish_wandb_run(f'{entity}/{project}/{id}'):
            self.wandb_active = True
            return f'{entity}/{project}/{id}'
        else:
            self.wandb_active = False
            logger.warning('WandB is not active. WandB run id ' 
                           f'{entity}/{project}/{id} does not exist.')
            return id
    
    def _try_establish_wandb_run(self, run_id: str) -> bool:
        api = wandb.Api()
        try: 
            _ = api.run(run_id)
            return True
        except:
            return False 

    def write_config_to_wandb(self, 
                              wandb_config_obs: Any) -> None:
        """
        Writes the config to wandb. This is done after the config is
        initialised.

        Parameters
        ----------
        wandb_config_obs : wandb.config
            The wandb config object. It is passed in this manner to reduce the 
            need of importing wandb in this file.
        """
        # Write the config to wandb
        dict_config = self.config.get_as_dict()

        # Save all the keys which are in the wandb sweep dict to separate
        # dictionary
        sweep_values = {}
        for key in self.wandb_sweep_dict.keys():
            sweep_values[key] = dict_config.pop(key)
        
        # Set all the config values to wandb which are not affected by sweep
        wandb_config_obs.update(dict_config)

        # Set the sweep values to wandb
        for key, value in sweep_values.items():
            # Ensure that the values in the subdicts are the same as in the 
            # wandb sweep dict
            if not isinstance(value, dict):
                continue
            for subkey, subvalue in self.wandb_sweep_dict[key].items():
                if subkey not in value:
                    continue
                if value[subkey] != subvalue:
                    logger.warning(f'Value of [{subkey}] in [{key}] is not the '
                                   f'same in Configuration and WandB Sweep. '
                                   f'Configuration value: {value[subkey]}, '
                                   f'WandB Sweep value: {subvalue}')
                    

            wandb_config_obs[key].update(value)
            
        return None

class ExperimentManager(ExperimentManagerBase):
    """
    This class is a wrapper for the ExperimentManagerBase class. It adds
    nothing to the base class and the name is kept for backwards compatibility.
    
    This class should be used for constructing an ExperimentManager object from 
    a config.yaml file.
    """
    def __init__(self, config_path: Path) -> None:
        # =================================================================
        # Load yaml config
        cfg = YAML().load(open(config_path, 'r'))

        super().__init__(cfg)
        return None

class ExperimentManagerFromExpID(ExperimentManagerBase):
    """
    This class should be used for constructing an ExperimentManager object from
    an experiment id string.
    """
    def __init__(self, exp_id_dict: Dict,
                 create_plot_dir: bool = True) -> None:
        # =================================================================
        # Ensure that passed dictionary is correct
        if 'experiment_id' not in exp_id_dict:
            raise ValueError('experiment_id not in passed dictionary.')
        if 'task' not in exp_id_dict:
            raise ValueError('task not in passed dictionary.')
        
        super().__init__(exp_id_dict, create_plot_dir=create_plot_dir)
        return None
