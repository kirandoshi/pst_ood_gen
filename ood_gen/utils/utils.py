from typing import Dict, Any, Protocol, ClassVar, Optional
from pathlib import Path
import logging
from datetime import datetime

import numpy.typing as npt
import numpy as np
import torch
import h5py

def save_checkpoint(state: Dict, save_path: Path) -> None:
    """
    Saves torch model and training state to checkpoint file.

    :arg state: Dict which saves the torch model state 
    :arg save_path: Destination path to save the model state
    """
    torch.save(state, save_path)
    logging.info(f'DONE: Saved checkpoint to {save_path}.')
    return None

def load_checkpoint(ckpt_path: Path, map_location: Any = None) -> Dict:
    """
    Loads torch model and training state from checkpoint file

    :arg ckpt_path: Path to where model is saved
    :arg map_loaction: Specify where stuff is loaded to, usually a torch.device type
    """

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=map_location)
        logging.info(f'DONE: Loading checkpoint from {ckpt_path}.')
        return ckpt
    else:
        logging.warn(f'FAIL: Checkpoint could not be loaded from {ckpt_path} because it does not exist.')
        logging.warn('Continuing without loaded checkpoint.')
        return None

####################################################
# Functions for file and folder handling
# Easy editing here if file structure changes
#################################################### 

def get_project_root() -> Path:
    """Returns project root folder."""
    return Path(__file__).parent.parent.parent

def get_experiment_folder_path() -> Path:
    """Returns the root folder for all experiments."""
    return get_project_root() / 'experiments'

def get_meta_eval_output_folder_path() -> Path:
    """Returns the root folder for all meta evaluation outputs."""
    return get_project_root() / 'meta_eval_output'

def get_time_stamp_str() -> str:
     return datetime.now().strftime('%Y%m%d_%H%M%S')

####################################################
# Proper dataclass type checking
####################################################
class DataclassType(Protocol):
    # as already noted in comments, checking for this attribute is currently
    # the most reliable way to ascertain that something is a dataclass
    __dataclass_fields__: ClassVar[Dict[str, Any]] 

####################################################
# Dict key level switching
####################################################
def switch_first_and_second_level_keys(dict_to_switch: dict) -> dict:
    """
    Takes a dictionary with two levels of keys, where the second level keys are
    the same for each first level key. Switch the keys, such that the second 
    level keys are the first level keys and the first level keys are the second
    level keys.

    Parameters
    ----------
    dict_to_switch : dict
        Dictionary to be switched. The dictionary should have two levels of 
        keys. The second level keys should be the same for each first level key.
    """
    # Check that keys are the same for each second level key
    first_level_keys = list(dict_to_switch.keys())
    second_level_keys = list(dict_to_switch[first_level_keys[0]].keys())
    for key in first_level_keys:
        assert list(dict_to_switch[key].keys()) == second_level_keys 

    # Switch the keys
    new_dict = {}
    for first_level_key, second_level_dict in dict_to_switch.items():
        for second_level_key, value in second_level_dict.items():
            if second_level_key not in new_dict.keys():
                new_dict[second_level_key] = {}
            new_dict[second_level_key][first_level_key] = value
    
    return new_dict

####################################################
# Dict HDF5 file handling
####################################################
def save_dict_of_arrays_to_hdf5(
        data: dict[str, npt.NDArray],
        group: h5py.Group,
        dataset_name_prefix: str | None = None) -> None:
    """
    Save a dictionary of numpy arrays to a hdf5 group.

    Parameters
    ----------
    data : dict[str, npt.NDArray]
        Dictionary containing the data to be saved.
    group : h5py.Group
        Group to which the data should be saved.
    dataset_name_prefix : str | None, optional
        Prefix to be added to the dataset names, by default None.
        If a prefix is provided, it is added to the dict keys such that it 
        creates a new group one level above the dict keys.
    """
    for key, value in data.items():
        if dataset_name_prefix is None:
            dataset_name = key
        else:
            dataset_name = dataset_name_prefix + '/' +key 
        group.create_dataset(dataset_name, data=value)
    
    return None

# Load data from nested groups in a hdf5 file into a nested dict
def load_dict_of_arrays_from_hdf5(
        group: h5py.Group) -> dict[str, Any]:
    """
    Load a dictionary of numpy arrays from a hdf5 group.

    Parameters
    ----------
    group : h5py.Group
        Group from which the data should be loaded.

    Returns
    -------
    dict[str, Any]
        Dictionary containing the loaded data. The values can be either 
        numpy arrays or nested dictionaries.
    """
    data = {}
    for key, item in group.items():
        if isinstance(item, h5py.Dataset):
            data[key] = item[:]
        elif isinstance(item, h5py.Group):
            data[key] = load_dict_of_arrays_from_hdf5(item)
        else:
            raise ValueError(f'Unknown item type: {type(item)}')
    
    return data