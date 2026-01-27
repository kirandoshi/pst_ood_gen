from ood_gen.tasks.pusht.pusht_data_generator_config import PushTDatasetGenConfig
from ood_gen.tasks.pusht.pusht_utils import StateIdx
from ood_gen.utils.utils import get_project_root, get_time_stamp_str

import numpy as np
import h5py
import shutil

import pickle
from dataclasses import asdict, dataclass
from typing import Dict, Tuple


class PushTDatasetModifierBase():

    def __init__(self,
                 config: 'PushTDatasetGenConfig') -> None:
        """
        Initializes the PushTDeltaActionModifier.

        Parameters
        ----------
        config : dataclass
            Configuration for the PushT task.
        """
        self.config = config

        self.load_data_time_stamp = config.load_data_time_stamp

        if self.load_data_time_stamp is None:
            raise ValueError('No load data time stamp provided.')

        self.data_location = 'pusht'

        # Set dataset id for new dataset
        if config.custom_dataset_id is not None:
            self.data_time_stamp = config.custom_dataset_id
        else:
            self.data_time_stamp = get_time_stamp_str()

        self._check_config(config)

        self._compute_origin()

        return None

    def _check_config(
            self,
            config: PushTDatasetGenConfig) -> None:
        """
        Check the config for the PushTDeltaActionModifier.
        """
        if self.load_data_time_stamp is None:
            raise ValueError('No load data time stamp provided.')

        project_root = get_project_root()
        file_name = (self.load_data_time_stamp + '_config.pkl')
        config_path = (project_root / 'data' / self.data_location /
                       file_name)

        with open(config_path, 'rb') as f:
            dataset_generator_config = pickle.load(f)

        # Check if the settings are the same
        current_config_dict = asdict(config)

        for key, value in current_config_dict.items():
            if key in dataset_generator_config.keys():
                if key in ['delta_action', 'load_data_time_stamp']:
                    continue
                if config.modify_test_initial_states:
                    if key == 'n_test_episodes':
                        continue
                    if key =='n_validation_episodes_no_expert':
                        continue
                    if key=='modify_test_initial_states':
                        continue
                if not value == dataset_generator_config[key]:
                    raise ValueError('Config does not match the config with '
                                     'which the dataset was generated. '
                                     f'Key: {key}, '
                                     f'Config value: {value}, '
                                     f'Dataset generation value: '
                                     f'{dataset_generator_config[key]}.')


        return None

    def _save_config(
            self,
            config: dataclass,
            save_path_root: str,) -> None:
        dict_config = asdict(config)

        # Save config as text file
        save_path = save_path_root / (self.data_time_stamp + '_config.txt')
        with open(save_path, 'w') as f:
            print(dict_config, file=f)

        # Save config as dict
        save_path = save_path_root / (self.data_time_stamp + '_config.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump(dict_config, f)

        return None

    def _load_data(self) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Loads the data from the disk.
        """
        raise NotImplementedError

    def _compute_origin(self) -> None:
        """
        Compute the origin of the end-effector.
        """
        if self.config.window_size_centre:
            centre = self.config.window_size_check_value // 2
            self.origin = np.array([centre, centre])
        else:
            self.origin = np.array([0, 0])
        return None

    def generate_and_save_data(self) -> None:
        """
        Runs the logic of the modification of the data.
        """
        raise NotImplementedError


class PushTDeltaActionModifier():
    """
    Class for modifying the action space of the PushT task.
    """

    def __init__(self,
                 config: 'PushTDatasetGenConfig') -> None:
        """
        Initializes the PushTDeltaActionModifier.

        Parameters
        ----------
        config : dataclass
            Configuration for the PushT task.
        """
        self.config = config

        self.load_data_time_stamp = config.load_data_time_stamp

        if self.load_data_time_stamp is None:
            raise ValueError('No load data time stamp provided.')

        self.data_location = 'pusht'

        # Set dataset id for new dataset
        if config.custom_dataset_id is not None:
            self.data_time_stamp = config.custom_dataset_id
        else:
            self.data_time_stamp = get_time_stamp_str()

        self._check_config(config)

        self._compute_origin()

        return None

    def _compute_origin(self) -> None:
        """
        Compute the origin of the end-effector.
        """
        if self.config.window_size_centre:
            centre = self.config.window_size_check_value // 2
            self.origin = np.array([centre, centre])
        else:
            self.origin = np.array([0, 0])
        return None

    def generate_and_save_data(self) -> None:
        """
        Generate and save the modified action space. Only need to load the 
        action data and modify it. Other files can be copied from the original
        and renamed. The new action data is saved into the copied hdf5 file.
        """
        # Load the action data
        action_data, obs_data = self._load_data()

        # Modify the action data
        modified_action_data = self._modify_action_data(action_data, obs_data)

        # Copy the original hdf5 file
        project_root = get_project_root()
        data_file_name = (self.load_data_time_stamp + '_demonstration_data' + '.hdf5')
        data_file_path = (project_root / 'data' / self.data_location /
                            data_file_name)

        new_data_file_name = (self.data_time_stamp + '_demonstration_data' + '.hdf5')
        new_data_file_path = (project_root / 'data' / self.data_location /
                            new_data_file_name)
        shutil.copy(data_file_path, new_data_file_path)

        # Save the modified action data
        with h5py.File(new_data_file_path, 'a') as f:
            for episode, data in modified_action_data.items():
                f[episode]['action'][:] = data

        # Copy the initial states ood files
        for i in range(self.config.n_ood_datasets):
            is_file_name = (self.load_data_time_stamp + '_initial_states_test' +
                            f'_{i}' + '.csv')
            is_file_path = (project_root / 'data' / self.data_location /
                            is_file_name)
            new_is_file_name = (self.data_time_stamp + '_initial_states_test' +
                                f'_{i}' + '.csv')
            new_is_file_path = (project_root / 'data' / self.data_location /
                                new_is_file_name)
            shutil.copy(is_file_path, new_is_file_path)

        # Copy trainval initial states file
        trainval_is_file_name = (self.load_data_time_stamp +
                                 '_initial_states_trainval' + '.csv')
        trainval_is_file_path = (project_root / 'data' / self.data_location /
                                trainval_is_file_name)
        new_trainval_is_file_name = (self.data_time_stamp +
                                     '_initial_states_trainval' + '.csv')
        new_trainval_is_file_path = (project_root / 'data' / self.data_location /
                                    new_trainval_is_file_name)
        shutil.copy(trainval_is_file_path, new_trainval_is_file_path)

        # Save the config
        config_save_path_root = (project_root / 'data' / self.data_location)

        self._save_config(self.config, config_save_path_root)

        return None

    def _modify_action_data(
            self,
            action_data: Dict[str, np.ndarray],
            obs_data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Modifies the action data. Takes the action data which is in absolute
        position format and converts it to delta action format. This is done
        by subtracting the previous action from the current action per episode.

        Parameters
        ----------
        action_data : dict
            Dictionary with the action data for each episode in absolute 
            position format. This isn't checked though!

        Returns
        -------
        dict
            Dictionary with the modified action data for each episode in delta
            action format.
        """
        modified_action_data = {}
        for episode, action_data, obs_data in \
                zip(action_data.keys(), action_data.values(), obs_data.values()):
            delta_actions = action_data - obs_data[:, 18:20]
            modified_action_data[episode] = delta_actions

        return modified_action_data

    def _load_data(self) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Loads the data from the disk.
        """
        # Load data from disk
        project_root = get_project_root()
        file_name = (self.load_data_time_stamp + '_demonstration_data' + '.hdf5')
        data_path = (project_root / 'data' / self.data_location /
                    file_name)
        action_dict = {}
        obs_dict = {}
        with h5py.File(data_path, 'r') as f:
            # Need to sort the episodes by their number, else the order is
            # episode_0, episode_1, episode_10, episode_11, ..., episode_2, ...
            # which is not what we want
            # The lambda function extracts the episode number from the string 
            # and converts it to an integer, this is then used to sort the
            # dict keys
            for i, episode in enumerate(sorted(f, key=lambda entry: int(entry.split("_")[-1]))):
                action_dict[episode] = f[episode]['action'][:]
                keypoint = f[episode]['keypoint'][:].reshape(-1, 1, 18).squeeze()
                state = f[episode]['state'][:, :2]
                obs_dict[episode] = np.concatenate((keypoint, state), axis=1)

        return action_dict, obs_dict

    def _check_config(
            self,
            config: 'PushTDatasetGenConfig') -> None:
        """
        Check the config for the PushTDeltaActionModifier.
        """
        if self.load_data_time_stamp is None:
            raise ValueError('No load data time stamp provided.')

        project_root = get_project_root()
        file_name = (self.load_data_time_stamp + '_config.pkl')
        config_path = (project_root / 'data' / self.data_location /
                       file_name)

        with open(config_path, 'rb') as f:
            dataset_generator_config = pickle.load(f)

        # Check if the settings are the same
        current_config_dict = asdict(config)

        for key, value in current_config_dict.items():
            if key in dataset_generator_config.keys():
                if key in ['delta_action', 'load_data_time_stamp']:
                    continue
                if not value == dataset_generator_config[key]:
                    raise ValueError('Config does not match the config with '
                                     'which the dataset was generated. '
                                     f'Key: {key}, '
                                     f'Config value: {value}, '
                                     f'Dataset generation value: '
                                     f'{dataset_generator_config[key]}.')

        return None

    def _save_config(
            self,
            config: dataclass,
            save_path_root: str,) -> None:
        dict_config = asdict(config)

        # Save config as text file
        save_path = save_path_root / (self.data_time_stamp + '_config.txt')
        with open(save_path, 'w') as f:
            print(dict_config, file=f)

        # Save config as dict
        save_path = save_path_root / (self.data_time_stamp + '_config.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump(dict_config, f)

        return None


class PushTFrameModifier(PushTDatasetModifierBase):
    """
    Class for modifying the frame of the PushT task.

    Obsolete class, kept for reference.
    """

    def __init__(self,
                 config: 'PushTDatasetGenConfig') -> None:
        """
        Initializes the PushTFrameModifier.

        Parameters
        ----------
        config : dataclass
            Configuration for the PushT task.
        """
        super().__init__(config)

        self.debug = False

        self.delta_action = config.delta_action

        self.modify_keypoint = config.object_centric_keypoint
        self.n_dim = 2

        self.normalised_goal_vector = config.normalised_goal_vector

        if self.modify_keypoint:
            # Load the grount truth keypoints in object centric frame 
            # When in object centric frame, the keypoints are in the object frame
            # and thus never change and are the same for all episodes
            file_name = (get_project_root() / 'ood_gen' / 'tasks' / 'pusht' /
                         'resources' / 'keypoints_local_frame_gt_seed_0.csv')
            self.keypoint_gt = np.loadtxt(file_name, delimiter=',')

        return None

    def _load_data(self) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Loads the data from the disk.
        """
        # Load data from disk
        project_root = get_project_root()
        file_name = (self.load_data_time_stamp + '_demonstration_data' + '.hdf5')
        data_path = (project_root / 'data' / self.data_location /
                    file_name)
        action_dict = {}
        keypoint_dict = {}
        state_dict = {}
        with h5py.File(data_path, 'r') as f:
            # Need to sort the episodes by their number, else the order is
            # episode_0, episode_1, episode_10, episode_11, ..., episode_2, ...
            # which is not what we want
            # The lambda function extracts the episode number from the string 
            # and converts it to an integer, this is then used to sort the
            # dict keys
            for i, episode in enumerate(sorted(f, key=lambda entry: int(entry.split("_")[-1]))):
                action_dict[episode] = f[episode]['action'][:]
                keypoint_dict[episode] = f[episode]['keypoint'][:]
                # obs_dict[episode] = np.concatenate((keypoint, state), axis=1)
                state_dict[episode] = f[episode]['state'][:]

        return action_dict, keypoint_dict, state_dict

    def _modify_data(
            self,
            action_data_dict: Dict[str, np.ndarray],
            keypoint_data_dict: Dict[str, np.ndarray],
            state_data_dict: Dict[str, np.ndarray]
            ) -> Tuple[Dict[str, np.ndarray],
                       Dict[str, np.ndarray],
                       Dict[str, np.ndarray]]:
        """

        """
        object_pos_idx = slice(StateIdx.BLOCK_POS_X.value,
                               StateIdx.BLOCK_POS_Y.value + 1)
        agent_pos_idx = slice(StateIdx.AGENT_POS_X.value,
                                StateIdx.AGENT_POS_Y.value + 1)
        modified_state_data = {}
        modified_action_data = {}
        modified_keypoint_data = {}
        goal_vector_data = {}
        for episode, action_data, keypoint_data, state_data in \
                zip(action_data_dict.keys(), action_data_dict.values(),
                    keypoint_data_dict.values(), state_data_dict.values()):

            # Rotation matrix
            rot_angle = state_data[:, StateIdx.BLOCK_ANGLE.value]
            # Rotates vector from world frame to t object frame
            rot_matrix_BA = np.array([[np.cos(rot_angle), np.sin(rot_angle)],
                                      [-np.sin(rot_angle), np.cos(rot_angle)]])
            rot_matrix_BA = np.moveaxis(rot_matrix_BA, 2, 0)


            A_A_B = state_data[:, object_pos_idx]
            # Modify the observation data
            # EE pos to object origin in world frame
            A_A_ee = state_data[:, agent_pos_idx]
            A_B_ee = A_A_ee - A_A_B
            # EE pos to object origin in object frame
            # B_B_ee = np.multiply(rot_matrix_BA, np.expand_dims(A_B_ee, 2))
            B_B_ee = np.matmul(rot_matrix_BA, np.expand_dims(A_B_ee, 2)).squeeze()

            # Modify the action data
            # EE pos (action) to object origin in world frame
            A_B_ee_action = action_data - A_A_B
            # EE pos (action) to object origin in object frame
            B_B_ee_action = np.matmul(rot_matrix_BA, np.expand_dims(A_B_ee_action, 2)).squeeze()

            if self.delta_action:
                B_B_ee_action = B_B_ee_action - B_B_ee

            if self.modify_keypoint:
                # First dim is batch dim, second dim is n_keypoints, 
                # third dim is n_dim
                batch_size = keypoint_data.shape[0]
                # tiled_A_A_B = np.tile(A_A_B, n_keypoints)
                A_B_keypoint = keypoint_data - np.expand_dims(A_A_B, 1)
                # tiled_rot_matrix_BA = np.tile(rot_matrix_BA, n_keypoints)
                B_B_keypoint_transposed = (rot_matrix_BA
                                @ np.transpose(A_B_keypoint, (0, 2, 1)))
                B_B_keypoint = np.transpose(B_B_keypoint_transposed, (0, 2, 1))

                # Compare the computed keypoints with the ground truth
                # keypoints
                tiled_gt = np.tile(self.keypoint_gt, (batch_size, 1, 1))
                assert np.allclose(B_B_keypoint, tiled_gt,
                                   rtol=1e-2, atol=1e-2), \
                    'Computed keypoints do not match the ground truth keypoints.'
                # Keep ground truth keypoints
                mod_kps = B_B_keypoint

            if self.normalised_goal_vector:
                # Goal vector is the vector from the object to the origin of the
                # end-effector
                # In world frame we can subtract obj pos from origin to get goal
                A_goal_vector = self.origin -A_A_B
                # Transform the goal vector to the object frame
                B_goal_vector = np.matmul(rot_matrix_BA, np.expand_dims(A_goal_vector, 2)).squeeze()
                # Normalise the goal vector
                B_goal_vector = B_goal_vector / np.linalg.norm(B_goal_vector, axis=1, keepdims=True)
                goal_vector_data[episode] = B_goal_vector

            # Save the modified data
            original_state_data = state_data.copy()
            state_data[:, agent_pos_idx] = B_B_ee
            modified_state_data[episode] = state_data
            modified_action_data[episode] = B_B_ee_action

            if self.modify_keypoint:
                modified_keypoint_data[episode] = mod_kps

            if self.debug:
                self._debug_plot(action_data, B_B_ee_action,
                                 original_state_data, state_data)
                input('Press enter to continue.')

        return (modified_action_data, modified_state_data, modified_keypoint_data,
                goal_vector_data)

    def _debug_plot(self,
                    original_act: np.ndarray,
                    mod_act: np.ndarray,
                    original_state: np.ndarray,
                    mod_state: np.ndarray) -> None:
        """
        Debug plot for the frame modification.
        """
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, 2)

        # Plot original data
        ax = axs[0]
        ax.scatter(original_state[:, StateIdx.BLOCK_POS_X.value],
                   original_state[:, StateIdx.BLOCK_POS_Y.value],
                   label='T-Position')
        ax.scatter(original_state[:, StateIdx.AGENT_POS_X.value],
                   original_state[:, StateIdx.AGENT_POS_Y.value],
                   label='EE-Position')
        # Make orthogonal pair of vectors for the object using the angle
        for i, (x, y, angle) in enumerate(zip(
                original_state[:, StateIdx.BLOCK_POS_X.value],
                original_state[:, StateIdx.BLOCK_POS_Y.value],
                original_state[:, StateIdx.BLOCK_ANGLE.value])):
            # Make orthogonal pair of vectors for the object using the angle
            x_ = [x, x + np.cos(angle)]
            y_ = [y, y + np.sin(angle)]
            ax.plot(x_, y_)
        ax.set_title('Original')
        ax.legend()
        ax.set_xlim([0, 1024])
        ax.set_ylim([0, 1024])

        # Plot modified data
        ax = axs[1]
        ax.scatter(mod_state[:, StateIdx.BLOCK_POS_X.value],
                     mod_state[:, StateIdx.BLOCK_POS_Y.value],
                     label='T-Position')
        ax.scatter(mod_state[:, StateIdx.AGENT_POS_X.value],
                        mod_state[:, StateIdx.AGENT_POS_Y.value],
                        label='EE-Position')
        # Make orthogonal pair of vectors for the object using the angle
        for i, (x, y, angle) in enumerate(zip(
                mod_state[:, StateIdx.BLOCK_POS_X.value],
                mod_state[:, StateIdx.BLOCK_POS_Y.value],
                mod_state[:, StateIdx.BLOCK_ANGLE.value])):
            # Make orthogonal pair of vectors for the object using the angle
            x_ = [x, x + np.cos(angle)]
            y_ = [y, y + np.sin(angle)]
            ax.plot(x_, y_)
        ax.set_title('Modified')
        ax.legend()
        ax.set_xlim([0, 1024])
        ax.set_ylim([0, 1024])

        plt.show()

        return None

    def generate_and_save_data(self) -> None:
        """
        Generate and save the modified action space. Only need to load the 
        action data and modify it. Other files can be copied from the original
        and renamed. The new action data is saved into the copied hdf5 file.
        """
        # Load the action data
        action_data, keypoint_data, state_data = self._load_data()

        # Modify the action data
        (modified_action_data,
         modified_state_data,
         modified_keypoint_data,
         goal_vector_data) = self._modify_data(
            action_data, keypoint_data, state_data)

        if self.debug:
            # Don't save any data in debug mode
            return None

        # Copy the original hdf5 file
        project_root = get_project_root()
        data_file_name = (self.load_data_time_stamp + '_demonstration_data' + '.hdf5')
        data_file_path = (project_root / 'data' / self.data_location /
                            data_file_name)

        new_data_file_name = (self.data_time_stamp + '_demonstration_data' + '.hdf5')
        new_data_file_path = (project_root / 'data' / self.data_location /
                            new_data_file_name)
        shutil.copy(data_file_path, new_data_file_path)

        with h5py.File(new_data_file_path, 'a') as f:
            for episode, action_data, state_data in zip(
                        modified_action_data.keys(),
                        modified_action_data.values(),
                        modified_state_data.values()):
                f[episode]['action'][:] = action_data
                f[episode]['state'][:] = state_data
                if self.modify_keypoint:
                    f[episode]['keypoint'][:] = modified_keypoint_data[episode]
                if self.normalised_goal_vector:
                    f[episode].create_dataset('goal_vector',
                                              data=goal_vector_data[episode])

        # Copy the initial states ood files
        for i in range(self.config.n_ood_datasets):
            is_file_name = (self.load_data_time_stamp + '_initial_states_test' +
                            f'_{i}' + '.csv')
            is_file_path = (project_root / 'data' / self.data_location /
                            is_file_name)
            new_is_file_name = (self.data_time_stamp + '_initial_states_test' +
                                f'_{i}' + '.csv')
            new_is_file_path = (project_root / 'data' / self.data_location /
                                new_is_file_name)
            shutil.copy(is_file_path, new_is_file_path)

        # Copy trainval initial states file
        trainval_is_file_name = (self.load_data_time_stamp +
                                 '_initial_states_trainval' + '.csv')
        trainval_is_file_path = (project_root / 'data' / self.data_location /
                                trainval_is_file_name)
        new_trainval_is_file_name = (self.data_time_stamp +
                                     '_initial_states_trainval' + '.csv')
        new_trainval_is_file_path = (project_root / 'data' / self.data_location /
                                    new_trainval_is_file_name)
        shutil.copy(trainval_is_file_path, new_trainval_is_file_path)

        # Save the config
        config_save_path_root = (project_root / 'data' / self.data_location)

        self._save_config(self.config, config_save_path_root)

        return None