import logging
import shutil

import numpy as np
import h5py
import pygame

from ood_gen.base_dataset_operator import BaseDatasetOperator
from ood_gen.tasks.pusht.pusht_keypoints_env import PushTKeypointsConfigGoalEnv

from .pusht_data_generator_config import PushTDatasetGenConfig
from .pusht_generator_config_cleanser import PushTDataGenConfigurationCleanser

logger = logging.getLogger(__name__)

class PushTGeneratorBase(BaseDatasetOperator):
    """
    Base clase for generating demonstration data for Push-T task.
    """
    def __init__(self, config: PushTDatasetGenConfig) -> None:
        """
        Parameters
        ----------
        config : dataclass
            Configuration for the data generation.
        """ 
        super().__init__(config,
                         task_name='pusht')
        # Save some config values
        self.custom_id = config.custom_dataset_id
        self.seed = config.seed

        self.replay_buffer = []
        kp_kwargs = (
            PushTKeypointsConfigGoalEnv.genenerate_keypoint_manager_params())
        self.env = PushTKeypointsConfigGoalEnv(
            config,
            render_size=config.render_size, 
            render_action=False, **kp_kwargs)
        self.agent = self.env.teleop_agent()
        self.clock = pygame.time.Clock()

        self.rng = np.random.default_rng(seed=config.seed)

        env_window_size = self.env.window_size

        if config.window_size_check_value != env_window_size:
            raise ValueError(
                f'Window size in config ({config.window_size_check_value}) '
                f'does not match window size of environment '
                f'({env_window_size}).')
        
        if self._config.n_test_episodes_with_expert > 0:
            # Only generate if there is one OOD interval - no support for the 
            # case where there are multiple OOD intervals
            assert len(self._config.out_dist_interval) == 2, (
                'OOD expert demonstrations only supported if there is one OOD '
                'interval.')
            
        # Ensure that n_ood_datasets is equal to the number of OOD intervals
        assert (self._config.n_ood_datasets 
                == len(self._config.out_dist_interval) - 1), (
            'Number of OOD datasets must be equal to the number of OOD '
            'intervals.')

        if config.window_size_centre:
            self.centroid = np.ones((1,2)) * env_window_size / 2

        return None
    
    def _cleanse_config(self) -> None:
        """
        Cleanse the configuration.
        """
        self._config = self._cleanser.clense_generator_config(self._config)
        return None
    
    def _set_cleanser(self):
        """
        Set the cleanser to use for cleansing the configuration.
        """
        self._cleanser = PushTDataGenConfigurationCleanser()
        return None
    
    def generate_and_save_data(self) -> None:

        ############################
        # Training and validation data
        ############################
        logger.info('#'*100)
        logger.info(f'Generating {self._config.n_training_episodes} training '
                    'demonstrations.')
        logger.info(f'Generating {self._config.n_validation_episodes} '
                    'validation demonstrations.')
        
        train_init_states = self._generate_initial_state(
            n_initial_states=(self._config.n_training_episodes
                            + self._config.n_validation_episodes),
            block_init_pos_range=self._config.in_dist_interval)

        # Generate data
        self.generate(initial_states=train_init_states)

        demonstration_data_path = (self._save_folder 
            / f'{self._time_stamp}_demonstration_data.hdf5')
        
        # Ensure the folder exists
        if not demonstration_data_path.parent.exists():
            demonstration_data_path.parent.mkdir()
        
        # Save data
        with h5py.File(demonstration_data_path, 'w') as f:
            for i, episode in enumerate(self.replay_buffer):
                episode_group = f.create_group(f'episode_{f"{i:04d}"}')
                for key, value in episode.items():
                    episode_group.create_dataset(key, data=value)

        # Keep a copy of training and validation in memory
        train_val_demonstrations = self.replay_buffer.copy()
        
        # Save initial states
        initial_states_path = (self._save_folder 
            / f'{self._time_stamp}_initial_states_trainval.csv')
        np.savetxt(initial_states_path, train_init_states, delimiter=',')

        # Clear replay buffer
        self._clear_replay_buffer()

        # Add validation initial states with no expert demonstrations
        is_file_name = (self._time_stamp + '_initial_states_val_no_expert' 
                        + '.csv')
        is_file_path = self._save_folder / is_file_name
        is_no_expert = self._generate_initial_state(
            self._config.n_validation_episodes_no_expert, 
            block_init_pos_range=self._config.in_dist_interval)
        np.savetxt(is_file_path, is_no_expert, delimiter=',')

        ############################
        # Out-of-distribution data
        ############################

        # Check if expert demonstrations are requested for OOD states
        if self._config.n_test_episodes_with_expert > 0:
            logger.info('#'*100)
            logger.info(f'Generating {self._config.n_test_episodes_with_expert} '
                        'test demonstrations with expert demonstrations.')
            ood_init_states_w_expert = self._generate_initial_state(
                n_initial_states=self._config.n_test_episodes_with_expert,
                block_init_pos_range=self._config.out_dist_interval)
            
            self.generate(initial_states=ood_init_states_w_expert)

            ood_data_path = (self._save_folder
                / f'{self._time_stamp}_test_demonstration_data.hdf5')
            
            # Save data
            with h5py.File(ood_data_path, 'w') as f:
                for i, episode in enumerate(self.replay_buffer):
                    episode_group = f.create_group(f'episode_{f"{i:04d}"}')
                    for key, value in episode.items():
                        episode_group.create_dataset(key, data=value)
            
            # Keep a copy of training and validation in memory
            test_demonstrations = self.replay_buffer.copy()
            
            # Generate more OOD intial states without expert demonstrations
            ood_init_states_wo_expert = self._generate_initial_state(
                n_initial_states=self._config.n_test_episodes,
                block_init_pos_range=self._config.out_dist_interval)
            
            # Combine the two sets of initial states
            ood_init_states = np.concatenate(
                [ood_init_states_w_expert, ood_init_states_wo_expert], axis=0)
            
            # Save all OOD initial states
            initial_states_path = (self._save_folder
                / f'{self._time_stamp}_initial_states_test.csv')
            
            np.savetxt(initial_states_path, ood_init_states, delimiter=',')

            self._clear_replay_buffer()

            ############################
            # Combined demonstration data
            ############################

            # Combine training, validation, and test data into one file
            combined_data_path = (self._save_folder
                / f'{self._time_stamp}_combined_demonstration_data.hdf5')
            ep_counter = 0
            with h5py.File(combined_data_path, 'w') as f:
                # Training and validation data
                for episode in train_val_demonstrations:
                    episode_group = f.create_group(
                        f'episode_{f"{ep_counter:04d}"}')
                    for key, value in episode.items():
                        episode_group.create_dataset(key, data=value)
                    ep_counter += 1
                # Test data
                for episode in test_demonstrations:
                    episode_group = f.create_group(
                        f'episode_{f"{ep_counter:04d}"}')
                    for key, value in episode.items():
                        episode_group.create_dataset(key, data=value)
                    ep_counter += 1

        else:
            logger.info('#'*100)
            logger.info(f'Generating test initial states for OOD data.')
            # Only generate OOD initial states
            for i in range(len(self._config.out_dist_interval)-1):
                ood_init_states = self._generate_initial_state(
                    n_initial_states=self._config.n_test_episodes,
                    block_init_pos_range=self._config.out_dist_interval[i:i+2])
                initial_states_path = (self._save_folder
                    / f'{self._time_stamp}_initial_states_test_{i}.csv')
                np.savetxt(initial_states_path, ood_init_states, delimiter=',')

        self._save_config()

        return None
    
    def generate(
            self,
            initial_states: np.ndarray) -> None:
        """
        Generate demonstration data.
        """
        # Delete all previous data
        self.replay_buffer = []
        episode_counter = 0
        max_episodes = initial_states.shape[0]
        while episode_counter < max_episodes:
            logger.info('#'*50)
            logger.info(f'Starting episode: {episode_counter}')
            logger.info(f'Initial state: {initial_states[episode_counter]}')
            
            episode = list()

            obs = self.env.reset(reset_state=initial_states[episode_counter])
            info = self.env._get_info()
            img = self.env.render(mode='human')
            retry = False
            pause = False
            done = False
            plan_idx = 0
            pygame.display.set_caption(f'plan_idx:{plan_idx}')
            while not done:
                for event in pygame.event.get():
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_SPACE:
                            plan_idx += 1
                            pygame.display.set_caption(f'plan_idx:{plan_idx}')
                            pause = True
                        elif event.key == pygame.K_r:
                            retry=True
                        elif event.key == pygame.K_q:
                            return None
                    if event.type == pygame.KEYUP:
                        if event.key == pygame.K_SPACE:
                            pause = False
                if retry:
                    break
                if pause:
                    continue
                act = self.agent.act(obs)
                if not act is None:
                    data = {
                        'action': np.float32(act),
                        'obs': np.float32(obs),
                    }
                    episode.append(data)
                obs, reward, done, info = self.env.step(act)
                img = self.env.render(mode='human')
                self.clock.tick(self._config.control_hz)

                # If no action has been taken yet, we are not done yet
                if len(episode) == 0:
                    done = False

            if not retry:
                data_dict = dict()
                for key in episode[0].keys():
                    data_dict[key] = np.stack(
                        [x[key] for x in episode])
                self.replay_buffer.append(data_dict)
                logger.info(f'Episode done: {episode_counter}')
                episode_counter += 1
            else:
                logger.info(f'Episode retry: {episode_counter}')
    
    def _clear_replay_buffer(self) -> None:
        """
        Clear the replay buffer.
        """
        self.replay_buffer = []
        return None
    
    def _generate_initial_state(
            self, 
            n_initial_states: int,
            block_init_pos_range: np.ndarray,
            block_init_ori_range: np.ndarray = None,
            agent_init_pos_range: np.ndarray = None,) -> np.ndarray:
        """
        Generate initial state for the environment.
        """
        if self._config.agent_rnd_init_pos:
            agent_pos = self._sample_circle(
                n_initial_states, 
                r_max=agent_init_pos_range[1], 
                r_min=agent_init_pos_range[0], 
                centroid=self.centroid[0])
        else:
            agent_pos = np.tile(self.centroid, (n_initial_states, 1))           

        block_pos = self._sample_circle(
            n_initial_states, 
            r_max=block_init_pos_range[1], 
            r_min=block_init_pos_range[0], 
            centroid=self.centroid[0])
        
        
        block_o = (self.rng.uniform(size=(n_initial_states, 1))
                       * 2 * np.pi - np.pi)
        
        return np.concatenate([agent_pos, block_pos, block_o], axis=1)
    
    def _sample_circle(
            self, 
            n_samples: int, 
            r_max: float, 
            r_min: float = 0.0,
            centroid: np.ndarray = None) -> np.ndarray:
        """
        Sample points on a circle or annulus in 2D.

        Parameters
        ----------
        n_samples : int
            Number of samples to generate.
        r_max : float
            Outer radius.
        r_min : float, optional
            Inner radius. If not provided, the inner radius is 0 (circle).
        centroid : np.ndarray, optional
            Centroid of the circle. If not provided, the centroid is [0, 0].
        
        Returns
        -------
        np.ndarray
            Array of shape (n_samples, 2) containing the coordinates of the 
            samples.
        """
        if centroid is None:
            centroid = np.array([0, 0])
        
        r = self.rng.uniform(low=0, high=1, size=n_samples)
        r = np.sqrt(r * (r_max**2 - r_min**2) + r_min**2)
        theta = self.rng.uniform(low=0, high=2*np.pi, size=n_samples)

        # Convert to cartesian coordinates and integer as pixel coordinates
        x = (r * np.cos(theta)).astype(int) + centroid[0]
        y = (r * np.sin(theta)).astype(int) + centroid[1]

        return np.stack([x, y], axis=1)
    
class PushTAdditionalDemonstrationGenerator(PushTGeneratorBase):
    """
    Takes a dataset and adds additional demonstration data to it.
    """
    def __init__(self, config: PushTDatasetGenConfig) -> None:
        super().__init__(config)

        exclude_keys = (
            self._cleanser.additional_demonstration_data_ignore_values)
        
        # Check if the config matches the config with which the dataset was
        # generated and save the config with which the dataset was generated
        self._check_config(config, exclude_keys=exclude_keys)

        # Overwrite rng with new seed
        self.rng = np.random.default_rng(seed=config.add_data_seed)
        return None
    
    def _cleanse_config(self) -> None:
        self._config = self._cleanser.cleanse_generator_config_set_array(
            self._config, 
            self._cleanser.additional_demonstration_data_none_values)
        return None
    
    def generate_and_save_data(self) -> None:
        """
        Generate and save the data.
        """

        # Compute how many additional episodes are needed
        self._prev_n_training_episodes = (
            self._prev_config["n_training_episodes"])
        self._prev_n_validation_episodes = (
            self._prev_config["n_validation_episodes"])
        self._prev_n_test_episodes_with_expert = (
            self._prev_config["n_test_episodes_with_expert"])
        n_training_additional = (self._config.n_training_episodes 
                                 - self._prev_n_training_episodes)
        n_validation_additional = (self._config.n_validation_episodes
                                   - self._prev_n_validation_episodes)
        n_test_additional = (self._config.n_test_episodes_with_expert
                             - self._prev_n_test_episodes_with_expert)
        
        # Generate additional data
        all_false = 0
        if n_training_additional <= 0:
            n_training_additional = 0
            all_false += 1
        if n_validation_additional <= 0:
            n_validation_additional = 0
            all_false += 1
        if n_test_additional <= 0:
            n_test_additional = 0
            all_false += 1
        
        if all_false == 3:
            raise ValueError('No additional data to generate.')

        ############################
        # Training and validation data
        ############################
        logger.info('#'*100)
        logger.info(f'Current number of training episodes according to '
                        f'previous config: {self._prev_n_training_episodes}')
        logger.info(f'Current number of validation episodes according to '
                    f'previous config: {self._prev_n_validation_episodes}')

        if n_training_additional > 0 or n_validation_additional > 0:
            current_episode_counter = 0
            # Load previous data
            train_val_load_data = self._load_data(
                load_training_data=True, load_test_data=False)
            demonstration_data_path = (self._save_folder
                / f'{self._time_stamp}_demonstration_data.hdf5')
            train_val_is_path = (self._save_folder
                / f'{self._time_stamp}_initial_states_trainval.csv')
            train_val_load_is = np.loadtxt(
                self._load_folder
                / (f'{self._config.load_data_time_stamp}_initial_states_trainval'
                    +'.csv'), 
                delimiter=',')
        
            ############################
            # Handle demonstration data
            logger.info(f'Current number of loaded training and validation '
                        f'episodes: {len(train_val_load_data)}')
            logger.info('')
            logger.info(f'Generating {n_training_additional} additional '
                        'training demonstrations.')
            logger.info(f'Generating {n_validation_additional} additional '
                        'validation demonstrations.')
            train_val_init_states = self._generate_initial_state(
                n_initial_states=(n_training_additional
                                  + n_validation_additional),
                block_init_pos_range=self._config.in_dist_interval)
            self.generate(initial_states=train_val_init_states)

            
            # Save old data up to the number of training episodes
            with h5py.File(demonstration_data_path, 'w') as f:
                # Save previous training data
                for episode in train_val_load_data[:self._prev_n_training_episodes]:
                    episode_group = f.create_group(
                        f'episode_{f"{current_episode_counter:04d}"}')
                    for key, value in episode.items():
                        episode_group.create_dataset(key, data=value)
                    current_episode_counter += 1
                    if (current_episode_counter 
                        == self._prev_n_training_episodes):
                        break
                # Save additional training data
                for episode in self.replay_buffer[:n_training_additional]:
                    episode_group = f.create_group(
                        f'episode_{f"{current_episode_counter:04d}"}')
                    for key, value in episode.items():
                        episode_group.create_dataset(key, data=value)
                    current_episode_counter += 1
                # Save previous validation data
                for episode in (
                        train_val_load_data[self._prev_n_training_episodes:]):
                    episode_group = f.create_group(
                        f'episode_{f"{current_episode_counter:04d}"}')
                    for key, value in episode.items():
                        episode_group.create_dataset(key, data=value)
                    current_episode_counter += 1
                for episode in self.replay_buffer[n_training_additional:]:
                    episode_group = f.create_group(
                        f'episode_{f"{current_episode_counter:04d}"}')
                    for key, value in episode.items():
                        episode_group.create_dataset(key, data=value)
                    current_episode_counter += 1
            
            ############################
            # Handle initial states
            
            new_train_val_initial_states = np.concatenate(
                [train_val_load_is[:self._prev_n_training_episodes],
                 train_val_init_states[:n_training_additional],
                 train_val_load_is[self._prev_n_training_episodes:],
                 train_val_init_states[n_training_additional:]], axis=0)
        
            np.savetxt(train_val_is_path, new_train_val_initial_states, 
                       delimiter=',')
            
            # Copy val no expert initial states file, as it is not changed
            self._initial_states_copy_util(file_name_postfix='val_no_expert')

            self._clear_replay_buffer()
        else:
            logger.info('')
            logger.info('No additional training or validation data to '
                        'generate.')
            logger.info('Copying the dataset and initial states files.')

            # Copy the dataset
            self._dataset_copy_util(
                file_name_postfix='', must_copy=True)
            
            # Copy trainval initial states file
            self._initial_states_copy_util(file_name_postfix='trainval')

            # Copy val no expert initial states file
            self._initial_states_copy_util(file_name_postfix='val_no_expert')
            
        ############################
        # Out-of-distribution data
        ############################
        logger.info('#'*100)
        logger.info(f'Current number of test episodes according to '
                        f'previous config: '
                        f'{self._prev_n_test_episodes_with_expert}')

        if n_test_additional > 0:
            current_episode_counter = 0
            # Load previous data
            test_load_data = self._load_data(
                load_training_data=False, load_test_data=True)
            ood_data_path = (self._save_folder
                / f'{self._time_stamp}_test_demonstration_data.hdf5')          
            ood_is_path = (self._save_folder
                / f'{self._time_stamp}_initial_states_test.csv')
            test_load_is = np.loadtxt(
                self._load_folder
                / (f'{self._config.load_data_time_stamp}_initial_states_test'
                    +'.csv'), 
                delimiter=',')
            
            # Check if the number of loaded test episodes matches the config
            assert (len(test_load_data) 
                    == self._prev_n_test_episodes_with_expert), (
                'Number of loaded test episodes does not match the config '
                'number of test episodes with expert demonstrations.')
        
            ############################
            # Handle demonstration data
            logger.info(f'Current number of loaded test episodes: '
                        f'{len(test_load_data)}')
            logger.info('')
            logger.info(f'Generating {n_test_additional} additional test '
                        'demonstrations.')
            ood_init_states_w_expert = self._generate_initial_state(
                n_initial_states=n_test_additional,
                block_init_pos_range=self._config.out_dist_interval)
            
            self.generate(initial_states=ood_init_states_w_expert)

            # Save old data up to the number of training episodes
            with h5py.File(ood_data_path, 'w') as f:
                # Save previous test data
                for episode in test_load_data:
                    episode_group = f.create_group(
                        f'episode_{f"{current_episode_counter:04d}"}')
                    for key, value in episode.items():
                        episode_group.create_dataset(key, data=value)
                    current_episode_counter += 1
                # Save additional training data
                for episode in self.replay_buffer:
                    episode_group = f.create_group(
                        f'episode_{f"{current_episode_counter:04d}"}')
                    for key, value in episode.items():
                        episode_group.create_dataset(key, data=value)
                    current_episode_counter += 1
            
            ############################
            # Handle initial states
            
            new_ood_initial_states = np.concatenate(
                [test_load_is[:self._prev_n_test_episodes_with_expert],
                 ood_init_states_w_expert,
                 test_load_is[self._prev_n_test_episodes_with_expert:]], 
                axis=0)
            
            np.savetxt(ood_is_path, new_ood_initial_states, delimiter=',')
            
            self._clear_replay_buffer()
        
        else:
            logger.info('')
            logger.info('No additional test data to generate.')
            logger.info('Copying the dataset and initial states files.')

            # Copy the dataset
            self._dataset_copy_util(
                file_name_prefix='test', must_copy=True)
            
            # Copy test initial states file
            self._initial_states_copy_util(file_name_postfix='test')
        
        ############################
        # Combined demonstration data
        ############################

        # Combine training, validation, and test data into one file
        # Load the just created dataset and combine it
        combined_data_path = (self._save_folder
            / f'{self._time_stamp}_combined_demonstration_data.hdf5')
        
        newly_created_trainval_path = (self._save_folder
            / f'{self._time_stamp}_demonstration_data.hdf5')
        newly_created_ood_path = (self._save_folder
            / f'{self._time_stamp}_test_demonstration_data.hdf5')
        
        newly_created_data = []

        # Open the newly created files and read the data
        with h5py.File(newly_created_trainval_path, 'r') as f:
            # First read the training and validation data
            for episode in f:
                episode_dict = dict()
                for key in f[episode]:
                    episode_dict[key] = f[episode][key][()]
                newly_created_data.append(episode_dict)
        
        with h5py.File(newly_created_ood_path, 'r') as f:
            # Then read the test data
            for episode in f:
                episode_dict = dict()
                for key in f[episode]:
                    episode_dict[key] = f[episode][key][()]
                newly_created_data.append(episode_dict)
        
        # Save the combined data
        with h5py.File(combined_data_path, 'w') as f:
            for i, episode in enumerate(newly_created_data):
                episode_group = f.create_group(f'episode_{f"{i:04d}"}')
                for key, value in episode.items():
                    episode_group.create_dataset(key, data=value)


        # Save config with which data was generated
        self._save_config()

        # Save the log of changes in the config
        self._save_config_changes()

        return None
    
    def _load_data(
            self,
            load_training_data: bool = True,
            load_test_data: bool = False,
            **kwargs) -> list:
        """
        Load the data from the dataset.

        Overrides the base class method to load the data - only slight changes.
        """
        # Load data from disk
        assert not (load_training_data and load_test_data), \
            'Only one of load_training_data and load_test_data can be True.'
        if load_training_data:
            file_name = (self._config.load_data_time_stamp + 
                        '_demonstration_data.hdf5')
        elif load_test_data:
            file_name = (self._config.load_data_time_stamp + 
                        '_test_demonstration_data.hdf5')
        else:
            raise ValueError('Either load_training_data or load_test_data '
                             'must be True.')
        
        file_path = self._load_folder / file_name

        # Check if the file exists
        if load_training_data:
            assert file_path.exists(), \
                f'The file {file_path} does not exist.'
        elif load_test_data:
            if not file_path.exists():
                logger.warning(f'Test data file {file_path} does not exist.')
                return []
        else:
            raise ValueError('Either load_training_data or load_test_data '
                             'must be True.')

        episode_list = []

        with h5py.File(file_path, 'r') as f:
            for episode in f:
                episode_dict = dict()
                for key in f[episode]:
                    episode_dict[key] = f[episode][key][()]
                episode_list.append(episode_dict)
        
        return episode_list
    
    def _dataset_copy_util(
            self,
            file_name_postfix: str = '',
            file_name_prefix: str = '',
            must_copy: bool = True) -> None:
        if not file_name_postfix == '':
            file_name_postfix = '_' + file_name_postfix

        if not file_name_prefix == '':
            file_name_prefix = '_' + file_name_prefix

        old_file_name = (self._config.load_data_time_stamp 
                         + file_name_prefix
                         + '_demonstration_data'
                         + file_name_postfix
                         + '.hdf5')
        old_file_path = self._load_folder / old_file_name
        new_file_name = (self._time_stamp
                         + file_name_prefix
                         + '_demonstration_data'
                         + file_name_postfix
                         + '.hdf5')
        new_file_path = self._save_folder / new_file_name

        # Only copy if the file exists
        if old_file_path.exists():
            shutil.copy(old_file_path, new_file_path)
        else:
            if must_copy:
                raise FileNotFoundError(
                    f'The file {old_file_path} does not exist '
                    'and must be copied.')
            else:
                logging.info(f'The file {old_file_path} does not exist. '
                    'The file will not be copied.')
        
        return None  
    
    def _initial_states_copy_util(
            self,
            file_name_postfix: str,) -> None:
        old_file_name = (self._config.load_data_time_stamp 
                         + '_initial_states_'
                         + file_name_postfix
                         + '.csv')
        old_file_path = self._load_folder / old_file_name
        new_file_name = (self._time_stamp
                         + '_initial_states_'
                         + file_name_postfix
                         + '.csv')
        new_file_path = self._save_folder / new_file_name
        
        # Only copy if the file exists
        if old_file_path.exists():
            shutil.copy(old_file_path, new_file_path)
        else:
            logging.info(f'The file {old_file_path} does not exist. '
                  'The file will not be copied.')

        return None