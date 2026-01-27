from pathlib import Path
from typing import Tuple, Dict
from copy import copy
import numpy as np
from tqdm import tqdm
import torch

from .pusht_keypoints_env import PushTKeypointsConfigGoalEnv
from .pusht_utils import (VideoRecordingWrapper,
                          VideoRecorder,)
from .pusht_parser import PushtParser
from ood_gen.configuration import Configuration, ModelType
from ood_gen.evaluator import BaseModelForEvaluation
from ood_gen.tasks.pusht_common.multi_step_wrapper import MultiStepWrapper

class PushTRunner:

    def __init__(self, 
                 config: Configuration,
                 policy: BaseModelForEvaluation,
                 file_path: Path = None) -> None:
        """
        Parameters
        ----------
        config : dataclass
            Configuration for running the environment.
        """

        kp_kwargs = (
            PushTKeypointsConfigGoalEnv.genenerate_keypoint_manager_params())

        self.max_steps = 400

        # Depending on the model type, the environment is either multi-step or
        # single-step
        if config.model_type == ModelType.MLP:
            multi_step = False
        elif config.model_type == ModelType.DIFFUSION_TRANSFORMER:
            if (config.model_cfg.n_action_steps > 1 
                    or config.model_cfg.n_obs_steps > 1):
                multi_step = True
            else:
                multi_step = False
        else:
            raise ValueError(f"Model type {config.model_type} not supported in"
                             f"{self.__class__.__name__}")

        video_env = VideoRecordingWrapper(
            PushTKeypointsConfigGoalEnv(
                config.validation_dataset_cfg,
                render_size=config.validation_dataset_cfg.render_size, 
                render_action=False, **kp_kwargs),
            video_recoder=VideoRecorder.create_h264(
                fps=config.validation_dataset_cfg.rec_fps,
                codec='h264',
                input_pix_fmt='rgb24',
                crf=config.validation_dataset_cfg.rec_crf,
                thread_type='FRAME',
                thread_count=1
            ),
            file_path=None,
        )

        self._actual_max_steps = copy(self.max_steps)

        if multi_step:
            self.env = MultiStepWrapper(
                video_env, 
                n_action_steps=config.model_cfg.n_action_steps,
                n_obs_steps=config.model_cfg.n_obs_steps,
                max_episode_steps=self.max_steps,
                reward_agg_method='last')
            self._actual_max_steps = (self.max_steps 
                                      // config.model_cfg.n_action_steps) + 1
        else:
            self.env = video_env
        
        self.converter = PushtParser(config.validation_dataset_cfg,
                                     parse_trajectory_data=multi_step)

        self.rng = np.random.default_rng(seed=config.general_cfg.seed)

        self.policy = policy

        self.max_steps = 400

        self._base_file_path = file_path

        self._multi_step = multi_step

        return None
    
    def set_base_file_path(self, file_path: Path) -> None:
        """
        Set the base file path for the runner.
        """
        if file_path.exists():
            self._base_file_path = file_path
        elif file_path.parent.exists():
            # Create the folder
            file_path.mkdir()
            self._base_file_path = file_path
        else:
            raise ValueError(f"Folder {file_path.parent} does not exist.")
        return None
    
    def run(self,
            reset_state: np.ndarray = None,
            video_file_name: str = None) -> Tuple[np.ndarray,
                                                  Dict[str, np.ndarray],
                                                  Dict[str, np.ndarray],
                                                  bool]:
        done = False

        pbar = tqdm(total=self._actual_max_steps, 
                    desc=f"Eval PushtKeypointsRunner", 
                    leave=False)

        if video_file_name is not None:
            video_file_path = self._base_file_path / video_file_name
        else:
            video_file_path = None
        obs_env = self.env.reset(video_file_path=video_file_path,
                             reset_state=reset_state,)
        
        count = 0

        rewards = []
        obs_container = []
        normalised_obs_container = []
        act_container = []
        normalised_act_container = []
        if self._multi_step:
            multi_step_obs_container = []
            multi_step_act_container = []

        while not done and count < self._actual_max_steps:
            # Combine all information into a single array which is then parsed
            # obs = np.concatenate([obs_env, unravel_info_to_array(info)])
            obs = np.concatenate([obs_env])

            # Convert obs to policy input
            # Applies potential frame transformations
            # The anchor index is set to -1 to indicate that the last obs is
            # the anchor
            pi_adj_obs = self.converter.get_policy_adjusted_obs(obs,
                                                                anchor_idx=-1)
            
            # Save current obs
            if self._multi_step:
                # The last obs is the newest obs
                obs_container.append(obs[-1,:])
                multi_step_obs_container.append(obs)
            else:
                obs_container.append(obs)
            # Save normalised obs for analysis purposes only
            normalised_obs_container.append(
                self.get_normalised_policy_obs(pi_adj_obs))

            # Obs to torch tensor
            pi_adj_obs = torch.from_numpy(pi_adj_obs).to(
                self.policy.device).to(torch.float32)
            
            # Add batch dimension
            pi_adj_obs = pi_adj_obs.unsqueeze(0)

            # Predict action
            action = self.policy.evaluate(pi_adj_obs).detach().cpu().numpy()

            # Remove batch dimension
            action = action.squeeze(0)

            # Save normalised policy action for analysis purposes only
            normalised_act_container.append(
                self.get_normalised_policy_output(action))

            # Convert policy action format to env action format
            # Applies potential frame transformations
            action = self.converter.transform_action_policy_env(action, obs,
                                                                anchor_idx=-1)

            obs_env, reward, done, info = self.env.step(action)
            # update pbar
            pbar.update(1)

            rewards.append(reward)
            # Save current environment action
            if self._multi_step:
                # Save the full action trajectory
                multi_step_act_container.append(action)
                # Only save the first action which corresponds to the action
                # taken in the equivalent obs state
                act_container.append(action[0])
            else:
                act_container.append(action)

            count += 1

        pbar.close()
        rewards = np.array(rewards)
        obs_container = np.stack(obs_container)
        act_container = np.stack(act_container)

        normalised_obs_container = np.stack(normalised_obs_container)
        normalised_act_container = np.stack(normalised_act_container)

        # Get the parsed obs and act
        parsed_obs_container = self.converter.get_parsed_obs(obs_container)
        parsed_act_container = self.converter.get_parsed_action(act_container)

        if self._multi_step:
            multi_step_obs_container = np.stack(multi_step_obs_container)
            multi_step_act_container = np.stack(multi_step_act_container)
            multi_step_parsed_obs_container = self.converter.get_parsed_obs(
                multi_step_obs_container)
            multi_step_parsed_act_container = self.converter.get_parsed_action(
                multi_step_act_container)

        if self._multi_step:
            obs_dict = {
                'obs': obs_container,
                'normalised_obs': normalised_obs_container,
                'parsed_obs': parsed_obs_container,
                'multi_step_obs': multi_step_obs_container,
                'multi_step_parsed_obs': multi_step_parsed_obs_container,
            }
            act_dict = {
                'act': act_container,
                'normalised_act': normalised_act_container,
                'parsed_act': parsed_act_container,
                'multi_step_act': multi_step_act_container,
                'multi_step_parsed_act': multi_step_parsed_act_container,
            }
        else:
            obs_dict = {
                'obs': obs_container,
                'normalised_obs': normalised_obs_container,
                'parsed_obs': parsed_obs_container,
            }

            act_dict = {
                'act': act_container,
                'normalised_act': normalised_act_container,
                'parsed_act': parsed_act_container,
            }
        
        # Check if done because of max steps, if so return done as False
        if (self._actual_max_steps - 1 <= count 
                and count <= self._actual_max_steps):
            done = False

        return rewards, obs_dict, act_dict, done
    
    def get_normalised_policy_obs(self, obs: np.ndarray) -> np.ndarray:
        """
        Get the normalised policy observation.

        Obs already needs to be in the policy input format.
        """
        # To tensor
        obs = torch.from_numpy(np.copy(obs)).to(self.policy.device).to(
            torch.float32)
        # Get normalisation from policy
        obs = self.policy._normalise_input(obs).detach().cpu().numpy()

        return obs

    def get_normalised_policy_output(self, action: np.ndarray) -> np.ndarray:
        """
        Get the normalised policy output.

        Action already needs to be in the policy output format.
        """
        # To tensor
        action = torch.from_numpy(np.copy(action)).to(self.policy.device).to(
            torch.float32)
        # Get normalisation from policy
        action = self.policy._normalise_output(action).detach().cpu().numpy()

        return action
            
