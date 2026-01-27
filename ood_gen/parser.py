from typing import Callable

import numpy as np
import numpy.typing as npt

from ood_gen.configuration import DatasetConfigProtocol
from ood_gen.transformations import assert_fully_parsed

class BaseParser:

    def __init__(
            self,
            config: DatasetConfigProtocol,
            parse_trajectory_data: bool = False,
            **kwargs) -> None:
        # Save the configuration
        self.config = config

        # Select the functions based on the configuration
        (self._selected_policy_adjusted_obs_fn,
         self._selected_transformation_action_env_policy,
         self._selected_transformation_action_policy_env) = (
             self._select_adjuster_fns())
        
        # Bool used to determine if data is provided in the form of trajectories
        self._parse_trajectory_data = parse_trajectory_data

        return None
    
    def set_parse_trajectory_data(self, parse_trajectory_data: bool) -> None:
        """
        Set the parse_trajectory_data attribute.
        """
        self._parse_trajectory_data = parse_trajectory_data

        return None
    
    def get_parse_trajectory_data(self) -> bool:
        """
        Get the parse_trajectory_data attribute.
        """
        return self._parse_trajectory_data
    
    @staticmethod
    @assert_fully_parsed
    def _parse_obs(
            obs: npt.NDArray[np.float64]) -> dict[str, npt.NDArray[np.float64]]:
        """
        Parses the observation into a dictionary with named keys.

        Only works for an observation with one dimension.

        Ensures single source of truth for parsing observations.

        Parameters
        ----------
        obs : npt.NDArray[np.float64]
            The observation to be parsed. It conforms to env.observation_space.
        """
        raise NotImplementedError
    
    def _batched_parsed_obs(
            self,
            obs: npt.NDArray[np.float64],
            parse_obs_fun: Callable) -> dict[str, npt.NDArray[np.float64]]:
        """
        Checks the shape of obs to determine if it is batched or not.

        This function can handle the following cases:
        - Shape: (n,) -> Single obs - no trajectory data
        - Shape: (b, n) -> Batched obs - no trajectory data
        - Shape: (t, n) -> Single obs - trajectory data
        - Shape: (b, t, n) -> Batched obs - trajectory data

        Parameters
        ----------
        obs : npt.NDArray[np.float64]
            The observation(s) to be parsed.
        parse_obs_fun : Callable
            The function to parse a batch of observations, needs to take an 
            array of shape (x, y, n) and return a dictionary of arrays. X and y 
            can be any size.
        """
        original_shape = obs.shape
        squeeze_dim_0 = False
        squeeze_dim_1 = False

        if len(obs.shape) == 1:
            # Single observation
            # (n,) -> (1, 1, n)
            obs = obs[np.newaxis, np.newaxis, :]
            parsed_obs = parse_obs_fun(obs)
            squeeze_dim_0 = True
            squeeze_dim_1 = True
        elif len(obs.shape) == 2:
            # Parsing doesn't depend on whether dim 1 is trajectory or batch
            # (b/t, n) -> (1, b/t, n)
            obs = obs[np.newaxis, :, :]
            # Dict of arrays with shape (1, b/t, n)
            parsed_obs = parse_obs_fun(obs)
            squeeze_dim_0 = True

        
        elif len(obs.shape) == 3:
            # Batched observations with trajectory data
            # (b, t, n)
            parsed_obs = parse_obs_fun(obs)
        
        else:
            raise ValueError(f"Invalid obs shape: {obs.shape}. Can only be 1D, "
                     "2D, or 3D.")
        # Squeeze dimensions if needed
        if squeeze_dim_0 or squeeze_dim_1:
            for key in parsed_obs.keys():
                parsed_array = parsed_obs[key]
                if squeeze_dim_0:
                    parsed_array = np.squeeze(parsed_array, axis=0)
                if squeeze_dim_1:
                    parsed_array = np.squeeze(parsed_array, axis=0)
                parsed_obs[key] = parsed_array
                # Ensure first dimensions are correct
                assert (
                    parsed_obs[key].shape[:len(original_shape)-1] == 
                    original_shape[:-1]
                ), (f"The shape of the parsed observation for key {key} is not "
                    "correct after squeezing. Expected first dimensions to be "
                    f"{original_shape[:-1]}, but got "
                    f"{parsed_obs[key].shape[:len(original_shape)-1]}."
                )

        
        return parsed_obs
        
    def get_parsed_obs(
            self,
            batched_obs: npt.NDArray[np.float64]
        ) -> dict[str, npt.NDArray[np.float64]]:
        """
        Returns the parsed obs and can handle batched obs as well as single obs.
        """
        return self._batched_parsed_obs(batched_obs, self._parse_obs)
    
    @staticmethod
    @assert_fully_parsed
    def _parse_action(
            action: npt.NDArray[np.float64]
            ) -> dict[str, npt.NDArray[np.float64]]:
        """
        Parses the action into a dictionary with named keys.

        Only works for an action with one dimension.

        Ensures single source of truth for parsing actions.

        Parameters
        ----------
        action : npt.NDArray[np.float64]
            The action to be parsed. It conforms to env.action_space.
        """
        raise NotImplementedError
    
    def _batched_parsed_action(
            self,
            action: npt.NDArray[np.float64],
            parse_action_fun: Callable) -> dict[str, npt.NDArray[np.float64]]:
        """
        Checks the shape of action to determine if it is batched or not.

        This function can handle the following cases:
        - Shape: (n,) -> Single action - no trajectory data
        - Shape: (b, n) -> Batched action - no trajectory data
        - Shape: (t, n) -> Single action - trajectory data
        - Shape: (b, t, n) -> Batched action - trajectory data

        Parameters
        ----------
        action : npt.NDArray[np.float64]
            The action(s) to be parsed.
        parse_action_fun : Callable
            The function to parse a batch of actions, needs to take an 
            array of shape (x, y, n) and return a dictionary of arrays. X and y 
            can be any size.
        """
        original_shape = action.shape
        squeeze_dim_0 = False
        squeeze_dim_1 = False

        if len(action.shape) == 1:
            # Single action
            # (n,) -> (1, 1, n)
            action = action[np.newaxis, np.newaxis, :]
            parsed_action = parse_action_fun(action)
            squeeze_dim_0 = True
            squeeze_dim_1 = True
        elif len(action.shape) == 2:
            # Parsing doesn't depend on whether dim 1 is trajectory or batch
            # (b/t, n) -> (1, b/t, n)
            action = action[np.newaxis, :, :]
            # Dict of arrays with shape (1, b/t, n)
            parsed_action = parse_action_fun(action)
            squeeze_dim_0 = True

        
        elif len(action.shape) == 3:
            # Batched actions with trajectory data
            # (b, t, n)
            parsed_action = parse_action_fun(action)
        
        else:
            raise ValueError(f"Invalid action shape: {action.shape}. Can only be 1D, "
                     "2D, or 3D.")
        # Squeeze dimensions if needed
        if squeeze_dim_0 or squeeze_dim_1:
            for key in parsed_action.keys():
                parsed_array = parsed_action[key]
                if squeeze_dim_0:
                    parsed_array = np.squeeze(parsed_array, axis=0)
                if squeeze_dim_1:
                    parsed_array = np.squeeze(parsed_array, axis=0)
                parsed_action[key] = parsed_array
                # Ensure first dimensions are correct
                assert (
                    parsed_action[key].shape[:len(original_shape)-1] == 
                    original_shape[:-1]
                ), (f"The shape of the parsed action for key {key} is not "
                    "correct after squeezing. Expected first dimensions to be "
                    f"{original_shape[:-1]}, but got "
                    f"{parsed_action[key].shape[:len(original_shape)-1]}."
                )

        
        return parsed_action
    
    def get_parsed_action(
            self,
            batched_action: npt.NDArray[np.float64]
            ) -> dict[str, npt.NDArray[np.float64]]:
        """
        Returns the parsed action and can handle batched actions as well as
        single actions.
        """
        return self._batched_parsed_action(batched_action, self._parse_action)
    
    def get_policy_adjusted_obs(
            self,
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Returns the obs in the format expected by the policy.

        This format is based on the configuration values.
        """
        policy_adjusted_obs = self._selected_policy_adjusted_obs_fn(obs,
                                                                    **kwargs)

        return policy_adjusted_obs
    
    def _select_adjuster_fns(
            self
        ) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]:
        """
        Selects the policy adjusted obs function based on the configuration.

        First checks if the configuration is valid.
        """
        
        current_config_msg = (
            f"ee_pose_used={self.config.ee_pose_used}, "
            f"ee_centric_frame={self.config.ee_centric_frame}, "
            f"clipped_static_point_vector="
            f"{self.config.clipped_static_point_vector}")
                
        # Assert that no forbidden combinations are used
        assert not (not self.config.ee_centric_frame
                    and self.config.clipped_static_point_vector), (
            "Cannot use clipped_static_point_vector without ee_centric_frame. "
            f"Current config is {current_config_msg}.")
        
        assert (self.config.ee_centric_frame
                or self.config.ee_pose_used 
                or self.config.clipped_static_point_vector), (
            "Cannot have all of ee_posed_used, ee_centric_frame and "
            "clipped_static_point_vector as False. "
            f"Current config is {current_config_msg}.")
        
        self._not_implemented_message = (
            f"The current configuration with {current_config_msg} "
            "is not implemented yet for adjusting the obs based on the policy.")
        
        if (self.config.ee_centric_frame 
                and not self.config.clipped_static_point_vector):
            return (self._adjust_ee_centric_frame,
                    self._action_transformation_env_policy_ee_centric_frame,
                    self._action_transformation_policy_env_ee_centric_frame)
        elif (self.config.clipped_static_point_vector 
                and self.config.ee_centric_frame):
            return (self._adjust_clipped_static_point_vector,
                    # These functions are the same for the static point vector 
                    # case as for the ee_centric frame case
                    self._action_transformation_env_policy_ee_centric_frame,
                    self._action_transformation_policy_env_ee_centric_frame)
        elif (not self.config.ee_centric_frame
                and not self.config.clipped_static_point_vector):
            return (self._adjust_base_case,
                    self._action_transformation_env_policy_base_case,
                    self._action_transformation_policy_env_base_case)
        else:
            raise ValueError("Invalid configuration")
    
    ############################################################################
    # Obs adjustment functions
    ############################################################################
    
    def _adjust_base_case(
            self,
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Adjusts the obs based on the base case configuration.
        """
        raise NotImplementedError(self._not_implemented_message)
    
    def _adjust_ee_centric_frame(
            self,
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Adjusts the obs based on the ee centric frame configuration.
        """
        raise NotImplementedError(self._not_implemented_message)
    
    def _adjust_clipped_static_point_vector(
            self,
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Adjusts the obs based on the clipped static point vector configuration.
        """
        raise NotImplementedError(self._not_implemented_message)
    
    ############################################################################
    # Action transformation functions (env -> policy and policy -> env)
    ############################################################################  
        
    def transform_action_env_policy(
            self,
            action: npt.NDArray[np.float64],
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Returns an action from the format that the environment expects in to the 
        format the policy is supposed to output.

        This format is based on the configuration values.

        Inverse of transform_action_policy_env.

        Parameters
        ----------
        action : npt.NDArray[np.float64]
            The action in the format the environment expects.
        obs : npt.NDArray[np.float64]
            The observation from the environment in the environment format.

        Returns
        -------
        npt.NDArray[np.float64]
            The action in the format the policy expects.
        """
        return self._selected_transformation_action_env_policy(
            action, obs, **kwargs)
    
    def transform_action_policy_env(
            self,
            action: npt.NDArray[np.float64],
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Returns an action from the format that the policy outputs in to the 
        format the environment expects.

        This format is based on the configuration values.

        Inverse of transform_action_env_policy.

        Parameters
        ----------
        action : npt.NDArray[np.float64]
            The action in the format the policy expects.
        obs : npt.NDArray[np.float64]
            The observation from the environment in the environment format.

        Returns
        -------
        npt.NDArray[np.float64]
            The action in the format the environment expects.
        """
        return self._selected_transformation_action_policy_env(
            action, obs, **kwargs)
    
    def _action_transformation_env_policy_base_case(
            self,
            action: npt.NDArray[np.float64],
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Adjusts the action based on the base case configuration.
        """
        raise NotImplementedError(self._not_implemented_message)
    
    def _action_transformation_policy_env_base_case(
            self,
            action: npt.NDArray[np.float64],
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Adjusts the action based on the base case configuration.
        """
        raise NotImplementedError(self._not_implemented_message)
    
    def _action_transformation_env_policy_ee_centric_frame(
            self,
            action: npt.NDArray[np.float64],
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Adjusts the action based on the ee centric frame configuration.

        Transforms the action as expected by the environment to the action as
        expected by the policy.

        Parameters
        ----------
        action : npt.NDArray[np.float64]
            The action in the format the environment expects.
        obs : npt.NDArray[np.float64]
            The observation as given by the environment.
        """
        raise NotImplementedError(self._not_implemented_message)
    
    def _action_transformation_policy_env_ee_centric_frame(
            self,
            action: npt.NDArray[np.float64],
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Adjusts the action based on the ee centric frame configuration.

        Transforms the action in the format the policy outputs to the format
        that the environment expects.

        Parameters
        ----------
        action : npt.NDArray[np.float64]
            The action in the format the policy outputs.
        obs : npt.NDArray[np.float64]
            The observation as given by the environment.
        """
        raise NotImplementedError(self._not_implemented_message)