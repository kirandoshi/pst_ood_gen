import numpy as np
import numpy.typing as npt
from spatialmath import Quaternion

from ood_gen.parser import BaseParser
from ood_gen.configuration import DatasetConfigProtocol
from ood_gen.transformations import (
    assert_fully_parsed,
    transform_position_vector_from_A_to_B_3D,
    transform_orientation_quaternion_from_A_to_B,
    clip_data_3D
)

class PushTRealParser(BaseParser):

    def __init__(
            self,
            config: (DatasetConfigProtocol),
            **kwargs) -> None:
        super().__init__(config, **kwargs)

        # Enable debug mode if specified in kwargs
        self._debug = kwargs.get("debug", False)
        if self._debug:
            print("PushTRealParser initialized in debug mode.")
            self._debug_var_collector = {}

        return None
    
    @staticmethod
    @assert_fully_parsed
    def _parse_obs(
        obs: npt.NDArray[np.float64]
    ) -> dict[str, npt.NDArray[np.float64]]:
        """
        Parse the observation into a dictionary of components. 
        The obs must have the following dimensions:
        (x, y, n), where n is the dimension of the observation space and x and y
        are optional batch and time dimensions. These dimensions can have size 1.

        Parameters
        ----------
        obs : dict[str, npt.NDArray[np.float64]] 
            The observation dictionary.

        Returns
        -------
        dict[str, npt.NDArray[np.float64]]
            A dictionary containing the parsed components.
        """
        obs_return = {}
        obs_return['ee_pos'] = obs[:, :, :3] 
        obs_return['ee_orient'] = obs[:, :, 3:7]
        obs_return['arm_qpos'] = obs[:, :, 7:13]
        obs_return['gripper_state'] = obs[:, :, 13:14]
        obs_return['obj_pos'] = obs[:, :, 14:17]
        obs_return['obj_orient'] = obs[:, :, 17:21]
        obs_return['goal_pos'] = obs[:, :, 21:24]
        obs_return['goal_orient'] = obs[:, :, 24:28]

        return obs_return
    
    @staticmethod
    @assert_fully_parsed
    def _parse_action(
        action: npt.NDArray[np.float64]
    ) -> dict[str, npt.NDArray[np.float64]]:
        """
        Parse the action, which is the output of the policy, into a dictionary
        of components. The action must have the following dimensions:
        (x, y, m), where m is the dimension of the action space and x and y are
        optional batch and time dimensions. These dimensions can have size 1.

        Parameters
        ----------
        action : npt.NDArray[np.float64]
            The action array.
        
        Returns
        -------
        dict[str, npt.NDArray[np.float64]]
            A dictionary containing the parsed components.
        """
        action_return = {}
        action_return['next_ee_pos'] = action[:, :, :3]
        action_return['next_ee_orient'] = action[:, :, 3:7]
        action_return['gripper_state'] = action[:, :, 7:8]
            
        return action_return
    
    ########################################################################
    # Obs transformation functions
    ########################################################################
    
    def _adjust_base_case(
            self,
            obs: dict[str, npt.NDArray[np.float64]],
            **kwargs
    ) -> npt.NDArray[np.float64]:
        """
        Adjust the base case observation to be relative to the end-effector
        position and orientation.

        Parameters
        ----------
        obs : dict[str, npt.NDArray[np.float64]]
            The observation dictionary.
        
        Returns
        -------
        npt.NDArray[np.float64]
            The adjusted observation array.
        """
        parsed_obs = self._batched_parsed_obs(obs, self._parse_obs)

        # All of the parsed obs are used in the base case
        adjusted_obs = np.hstack((
            parsed_obs['ee_pos'], parsed_obs['ee_orient'],
            parsed_obs['gripper_state'], parsed_obs['obj_pos'],
            parsed_obs['obj_orient'], parsed_obs['goal_pos'],
            parsed_obs['goal_orient']
        ))

        return adjusted_obs
    
    def _adjust_ee_centric_frame(
            self,
            obs: dict[str, npt.NDArray[np.float64]],
            **kwargs
    ) -> npt.NDArray[np.float64]:
        """
        Adjust the observation to be in the end-effector centric frame.

        Parameters
        ----------
        obs : dict[str, npt.NDArray[np.float64]]
            The observation dictionary.
        
        Returns
        -------
        npt.NDArray[np.float64]
            The adjusted observation array.
        """
        parsed_obs = self._batched_parsed_obs(obs, self._parse_obs)

        # Get parsed obs in the end-effector centric frame
        E_parsed_obs = self._transform_parsed_obs_WE(parsed_obs, **kwargs)

        # All of the E parsed obs are used in the ee-centric frame
        adjusted_obs = np.hstack((
            E_parsed_obs['ee_pos'], E_parsed_obs['ee_orient'],
            E_parsed_obs['gripper_state'], E_parsed_obs['obj_pos'],
            E_parsed_obs['obj_orient'], E_parsed_obs['goal_pos'],
            E_parsed_obs['goal_orient']
        ))

        return adjusted_obs

    def _adjust_clipped_static_point_vector(
            self,
            obs: dict[str, npt.NDArray[np.float64]],
            **kwargs
    ) -> npt.NDArray[np.float64]:

        parsed_obs = self._batched_parsed_obs(obs, self._parse_obs)

        # Get parsed obs in the end-effector centric frame
        E_parsed_obs = self._transform_parsed_obs_WE(parsed_obs, **kwargs)

        obj_pos = E_parsed_obs['obj_pos']
        goal_pos = E_parsed_obs['goal_pos']

        # Clip the object position if its norm is greater than the clipped 
        # region
        clipped_obj_pos = clip_data_3D(obj_pos, self.config.clipped_region)

        # Clip the goal position if its norm is greater than the clipped region
        clipped_goal_pos = clip_data_3D(goal_pos, self.config.clipped_region)

        # Construct the adjusted observation
        adjusted_obs = np.hstack(
            (E_parsed_obs['ee_pos'], E_parsed_obs['ee_orient'],
             E_parsed_obs['gripper_state'], clipped_obj_pos, 
             E_parsed_obs['obj_orient'], clipped_goal_pos,
             E_parsed_obs['goal_orient']
            )
        )

        return adjusted_obs

    ########################################################################
    # Action transformation functions 
    ########################################################################

    def _action_transformation_env_policy_base_case(
            self,
            action: npt.NDArray[np.float64],
            obs: dict[str, npt.NDArray[np.float64]],
            **kwargs
    ) -> npt.NDArray[np.float64]:
        """
        Adjusts the action in format of the environment into the format required
        for the policy in the base case.
        """
        # In the base case, the action is already in the correct format
        return action
    
    def _action_transformation_policy_env_base_case(
            self,
            action: npt.NDArray[np.float64],
            obs: dict[str, npt.NDArray[np.float64]],
            **kwargs
    ) -> npt.NDArray[np.float64]:
        """
        Adjusts the action in format of the policy into the format required for
        the environment in the base case.
        """
        # In the base case, the action is already in the correct format
        return action
    
    def _action_transformation_env_policy_ee_centric_frame(
            self,
            action: npt.NDArray[np.float64],
            obs: dict[str, npt.NDArray[np.float64]],
            **kwargs
    ) -> npt.NDArray[np.float64]:
        """
        Adjusts the action in format of the environment into the format required
        for the policy in the end-effector centric frame.

        Parameters
        ----------
        action : npt.NDArray[np.float64]
            The action in the format which the environment returns.
        obs : dict[str, npt.NDArray[np.float64]]
            The observation dictionary.
        **kwargs : dict, optional
            Additional keyword arguments.
            - anchor_idx : int
                The index of the anchor observation in the trajectory. This is
                required if the parser is set to parse trajectory data.
        """
        parsed_action = self._batched_parsed_action(action, self._parse_action)
        parsed_obs = self._batched_parsed_obs(obs, self._parse_obs)

        W_next_ee_pos = parsed_action['next_ee_pos']
        W_next_ee_orient = parsed_action['next_ee_orient']
        W_ee_pos = parsed_obs['ee_pos']
        W_ee_orient = parsed_obs['ee_orient']

        if self._debug:
            self._add_to_debug_var_collector(
                "W_next_ee_pos", 
                "_action_transformation_env_policy_ee_centric_frame", 
                W_next_ee_pos
            )
            self._add_to_debug_var_collector(
                "W_next_ee_orient", 
                "_action_transformation_env_policy_ee_centric_frame", 
                W_next_ee_orient
            )
            self._add_to_debug_var_collector(
                "W_ee_pos", 
                "_action_transformation_env_policy_ee_centric_frame", 
                W_ee_pos
            )
            self._add_to_debug_var_collector(
                "W_ee_orient", 
                "_action_transformation_env_policy_ee_centric_frame", 
                W_ee_orient
            )

        if self._parse_trajectory_data:
            assert "anchor_idx" in kwargs, (
                "Anchor index is required when parsing trajectory data."
            )
            anchor_idx = kwargs['anchor_idx']

            # Use the anchor index to determine the relevant end-effector 
            # position
            t_ee_pos = W_ee_pos[anchor_idx]
            t_ee_orientation = W_ee_orient[anchor_idx]
        else:
            t_ee_pos = W_ee_pos
            t_ee_orientation = W_ee_orient
        
        if self._debug:
            self._add_to_debug_var_collector(
                "t_ee_pos", 
                "_action_transformation_env_policy_ee_centric_frame",
                t_ee_pos
            )
            self._add_to_debug_var_collector(
                "t_ee_orientation", 
                "_action_transformation_env_policy_ee_centric_frame",
                t_ee_orientation
            )

        # Transform the next end-effector position to the end-effector centric
        # frame
        E_next_ee_pos = transform_position_vector_from_A_to_B_3D(
            W_next_ee_pos, t_ee_pos, t_ee_orientation, 
            self._parse_trajectory_data
        )

        # Reshape if the output shape does not match the input shape
        if E_next_ee_pos.shape != W_next_ee_pos.shape:
            E_next_ee_pos = E_next_ee_pos.reshape(W_next_ee_pos.shape)

        # Transform the next end-effector orientation to the end-effector
        # centric frame
        E_next_ee_orient = transform_orientation_quaternion_from_A_to_B(
            W_next_ee_orient, t_ee_orientation, self._parse_trajectory_data
        )

        # Reshape if the output shape does not match the input shape
        if E_next_ee_orient.shape != W_next_ee_orient.shape:
            E_next_ee_orient = E_next_ee_orient.reshape(W_next_ee_orient.shape)

        # Construct the transformed action
        # Add gripper state which is unchanged
        transformed_action = np.hstack((
            E_next_ee_pos, E_next_ee_orient, parsed_action['gripper_state']
        ))

        if self._debug:
            self._add_to_debug_var_collector(
                "E_next_ee_pos", 
                "_action_transformation_env_policy_ee_centric_frame",
                E_next_ee_pos
            )
            self._add_to_debug_var_collector(
                "E_next_ee_orient", 
                "_action_transformation_env_policy_ee_centric_frame",
                E_next_ee_orient
            )

        return transformed_action
    
    def _action_transformation_policy_env_ee_centric_frame(
            self,
            action: npt.NDArray[np.float64],
            obs: dict[str, npt.NDArray[np.float64]],
            **kwargs
    ) -> npt.NDArray[np.float64]:
        """
        Adjusts the action in format of the policy into the format required for
        the environment in the end-effector centric frame.

        Parameters
        ----------
        action : npt.NDArray[np.float64]
            The action in the format which the policy outputs.
        obs : dict[str, npt.NDArray[np.float64]]
            The observation dictionary.
        **kwargs : dict, optional
            Additional keyword arguments.
            - anchor_idx : int
                The index of the anchor observation in the trajectory. This is
                required if the parser is set to parse trajectory data.
        """
        parsed_action = self._batched_parsed_action(action, self._parse_action)
        parsed_obs = self._batched_parsed_obs(obs, self._parse_obs)

        E_next_ee_pos = parsed_action['next_ee_pos']
        E_next_ee_orient = parsed_action['next_ee_orient']
        
        W_ee_pos = parsed_obs['ee_pos']
        W_ee_orient = parsed_obs['ee_orient']

        if self._debug:
            self._add_to_debug_var_collector(
                "E_next_ee_pos", 
                "_action_transformation_policy_env_ee_centric_frame", 
                E_next_ee_pos
            )
            self._add_to_debug_var_collector(
                "E_next_ee_orient", 
                "_action_transformation_policy_env_ee_centric_frame", 
                E_next_ee_orient
            )
            self._add_to_debug_var_collector(
                "W_ee_pos", 
                "_action_transformation_policy_env_ee_centric_frame", 
                W_ee_pos
            )
            self._add_to_debug_var_collector(
                "W_ee_orient", 
                "_action_transformation_policy_env_ee_centric_frame", 
                W_ee_orient
            )

        if self._parse_trajectory_data:
            assert "anchor_idx" in kwargs, (
                "Anchor index is required when parsing trajectory data."
            )
            anchor_idx = kwargs['anchor_idx']

            # Use the anchor index to determine the relevant end-effector 
            # position
            W_t_ee_pos = W_ee_pos[anchor_idx]
            W_t_ee_orientation = W_ee_orient[anchor_idx]
        else:
            W_t_ee_pos = W_ee_pos
            W_t_ee_orientation = W_ee_orient

        if self._debug:
            self._add_to_debug_var_collector(
                "W_t_ee_pos", 
                "_action_transformation_policy_env_ee_centric_frame",
                W_t_ee_pos
            )
            self._add_to_debug_var_collector(
                "W_t_ee_orientation", 
                "_action_transformation_policy_env_ee_centric_frame",
                W_t_ee_orientation
            )

        # Need to compute the position and orientation of the world frame 
        # relative to the end-effector frame

        # To get the orientation of the world frame relative to the
        # end-effector frame, we can invert the orientation of the
        # end-effector relative to the world frame
        E_t_W_orientation = Quaternion(W_t_ee_orientation).unit().inv().vec

        # Get the origin of the world frame expressed in the end-effector frame
        E_t_W_pos = transform_position_vector_from_A_to_B_3D(
            np.zeros(3),        # World frame origin
            W_t_ee_pos,         # End-effector position in world frame
            W_t_ee_orientation, # End-effector orientation in world frame
            False # Single position transformation
        )

        # Transform the next end-effector position to the world frame
        W_next_ee_pos = transform_position_vector_from_A_to_B_3D(
            E_next_ee_pos, E_t_W_pos, E_t_W_orientation,
            self._parse_trajectory_data
        )

        # Reshape if the output shape does not match the input shape
        if W_next_ee_pos.shape != E_next_ee_pos.shape:
            W_next_ee_pos = W_next_ee_pos.reshape(E_next_ee_pos.shape)

        if self._debug:
            self._add_to_debug_var_collector(
                "W_next_ee_pos", 
                "_action_transformation_policy_env_ee_centric_frame",
                W_next_ee_pos
            )
            self._add_to_debug_var_collector(
                "E_t_W_pos", 
                "_action_transformation_policy_env_ee_centric_frame",
                E_t_W_pos
            )
            self._add_to_debug_var_collector(
                "E_t_W_orientation", 
                "_action_transformation_policy_env_ee_centric_frame",
                E_t_W_orientation
            )

        # Transform the next end-effector orientation to the world frame
        W_next_ee_orient = transform_orientation_quaternion_from_A_to_B(
            E_next_ee_orient, E_t_W_orientation, self._parse_trajectory_data,
        )
        # Reshape if the output shape does not match the input shape
        if W_next_ee_orient.shape != E_next_ee_orient.shape:
            W_next_ee_orient = W_next_ee_orient.reshape(E_next_ee_orient.shape)

        if self._debug:
            self._add_to_debug_var_collector(
                "W_next_ee_orient", 
                "_action_transformation_policy_env_ee_centric_frame",
                W_next_ee_orient
            )

        # Construct the transformed action
        # Add gripper state which is unchanged
        transformed_action = np.hstack((
            W_next_ee_pos, W_next_ee_orient, parsed_action['gripper_state']
        ))

        return transformed_action

    ########################################################################
    # Helper functions 
    ########################################################################
    
    def _transform_parsed_obs_WE(
            self,
            parsed_obs: dict[str, npt.NDArray[np.float64]],
            **kwargs
    ) -> dict[str, npt.NDArray[np.float64]]:
        """
        Transform the parsed observation from world frame to end-effector
        centric frame.
        """
        # Get end-effector pose
        ee_pos = parsed_obs['ee_pos']
        ee_orientation = parsed_obs['ee_orient']

        # Get the object position
        W_obj_pos = parsed_obs['obj_pos']

        # Check if the parser is parsing trajectory data
        if self._parse_trajectory_data:
            assert "anchor_idx" in kwargs, (
                "Anchor index is required when parsing trajectory data."
            )
            anchor_idx = kwargs['anchor_idx']

            # Use the anchor index to determine the relevant hand position
            # for the transformation
            t_ee_pos = ee_pos[anchor_idx]
            t_ee_orientation = ee_orientation[anchor_idx]
        else:
            t_ee_pos = ee_pos
            t_ee_orientation = ee_orientation
        
        # Transform the object position to the end-effector centric frame
        E_obj_pos = transform_position_vector_from_A_to_B_3D(
            W_obj_pos, t_ee_pos, t_ee_orientation, self._parse_trajectory_data
        )

        # Reshape if the output shape does not match the input shape
        if E_obj_pos.shape != W_obj_pos.shape:
            E_obj_pos = E_obj_pos.reshape(W_obj_pos.shape)

        # Get the object orientation
        W_obj_orientation = parsed_obs['obj_orient']

        # Transform the object orientation to the end-effector centric frame
        E_obj_orientation = transform_orientation_quaternion_from_A_to_B(
            W_obj_orientation, t_ee_orientation, self._parse_trajectory_data
        )

        # Reshape if the output shape does not match the input shape
        if E_obj_orientation.shape != W_obj_orientation.shape:
            E_obj_orientation = E_obj_orientation.reshape(
                W_obj_orientation.shape
            )

        # Get the goal position
        W_goal_pos = parsed_obs['goal_pos']

        # Transform the goal position to the end-effector centric frame
        E_goal_pos = transform_position_vector_from_A_to_B_3D(
            W_goal_pos, t_ee_pos, t_ee_orientation, self._parse_trajectory_data
        )

        # Reshape if the output shape does not match the input shape
        if E_goal_pos.shape != W_goal_pos.shape:
            E_goal_pos = E_goal_pos.reshape(W_goal_pos.shape)
        
        # Get the goal orientation
        W_goal_orientation = parsed_obs['goal_orient']

        # Transform the goal orientation to the end-effector centric frame
        E_goal_orientation = transform_orientation_quaternion_from_A_to_B(
            W_goal_orientation, t_ee_orientation, self._parse_trajectory_data
        )

        # Reshape if the output shape does not match the input shape
        if E_goal_orientation.shape != W_goal_orientation.shape:
            E_goal_orientation = E_goal_orientation.reshape(
                W_goal_orientation.shape
            )

        # Transform the end-effector position to the end-effector centric frame
        # In case of trajectory data the anchor index is used to determine the
        # relevant end-effector position for the transformation
        # Else this should return a zero vector
        E_ee_pos = transform_position_vector_from_A_to_B_3D(
            ee_pos, t_ee_pos, t_ee_orientation, self._parse_trajectory_data
        )

        # Reshape if the output shape does not match the input shape
        if E_ee_pos.shape != ee_pos.shape:
            E_ee_pos = E_ee_pos.reshape(ee_pos.shape)
        
        # Transform the end-effector orientation to the end-effector centric
        # frame. 
        # In case of trajectory data the anchor index is used to determine the
        # relevant end-effector orientation for the transformation
        # Else this should return an identity orientation
        E_ee_orientation = transform_orientation_quaternion_from_A_to_B(
            ee_orientation, t_ee_orientation, self._parse_trajectory_data
        )

        # Reshape if the output shape does not match the input shape
        if E_ee_orientation.shape != ee_orientation.shape:
            E_ee_orientation = E_ee_orientation.reshape(ee_orientation.shape)
        
        # Copy the parsed obs and update the values
        transformed_obs = parsed_obs.copy()
        transformed_obs['obj_pos'] = E_obj_pos
        transformed_obs['obj_orient'] = E_obj_orientation
        transformed_obs['goal_pos'] = E_goal_pos
        transformed_obs['ee_pos'] = E_ee_pos
        transformed_obs['ee_orient'] = E_ee_orientation
        transformed_obs['goal_orient'] = E_goal_orientation

        return transformed_obs
    
    def _add_to_debug_var_collector(
            self,
            var_name: str,
            group_name: str,
            var_value: npt.NDArray[np.float64]
    ) -> None:
        """
        Adds a variable to the debug variable collector.

        Parameters
        ----------
        var_name : str
            The name of the variable.
        group_name : str
            The name of the group to which the variable belongs, this should be
            the name of function in which the variable is collected.
        var_value : npt.NDArray[np.float64]
            The value of the variable.
        """
        full_name = f"{group_name}/{var_name}"
        if full_name in self._debug_var_collector:
            self._debug_var_collector[full_name] = np.vstack((
                self._debug_var_collector[full_name], var_value
            ))
        else:
            self._debug_var_collector[full_name] = var_value

        return None
    
    def get_debug_var_collector(
            self
    ) -> dict[str, npt.NDArray[np.float64]]:
        """
        Returns the debug variable collector.

        Returns
        -------
        dict[str, npt.NDArray[np.float64]]
            The debug variable collector.
        """
        if self._debug:
            return self._debug_var_collector
