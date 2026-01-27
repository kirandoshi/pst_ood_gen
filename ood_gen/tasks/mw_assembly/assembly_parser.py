from typing import Dict

import numpy as np
import numpy.typing as npt
from spatialmath import Quaternion

from ood_gen.configuration import DatasetConfigProtocol
from ood_gen.tasks.mw_base_task.base_parser import BaseMWParser
from ood_gen.transformations import (
        assert_fully_parsed,
        transform_position_vector_from_A_to_B_3D,
        transform_orientation_quaternion_from_A_to_B,)

from .assembly_data_generator_config import AssemblyDatasetGeneratorConfiguration

class AssemblyEnvParser(BaseMWParser):
    """
    Parser for the assembly task environment.
    """
    def __init__(
            self, 
            config: (DatasetConfigProtocol 
                     | AssemblyDatasetGeneratorConfiguration)) -> None:
        super().__init__(config)

        # Hard code the orientation of the hand
        # For a former version of the environment, the orientation of the hand
        # was hardcoded in the environment. In the former base class, it can
        # be found in metaworld/envs/mujoco/sawyer_xyz/
        # sawyer_xyz_env.py > SawyerXYZEnv > set_xyz_action at line 314, 
        # self.data.mocap_quat = np.array([1, 0, 1, 0])

        # The new version of the environment uses a different base class,
        # in which the orientation of the hand is set to varying values and not
        # a single fixed value - in this case it needs to be retrieved from the
        # observation.
        if config.ee_orientation_fixed_in_env:
            self._ee_orientation_is_fixed = True
            self.hand_orientation = np.array([1, 0, 1, 0])
            self._clipping_orientation = np.array([1, 0, 1, 0])
        else:
            self._ee_orientation_is_fixed = False
            self.hand_orientation = None
            self._clipping_orientation = np.array([1, 0, 1, 0])

        return None
    
    @staticmethod
    @assert_fully_parsed
    def _parse_obs(
            obs: npt.NDArray[np.float64]) -> Dict[str, npt.NDArray[np.float64]]:
        """
        Parses the observation into a dictionary with named keys.

        Only works for an observation with one dimension.

        Ensures single source of truth for parsing observations.

        The parsing depends on the size of the observation vector, which depends
        on the version of the environment.
        If the obs vector has 46 elements, the orientation of the end effector
        is included in the observation, else it is not.

        The obs must have the following dimensions:
        (x, y, n), where n is the dimension of the observation space and x and y
        are optional batch and time dimensions. These dimensions can have size 1.

        Return Dict keys:
        - hand_pos: The position of the hand
        - gripper_distance_apart: The distance between the grippers
        - obj_pos: The position of the wrench
        - obj_rot: The orientation of the wrench
        - goal_pos: The position of the peg
        OPTIONAL:
        - hand_orientation: The orientation of the hand
        """
        obs_n = obs.shape[-1]
        if obs_n == 39:
            named_obs_dict = {
                "hand_pos": obs[:, :, :3],
                "gripper_distance_apart": obs[:, :, 3:4],
                "obj_pos": obs[:, :, 4:7],        # Wrench position
                "obj_rot": obs[:, :, 7:11],       # Wrench orientation
                "goal_pos": obs[:, :, -3:],       # Peg position
                "unused_info_curr_obs": obs[:, :, 11:18],
                "_prev_obs": obs[:, :, 18:36],
            }
        elif obs_n == 47:
            named_obs_dict = {
                "hand_pos": obs[:, :, :3],
                "hand_orientation": obs[:, :, 3:7],
                "gripper_distance_apart": obs[:, :, 7:8],
                "obj_pos": obs[:, :, 8:11],       # Wrench position
                "obj_rot": obs[:, :, 11:15],      # Wrench orientation
                "goal_pos": obs[:, :, -3:],       # Peg position
                "unused_info_curr_obs": obs[:, :, 15:22],
                "_prev_obs": obs[:, :, 22:44],
            }
        else:
            raise ValueError("Unknown observation shape.")

        return named_obs_dict

    @staticmethod
    @assert_fully_parsed
    def _parse_action(
            action: npt.NDArray[np.float64]
            ) -> Dict[str, npt.NDArray[np.float64]]:
        """
        Parses the action into a dictionary with named keys.

        Only works for an action with one dimension.

        Ensures single source of truth for parsing actions.

        Overwrites the base class method to account for the different action
        shapes in the assembly environment.

        The action must have the following dimensions:
        (x, y, n), where n is the dimension of the observation space and x and y
        are optional batch and time dimensions. These dimensions can have size 1.

        If the action vector has 4 elements, the action is parsed into:
        - delta_pos: The change in position of the end effector
        - grab_effort: The effort to grab the object
        If the action vector has 5 elements, the action is parsed into:
        - delta_pos: The change in position of the end effector
        - delta_angle: The change in orientation of the end effector
        - grab_effort: The effort to grab the object

        Parameters
        ----------
        action : npt.NDArray[np.float64]
            The action to be parsed. It conforms to env.action_space.
        """
        action_n = action.shape[-1]
        if action_n == 4:
            named_action_dict = {
                "delta_pos": action[:, :, :3],
                "grab_effort": action[:, :, 3:4]
            }
        elif action_n == 5:
            named_action_dict = {
                "delta_pos": action[:, :, :3],
                "delta_angle": action[:, :, 3:4],
                "grab_effort": action[:, :, 4:5]
            }
        else:
            raise ValueError("Unknown action shape.")

        return named_action_dict
        
    def _adjust_base_case(
            self,
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        parsed_obs = self._batched_parsed_obs(obs, self._parse_obs)
        hand_pos = parsed_obs["hand_pos"]
        gripper_distance_apart = parsed_obs["gripper_distance_apart"]
        obj_pos = parsed_obs["obj_pos"]
        obj_rot = parsed_obs["obj_rot"]
        goal_pos = parsed_obs["goal_pos"]

        if self._ee_orientation_is_fixed:
            hand_orientation = self.hand_orientation
        else:
            hand_orientation = parsed_obs["hand_orientation"]

        if self.config.ee_pose_used and self.config.ee_orientation_used:
            adjusted_obs = np.hstack(
                (hand_pos, hand_orientation, gripper_distance_apart, obj_pos,
                 obj_rot, goal_pos))
        elif self.config.ee_pose_used:
            adjusted_obs = np.hstack(
                (hand_pos, gripper_distance_apart, obj_pos, obj_rot, goal_pos))
        elif self.config.ee_orientation_used:
            adjusted_obs = np.hstack(
                (hand_orientation, gripper_distance_apart, obj_pos, obj_rot,
                 goal_pos))
        else:
            adjusted_obs = np.hstack(
                (gripper_distance_apart, obj_pos, obj_rot, goal_pos))
        
        return adjusted_obs
    
    def _adjust_ee_centric_frame(
            self,
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        parsed_obs = self._batched_parsed_obs(obs, self._parse_obs)
        
        # Get parsed obs in the end effector centric frame
        E_parsed_obs = self._transform_parsed_obs_WE(parsed_obs,
                                                     **kwargs)

        gripper_distance_apart = E_parsed_obs["gripper_distance_apart"]
        obj_pos = E_parsed_obs["obj_pos"]
        obj_rot = E_parsed_obs["obj_rot"]
        goal_pos = E_parsed_obs["goal_pos"]

        # Select the appropriate hand orientation
        if self._ee_orientation_is_fixed:
            hand_orientation = self.hand_orientation
        else:
            hand_orientation = E_parsed_obs["hand_orientation"]

        if self.config.ee_pose_used and self.config.ee_orientation_used:
            hand_pos = E_parsed_obs["hand_pos"]
            adjusted_obs = np.hstack(
                (hand_pos, hand_orientation, gripper_distance_apart, obj_pos,
                 obj_rot, goal_pos)) 
        elif self.config.ee_pose_used:
            hand_pos = E_parsed_obs["hand_pos"]
            adjusted_obs = np.hstack(
                (hand_pos, gripper_distance_apart, obj_pos, obj_rot, goal_pos))
        elif self.config.ee_orientation_used:
            adjusted_obs = np.hstack(
                (hand_orientation, gripper_distance_apart, obj_pos, obj_rot,
                 goal_pos))
        else:
            adjusted_obs = np.hstack(
                (gripper_distance_apart, obj_pos, obj_rot, goal_pos))
        
        return adjusted_obs
    
    def _adjust_clipped_static_point_vector(
            self,
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        parsed_obs = self._batched_parsed_obs(obs, self._parse_obs)

        # Get parsed obs in the end effector centric frame
        E_parsed_obs = self._transform_parsed_obs_WE(parsed_obs, **kwargs)

        gripper_distance_apart = E_parsed_obs["gripper_distance_apart"]
        obj_pos = E_parsed_obs["obj_pos"]
        obj_rot = E_parsed_obs["obj_rot"]
        goal_pos = E_parsed_obs["goal_pos"]

        # Select the appropriate hand orientation
        if self._ee_orientation_is_fixed:
            hand_orientation = self.hand_orientation
        else:
            hand_orientation = E_parsed_obs["hand_orientation"]

        # Clip the object position if its norm is greater than the clipped region
        clipped_obj_pos = self._clip_data(obj_pos, self.config.clipped_region,
                                          self._clipping_orientation)

        # Clip the goal position if its norm is greater than the clipped region
        clipped_goal_pos = self._clip_data(goal_pos, self.config.clipped_region,
                                           self._clipping_orientation)
        
        # TODO: TBD If the ee pos traj needs to be clipped
        if self.config.ee_pose_used and self.config.ee_orientation_used:
            hand_pos = E_parsed_obs["hand_pos"]
            adjusted_obs = np.hstack(
                (hand_pos, hand_orientation, gripper_distance_apart, 
                 clipped_obj_pos, obj_rot, clipped_goal_pos))
        elif self.config.ee_pose_used:
            hand_pos = E_parsed_obs["hand_pos"]
            adjusted_obs = np.hstack(
                (hand_pos, gripper_distance_apart, clipped_obj_pos, obj_rot, 
                 clipped_goal_pos))
        elif self.config.ee_orientation_used:
            adjusted_obs = np.hstack(
                (hand_orientation, gripper_distance_apart, clipped_obj_pos, 
                 obj_rot, clipped_goal_pos))
        else:
            adjusted_obs = np.hstack(
                (gripper_distance_apart, clipped_obj_pos, obj_rot, 
                clipped_goal_pos))
        
        return adjusted_obs
    
    def _transform_parsed_obs_WE(
            self,
            parsed_obs: Dict[str, npt.NDArray[np.float64]],
            **kwargs,
        ) -> Dict[str, npt.NDArray[np.float64]]:
        # Get the hand position
        hand_pos = parsed_obs["hand_pos"]
        if self._ee_orientation_is_fixed:
            hand_orientation = self.hand_orientation
        else:
            hand_orientation = parsed_obs["hand_orientation"]

        # Get the object position
        W_obj_pos = parsed_obs["obj_pos"]

        # Check if the parser is parsing trajectory data
        if self._parse_trajectory_data:
            assert "anchor_idx" in kwargs, (
                "Anchor index is required when parsing trajectory data.")
            anchor_idx = kwargs["anchor_idx"]
            # Use the anchor index to determine the relevant hand position
            # for the transformation
            t_hand_pos = hand_pos[anchor_idx]

            if self._ee_orientation_is_fixed:
                # When hand orientation is fixed, we only have one orientation
                t_hand_orientation = hand_orientation
            else:
                t_hand_orientation = hand_orientation[anchor_idx]
        else:
            t_hand_pos = hand_pos
            t_hand_orientation = hand_orientation

        # Transform the object position to the end effector centric frame
        E_obj_pos = transform_position_vector_from_A_to_B_3D(
            W_obj_pos, t_hand_pos, t_hand_orientation, 
            self._parse_trajectory_data)
        
        # Ensure that the array has the same shape as the input
        if E_obj_pos.shape != W_obj_pos.shape:
            E_obj_pos = E_obj_pos.reshape(W_obj_pos.shape)

        # Get the object rotation
        W_obj_rot = parsed_obs["obj_rot"]

        # Transform the object rotation to the end effector centric frame
        E_obj_rot = transform_orientation_quaternion_from_A_to_B(
            W_obj_rot, t_hand_orientation, self._parse_trajectory_data)
        
        # Ensure that the array has the same shape as the input
        if E_obj_rot.shape != W_obj_rot.shape:
            E_obj_rot = E_obj_rot.reshape(W_obj_rot.shape)
        
        # Get the goal position
        W_goal_pos = parsed_obs["goal_pos"]

        # Transform the goal position to the end effector centric frame
        E_goal_pos = transform_position_vector_from_A_to_B_3D(
            W_goal_pos, t_hand_pos, t_hand_orientation,
            self._parse_trajectory_data)
        
        # Ensure that the array has the same shape as the input
        if E_goal_pos.shape != W_goal_pos.shape:
            E_goal_pos = E_goal_pos.reshape(W_goal_pos.shape)
        
        # Transform the end-effector position to the end effector centric
        # frame 
        # In case of trajectory data the anchor index is used to determine the
        # relevant hand position for the transformation
        # Else this should return a zero vector
        E_hand_pos = transform_position_vector_from_A_to_B_3D(
            hand_pos, t_hand_pos, t_hand_orientation,
            self._parse_trajectory_data)
        
        # Ensure that the array has the same shape as the input
        if E_hand_pos.shape != hand_pos.shape:
            E_hand_pos = E_hand_pos.reshape(hand_pos.shape)
        
        # Transform the end-effector orientation to the end effector centric
        # frame
        # In case of trajectory data the anchor index is used to determine the
        # relevant hand orientation for the transformation
        # Else this should return an identity orientation
        E_hand_orientation = transform_orientation_quaternion_from_A_to_B(
            hand_orientation, t_hand_orientation, self._parse_trajectory_data)
        
        # Ensure that the array has the same shape as the input
        if E_hand_orientation.shape != hand_orientation.shape:
            E_hand_orientation = E_hand_orientation.reshape(
                hand_orientation.shape)
        
        # Copy the parsed obs and update the values
        transformed_obs = parsed_obs.copy()
        transformed_obs["obj_pos"] = E_obj_pos
        transformed_obs["obj_rot"] = E_obj_rot
        transformed_obs["goal_pos"] = E_goal_pos
        transformed_obs["hand_pos"] = E_hand_pos
        transformed_obs["hand_orientation"] = E_hand_orientation

        return transformed_obs
    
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
            The observation as given by the environment. In this case, it is
            not used because the orientation of the hand is hardcoded in the
            environment.
        """
        return self._action_transformation_common_ee_centric_frame(
            action,
            obs,
            True,
            **kwargs)
    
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
            The observation as given by the environment. In this case, it is
            not used because the orientation of the hand is hardcoded in the
            environment.
        """
        return self._action_transformation_common_ee_centric_frame(
            action,
            obs,
            False,
            **kwargs)
    
    def _action_transformation_common_ee_centric_frame(
            self,
            action: npt.NDArray[np.float64],
            observation: npt.NDArray[np.float64],
            invert: bool,
            **kwargs) -> npt.NDArray[np.float64]:
        """
        For this environment, the only difference between both directions is 
        the rotation of the action vector. By inversion of the saved rotation
        the opposite transformation is achieved. Therefore the same function
        is used for both directions, with the additional invert parameter.

        Parameters
        ----------
        invert : bool
            If True, the action is transformed from the environment to the 
            policy. If False, the action is transformed from the 
            environment to the policy.
        """
        parsed_action = self._batched_parsed_action(action, self._parse_action)
        parsed_observation = self._batched_parsed_obs(observation, 
                                                      self._parse_obs)
        
        pos_delta = parsed_action["delta_pos"]
        grab_effort = parsed_action["grab_effort"]


        # Select the appropriate hand orientation
        if self._ee_orientation_is_fixed:
            hand_orientation = self.hand_orientation
        else:
            hand_orientation = parsed_observation["hand_orientation"]

        # Check if the parser is parsing trajectory data
        if self._parse_trajectory_data:
            assert "anchor_idx" in kwargs, (
                "Anchor index is required when parsing trajectory data.")
            anchor_idx = kwargs["anchor_idx"]
            # Use the anchor index to determine the relevant hand or
            # for the transformation
            if self._ee_orientation_is_fixed:
                # When hand orientation is fixed, we only have one orientation
                t_hand_orientation = hand_orientation
            else:
                t_hand_orientation = hand_orientation[anchor_idx]
        else:
            t_hand_orientation = hand_orientation

        # Action is a general vector, not a position vector
        # Therefore its basis has to be changed but it doesn't have to be 
        # translated
        # Thus pass a zero vector as the translation vector
        if invert:
            # From W to E
            # Pos delta is in W
            # Hand orientation defines the orientation of E in W
            transformed_pos_delta = transform_position_vector_from_A_to_B_3D(
                    pos_delta,
                    np.zeros(3),
                    t_hand_orientation,
                    trajectory_data=self._parse_trajectory_data)
        else:
            # From E to W
            # Pos delta is in E
            # inverse defines the orientation of W in E
            inverse = Quaternion(t_hand_orientation).unit().inv().vec
            transformed_pos_delta = transform_position_vector_from_A_to_B_3D(
                    pos_delta,
                    np.zeros(3),
                    inverse,
                    trajectory_data=self._parse_trajectory_data)
            
        # Ensure that the array has the same shape as the input
        if transformed_pos_delta.shape != pos_delta.shape:
            transformed_pos_delta = transformed_pos_delta.reshape(
                pos_delta.shape)
        
        if not self._ee_orientation_is_fixed:
            # Add the delta angle to the action
            # If this were a full orientation, it would have to be transformed
            # into the end-effector frame, but because it is just an angle no
            # transformation is needed
            angle_delta = parsed_action["delta_angle"]
            adjusted_action = np.hstack((transformed_pos_delta, angle_delta, 
                                         grab_effort))
        else:
            adjusted_action = np.hstack((transformed_pos_delta, grab_effort))

        return adjusted_action