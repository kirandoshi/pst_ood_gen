import numpy as np
import numpy.typing as npt
from spatialmath import Quaternion

from ood_gen.configuration import PickPlaceDatasetConfig
from ood_gen.tasks.mw_pick_place.data_generator_config import (
    PickPlaceDatasetGeneratorConfiguration)
from ood_gen.tasks.mw_base_task.base_parser import BaseMWParser
from ood_gen.transformations import (assert_fully_parsed,
                                     transform_position_vector_from_A_to_B_3D,
                                     transform_orientation_quaternion_from_A_to_B,)

class SawyerPickPlaceEnvParser(BaseMWParser):

    def __init__(
            self,
            config: (PickPlaceDatasetConfig 
                     | PickPlaceDatasetGeneratorConfiguration),
            **kwargs) -> None:
        super().__init__(config, **kwargs)

        # Hard code the orientation of the hand
        # It is hardcoded because it is fixed in the environment anyway and 
        # its better not to change the environment obs to get it in a general
        # way.
        # The hardcoded value is defined in metaworld/envs/mujoco/sawyer_xyz/
        # sawyer_xyz_env.py > SawyerXYZEnv > set_xyz_action at line 314, 
        # self.data.mocap_quat = np.array([1, 0, 1, 0])
        self.hand_orientation = np.array([1, 0, 1, 0])

        return None
    
    @staticmethod
    @assert_fully_parsed
    def _parse_obs(
            obs: npt.NDArray[np.float64]) -> dict[str, npt.NDArray[np.float64]]:
        """
        Parses the observation into a dictionary with named keys.

        The obs must have the following dimensions:
        (x, y, n), where n is the dimension of the observation space and x and y
        are optional batch and time dimensions. These dimensions can have size 1.

        Ensures single source of truth for parsing observations.
        """
        named_obs_dict = {
            "hand_pos": obs[:, :, :3],
            "gripper_distance_apart": obs[:, :, 3:4],
            "puck_pos": obs[:, :, 4:7],
            "puck_rot": obs[:, :, 7:11],
            "goal_pos": obs[:, :, -3:],
            "unused_info_curr_obs": obs[:, :, 11:18],
            "_prev_obs": obs[:, :, 18:36],
        }
        return named_obs_dict
     
    def _adjust_base_case(
            self,
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Adjusts the obs based on the base case configuration.
        """
        parsed_obs = self._batched_parsed_obs(obs, self._parse_obs)
        hand_pos = parsed_obs["hand_pos"]
        gripper_distance_apart = parsed_obs["gripper_distance_apart"]
        obj_pos = parsed_obs["puck_pos"]
        obj_rot = parsed_obs["puck_rot"]
        goal_pos = parsed_obs["goal_pos"]

        if self.config.ee_pose_used:
            adjusted_obs = np.hstack(
                (hand_pos, gripper_distance_apart, obj_pos, obj_rot, goal_pos))
        else:
            adjusted_obs = np.hstack(
                (gripper_distance_apart, obj_pos, obj_rot, goal_pos))
            
        return adjusted_obs
    
    def _adjust_ee_centric_frame(
            self,
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Adjusts the obs based on the ee centric frame configuration.
        """
        parsed_obs = self._batched_parsed_obs(obs, self._parse_obs)

        E_parsed_obs = self._transform_parsed_obs_WE(parsed_obs,
                                                       **kwargs)

        gripper_distance_apart = E_parsed_obs["gripper_distance_apart"]
        E_obj_rot = E_parsed_obs["puck_rot"]
        E_obj_pos = E_parsed_obs["puck_pos"]
        E_goal_pos = E_parsed_obs["goal_pos"]

        if self.config.ee_pose_used:
            E_hand_pos = E_parsed_obs["hand_pos"]
            adjusted_obs = np.hstack(
                (E_hand_pos, gripper_distance_apart, E_obj_pos, E_obj_rot, 
                 E_goal_pos))
        else:
            adjusted_obs = np.hstack(
                (gripper_distance_apart, E_obj_pos, E_obj_rot, 
                E_goal_pos))
        
        return adjusted_obs
    
    def _adjust_clipped_static_point_vector(
            self,
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Adjusts the obs based on the clipped static point vector configuration.
        """
        parsed_obs = self._batched_parsed_obs(obs, self._parse_obs)
        
        E_parsed_obs = self._transform_parsed_obs_WE(parsed_obs,
                                                     **kwargs)
        E_obj_rot = E_parsed_obs["puck_rot"]
        E_obj_pos = E_parsed_obs["puck_pos"]
        E_goal_pos = E_parsed_obs["goal_pos"]
        gripper_distance_apart = E_parsed_obs["gripper_distance_apart"]

        clipped_region = self.config.clipped_region

        # Clip the object and goal position if their norm is greater than the
        # clipped region

        # TODO: Use the generalised clipping function from transformations.py 
        # - clip_data_2D

        # Object position
        E_obj_pos_clipped = self._clip_data(E_obj_pos, clipped_region,
                                            self.hand_orientation)
        # Goal position
        E_goal_pos_clipped = self._clip_data(E_goal_pos, clipped_region,
                                             self.hand_orientation)

        # TODO: TBD If the ee pos traj needs to be clipped
        if self.config.ee_pose_used:
            E_hand_pos = E_parsed_obs["hand_pos"]
            adjusted_obs = np.hstack(
                (E_hand_pos, gripper_distance_apart, E_obj_pos_clipped, 
                 E_obj_rot, E_goal_pos_clipped))
        else:
            adjusted_obs = np.hstack(
                (gripper_distance_apart, E_obj_pos_clipped, E_obj_rot, 
                E_goal_pos_clipped))
        
        return adjusted_obs
    
    def _transform_parsed_obs_WE(
            self,
            parsed_obs: dict[str, npt.NDArray[np.float64]],
            **kwargs,
        ) -> dict[str, npt.NDArray[np.float64]]:
        """
        Transforms the values in the parsed obs which are in the world frame
        into the end effector frame.

        Parameters
        ----------
        parsed_obs : dict[str, npt.NDArray[np.float64]]
            The parsed obs with the values in the world frame.
        """
        hand_pos = parsed_obs["hand_pos"]
        gripper_distance_apart = parsed_obs["gripper_distance_apart"]
        W_obj_pos = parsed_obs["puck_pos"]
        W_obj_rot = parsed_obs["puck_rot"]
        W_goal_pos = parsed_obs["goal_pos"]
        hand_orientation = self.hand_orientation

        # Check if the parser is parsing trajectory data
        if self._parse_trajectory_data:
            assert 'anchor_idx' in kwargs, (
                "Anchor index is required when parsing trajectory data.")
            anchor_idx = kwargs['anchor_idx']
            # Use the anchor index to determine the relevant hand position
            # for the transformation
            t_hand_pos = hand_pos[anchor_idx]
            # Hand orientation is always fixed
            t_hand_orientation = hand_orientation
        else:
            t_hand_pos = hand_pos
            t_hand_orientation = hand_orientation

        # Transform the object position to the end effector centric frame
        E_obj_pos = transform_position_vector_from_A_to_B_3D(
            W_obj_pos, t_hand_pos, t_hand_orientation, 
            self._parse_trajectory_data)

        # Transform the object rotation to the end effector centric frame
        E_obj_rot = transform_orientation_quaternion_from_A_to_B(
            W_obj_rot, t_hand_orientation, self._parse_trajectory_data)
        
        # Transform the end-effector position to the end effector centric
        # frame 
        # In case of trajectory data the anchor index is used to determine the
        # relevant hand position for the transformation
        # Else this should return a zero vector
        E_hand_pos = transform_position_vector_from_A_to_B_3D(
            hand_pos, t_hand_pos, t_hand_orientation,
            self._parse_trajectory_data)
        
        # Transform the goal position to the end effector centric frame
        E_goal_pos = transform_position_vector_from_A_to_B_3D(
            W_goal_pos, t_hand_pos, t_hand_orientation, 
            self._parse_trajectory_data)

        # Copy the parsed obs and update the values
        transformed_obs = parsed_obs.copy()
        transformed_obs["puck_pos"] = E_obj_pos
        transformed_obs["puck_rot"] = E_obj_rot
        transformed_obs["goal_pos"] = E_goal_pos
        transformed_obs["hand_pos"] = E_hand_pos

        return transformed_obs

    ############################################################################
    # Action transformation functions (env -> policy and policy -> env)
    ############################################################################   
    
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
            environment. More generally, the orientation of the hand would have
            to be passed in as well. Thats why it is included in the function
            signature.
        """
        return self._action_transformation_common_ee_centric_frame(
            action,
            obs,
            True)
    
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
            environment. More generally, the orientation of the hand would have
            to be passed in as well. Thats why it is included in the function
            signature.
        """
        return self._action_transformation_common_ee_centric_frame(
            action,
            obs,
            False)
    
    def _action_transformation_common_ee_centric_frame(
            self,
            action: npt.NDArray[np.float64],
            obs: npt.NDArray[np.float64],
            invert: bool) -> npt.NDArray[np.float64]:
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
        
        pos_delta = parsed_action["delta_pos"]
        grab_effort = parsed_action["grab_effort"]

        batched = False
        batch_size = 1
        if len(pos_delta.shape) == 2:
            batched = True
            batch_size = pos_delta.shape[0]

        # Action is a general vector, not a position vector
        # Therefore its basis has to be changed but it doesn't have to be 
        # translated
        # Env action is in the world frame, policy action is in the end
        # effector frame
        # Therefore the action has to be rotated from the world frame to the
        # end effector frame
        rotation_WE_single = Quaternion(self.hand_orientation).unit().SO3()

        if batched:
            rotation_WE = [rotation_WE_single] * batch_size
        else:
            rotation_WE = rotation_WE_single

        if invert:
            if batched:
                transformed_pos_delta = []
                for i in range(batch_size):
                    transformed_pos_delta.append(rotation_WE[i].inv() * 
                                                 pos_delta[i])
            else:
                transformed_pos_delta = rotation_WE.inv() * pos_delta
        else:
            if batched:
                transformed_pos_delta = []
                for i in range(batch_size):
                    transformed_pos_delta.append(rotation_WE[i] * pos_delta[i])
            else:
                transformed_pos_delta = rotation_WE * pos_delta
        
        # Convert the lists into numpy arrays
        # And squeeze to remove unnecessary singleton dimensions part of the 
        # vector representation
        transformed_pos_delta = np.array(transformed_pos_delta).squeeze()

        adjusted_action = np.hstack((transformed_pos_delta, grab_effort))

        return adjusted_action