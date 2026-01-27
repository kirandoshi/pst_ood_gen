import numpy as np
import numpy.typing as npt

from ood_gen.parser import BaseParser
from ood_gen.configuration import PushTDatasetConfig
from ood_gen.transformations import (assert_fully_parsed,
                                     transform_position_vector_from_A_to_B_2D,
                                     transform_orientation_scalar_from_A_to_B,
                                     clip_data_2D)

class PushtParser(BaseParser):
    def __init__(
            self, 
            config: PushTDatasetConfig,
            **kwargs) -> None:
        super().__init__(config, **kwargs)

        self._legacy_obs = False
        self._legacy_goal_pos = None
        self._legacy_goal_pos_set = False

        self._hand_orientation = 0.0

        # Check that if end-effector frame is active, then delta action should
        # be active too
        if self.config.ee_centric_frame:
            assert self.config.delta_action, \
                "End-effector centric frame implies delta action."

        return None
    
    def set_legacy_obs(self, legacy_obs: bool) -> None:
        self._legacy_obs = legacy_obs
        return None
    
    def set_legacy_goal_pos(self, goal_pos: npt.NDArray[np.float64]) -> None:
        self._legacy_goal_pos = goal_pos
        self._legacy_goal_pos_set = True
        return None

    @staticmethod
    @assert_fully_parsed
    def _parse_obs(
            obs: npt.NDArray[np.float64]) -> dict[str, npt.NDArray[np.float64]]:
        """
        Parses the observation into a dictionary with named keys.        
        Ensures single source of truth for parsing observations. 

        The obs must have the following dimensions:
        (x, y, n), where n is the dimension of the observation space and x and y
        are optional batch and time dimensions. These dimensions can have size 1.

        Parameters
        ----------
        obs : npt.NDArray[np.float64]
            The observation to be parsed. It conforms to env.observation_space.
        """
        parsed_obs = dict()

        # The obs to be parsed is a concatenation of the obs from then env and
        # the info from the env. 0 to X is the env obs and X+1 to X+Y is the
        # info from the env.
        # Obs values
        # There are 9 kps with 2 values each, therefore 18 values
        parsed_obs['keypoint'] = obs[:, :, :18]
        # The next 2 values are the hand position 
        parsed_obs['unused_hand_pos'] = obs[:, :, 18:20]
        # The next 18 values are the keypoint mask values
        parsed_obs['keypoint_mask'] = obs[:, :, 20:38]
        # The next 2 values are the hand position mask values
        parsed_obs['unused_hand_pos_mask'] = obs[:, :, 38:40]
        # Info values
        # The start index of the info from the env
        isd = 40
        parsed_obs['hand_pos'] = obs[:, :, isd:isd+2]
        parsed_obs['hand_vel'] = obs[:, :, isd+2:isd+4]
        parsed_obs['obj_pos'] = obs[:, :, isd+4:isd+6]
        parsed_obs['obj_rot'] = obs[:, :, isd+6:isd+7]
        parsed_obs['goal_pos'] = obs[:, :, isd+7:isd+9]
        parsed_obs['goal_rot'] = obs[:, :, isd+9:isd+10]
        parsed_obs['n_contacts'] = obs[:, :, isd+10:isd+11]

        return parsed_obs
    
    @staticmethod
    # Special function to transform legacy data
    def _inverse_parse_obs(
        parsed_obs: dict[str, npt.NDArray[np.float64]]
    ) -> npt.NDArray[np.float64]:
        """
        Inverse parses the observation from a dictionary with named keys to a
        single array.

        Only works for both batched and single parsed observations.
        """
        all_keys_to_shape = {
            'keypoint': 18, 'unused_hand_pos': 2, 'keypoint_mask': 18,
            'unused_hand_pos_mask': 2, 'hand_pos': 2, 'hand_vel': 2,
            'obj_pos': 2, 'obj_rot': 1, 'goal_pos': 2, 'goal_rot': 1,
            'n_contacts': 1
        }
        fill_obs_dict = {}
        obs_dims = None
        obs_other_dims = None
        # Get the data which is present in the parsed obs
        for key in parsed_obs.keys():
            fill_obs_dict[key] = parsed_obs[key]

            if obs_dims is None:
                obs_dims = len(parsed_obs[key].shape)
            else:
                assert obs_dims == len(parsed_obs[key].shape), (
                    "All parsed obs should have the same dimensionality.")
            
            if obs_other_dims is None:
                obs_other_dims = parsed_obs[key].shape[:-1]
            else:
                assert obs_other_dims == parsed_obs[key].shape[:-1], (
                    "All parsed obs should have the same shape except the last "
                    "dimension.")        
        
        # Fill the missing data with NaNs
        for key in all_keys_to_shape.keys():
            if key not in fill_obs_dict.keys():
                # fill_obs_dict[key] = np.ones(all_keys_to_shape[key]) * np.nan
                curr_shape = obs_other_dims + (all_keys_to_shape[key],)
                fill_obs_dict[key] = np.ones(curr_shape) * np.nan
        
        out_obs = np.hstack(
            (fill_obs_dict['keypoint'], fill_obs_dict['unused_hand_pos'],
             fill_obs_dict['keypoint_mask'], fill_obs_dict['unused_hand_pos_mask'],
             fill_obs_dict['hand_pos'], fill_obs_dict['hand_vel'],
             fill_obs_dict['obj_pos'], fill_obs_dict['obj_rot'],
             fill_obs_dict['goal_pos'], fill_obs_dict['goal_rot'],
             fill_obs_dict['n_contacts'])
        )
        
        return out_obs
    
    def _parse_obs_legacy(
            self,
            obs: dict[str, npt.NDArray[np.float32]]
        ) -> dict[str, npt.NDArray[np.float32]]:
        """
        Parses the observation into a dictionary with named keys.

        Only works for a batched observation.

        Ensures single source of truth for parsing observations for legacy 
        recorded datasets. New datasets should use the _parse_obs method, but I 
        have kept this method for backward compatibility. Mainly because 
        recording the dataset again is time consuming.
        """
        parsed_obs = dict()
        assert len(obs['state'].shape) == 2, "State shape is not 2D."
        parsed_obs["hand_pos"] = obs['state'][:, :2]
        parsed_obs["obj_pos"] = obs['state'][:, 2:4]
        # Object rotation is 1D, so we need to reshape it to 2D
        parsed_obs["obj_rot"] = obs['state'][:, 4][:, np.newaxis]

        assert len(obs['keypoint'].shape) == 3, "Keypoint shape is not Bx2."
        parsed_obs["keypoint"] = np.reshape(obs['keypoint'], 
                                            (obs['keypoint'].shape[0], -1))

        # Goal position was not recorded in the dataset, so we set it manually
        assert self._legacy_goal_pos_set, "Goal position not set."
        goal_pos = np.tile(self._legacy_goal_pos, (obs['state'].shape[0], 1))
        parsed_obs["goal_pos"] = goal_pos

        return parsed_obs
    
    def get_parsed_obs(
            self,
            batched_obs: npt.NDArray[np.float64]
        ) -> dict[str, npt.NDArray[np.float64]]:
        """
        Returns the parsed obs and can handle batched obs as well as single obs.
        """
        return self._batched_parsed_obs_handle_legacy(batched_obs)
    
    def get_inverse_parsed_obs(
            self,
            parsed_obs: dict[str, npt.NDArray[np.float64]]
        ) -> npt.NDArray[np.float64]:
        """
        Inverse parses the observation from a dictionary with named keys to a
        single array.
        """
        return self._inverse_parse_obs(parsed_obs)
    
    def _batched_parsed_obs_handle_legacy(
            self,
            batched_obs: npt.NDArray[np.float64]
        ) -> dict[str, npt.NDArray[np.float64]]:
        """
        Returns the parsed obs and can handle batched obs as well as single obs.
        """
        if self._legacy_obs:
            return self._parse_obs_legacy(batched_obs)
        else:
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
        parsed_act = dict()

        # The action is just the next hand position
        parsed_act['next_hand_pos'] = action

        return parsed_act
    
    def _adjust_base_case(
            self,
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        parsed_obs = self._batched_parsed_obs_handle_legacy(obs)
        hand_pos = parsed_obs["hand_pos"]
        keypoint = parsed_obs["keypoint"]
        obj_pos = parsed_obs["obj_pos"]
        obj_rot = parsed_obs["obj_rot"]
        goal_pos = parsed_obs["goal_pos"]

        if len(keypoint.shape) == 3:
            keypoint = keypoint.reshape(keypoint.shape[0], -1)

        if self.config.ee_pose_used:
            adjusted_obs = np.hstack(
                (hand_pos, obj_pos, obj_rot, goal_pos))
        else:
            adjusted_obs = np.hstack(
                (obj_pos, obj_rot, goal_pos))
        
        return adjusted_obs
    
    def _adjust_ee_centric_frame(
            self,
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        parsed_obs = self._batched_parsed_obs_handle_legacy(obs)
        
        # Get parsed obs in the end effector centric frame
        E_parsed_obs = self._transform_parsed_obs_WE(parsed_obs,
                                                     **kwargs)

        obj_pos = E_parsed_obs["obj_pos"]
        obj_rot = E_parsed_obs["obj_rot"]
        goal_pos = E_parsed_obs["goal_pos"]

        if self.config.ee_pose_used:
            hand_pos = E_parsed_obs["hand_pos"]
            adjusted_obs = np.hstack(
                (hand_pos, obj_pos, obj_rot, goal_pos))
        else:
            adjusted_obs = np.hstack(
                (obj_pos, obj_rot, goal_pos))
        
        return adjusted_obs
    
    def _adjust_clipped_static_point_vector(
            self,
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        parsed_obs = self._batched_parsed_obs_handle_legacy(obs)

        # Get parsed obs in the end effector centric frame
        E_parsed_obs = self._transform_parsed_obs_WE(parsed_obs, **kwargs)

        obj_pos = E_parsed_obs["obj_pos"]
        obj_rot = E_parsed_obs["obj_rot"]
        goal_pos = E_parsed_obs["goal_pos"]

        # Clip the object position if its norm is greater than the clipped region
        clipped_obj_pos = clip_data_2D(obj_pos, self.config.clipped_region)

        # Clip the goal position if its norm is greater than the clipped region
        clipped_goal_pos = clip_data_2D(goal_pos, self.config.clipped_region)

        # TBD If the ee pos traj needs to be clipped
        if self.config.ee_pose_used:
            hand_pos = E_parsed_obs["hand_pos"]
            adjusted_obs = np.hstack(
                (hand_pos, clipped_obj_pos, obj_rot, 
                 clipped_goal_pos))
        else:
            adjusted_obs = np.hstack(
                (clipped_obj_pos, obj_rot, 
                 clipped_goal_pos))
        
        return adjusted_obs
    
    def _transform_parsed_obs_WE(
            self,
            parsed_obs: dict[str, npt.NDArray[np.float64]],
            **kwargs,
        ) -> dict[str, npt.NDArray[np.float64]]:
        # Get the hand position
        hand_pos = parsed_obs["hand_pos"]
        hand_orientation = self._hand_orientation

        # Get the object position
        W_obj_pos = parsed_obs["obj_pos"]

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
        E_obj_pos = transform_position_vector_from_A_to_B_2D(
            W_obj_pos, t_hand_pos, t_hand_orientation, 
            self._parse_trajectory_data)

        # Get the object rotation
        W_obj_rot = parsed_obs["obj_rot"]

        # Transform the object rotation to the end effector centric frame
        E_obj_rot = transform_orientation_scalar_from_A_to_B(
            W_obj_rot, t_hand_orientation, self._parse_trajectory_data)
        
        # Get the goal position
        W_goal_pos = parsed_obs["goal_pos"]

        # Transform the goal position to the end effector centric frame
        E_goal_pos = transform_position_vector_from_A_to_B_2D(
            W_goal_pos, t_hand_pos, t_hand_orientation, 
            self._parse_trajectory_data)
        
        # Transform the end-effector position to the end effector centric
        # frame 
        # In case of trajectory data the anchor index is used to determine the
        # relevant hand position for the transformation
        # Else this should return a zero vector
        E_hand_pos = transform_position_vector_from_A_to_B_2D(
            hand_pos, t_hand_pos, t_hand_orientation,
            self._parse_trajectory_data)
        
        # Copy the parsed obs and update the values
        transformed_obs = parsed_obs.copy()
        transformed_obs["obj_pos"] = E_obj_pos
        transformed_obs["obj_rot"] = E_obj_rot
        transformed_obs["goal_pos"] = E_goal_pos
        transformed_obs["hand_pos"] = E_hand_pos

        return transformed_obs
    
    def _action_transformation_env_policy_base_case(
            self,
            action: npt.NDArray[np.float64],
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Adjusts the action based on the base case configuration.
        """
        parsed_obs = self._batched_parsed_obs_handle_legacy(obs)

        # Make action delta action
        if self.config.delta_action:
            # Action is a position vector in world frame
            W_next_ee_pos = action
            W_current_ee_pos = parsed_obs["hand_pos"]

            # Check if the parser is parsing trajectory data
            if self._parse_trajectory_data:
                assert 'anchor_idx' in kwargs, (
                "Anchor index is required when parsing trajectory data.")
                anchor_idx = kwargs['anchor_idx']
                # Use the anchor index to determine the relevant hand position
                # for the transformation
                t_W_current_ee_pos = W_current_ee_pos[anchor_idx]
            else:
                t_W_current_ee_pos = W_current_ee_pos

            # Delta action is the transformation in position without a rotation,
            # therefore the rotation angle is 0.0
            return_action = transform_position_vector_from_A_to_B_2D(
            W_next_ee_pos, t_W_current_ee_pos, 0.0, self._parse_trajectory_data)
        else:
            return_action = action

        return return_action
    
    def _action_transformation_policy_env_base_case(
            self,
            action: npt.NDArray[np.float64],
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Adjusts the action based on the base case configuration.
        """
        parsed_obs = self._batched_parsed_obs_handle_legacy(obs)

        # Make action delta action
        if self.config.delta_action:
            # Action is a position vector in the end effector centric frame
            E_next_ee_pos = action
            W_current_W_E = parsed_obs["hand_pos"]

            # Check if the parser is parsing trajectory data
            if self._parse_trajectory_data:
                assert 'anchor_idx' in kwargs, (
                "Anchor index is required when parsing trajectory data.")
                anchor_idx = kwargs['anchor_idx']
                # Use the anchor index to determine the relevant hand position
                # for the transformation
                t_W_current_W_E = W_current_W_E[anchor_idx]
            else:
                t_W_current_W_E = W_current_W_E

            # Compute the position of the world frame origin in the end
            # effector centric frame
            # -self._hand_orientation is self._hand_orientation.inv() in the 
            # 2D case
            # # The vector to be transformed is not a trajectory - so set to 
            # # false no matter what the value of self._parse_trajectory_data is
            E_current_E_W = transform_position_vector_from_A_to_B_2D(
                np.zeros(2), t_W_current_W_E, -self._hand_orientation,
                False)
            
            # E_current_E_W should be a 1D vector
            assert (len(E_current_E_W.shape) == 1
                    or (len(E_current_E_W.shape) == 2 
                        and E_current_E_W.shape[0] == 1)), (
                "E_current_E_W should be a 1D vector.")
            
            # Delta action is the transformation in position without a rotation,
            # therefore the rotation angle is 0.0
            W_next_ee_pos = transform_position_vector_from_A_to_B_2D(
                E_next_ee_pos, E_current_E_W, 0.0, self._parse_trajectory_data)             
            return_action = W_next_ee_pos
        else:
            return_action = action

        return return_action
    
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
        # Transform the to end-effector centric frame
        parsed_obs = self._batched_parsed_obs_handle_legacy(obs)

        # Action is a position vector in world frame
        W_next_ee_pos = action
        W_current_ee_pos = parsed_obs["hand_pos"]

        # Check if the parser is parsing trajectory data
        if self._parse_trajectory_data:
            assert 'anchor_idx' in kwargs, (
                "Anchor index is required when parsing trajectory data.")
            anchor_idx = kwargs['anchor_idx']
            # Use the anchor index to determine the relevant hand position
            # for the transformation
            t_W_current_ee_pos = W_current_ee_pos[anchor_idx]
        else:
            t_W_current_ee_pos = W_current_ee_pos

        # In end effector centric frame it is already a delta action
        E_next_ee_pos = transform_position_vector_from_A_to_B_2D(
            W_next_ee_pos, t_W_current_ee_pos, self._hand_orientation,
            self._parse_trajectory_data)
        
        return E_next_ee_pos

    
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
        parsed_obs = self._batched_parsed_obs_handle_legacy(obs)

        # Action is a position vector in the end effector centric frame
        E_next_ee_pos = action
        W_current_W_E = parsed_obs["hand_pos"]

        # Check if the parser is parsing trajectory data
        if self._parse_trajectory_data:
            assert 'anchor_idx' in kwargs, (
                "Anchor index is required when parsing trajectory data.")
            anchor_idx = kwargs['anchor_idx']
            # Use the anchor index to determine the relevant hand position
            # for the transformation
            t_W_current_W_E = W_current_W_E[anchor_idx]
        else:
            t_W_current_W_E = W_current_W_E

        # -self._hand_orientation is self._hand_orientation.inv() in the 
        # 2D case
        # The vector to be transformed is not a trajectory - so set to
        # false no matter what the value of self._parse_trajectory_data is
        E_current_E_W = transform_position_vector_from_A_to_B_2D(
            np.zeros(2), t_W_current_W_E, -self._hand_orientation,
            False)
        
        # E_current_E_W should be a 1D vector
        assert (len(E_current_E_W.shape) == 1
                or (len(E_current_E_W.shape) == 2 
                    and E_current_E_W.shape[0] == 1)), (
            "E_current_E_W should be a 1D vector.")
        
        W_next_ee_pos = transform_position_vector_from_A_to_B_2D(
            E_next_ee_pos, E_current_E_W, -self._hand_orientation,
            self._parse_trajectory_data)
        
        return W_next_ee_pos