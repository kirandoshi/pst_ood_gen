from typing import Dict, Tuple, Optional, Callable
from dataclasses import dataclass

import numpy as np
from gym import spaces
import pygame

from ood_gen.tasks.pusht.pusht_env import PushTEnv
from ood_gen.tasks.pusht.pymunk_keypoint_manager import PymunkKeypointManager
from ood_gen.tasks.pusht_common.video_recording_wrapper import (
    unravel_info_to_array)

class PushTKeypointsEnv(PushTEnv):
    def __init__(self,
            legacy=False,
            block_cog=None, 
            damping=None,
            render_size=96,
            keypoint_visible_rate=1.0, 
            agent_keypoints=False,
            draw_keypoints=False,
            reset_to_state=None,
            render_action=True,
            local_keypoint_map: Dict[str, np.ndarray]=None, 
            color_map: Optional[Dict[str, np.ndarray]]=None):
        super().__init__(
            legacy=legacy, 
            block_cog=block_cog,
            damping=damping,
            render_size=render_size,
            reset_to_state=reset_to_state,
            render_action=render_action)
        ws = self.window_size

        if local_keypoint_map is None:
            # create default keypoint definition
            kp_kwargs = self.genenerate_keypoint_manager_params()
            local_keypoint_map = kp_kwargs['local_keypoint_map']
            color_map = kp_kwargs['color_map']

        # create observation spaces
        Dblockkps = np.prod(local_keypoint_map['block'].shape)
        Dagentkps = np.prod(local_keypoint_map['agent'].shape)
        Dagentpos = 2

        Do = Dblockkps
        if agent_keypoints:
            # blockkp + agnet_pos
            Do += Dagentkps
        else:
            # blockkp + agnet_kp
            Do += Dagentpos
        # obs + obs_mask
        Dobs = Do * 2

        low = np.zeros((Dobs,), dtype=np.float64)
        high = np.full_like(low, ws)
        # mask range 0-1
        high[Do:] = 1.

        # (block_kps+agent_kps, xy+confidence)
        self.observation_space = spaces.Box(
            low=low,
            high=high,
            shape=low.shape,
            dtype=np.float64
        )

        self.keypoint_visible_rate = keypoint_visible_rate
        self.agent_keypoints = agent_keypoints
        self.draw_keypoints = draw_keypoints
        self.kp_manager = PymunkKeypointManager(
            local_keypoint_map=local_keypoint_map,
            color_map=color_map)
        self.draw_kp_map = None

    @classmethod
    def genenerate_keypoint_manager_params(cls):
        env = PushTEnv()
        kp_manager = PymunkKeypointManager.create_from_pusht_env(env)
        kp_kwargs = kp_manager.kwargs
        return kp_kwargs

    def _get_obs(self):
        # get keypoints
        obj_map = {
            'block': self.block
        }
        if self.agent_keypoints:
            obj_map['agent'] = self.agent

        kp_map = self.kp_manager.get_keypoints_global(
            pose_map=obj_map, is_obj=True)
        # python dict guerentee order of keys and values
        kps = np.concatenate(list(kp_map.values()), axis=0)

        # select keypoints to drop
        n_kps = kps.shape[0]
        visible_kps = self.np_random.random(size=(n_kps,)) < self.keypoint_visible_rate
        kps_mask = np.repeat(visible_kps[:,None], 2, axis=1)

        # save keypoints for rendering
        vis_kps = kps.copy()
        vis_kps[~visible_kps] = 0
        draw_kp_map = {
            'block': vis_kps[:len(kp_map['block'])]
        }
        if self.agent_keypoints:
            draw_kp_map['agent'] = vis_kps[len(kp_map['block']):]
        self.draw_kp_map = draw_kp_map
        
        # construct obs
        obs = kps.flatten()
        obs_mask = kps_mask.flatten()
        if not self.agent_keypoints:
            # passing agent position when keypoints are not available
            agent_pos = np.array(self.agent.position)
            obs = np.concatenate([
                obs, agent_pos
            ])
            obs_mask = np.concatenate([
                obs_mask, np.ones((2,), dtype=bool)
            ])

        # obs, obs_mask
        obs = np.concatenate([
            obs, obs_mask.astype(obs.dtype)
        ], axis=0)
        ########################################
        # OOD Gen modifictions
        ########################################
        # Add info stuff to obs
        info = self._get_info()
        info_arr = unravel_info_to_array(info)
        obs = np.concatenate([obs, info_arr])
        return obs
    
    
    def _render_frame(self, mode):
        img = super()._render_frame(mode)
        if self.draw_keypoints:
            self.kp_manager.draw_keypoints(
                img, self.draw_kp_map, radius=int(img.shape[0]/96))
        return img
    
class PushTKeypointsConfigGoalEnv(PushTKeypointsEnv):

    def __init__(self,
                 goal_config: dataclass,
                 **kwargs):
        super().__init__(**kwargs)

        self._reward_function = self._set_up_reward_function(goal_config)

        self._render_frame_goal_func = self._set_up_render_frame_goal_function(
            goal_config)

        return None
    
    def _compute_reward(self) -> Tuple[float, bool]:
        """
        Compute the reward and whether the episode is done.
        """
        # Compute reward
        reward, done = self._reward_function()

        return reward, done
    
    def _render_frame_goal(self, canvas, draw_options) -> None:
        self._render_frame_goal_func(canvas, draw_options)

        return None
    
    def _set_up_reward_function(self, 
            goal_config: dataclass) -> Callable[[], Tuple[float, bool]]:
        """
        Set up the reward function.
        """
        if goal_config.point_goal:
            self.goal_radius = goal_config.goal_radius
            reward_function = self._point_goal_reward_function
        else:
            raise ValueError('Goal type not supported.')
    
        return reward_function
    
    def _set_up_render_frame_goal_function(
            self,
            goal_config: dataclass) -> Callable[[str], np.ndarray]:
        """
        Set up the render frame goal function.
        """
        if goal_config.point_goal:
            render_frame_goal_func = self._render_frame_point_goal
        else:
            raise ValueError('Goal type not supported.')

        return render_frame_goal_func

    def _render_frame_point_goal(self, canvas, draw_options) -> None:
        """
        Render the goal on the canvas.
        """
        # Draw goal
        goal_pos = self.goal_pose[:2]
        goal_radius = self.goal_radius
        # Outer circle for visualization
        pygame.draw.circle(canvas, "Red", goal_pos, goal_radius*2)
        # Inner circle which is the goal which is evaluated by the env
        pygame.draw.circle(canvas, self.goal_color, goal_pos, goal_radius)

        return None
    
    def _point_goal_reward_function(self) -> Tuple[float, bool]:
        """
        Reward function for point goal. Computes distance of the T origin to the
        goal position.
        """
        # Compute reward - distance to goal position
        pos = self.block.position
        goal_pos = self.goal_pose[:2]
        dist = np.linalg.norm(pos - goal_pos)

        reward = dist
        
        # Determine if done
        done = False
        if dist < self.goal_radius:
            done = True

        return reward, done

    # def _is_in_goal(self) -> bool:
    #     """
    #     Check if the T origin is at the goal position.
    #     """
    #     # Check if the agent is in the goal
    #     pos = self.block.position 
    #     goal_pos = self.goal_pose[:2]
    #     dist = np.linalg.norm(pos - goal_pos)
    #     return dist < self.goal_radius