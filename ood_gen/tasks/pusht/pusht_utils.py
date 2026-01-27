from dataclasses import dataclass
from typing import List, Tuple, Optional, Callable
from enum import Enum
import numpy as np
import av
import gym
import math

class ObsToPolicyInputConverter():
    def __init__(self,
                 config: dataclass) -> None:
        self.config = config

        # Harmonises different observation configuration formats
        # (Slightly annoying but need for backwards compatibility)
        assert config.object_pose_used == (config.include_object_pos_in_obs 
                                           and config.include_object_ori_in_obs)

        # Keypoint information for the environment
        self.env_n_keypoints = 9
        self.env_keypoint_dims = 2 * self.env_n_keypoints

        # Converter from environment observation to policy input
        self.env_obs_to_policy_input = self._setup_converter()

        # Abstractions to deal with different observation formats
        (self.get_agent_pos_from_policy_obs,
         self.set_agent_position_in_policy_obs,
         self.get_keypoints_from_policy_obs,
         self.set_keypoints_in_policy_obs,
         self.get_goal_vector_from_policy_obs,
         self.set_goal_vector_in_policy_obs) = self._setup_obs_entries_getters_setters()

        return None
        
    ##############################################
    # Obs Env to Policy Input Converter functions
    ##############################################

    def _setup_converter(self) -> Callable:
        """
        Setup the converter.
        """
        if (self.config.include_object_pos_in_obs 
                and self.config.include_object_ori_in_obs):
            return self._converter_with_obj_pose
        elif self.config.include_object_pos_in_obs:
            return self._converter_with_obj_pos
        elif self.config.include_object_ori_in_obs:
            return self._converter_with_obj_ori
        else:
            return self._base_converter
    
    def _base_converter(
            self, 
            obs: np.ndarray,
            info: np.ndarray = None) -> np.ndarray:
        """
        Basic conversion of obs to policy input.
        """
        # Ignore the mask
        if len(obs.shape) == 1:
            obs_len = obs.shape[0]
            obs = obs[:obs_len//2]
        if self.config.no_keypoint:
            # Remove the keypoint information
            obs = obs[self.env_keypoint_dims:]
        return obs
    
    def _converter_with_obj_pos(
            self,
            obs: np.ndarray,
            info: np.ndarray) -> np.ndarray:
        pos = info['block_pose'][:2]
        # Run base to ignore mask
        obs = self._base_converter(obs)
        return np.concatenate((obs, pos))
    
    def _converter_with_obj_ori(
            self,
            obs: np.ndarray,
            info: np.ndarray) -> np.ndarray:
        ori = info['block_pose'][2]
        # Run base to ignore mask
        obs = self._base_converter(obs)
        return np.concatenate((obs, [ori]))
    
    def _converter_with_obj_pose(
            self,
            obs: np.ndarray,
            info: np.ndarray) -> np.ndarray:
        pose = info['block_pose']
        # Run base to ignore mask
        obs = self._base_converter(obs)
        return np.concatenate((obs, pose))
    
    ##############################################
    # Agent Position Getter and Setter functions
    ##############################################

    def _setup_obs_entries_getters_setters(self) -> Tuple[Callable, Callable]:
        """
        Setup the agent position getter.
        """
        
        if self.config.no_keypoint:
            self.n_keypoints = 0
            self.keypoint_dims = 0
            self.agent_pos = 0
        else:
            self.n_keypoints = 9
            self.keypoint_dims = 2 * self.n_keypoints
            self.agent_pos = self.keypoint_dims
        self.agent_pos_dim = 2

        # Goal vector is optional
        if self.config.normalised_static_point_vector:
            self.goal_vector = self.agent_pos + self.agent_pos_dim
            self.goal_vector_dim = 2
        else:
            self.goal_vector = self.agent_pos + self.agent_pos_dim
            self.goal_vector_dim = 0

        # Agent position is the same for all the cases!!
        return (self._base_agent_pos_getter, self._base_agent_pos_setter,
                self._base_keypoints_getter, self._base_keypoints_setter,
                self._base_goal_vector_getter, self._base_goal_vector_setter)
    
    def _base_agent_pos_getter(self, obs) -> np.ndarray:
        """
        Basic agent position getter. 
        
        Can get the agent position from the observation format as defined by the 
        dataset. Works for both individual and batched observations.
        """
        # Agent position defined in the setup
        first = self.agent_pos
        last = first + self.agent_pos_dim

        # Check if batched or individual
        if len(obs.shape) == 1:
            return obs[first:last]
        else:
            return obs[:, first:last]
    
    def _base_agent_pos_setter(self, obs, agent_pos) -> np.ndarray:
        """
        Basic agent position setter.

        Can set the agent position in the observation format as defined by the 
        dataset. Works only for individual observations.
        """
        # Agent position defined in the setup
        first = self.agent_pos
        last = first + self.agent_pos_dim
        obs[first:last] = agent_pos
        return obs
    
    def _base_goal_vector_setter(self, obs, goal_vector) -> np.ndarray:
        """
        Basic goal vector setter.


        Can set the goal vector in the observation format as defined by the
        dataset. Works only for individual observations.
        """
        # Goal vector defined in the setup
        first = self.goal_vector
        last = first + self.goal_vector_dim
        obs_max_idx = obs.shape[0]
        if first == obs_max_idx:
            obs = np.concatenate((obs, goal_vector))
        elif first < obs_max_idx:
            obs[first:last] = goal_vector
        return obs
    
    def _base_goal_vector_getter(self, obs) -> np.ndarray:
        """
        Basic goal vector getter.

        Can get the goal vector from the observation format as defined by the
        dataset. Works for both individual and batched observations.
        """
        # Goal vector defined in the setup
        first = self.goal_vector
        last = first + self.goal_vector_dim

        # Goal vector is optional
        if first == last:
            return None

        # Check if batched or individual
        if len(obs.shape) == 1:
            return obs[first:last]
        else:
            return obs[:, first:last]
    
    def _base_keypoints_getter(self, obs) -> np.ndarray:
        """
        Basic keypoints getter.

        Can get the keypoints from the observation format as defined by the
        dataset. Works for both individual and batched observations.
        """
        # Keypoints defined in the setup
        first = 0
        last = self.keypoint_dims

        # Check if batched or individual

        if len(obs.shape) == 1:
            # Individual
            if first == last:
                return np.array([])
            return obs[first:last]
        else:
            # Batched
            if first == last:
                return None
            return obs[:, first:last]
    
    def _base_keypoints_setter(self, obs, keypoints) -> np.ndarray:
        """
        Basic keypoints setter.

        Can set the keypoints in the observation format as defined by the
        dataset. Works only for individual observations.
        """
        # Keypoints defined in the setup
        first = 0
        last = self.keypoint_dims
        obs[first:last] = keypoints
        return obs

class StateIdx(Enum):
    """
    Enum for the indices of the state.
    """
    # Agent position
    AGENT_POS_X = 0
    AGENT_POS_Y = 1
    # Block position
    BLOCK_POS_X = 2
    BLOCK_POS_Y = 3
    # Block angle
    BLOCK_ANGLE = 4

class VideoRecorder:
    def __init__(self,
        fps,
        codec,
        input_pix_fmt,
        # options for codec
        **kwargs
    ):
        """
        input_pix_fmt: rgb24, bgr24 see https://github.com/PyAV-Org/PyAV/blob/bc4eedd5fc474e0f25b22102b2771fe5a42bb1c7/av/video/frame.pyx#L352
        """

        self.fps = fps
        self.codec = codec
        self.input_pix_fmt = input_pix_fmt
        self.kwargs = kwargs
        # runtime set
        self._reset_state()
    
    def _reset_state(self):
        self.container = None
        self.stream = None
        self.shape = None
        self.dtype = None
        self.start_time = None
        self.next_global_idx = 0
    
    @classmethod
    def create_h264(cls,
            fps,
            codec='h264',
            input_pix_fmt='rgb24',
            output_pix_fmt='yuv420p',
            crf=18,
            profile='high',
            **kwargs
        ):
        obj = cls(
            fps=fps,
            codec=codec,
            input_pix_fmt=input_pix_fmt,
            pix_fmt=output_pix_fmt,
            options={
                'crf': str(crf),
                'profile': profile
            },
            **kwargs
        )
        return obj


    def __del__(self):
        self.stop()

    def is_ready(self):
        return self.stream is not None

    def start(self, file_path, start_time=None):
        if self.is_ready():
            # if still recording, stop first and start anew.
            self.stop()
        
        # Check if file_path already exists, else make
        if not file_path.exists():
            file_path.parent.mkdir(parents=True, exist_ok=True)
            # file_path.mkdir(parents=True, exist_ok=True)

        self.container = av.open(str(file_path), mode='w')
        self.stream = self.container.add_stream(self.codec, rate=self.fps)
        codec_context = self.stream.codec_context
        for k, v in self.kwargs.items():
            setattr(codec_context, k, v)
        self.start_time = start_time
    
    def write_frame(self, img: np.ndarray, frame_time=None):
        if not self.is_ready():
            raise RuntimeError('Must run start() before writing!')
        
        n_repeats = 1
        if self.start_time is not None:
            local_idxs, global_idxs, self.next_global_idx \
                = get_accumulate_timestamp_idxs(
                # only one timestamp
                timestamps=[frame_time],
                start_time=self.start_time,
                dt=1/self.fps,
                next_global_idx=self.next_global_idx
            )
            # number of appearance means repeats
            n_repeats = len(local_idxs)
        
        if self.shape is None:
            self.shape = img.shape
            self.dtype = img.dtype
            h,w,c = img.shape
            self.stream.width = w
            self.stream.height = h
        assert img.shape == self.shape
        assert img.dtype == self.dtype

        frame = av.VideoFrame.from_ndarray(
            img, format=self.input_pix_fmt)
        for i in range(n_repeats):
            for packet in self.stream.encode(frame):
                self.container.mux(packet)

    def stop(self):
        if not self.is_ready():
            return

        # Flush stream
        for packet in self.stream.encode():
            self.container.mux(packet)

        # Close the file
        self.container.close()

        # reset runtime parameters
        self._reset_state()

class VideoRecordingWrapper(gym.Wrapper):
    def __init__(self, 
            env, 
            video_recoder: VideoRecorder,
            mode='rgb_array',
            file_path=None,
            steps_per_render=1,
            **kwargs
        ):
        """
        When file_path is None, don't record.
        """
        super().__init__(env)
        
        self.mode = mode
        self.render_kwargs = kwargs
        self.steps_per_render = steps_per_render
        self.file_path = file_path
        self.video_recoder = video_recoder

        self.step_count = 0

    def reset(self, 
              video_file_path = None,
              **kwargs):
        obs = super().reset(**kwargs)
        self.frames = list()
        self.step_count = 1
        self.video_recoder.stop()
        self.file_path = video_file_path
        return obs
    
    def step(self, action):
        result = super().step(action)
        self.step_count += 1
        if self.file_path is not None \
            and ((self.step_count % self.steps_per_render) == 0):
            if not self.video_recoder.is_ready():
                self.video_recoder.start(self.file_path)

            frame = self.env.render(
                mode=self.mode, **self.render_kwargs)
            assert frame.dtype == np.uint8
            self.video_recoder.write_frame(frame)
        return result
    
    def render(self, mode='rgb_array', **kwargs):
        if self.video_recoder.is_ready():
            self.video_recoder.stop()
        return self.file_path

def get_accumulate_timestamp_idxs(
    timestamps: List[float],  
    start_time: float, 
    dt: float, 
    eps:float=1e-5,
    next_global_idx: Optional[int]=0,
    allow_negative=False
    ) -> Tuple[List[int], List[int], int]:
    """
    For each dt window, choose the first timestamp in the window.
    Assumes timestamps sorted. One timestamp might be chosen multiple times due to dropped frames.
    next_global_idx should start at 0 normally, and then use the returned next_global_idx. 
    However, when overwiting previous values are desired, set last_global_idx to None.

    Returns:
    local_idxs: which index in the given timestamps array to chose from
    global_idxs: the global index of each chosen timestamp
    next_global_idx: used for next call.
    """
    local_idxs = list()
    global_idxs = list()
    for local_idx, ts in enumerate(timestamps):
        # add eps * dt to timestamps so that when ts == start_time + k * dt 
        # is always recorded as kth element (avoiding floating point errors)
        global_idx = math.floor((ts - start_time) / dt + eps)
        if (not allow_negative) and (global_idx < 0):
            continue
        if next_global_idx is None:
            next_global_idx = global_idx

        n_repeats = max(0, global_idx - next_global_idx + 1)
        for i in range(n_repeats):
            local_idxs.append(local_idx)
            global_idxs.append(next_global_idx + i)
        next_global_idx += n_repeats
    return local_idxs, global_idxs, next_global_idx

def unravel_info_to_array(info: dict) -> np.ndarray:
    """
    Unravel the info dict to an array.
    """
    return_array = []
    for _, value in info.items():
        if not type(value) == np.ndarray:
            value = np.array([value])
        return_array.append(value)
    return np.concatenate(return_array)
