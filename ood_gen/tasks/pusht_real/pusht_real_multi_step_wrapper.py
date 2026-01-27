from collections import deque
from typing import Any
import time

import dm_env
import gym
import numpy as np
import numpy.typing as npt

class MultiStepWrapper(gym.Wrapper):
    def __init__(
            self,
            env: Any, # Env type with step and reset functions
            target_timestep_duration: float,
            n_obs_steps: int = 1,
            n_action_steps: int = 1,
            max_episode_steps: int = None,
            reward_agg_method: str = 'max',
            debug: bool = False
        ) -> None:
        super().__init__(env)

        self._n_obs_steps = n_obs_steps
        self._n_action_steps = n_action_steps
        self._max_episode_steps = max_episode_steps
        self._reward_agg_method = reward_agg_method
        self._target_timestep_duration = target_timestep_duration
        self._actual_timestep_duration_log = []

        self.obs = deque(maxlen=n_obs_steps+1)
        self.reward = list()
        self.done = list()

        if debug:
            self._debug = True
            self.debug_obs = []
        else:
            self._debug = False

    def step(self, action: npt.NDArray[np.float64]) -> dm_env.TimeStep:
        """
        actions: (n_action_steps,) + action_shape
        """
        time_per_step_log = []
        for act in action:
            if len(self.done) > 0 and self.done[-1]:
                # termination
                break
            
            # Rate limiting
            start_time = time.time()

            ts = self.env.step(act)
            self.obs.append(ts.observation['obs_concat'])
            self.reward.append(ts.reward)
            # ts.last returns True if the episode is done, else False
            self.done.append(ts.last())
            if self._debug:
                self.debug_obs.append(ts.observation)

            # Rate limiting
            end_time = time.time()
            delta = end_time - start_time
            if delta < self._target_timestep_duration:
                required_sleep = self._target_timestep_duration - delta
                time.sleep(required_sleep)
            actual_end_time = time.time()
            self._actual_timestep_duration_log.append(actual_end_time - start_time)

        observation = self._get_obs(self._n_obs_steps)
        reward = aggregate(self.reward, self._reward_agg_method)
        done = aggregate(self.done, 'max')
        
        if done:
            step_type = dm_env.StepType.LAST
        else:
            step_type = dm_env.StepType.MID

        return dm_env.TimeStep(
            step_type=step_type,
            reward=reward,
            discount=None,
            observation=observation)

    def reset(self, **kwargs) -> dm_env.TimeStep:
        """Resets the environment using kwargs."""
        ts = super().reset(**kwargs)

        self.obs = deque([ts.observation['obs_concat']],
                         maxlen=self._n_obs_steps+1)
        self.reward = list()
        self.done = list()

        if self._debug:
            self.debug_obs = []

        observation = self._get_obs(self._n_obs_steps)
        return dm_env.TimeStep(
            step_type=dm_env.StepType.FIRST,
            reward=self.env.get_reward(),
            discount=None,
            observation=observation)

    def _get_obs(self, n_obs_steps: int):
        """
        Output (n_steps,) + obs_shape
        """
        assert len(self.obs) > 0
        stacked_obs = stack_last_n_obs(self.obs, n_obs_steps)
        return_obs = {'obs_concat': stacked_obs}
        return return_obs
    
    def get_debug_info(self) -> dict:
        if not self._debug:
            raise RuntimeError('Debug mode not enabled')
        return self.env.get_debug_info()

def aggregate(data, method='max'):
    if method == 'max':
        # equivalent to any
        return np.max(data)
    elif method == 'min':
        # equivalent to all
        return np.min(data)
    elif method == 'mean':
        return np.mean(data)
    elif method == 'sum':
        return np.sum(data)
    elif method == 'last':
        return data[-1]
    else:
        raise NotImplementedError() 

def stack_last_n_obs(all_obs, n_steps):
    assert(len(all_obs) > 0)
    all_obs = list(all_obs)
    result = np.zeros((n_steps,) + all_obs[-1].shape, 
        dtype=all_obs[-1].dtype)
    start_idx = -min(n_steps, len(all_obs))
    result[start_idx:] = np.array(all_obs[start_idx:])
    if n_steps > len(all_obs):
        # pad
        result[:start_idx] = result[start_idx]
    return result