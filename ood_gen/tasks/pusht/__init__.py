from gym.envs.registration import register
import ood_gen.tasks.pusht

register(
    id='pusht-keypoints-v0',
    entry_point='tasks.pusht.pusht_keypoints_env:PushTKeypointsEnv',
    max_episode_steps=200,
    reward_threshold=1.0
)