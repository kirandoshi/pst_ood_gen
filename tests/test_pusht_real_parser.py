#!/usr/bin/env python3
"""
Pytest test suite for PushTRealParser transformations.

Tests the correctness of coordinate frame transformations between world frame
and end-effector centric frame for both observations and actions.
"""

import numpy as np
import pytest

from ood_gen.tasks.pusht_real.pusht_real_parser import PushTRealParser
from ood_gen.configuration import PushTRealDatasetConfig


@pytest.fixture
def parser():
    """Create a PushTRealParser instance for testing."""
    config = PushTRealDatasetConfig()
    return PushTRealParser(config=config, debug=True)


@pytest.fixture
def random_obs_action():
    """Generate random observation and action for testing."""
    rng = np.random.default_rng(42)
    
    # Create random observation
    obs_ee_pos = rng.uniform(-0.5, 0.5, size=3)
    obs_ee_quat = rng.standard_normal(4)
    obs_ee_quat = obs_ee_quat / np.linalg.norm(obs_ee_quat)
    obs_arm_qpos = rng.uniform(-1, 1, size=6)
    obs_gripper_state = rng.uniform(0, 1, size=1)
    obs_obj_pos = rng.uniform(-0.5, 0.5, size=3)
    obs_obj_orient = rng.standard_normal(4)
    obs_obj_orient = obs_obj_orient / np.linalg.norm(obs_obj_orient)
    obs_goal_pos = rng.uniform(-0.5, 0.5, size=3)
    obs = np.concatenate([obs_ee_pos, obs_ee_quat,
                          obs_arm_qpos,
                          obs_gripper_state,
                          obs_obj_pos,
                          obs_obj_orient,
                          obs_goal_pos])
    
    # Create random action
    action_pos = rng.uniform(-0.5, 0.5, size=3)
    action_quat = rng.standard_normal(4)
    action_quat = action_quat / np.linalg.norm(action_quat)
    gripper_state = rng.uniform(0, 1, size=1)
    action = np.concatenate([action_pos, action_quat, gripper_state])
    
    return obs, action


@pytest.fixture
def base_components():
    """Create base components for constructing observations and actions."""
    W_base_ee_pos = np.array([0.25, 0.0, 0.3])
    W_base_ee_quat = np.array([1.0, 0.0, 0.0, 0.0])
    W_base_obj_pos = np.array([0.45, 0.0, 0.0])
    W_base_obj_quat = np.array([1.0, 0.0, 0.0, 0.0])
    W_base_goal_pos = np.array([0.45, 0.0, 0.0])
    
    obs_arm_qpos = np.array([0.0]*6)
    obs_gripper_state = np.array([0.0])
    
    W_base_action_pos = np.array([0.25, 0.0, 0.3])
    W_base_action_quat = np.array([1.0, 0.0, 0.0, 0.0])
    W_base_gripper_state = np.array([0.0])
    
    return {
        'ee_pos': W_base_ee_pos,
        'ee_quat': W_base_ee_quat,
        'obj_pos': W_base_obj_pos,
        'obj_quat': W_base_obj_quat,
        'goal_pos': W_base_goal_pos,
        'arm_qpos': obs_arm_qpos,
        'gripper_state': obs_gripper_state,
        'action_pos': W_base_action_pos,
        'action_quat': W_base_action_quat,
        'action_gripper': W_base_gripper_state
    }


class TestActionTransformationInverse:
    """Test that action transformations are proper inverses."""
    
    def test_env_to_policy_to_env(self, parser, random_obs_action):
        """Test env -> policy -> env transformation is identity."""
        obs, action = random_obs_action
        
        policy_action = parser._action_transformation_env_policy_ee_centric_frame(action, obs)
        reconstructed_action = parser._action_transformation_policy_env_ee_centric_frame(policy_action, obs)
        
        assert np.allclose(action, reconstructed_action, atol=1e-6), \
            f"env->policy->env failed: max diff = {np.max(np.abs(action - reconstructed_action))}"
    
    def test_policy_to_env_to_policy(self, parser, random_obs_action):
        """Test policy -> env -> policy transformation is identity."""
        obs, action = random_obs_action
        
        policy_action = parser._action_transformation_env_policy_ee_centric_frame(action, obs)
        env_action = parser._action_transformation_policy_env_ee_centric_frame(policy_action, obs)
        reconstructed_policy_action = parser._action_transformation_env_policy_ee_centric_frame(env_action, obs)
        
        assert np.allclose(policy_action, reconstructed_policy_action, atol=1e-6), \
            f"policy->env->policy failed: max diff = {np.max(np.abs(policy_action - reconstructed_policy_action))}"


class TestBasePoseTransformations:
    """Test transformations with base (identity) poses."""
    
    def test_base_action_to_ee_frame(self, parser, base_components):
        """Test action transformation when action equals EE pose (no movement)."""
        obs = np.concatenate([
            base_components['ee_pos'],
            base_components['ee_quat'],
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])
        
        action = np.concatenate([
            base_components['action_pos'],
            base_components['action_quat'],
            base_components['action_gripper']
        ])
        
        policy_action = parser._action_transformation_env_policy_ee_centric_frame(action, obs)
        expected = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        
        assert np.allclose(policy_action, expected, atol=1e-6), \
            f"Base action transformation failed"
    
    def test_base_action_from_ee_frame(self, parser, base_components):
        """Test inverse action transformation from EE frame."""
        obs = np.concatenate([
            base_components['ee_pos'],
            base_components['ee_quat'],
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])
        
        policy_action = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        world_action = parser._action_transformation_policy_env_ee_centric_frame(policy_action, obs)
        expected = np.array([0.25, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0, 0.0])
        
        assert np.allclose(world_action, expected, atol=1e-6), \
            f"Base action inverse transformation failed"
    
    def test_base_observation_ee_pose(self, parser, base_components):
        """Test observation transformation - EE should be at origin."""
        obs = np.concatenate([
            base_components['ee_pos'],
            base_components['ee_quat'],
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])
        
        E_obs = parser._adjust_ee_centric_frame(obs)
        
        assert np.allclose(E_obs[0:3], [0.0, 0.0, 0.0], atol=1e-6), \
            f"EE position should be at origin"
        assert np.allclose(E_obs[3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-6), \
            f"EE orientation should be identity"
    
    def test_base_observation_object_pose(self, parser, base_components):
        """Test observation transformation - object pose relative to EE."""
        obs = np.concatenate([
            base_components['ee_pos'],
            base_components['ee_quat'],
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])
        
        E_obs = parser._adjust_ee_centric_frame(obs)
        
        expected_obj_pos = np.array([0.2, 0.0, -0.3])
        expected_obj_quat = np.array([1.0, 0.0, 0.0, 0.0])
        
        assert np.allclose(E_obs[8:11], expected_obj_pos, atol=1e-6), \
            f"Object position transformation failed"
        assert np.allclose(E_obs[11:15], expected_obj_quat, atol=1e-6), \
            f"Object orientation transformation failed"
    
    def test_base_observation_goal_pose(self, parser, base_components):
        """Test observation transformation - goal pose relative to EE."""
        obs = np.concatenate([
            base_components['ee_pos'],
            base_components['ee_quat'],
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])
        
        E_obs = parser._adjust_ee_centric_frame(obs)
        
        expected_goal_pos = np.array([0.2, 0.0, -0.3])
        
        assert np.allclose(E_obs[15:18], expected_goal_pos, atol=1e-6), \
            f"Goal position transformation failed"


class TestRotatedEETransformations:
    """Test transformations with rotated end-effector orientations."""
    
    def test_90deg_y_rotation_observation(self, parser, base_components):
        """Test observation transformation with 90° rotation around y-axis."""
        W_shifted_ee_quat = np.array([0.7071068, 0.0, 0.7071068, 0.0])
        
        obs = np.concatenate([
            base_components['ee_pos'],
            W_shifted_ee_quat,
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])
        
        E_obs = parser._adjust_ee_centric_frame(obs)
        
        # EE should still be at origin with identity rotation
        assert np.allclose(E_obs[0:3], [0.0, 0.0, 0.0], atol=1e-6)
        assert np.allclose(E_obs[3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
        
        # Object position and orientation should be transformed
        expected_obj_pos = np.array([0.3, 0.0, 0.2])
        expected_obj_quat = np.array([0.7071068, 0.0, -0.7071068, 0.0])
        
        assert np.allclose(E_obs[8:11], expected_obj_pos, atol=1e-6)
        assert np.allclose(E_obs[11:15], expected_obj_quat, atol=1e-6)
    
    def test_90deg_y_rotation_action(self, parser, base_components):
        """Test action transformation with 90° EE rotation around y-axis."""
        W_shifted_ee_quat = np.array([0.7071068, 0.0, 0.7071068, 0.0])
        
        obs = np.concatenate([
            base_components['ee_pos'],
            W_shifted_ee_quat,
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])
        
        W_action_pos = base_components['action_pos'] + np.array([0.1, 0.2, 0.3])
        action = np.concatenate([
            W_action_pos,
            base_components['action_quat'],
            base_components['action_gripper']
        ])
        
        policy_action = parser._action_transformation_env_policy_ee_centric_frame(action, obs)
        expected = np.array([-0.3, 0.2, 0.1, 0.7071068, 0.0, -0.7071068, 0.0, 0.0])
        
        assert np.allclose(policy_action, expected, atol=1e-6)
    
    def test_45deg_y_rotation_observation(self, parser, base_components):
        """Test observation transformation with 45° rotation around y-axis."""
        W_shifted_ee_quat_45 = np.array([0.9238795, 0.0, 0.3826834, 0.0])
        
        obs = np.concatenate([
            base_components['ee_pos'],
            W_shifted_ee_quat_45,
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])
        
        E_obs = parser._adjust_ee_centric_frame(obs)
        
        # EE should be at origin with identity rotation
        assert np.allclose(E_obs[0:3], [0.0, 0.0, 0.0], atol=1e-6)
        assert np.allclose(E_obs[3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
        
        # Object should be transformed
        expected_obj_pos = np.array([0.353553, 0.0, -0.0707106])
        expected_obj_quat = np.array([0.9238795, 0.0, -0.3826834, 0.0])
        
        assert np.allclose(E_obs[8:11], expected_obj_pos, atol=1e-6)
        assert np.allclose(E_obs[11:15], expected_obj_quat, atol=1e-6)
    
    def test_45deg_y_rotation_action(self, parser, base_components):
        """Test action transformation with 45° EE rotation around y-axis."""
        W_shifted_ee_quat_45 = np.array([0.9238795, 0.0, 0.3826834, 0.0])
        
        obs = np.concatenate([
            base_components['ee_pos'],
            W_shifted_ee_quat_45,
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])
        
        W_action_pos = base_components['action_pos'] + np.array([0.1, 0.2, 0.3])
        action = np.concatenate([
            W_action_pos,
            base_components['action_quat'],
            base_components['action_gripper']
        ])
        
        policy_action = parser._action_transformation_env_policy_ee_centric_frame(action, obs)
        expected = np.array([-0.1414212, 0.2, 0.2828424, 0.9238795, 0.0, -0.3826834, 0.0, 0.0])
        
        assert np.allclose(policy_action, expected, atol=1e-6)
        
        # Test inverse
        W_action = parser._action_transformation_policy_env_ee_centric_frame(expected, obs)
        assert np.allclose(W_action, action, atol=1e-6)
    
    def test_90deg_x_rotation_observation(self, parser, base_components):
        """Test observation transformation with 90° rotation around x-axis."""
        W_shifted_ee_quat_x = np.array([0.7071068, 0.7071068, 0.0, 0.0])
        
        obs = np.concatenate([
            base_components['ee_pos'],
            W_shifted_ee_quat_x,
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])
        
        E_obs = parser._adjust_ee_centric_frame(obs)
        
        # EE should be at origin with identity rotation
        assert np.allclose(E_obs[0:3], [0.0, 0.0, 0.0], atol=1e-6)
        assert np.allclose(E_obs[3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
        
        # Object should be transformed
        expected_obj_pos = np.array([0.2, -0.3, 0.0])
        expected_obj_quat = np.array([0.7071068, -0.7071068, 0.0, 0.0])
        
        assert np.allclose(E_obs[8:11], expected_obj_pos, atol=1e-6)
        assert np.allclose(E_obs[11:15], expected_obj_quat, atol=1e-6)
    
    def test_90deg_x_rotation_action(self, parser, base_components):
        """Test action transformation with 90° EE rotation around x-axis."""
        W_shifted_ee_quat_x = np.array([0.7071068, 0.7071068, 0.0, 0.0])
        
        obs = np.concatenate([
            base_components['ee_pos'],
            W_shifted_ee_quat_x,
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])
        
        W_action_pos = base_components['action_pos'] + np.array([0.1, 0.2, 0.3])
        action = np.concatenate([
            W_action_pos,
            base_components['action_quat'],
            base_components['action_gripper']
        ])
        
        policy_action = parser._action_transformation_env_policy_ee_centric_frame(action, obs)
        expected = np.array([0.1, 0.3, -0.2, 0.7071068, -0.7071068, 0.0, 0.0, 0.0])
        
        assert np.allclose(policy_action, expected, atol=1e-6)
        
        # Test inverse
        W_action = parser._action_transformation_policy_env_ee_centric_frame(expected, obs)
        assert np.allclose(W_action, action, atol=1e-6)

class TestRotatedEETransformationTrajectory:
    """
    Test transformations over a trajectory.
    
    These test case ensure that the transformations hold consistently over
    trajectories of observations and actions, not just single instances, as this
    is this is a central use case for the parser in practice.
    """

    def test_45deg_y_rotation_observation_trajectory(
            self, 
            parser: PushTRealParser,
            base_components: dict):
        """
        Test observation transformation for two step trajectory.

        The observation first step is the base pose, and the second step
        is the EE rotated 45° around the y-axis and shifted by a small amount.
        """
        # Set the parse to trajectory mode
        parser.set_parse_trajectory_data(True)

        # Create an observation trajectory with two steps
        # First step: base pose
        obs_first_step = np.concatenate([
            base_components['ee_pos'],
            base_components['ee_quat'],
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])

        # Second step: 45 degree rotated pose around y-axis and shifted
        # by [0.15, -0.1, 0.05]
        W_shifted_ee_quat_45 = np.array([0.9238795, 0.0, 0.3826834, 0.0])
        W_shifted_ee_pos = (
            base_components['ee_pos'] + np.array([0.15, -0.1, 0.05])
        )
        obs_second_step = np.concatenate([
            W_shifted_ee_pos,
            W_shifted_ee_quat_45,
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])

        obs = np.stack([obs_first_step, obs_second_step], axis=0)

        E_obs = parser._adjust_ee_centric_frame(obs, anchor_idx=-1)

        # Second step expected values
        expected_ee_pos_step2 = np.array([0.0, 0.0, 0.0])
        expected_ee_quat_step2 = np.array([1.0, 0.0, 0.0, 0.0])
        expected_obj_pos_step2 = np.array([0.28284272, 0.1, -0.21213204])
        expected_obj_quat_step2 = np.array([0.9238795, 0.0, -0.3826834, 0.0])
        expected_goal_pos_step2 = np.array([0.28284272, 0.1, -0.21213204])

        # The object and goal positions are the same in both steps because they
        # don't move in this test case.
        expected_obj_pos_step1 = expected_obj_pos_step2
        expected_obj_quat_step1 = expected_obj_quat_step2
        expected_goal_pos_step1 = expected_goal_pos_step2

        # The end-effector moves, thus in the first step is will not be at the 
        # same place as in the second step.
        expected_ee_pos_step1 = np.array([-0.07071068, 0.1,  -0.14142136])
        expected_ee_quat_step1 = np.array([0.9238795, 0.0, -0.3826834, 0.0])

        # Test the first step
        assert np.allclose(E_obs[0, 0:3], expected_ee_pos_step1, atol=1e-6), \
            f"Trajectory EE position step 1 transformation failed"
        assert np.allclose(E_obs[0, 3:7], expected_ee_quat_step1, atol=1e-6), \
            f"Trajectory EE orientation step 1 transformation failed"
        assert np.allclose(E_obs[0, 8:11], expected_obj_pos_step1, atol=1e-6), \
            f"Trajectory object position step 1 transformation failed"
        assert np.allclose(E_obs[0, 11:15], expected_obj_quat_step1, atol=1e-6), \
            f"Trajectory object orientation step 1 transformation failed"
        assert np.allclose(E_obs[0, 15:18], expected_goal_pos_step1, atol=1e-6), \
            f"Trajectory goal position step 1 transformation failed"
        
        # Test the second step
        assert np.allclose(E_obs[1, 0:3], expected_ee_pos_step2, atol=1e-6), \
            f"Trajectory EE position step 2 transformation failed"
        assert np.allclose(E_obs[1, 3:7], expected_ee_quat_step2, atol=1e-6), \
            f"Trajectory EE orientation step 2 transformation failed"
        assert np.allclose(E_obs[1, 8:11], expected_obj_pos_step2, atol=1e-6), \
            f"Trajectory object position step 2 transformation failed"
        assert np.allclose(E_obs[1, 11:15], expected_obj_quat_step2, atol=1e-6), \
            f"Trajectory object orientation step 2 transformation failed"
        assert np.allclose(E_obs[1, 15:18], expected_goal_pos_step2, atol=1e-6), \
            f"Trajectory goal position step 2 transformation failed"

    def test_45deg_y_rotation_action_trajectory(
            self, 
            parser: PushTRealParser,
            base_components: dict):
        """
        Test action transformation for an action which changes position over a trajectory.

        The action trajectory only changes position, not orientation, and the 
        EE is rotated 45° around the y-axis at the anchor obs step. The first
        obs step is the base pose. 
        """
        # Set the parse to trajectory mode
        parser.set_parse_trajectory_data(True)

        # Create an observation trajectory with two steps
        # First step: base pose
        # Second step: 45 degree rotated pose around y-axis
        W_shifted_ee_quat_45 = np.array([0.9238795, 0.0, 0.3826834, 0.0])

        obs_first_step = np.concatenate([
            base_components['ee_pos'],
            base_components['ee_quat'],
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])
        
        obs_second_step = np.concatenate([
            base_components['ee_pos'],
            W_shifted_ee_quat_45,
            base_components['arm_qpos'],
            base_components['gripper_state'],
            base_components['obj_pos'],
            base_components['obj_quat'],
            base_components['goal_pos']
        ])

        obs = np.stack([obs_first_step, obs_second_step], axis=0)
        
        # Create a trajectory of actions
        trajectory_length = 5
        W_action_positions = [base_components['action_pos'] + np.array([0.05*(i+1), 0.075*(i+1), 0.1*(i+1)]) for i in range(trajectory_length)]
        actions = [np.concatenate([
            pos,
            base_components['action_quat'],
            base_components['action_gripper']
        ]) for pos in W_action_positions]
        actions = np.stack(actions, axis=0)

        policy_action = parser._action_transformation_env_policy_ee_centric_frame(
            actions, obs, anchor_idx=-1
        )

        # Build the expected actions manually
        expected_actions = []
        for i in range(trajectory_length):
            displacement = np.array([
                -0.03535534 * (i+1),
                0.075 * (i+1),
                0.10606602 * (i+1)
            ])
            expected_action = np.concatenate([
                displacement,
                np.array([0.9238795, 0.0, -0.3826834, 0.0])
            , np.array([0.0])])
            expected_actions.append(expected_action)

        expected_actions = np.stack(expected_actions, axis=0)

        assert np.allclose(policy_action, expected_actions, atol=1e-6), \
            f"Trajectory action transformation failed"
        
        # Test inverse
        W_actions = parser._action_transformation_policy_env_ee_centric_frame(
            expected_actions, obs, anchor_idx=-1
        )

        assert np.allclose(W_actions, actions, atol=1e-6), \
            f"Trajectory inverse action transformation failed"


if __name__ == "__main__":
    # This allows you to run the file directly with the VS Code debugger
    # Set breakpoints anywhere in the test functions and press F5
    
    # Run pytest with verbose output and stop on first failure
    # You can modify these arguments as needed
    pytest.main([
        __file__,           # Run tests in this file
        "-v",               # Verbose output
        "-s",               # Don't capture output (show print statements)
        # "-x",             # Stop on first failure (uncomment if desired)
        # "-k", "test_name" # Run only tests matching pattern (uncomment and modify if desired)
    ])
        