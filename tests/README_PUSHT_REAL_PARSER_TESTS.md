# PushT Real Parser Tests

## Overview

This test suite validates the coordinate frame transformations in `PushTRealParser` between world frame and end-effector (EE) centric frame for both observations and actions.

## Test File

`tests/test_pusht_real_parser.py`

## Test Structure

The tests are organized into 3 main test classes:

### 1. TestActionTransformationInverse
Tests that transformation functions are proper inverses:
- `test_env_to_policy_to_env`: Verifies env→policy→env is identity
- `test_policy_to_env_to_policy`: Verifies policy→env→policy is identity

### 2. TestBasePoseTransformations
Tests with identity (base) poses where no rotation is applied:
- `test_base_action_to_ee_frame`: Action transformation when action equals EE pose
- `test_base_action_from_ee_frame`: Inverse action transformation
- `test_base_observation_ee_pose`: EE should be at origin in EE frame
- `test_base_observation_object_pose`: Object pose relative to EE
- `test_base_observation_goal_pose`: Goal pose relative to EE

### 3. TestRotatedEETransformations
Tests with various EE orientations:
- 90° rotation around y-axis (observation and action)
- 45° rotation around y-axis (observation and action)
- 90° rotation around x-axis (observation and action)

## Running the Tests

### Run all tests
```bash
pytest tests/test_pusht_real_parser.py -v
```

### Run a specific test class
```bash
pytest tests/test_pusht_real_parser.py::TestActionTransformationInverse -v
```

### Run a specific test
```bash
pytest tests/test_pusht_real_parser.py::TestBasePoseTransformations::test_base_action_to_ee_frame -v
```

### Run with detailed output
```bash
pytest tests/test_pusht_real_parser.py -vv
```

### Run with print statements visible
```bash
pytest tests/test_pusht_real_parser.py -v -s
```

## Expected Results

All tests should pass with tolerance `atol=1e-6` for floating point comparisons.

## Fixtures

- `parser`: Creates a `PushTRealParser` instance with default config
- `random_obs_action`: Generates random observations and actions for general testing
- `base_components`: Provides base pose components for constructing specific test scenarios

## Dependencies

- numpy
- pytest
- ood_gen.tasks.pusht_real.pusht_real_parser
- ood_gen.configuration
