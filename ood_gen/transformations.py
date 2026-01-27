from typing import Callable, Any
import math

import numpy as np
import numpy.typing as npt
from spatialmath import Quaternion, SE3, SE2, SO2

################################################################################
# The following code is copied from metaworld
# File: metaworld/metaworld/policies/policy.py
################################################################################
def assert_fully_parsed(
    func: Callable[[npt.NDArray[np.float64]], dict[str, npt.NDArray[np.float64]]]
) -> Callable[[npt.NDArray[np.float64]], dict[str, npt.NDArray[np.float64]]]:
    """Decorator function to ensure observations are fully parsed.

    Args:
        func: The function to check

    Returns:
        The input function, decorated to assert full parsing
    """

    def inner(obs) -> dict[str, Any]:
        obs_dict = func(obs)
        # The shape of the obs when parsed is always (x, y, n), where n is the
        # dimension of the observation space and x and y are optional batch
        # and time dimensions. We are only interested in n here.
        assert obs.shape[2] == sum(
            [i.shape[2] for i in obs_dict.values()]
        ), "Observation not fully parsed"
        return obs_dict

    return inner

################################################################################
# End of metaworld code
################################################################################

################################################################################
# 2D and 3D Transformation functions
################################################################################
def transform_position_vector_from_A_to_B_2D(
        A_r_AP: npt.NDArray[np.float64],
        A_r_AB: npt.NDArray[np.float64],
        rot_AB: npt.NDArray[np.float64] | float,
        trajectory_data: bool) -> npt.NDArray[np.float64]:
    """
    Transforms a position vector of the point P in frame A to the position
    vector of the point P in frame B.

    Parameters
    ----------
    A_r_AP : npt.NDArray[np.float64]
        The position vector of point P in frame A. This vector is to be 
        transformed. It can have shape (2,) or (batch_size, 2).
    A_r_AB : npt.NDArray[np.float64]
        The position vector of the origin of frame B in frame A. It can have
        shape (2,) or (batch_size, 2).
    rot_AB : npt.NDArray[np.float64]
        The orientation of frame B expressed in frame A as a scalar angle. It
        can have shape (1,) or (batch_size, 1). The angle must be in radians.
    trajectory_data : bool
        See the docstring of function _transform_position_vector_from_A_to_B.
    """
    if type(rot_AB) == float:
        rot_AB_in = np.array([rot_AB])
    return _transform_position_vector_from_A_to_B(
        A_r_AP, A_r_AB, rot_AB_in, 2, trajectory_data)

def transform_position_vector_from_A_to_B_3D(
        A_r_AP: npt.NDArray[np.float64],
        A_r_AB: npt.NDArray[np.float64],
        rot_AB: npt.NDArray[np.float64],
        trajectory_data: bool) -> npt.NDArray[np.float64]:
    """
    Transforms a position vector of the point P in frame A to the position
    vector of the point P in frame B.

    Parameters
    ----------
    A_r_AP : npt.NDArray[np.float64]
        The position vector of point P in frame A. This vector is to be 
        transformed. It can have shape (3,) or (batch_size, 3).
    A_r_AB : npt.NDArray[np.float64]
        The position vector of the origin of frame B in frame A. It can have
        shape (3,) or (batch_size, 3).
    rot_AB : npt.NDArray[np.float64]
        The orientation of frame B expressed in frame A as a quaternion. It
        can have shape (4,) or (batch_size, 4). The quaternion must be in
        scalar-first format.
    trajectory_data : bool
        See the docstring of function _transform_position_vector_from_A_to_B.
    """
    return _transform_position_vector_from_A_to_B(
        A_r_AP, A_r_AB, rot_AB, 3, trajectory_data)

def _transform_position_vector_from_A_to_B(
        A_r_AP: npt.NDArray[np.float64],
        A_r_AB: npt.NDArray[np.float64],
        rot_AB: npt.NDArray[np.float64],
        dim: int,
        trajectory_data: bool) -> npt.NDArray[np.float64]:
    """
    Transforms a position vector of the point P in frame A to the position
    vector of the point P in frame B.

    Parameters
    ----------
    A_r_AP : npt.NDArray[np.float64]
        The position vector of point P in frame A. This vector is to be 
        transformed. A_r_AP can have shapes:
        - (dim,)
        - (batch_size, dim)
        - (trajectory_length, dim)
        - (batch_size, trajectory_length, dim)
    A_r_AB : npt.NDArray[np.float64]
        The position vector of the origin of frame B in frame A. It can have
        shape:
        - (dim,) 
        - (batch_size, dim)
    rot_AB : npt.NDArray[np.float64]
        The orientation of frame B expressed in frame A as a scalar angle.  
        It can have shapes:
        - (rot_dim,)
        - (batch_size, rot_dim)
        where rot_dim is 1 if dim = 2 and 4 if dim = 3. If dim = 2 the angle 
        must be in radians, if dim = 3 the quaternion must be in scalar-first 
        format.
    dim : int
        The dimension of the position vector. Can only be 2 or 3.
    trajectory_data : bool
        If True, the input data is a trajectory and has an additional dimension. 
        If False, the input data is a single time step.
        The assumption for the trajectory data is that the transformation target
        frame is the same for all time steps.
    """
    ##############################################
    # Checking the input for batchedness and shape
    ##############################################
    # Set default values for trajectory data
    trajectory_length = 1
    # Handle shape of the position vector
    pos_vector_shape = A_r_AP.shape
    if len(pos_vector_shape) == 1:
        assert len(A_r_AP) == dim, (
            f"Invalid size of the position vector. It should have size {dim} "
            f"but has size {len(A_r_AP)}.")
        batched = False
        batch_size = 1
        # Make the position vector 2D if it is 1D
        A_r_AP = A_r_AP[np.newaxis, :]
    elif len(pos_vector_shape) == 2:
        assert A_r_AP.shape[1] == dim, (
            f"Invalid size of the position vector. It should have size {dim} "
            f"but has size {A_r_AP.shape[1]}.")
        if trajectory_data:
            batched = False
            batch_size = 1
            trajectory_length = A_r_AP.shape[0]
        else:
            batched = True
            batch_size = A_r_AP.shape[0]
    elif len(pos_vector_shape) == 3:
        assert A_r_AP.shape[2] == dim, (
            f"Invalid size of the position vector. It should have size {dim} "
            f"but has size {A_r_AP.shape[2]}.")
        assert trajectory_data, (
            "The input data is a trajectory but the function is called with "
            "trajectory_data=False.")
        batched = True
        batch_size = A_r_AP.shape[0]
        trajectory_length = A_r_AP.shape[1]
        # Make vector 2D if it is 3D
        A_r_AP = A_r_AP.reshape((batch_size * trajectory_length, dim))
    else:
        raise ValueError("Invalid position vector shape: "
                            f"{A_r_AP.shape}. Can have upto 3 dimensions.")
    
    # Handle batching of the rotation quaternion and convert it into a
    # rotation matrix
    if dim == 2:
        rot_dim = 1
    elif dim == 3:
        rot_dim = 4
    else:
        raise ValueError("Invalid dimension. Can only be 2 or 3.")
    
    # Handle the shape of the rotation matrix
    if len(rot_AB.shape) == 1:
        assert len(rot_AB) == rot_dim, (
            "Invalid shape of the rotation information. It should have "
            f"({rot_dim},) or (batch_size, {rot_dim}).")
        
        if dim == 2:
            rot_format_AB = rot_AB
        elif dim == 3:
            rot_format_AB = Quaternion(rot_AB).unit().SO3()
        else:
            raise ValueError("Invalid dimension. Can only be 2 or 3.")
        
        if batched ^ trajectory_data:
            if batched:
                rot_format_AB = [rot_format_AB] * batch_size
            if trajectory_data:
                rot_format_AB = [rot_format_AB] * trajectory_length
        elif batched and trajectory_data:
            rot_format_AB = [rot_format_AB] * trajectory_length * batch_size
        else:
            # Neither batched nor trajectory data
            rot_format_AB = [rot_format_AB] * batch_size
        
    elif len(rot_AB.shape) == 2:
        assert batched ^ trajectory_data, (
            "Rotation matrix has 2 dimensions but the position vector has "
            "one or three dimensions.")
        if batched:
            assert rot_AB.shape[0] == batch_size, (
                "The batch size of the rotation matrix does not match the "
                "batch size of the position vector.")
            if dim == 2:
                # The rotation information is already in the correct format
                pass
            elif dim == 3:
                rot_format_AB = []
                for i in range(batch_size):
                    rot_format_AB.append(Quaternion(rot_AB[i]).unit().SO3())
            else:
                raise ValueError("Invalid dimension. Can only be 2 or 3.")

        if trajectory_data:
            if rot_AB.shape[0] == 1:
                # 2 dimensions but only one entry -> repeat for all time steps
                rot_format_AB = [rot_format_AB] * trajectory_length
            else:
                raise ValueError("When the position vector isn't batched but "
                                 "a trajectory, the rotation information can "
                                 "only have one entry.")
    else:
        raise ValueError("Invalid rotation matrix shape: "
                            f"{rot_AB.shape}. Can only be 1D or 2D.")
    
    # Handle shape of the origin of frame B in frame A
    if len(A_r_AB.shape) == 1:
        if batched ^ trajectory_data:
            if batched:
                A_r_AB = [A_r_AB] * batch_size
            if trajectory_data:
                A_r_AB = [A_r_AB] * trajectory_length
        elif batched and trajectory_data:
            A_r_AB = [A_r_AB] * trajectory_length * batch_size
        else:
            # Neither batched nor trajectory data
            A_r_AB = [A_r_AB] * batch_size
    elif len(A_r_AB.shape) == 2:
        assert batched ^ trajectory_data, (
            "Frame position vector has 2 dimensions but the position vector has"
            " one or three dimensions.")
        if batched:
            assert A_r_AB.shape[0] == batch_size, (
                "The batch size of the frame position vector does not match "
                "the batch size of the position vector.")
            # The frame position vector is already in the correct format
        if trajectory_data:
            if A_r_AB.shape[0] == 1:
                # 2 dimensions but only one entry -> repeat for all time steps
                A_r_AB = [A_r_AB] * trajectory_length
            else:
                raise ValueError("When the position vector isn't batched but "
                                 "a trajectory, the frame position vector can "
                                 "only have one entry.")
    else:
        raise ValueError("Invalid frame position vector shape: "
                            f"{A_r_AB.shape}. Can only be 1D or 2D.")
        
    ######################################
    # Transformation
    ######################################
    # Transform the position vector from frame A to frame B
    B_r_BP = []
    for i in range(batch_size * trajectory_length):
        # Compute transformation matrix from frame B to frame A
        if dim == 2:
            transformation_AB = SE2(A_r_AB[i], rot_format_AB[i])
        elif dim == 3:
            transformation_AB = SE3.Rt(rot_format_AB[i], A_r_AB[i])
        # Transformation matrix from frame A to frame B
        transformation_BA = transformation_AB.inv()
        # The spatial math packege handles the homogogenization of the
        # vector automatically
        B_r_BP.append(transformation_BA * A_r_AP[i])
    
    # Convert the list of transformed position vectors into a numpy array
    B_r_BP = np.array(B_r_BP)

    # Convert the transformed position vector back to the original shape
    B_r_BP = B_r_BP.reshape((batch_size, trajectory_length, dim))
    # Remove singleton dimensions
    B_r_BP = np.squeeze(B_r_BP)

    return B_r_BP

def transform_orientation_scalar_from_A_to_B(
        rot_AP: npt.NDArray[np.float64] | float,
        rot_AB: npt.NDArray[np.float64] | float,
        trajectory_data: bool) -> npt.NDArray[np.float64]:
    """
    Transforms a scalar orientation of frame A to the scalar orientation of
    frame B.

    Parameters
    ----------
    rot_AP : npt.NDArray[np.float64]
        The scalar orientation of frame A. It can have shape (1,) or 
        (batch_size, 1). The angle must be in radians.
    rot_AB : npt.NDArray[np.float64]
        The scalar orientation of frame B expressed in frame A. It can have
        shape (1,) or (batch_size, 1). The angle must be in radians.
    trajectory_data : bool
        Determines if the batch dimension of rot_AP signifies a batch or a 
        trajectory. If a trajectory, rot_AB must only have one entry.
    """
    rot_dim = 1
    rotation_format = "scalar orientation"
    ##############################################
    # Checking the input for batchedness and shape
    ##############################################
    # Convert both to numpy arrays if they are floats
    if type(rot_AP) == float:
        rot_AP = np.array([rot_AP])
    if type(rot_AB) == float:
        rot_AB = np.array([rot_AB])

    # Handle shape of the scalar orientation
    if len(rot_AP.shape) == 1:
        assert len(rot_AP) == rot_dim, (
            f"Invalid shape of the {rotation_format}. It should have "
            f"({rot_dim},) or (batch_size, {rot_dim}).")
        batched = False
        batch_size = 1
    elif len(rot_AP.shape) == 2:
        assert rot_AP.shape[1] == rot_dim, (
            f"Invalid shape of the {rotation_format}. It should have "
            f"({rot_dim},) or (batch_size, {rot_dim}).")
        batched = True
        batch_size = rot_AP.shape[0]
    else:
        raise ValueError(f"Invalid shape of the {rotation_format}: "
                            f"{rot_AP.shape}. Can only be 1D or 2D.")
    
    # If the scalar is not batched, add a batch dimension
    if not batched:
        rot_AP = rot_AP[np.newaxis, :]
    
    # Handle batching of the rotation scalar and convert it into a
    # rotation matrix
    if batched:
        if len(rot_AB.shape) == 1:
            assert len(rot_AB) == rot_dim, (
                f"Invalid shape of the {rotation_format}. It should have "
                f"({rot_dim},) or (batch_size, {rot_dim}).")
            rot_mat_AB = SO2(rot_AB)
            rot_mat_AB = [rot_mat_AB] * batch_size
        elif len(rot_AB.shape) == 2:
            if trajectory_data:
                if len(rot_AB.shape) == 1:
                    rot_mat_AB = SO2(rot_AB)
                    rot_mat_AB = [rot_mat_AB] * batch_size
                else:
                    raise ValueError("When the scalar orientation is batched "
                                        "but the function is called with "
                                        "trajectory_data=True, the rotation "
                                        "information can only have one entry.")
            assert rot_AB.shape[0] == batch_size, (
                "The batch size of the rotation matrix does not match the "
                "batch size of the position vector.")
        else:
            raise ValueError("Invalid rotation matrix shape: "
                                f"{rot_AB.shape}. Can only be 1D or 2D.")
    else:
        if len(rot_AB.shape) == 1:
            rot_mat_AB = SO2(rot_AB)
            rot_mat_AB = [rot_mat_AB] * batch_size
        else:
            raise ValueError("Modifier is batched but the original "
                                "vector is not.")
    
    ######################################
    # Transformation
    ######################################
    # Transform the scalar orientation from frame A to frame B
    rot_BP = []
    for i in range(batch_size):
        A_rot_mat_P = SO2(rot_AP[i])
        # Compute transformation matrix from frame A to frame B
        rot_mat_BA = rot_mat_AB[i].inv()
        # Compute transformed orientation
        rot_mat_BP = rot_mat_BA * A_rot_mat_P
        # Extract the scalar orientation
        rot_BP.append(rot_mat_BP.theta())
    
    # Convert the list of transformed scalar orientations into a numpy array
    rot_BP = np.array(rot_BP)

    if batched:
        # Output must have shape (batch_size, 1)
        # The array currently has shape (batch_size,)
        rot_BP = rot_BP[:, np.newaxis]
        # Check the shape of the output
        assert rot_BP.shape == (batch_size, 1), (
            "Invalid shape of the output. It should have shape "
            f"(batch_size, 1).")
    else:
        # Output must have shape (1,)
        # The array should currently have shape (1,)
        # Check the shape of the output
        assert rot_BP.shape == (1,), (
            "Invalid shape of the output. It should have shape (1,).")

    return rot_BP

def transform_orientation_quaternion_from_A_to_B(
        A_quat_P: npt.NDArray[np.float64],
        rot_AB: npt.NDArray[np.float64],
        trajectory_data: bool) -> npt.NDArray[np.float64]:
    """
    Transforms a quaternion representing the orientation of a frame P in 
    frame A to a quaternion representing the orientation of frame P in frame
    B.

    Parameters
    ----------
    A_quat_P : npt.NDArray[np.float64]
        The quaternion representing the orientation of frame P in frame A.
        This quaternion is to be transformed. It can have shape (4,) or 
        (batch_size, 4).
    rot_AB : npt.NDArray[np.float64]
        The orientation of frame B expressed in frame A.
    trajectory_data : bool
        Determines if the batch dimension of A_quat_P signifies a batch or a 
        trajectory. If a trajectory, rot_AB must only have one entry.
    """
    ##############################################
    # Checking the input for batchedness and shape
    ##############################################
    # Handle shape of the quaternion
    if len(A_quat_P.shape) == 1:
        assert len(A_quat_P) == 4, (
            "Invalid shape of the quaternion. It should have shape "
            "(4,) or (batch_size, 4).")
        batched = False
        batch_size = 1
    elif len(A_quat_P.shape) == 2:
        assert A_quat_P.shape[1] == 4, (
            "Invalid shape of the quaternion. It should have shape "
            "(4,) or (batch_size, 4).")
        batched = True
        batch_size = A_quat_P.shape[0]
    else:
        raise ValueError("Invalid quaternion shape: "
                            f"{A_quat_P.shape}. Can only be 1D or 2D.")

    # If the quaternion is not batched, add a batch dimension
    if not batched:
        A_quat_P = A_quat_P[np.newaxis, :]
    
    # Handle batching of the rotation quaternion and convert it into a
    # rotation matrix
    if batched:
        if len(rot_AB.shape) == 1:
            assert len(rot_AB) == 4, (
                "Invalid shape of the rotation matrix. It should have "
                "shape (4,) or (batch_size, 4).")
            rot_mat_AB = Quaternion(rot_AB).unit().SO3()
            rot_mat_AB = [rot_mat_AB] * batch_size
        elif len(rot_AB.shape) == 2:
            if trajectory_data:
                if len(rot_AB.shape) == 1:
                    rot_mat_AB = Quaternion(rot_AB).unit().SO3()
                    rot_mat_AB = [rot_mat_AB] * batch_size
                else:
                    raise ValueError("When the scalar orientation is batched "
                                        "but the function is called with "
                                        "trajectory_data=True, the rotation "
                                        "information can only have one entry.")
            else:
                assert rot_AB.shape[0] == batch_size, (
                    "The batch size of the rotation matrix does not match the "
                    "batch size of the position vector.")
                rot_mat_AB = []
                for i in range(batch_size):
                    rot_mat_AB.append(Quaternion(rot_AB[i]).unit().SO3())
        else:
            raise ValueError("Invalid rotation matrix shape: "
                                f"{rot_AB.shape}. Can only be 1D or 2D.")
    else:
        if len(rot_AB.shape) == 1:
            rot_mat_AB = Quaternion(rot_AB).unit().SO3()
            rot_mat_AB = [rot_mat_AB] * batch_size
        else:
            raise ValueError("Rotation matrix is batched but the position "
                                "vector is not.")
    
    ######################################
    # Transformation
    ######################################
    # Transform the quaternion from frame A to frame B
    B_quat_P = []
    for i in range(batch_size):
        A_rot_mat_P = Quaternion(A_quat_P[i]).unit().SO3()
        rot_mat_BA = rot_mat_AB[i].inv()
        rot_mat_BP = rot_mat_BA * A_rot_mat_P
        B_quat_P.append(rot_mat_BP.UnitQuaternion())
    
    # Convert the list of transformed quaternions into a numpy array
    B_quat_P = np.array(B_quat_P).squeeze()

    return B_quat_P

################################################################################
# End of 2D and 3D Transformation functions
################################################################################

################################################################################
# Clipping functions
################################################################################
def clip_data_2D(
        data: npt.NDArray[np.float64],
        clipping_value: float,) -> npt.NDArray[np.float64]:
    """
    Clips the data based on the clipping value. For each vector, if the
    norm of the vector is greater than the clipping value, it is scaled
    down to the clipping value.

    If the data is batched, it handles the clipping for each vector in the
    batch.

    Parameters
    ----------
    data : npt.NDArray[np.float64]
        The data to be clipped. It can have shape (2,) or (batch_size, 2).
    clipping_value : float
        The value which is used to clip the data.
    """
    return _clip_data(data, clipping_value)

def clip_data_3D(
        data: npt.NDArray[np.float64],
        clipping_value: float,
        frame_orientation: npt.NDArray[np.float64] | None = None,
        W_clipped_dims: list[int] | None = None) -> npt.NDArray[np.float64]:
    """
    Clips the data based on the clipping value. For each vector, if the
    norm of the vector is greater than the clipping value, it is scaled
    down to the clipping value.

    Handles if the data is clipped in all dimensions or only two dimensions.

    If the data is batched, it handles the clipping for each vector in the
    batch.

    Parameters
    ----------
    data : npt.NDArray[np.float64]
        The data to be clipped. It can have shape (3,) or (batch_size, 3).
    clipping_value : float
        The value which is used to clip the data.
    frame_orientation : npt.NDArray[np.float64], optional
        The orientation of the end effector frame in world frame expressed
        as a quaternion. If None, all dimensions are clipped.
    W_clipped_dims : list[int], optional
        The dimensions to be clipped expressed in the world frame. If None,
        all dimensions are clipped.
    """
    return _clip_data(data, clipping_value, frame_orientation, W_clipped_dims)

def _clip_data(
        data: npt.NDArray[np.float64],
        clipping_value: float,
        frame_orientation: npt.NDArray[np.float64] | None = None,
        W_clipped_dims: list[int] | None = None) -> npt.NDArray[np.float64]:
    """
    Clips the data based on the clipping value. For each vector, if the 
    norm of the vector is greater than the clipping value, it is scaled
    down to the clipping value.

    Handles if the data is clipped in all dimensions or only two dimensions.
    One dimension is not handled yet.

    If the data is batched, it handles the clipping for each vector in the
    batch.

    Parameters
    ----------
    data : npt.NDArray[np.float64]
        The data to be clipped. It can have shape (n,) or (batch_size, n).
    clipping_value : float
        The value which is used to clip the data.
    frame_orientation : npt.NDArray[np.float64], optional
        The orientation of the end effector frame in world frame expressed 
        as a quaternion. 2D is not supported yet.
    W_clipped_dims : list[int], optional
        The dimensions to be clipped expressed in the world frame. If None, 
        all dimensions are clipped. 
    """
    if (W_clipped_dims is None 
            or len(W_clipped_dims) == 0
            or len(W_clipped_dims) == 3):
        return _clip_data_all_dims(data, clipping_value)
    elif len(W_clipped_dims) == 2:
        if frame_orientation is None:
            raise ValueError("Frame orientation is required for clipping "
                                "only two dimensions.")
        E_clipped_dims = _transform_clipped_dims_3D(
            frame_orientation, W_clipped_dims)
        return _clip_data_certain_dims(
            data, clipping_value, E_clipped_dims)
    else:
        raise ValueError(f"Invalid clipped dims: {W_clipped_dims}. "
                            "Can only be None, 0, 2 or 3."
                            "The case for 1 dim needs to be thought through "
                            "before allowing it to be used with current "
                            "implementation.")

def _clip_data_all_dims(
        data: npt.NDArray[np.float64],
        clipping_value: float) -> npt.NDArray[np.float64]:
    """
    Clips the data based on the clipping value. For each vector, if the 
    norm of the vector is greater than the clipping value, it is scaled
    down to the clipping value.

    If the data is batched, it handles the clipping for each vector in the
    batch.
    """
    if len(data.shape) == 1:
        if np.linalg.norm(data) > clipping_value:
            return ((data / np.linalg.norm(data)) * clipping_value)
        else:
            return data
    elif len(data.shape) == 2:
        selection = np.linalg.norm(data, axis=1) > clipping_value
        return_data = data.copy()
        return_data[selection] = (
            (data[selection] 
                / np.linalg.norm(data[selection], axis=1)[:, np.newaxis])
            * clipping_value)
        return return_data
    else:
        raise ValueError(f"Invalid data shape: {data.shape}. Can only be 1D" 
                            " or 2D.")  

def _transform_clipped_dims_3D(
        frame_orientation: npt.NDArray[np.float64],
        clipped_dims: list[int]) -> list[int]:
    """
    Transforms the clipped dims configuration which is given in the world
    frame to the frame of the end effector.

    This transformation assumes that on of the planes formed by the 
    end-effector frame is parallel to the world frame. The direction of the
    aligned axis is irrelevant, (i.e. -1 or 1 is the same for its affect on
    the transformed clipped dims).

    Cannot handle a batch of frame orientations. Needs to be added in the 
    future.

    Parameters
    ----------
    frame_orientation : npt.NDArray[np.float64]
        The orientation of the end effector frame in world frame expressed 
        as a quaternion. It can have shape (4,).
    clipped_dims : list[int]
        The dimensions which are clipped in the world frame. These are the
        dimensions which are to be transformed to the end effector frame.

    Returns
    -------
    list[int]
        The dimensions which are clipped in the end effector frame.
    """
    # Assert that the frame orientation has the correct shape
    assert frame_orientation.shape == (4,), (
        "Invalid shape of the frame orientation. It has shape "
        f"{frame_orientation.shape}. It should have shape (4,).")
    # Transform the orientation quaternion to a rotation matrix
    frame_orientation = Quaternion(frame_orientation).unit().SO3()
    # First check that the orientation of the end effector frame is such
    # that one of the planes is parallel to the world frame
    # There has to be one axis which is a vector of 1 or -1 and the other
    # values are 0
    axis_aligned = []
    for i in range(3):
        row_aligned = math.isclose(
            np.sum(np.abs(frame_orientation.R[i, :])), 1)
        col_aligned = math.isclose(
            np.sum(np.abs(frame_orientation.R[:, i])), 1)
        axis_aligned.append(row_aligned and col_aligned)
    
    if not np.array(axis_aligned).any():
        raise ValueError("The end-effector frame is not aligned with any "
                            "of the world frame axes."
                            "The clipping of only two dimensions of the 3D "
                            "vector is not possible.")
    
    # Transform the clipped dims to their corresponding unit vectors in the
    # world frame
    clipped_unit_vectors = []
    for dim in clipped_dims:
        unit_vector = np.zeros(3)
        unit_vector[dim] = 1
        clipped_unit_vectors.append(unit_vector)
    
    # Transform the unit vectors to the end-effector frame
    clipped_unit_vectors_transformed = []
    for unit_vector in clipped_unit_vectors:
        clipped_unit_vectors_transformed.append(
            frame_orientation.inv() * unit_vector)

    # Get the dimension which is not clipped
    # It is the one which is the zero value in both transformed unit vectors
    non_clipped_dim_unit_vec = np.logical_and(
            np.isclose(clipped_unit_vectors_transformed[0], 0),
            np.isclose(clipped_unit_vectors_transformed[1], 0)).squeeze()

    non_clipped_dim = np.nonzero(non_clipped_dim_unit_vec)[0][0]
    
    # The clipped dims are the ones which are not the non-clipped dim
    transformed_clipped_dims = [i for i in range(3) if i != non_clipped_dim]

    return transformed_clipped_dims
    
def _clip_data_certain_dims(
        data: npt.NDArray[np.float64],
        clipping_value: float,
        dims: list[int]) -> npt.NDArray[np.float64]:
    """
    Clips the data based on the clipping value for certain dimensions. For
    each vector, if the norm of the vector is greater than the clipping
    value, it is scaled down to the clipping value.

    If the data is batched, it handles the clipping for each vector in the
    batch.
    """
    if len(data.shape) == 1:
        if np.linalg.norm(data[dims]) > clipping_value:
            data[dims] = ((data[dims] / np.linalg.norm(data[dims])) 
                            * clipping_value)
        return data
    elif len(data.shape) == 2:
        selection = np.linalg.norm(data[:, dims], axis=1) > clipping_value
        return_data = data.copy()
        if not selection.any():
            return return_data
        clipped_selection = (
            (data[selection][:, dims]
                / np.linalg.norm(data[selection][:, dims], axis=1)[:, np.newaxis])
            * clipping_value)
        
        # Insert the clipped data back into the return data
        for i, dim_select in enumerate(dims):
            return_data[selection, dim_select] = clipped_selection[:, i]

        return return_data
    else:
        raise ValueError(f"Invalid data shape: {data.shape}. Can only be 1D" 
                            " or 2D.")

################################################################################
# End of Clipping functions
################################################################################