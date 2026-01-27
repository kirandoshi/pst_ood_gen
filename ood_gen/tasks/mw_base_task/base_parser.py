from typing import Dict, Callable
import math

import numpy as np
import numpy.typing as npt
from spatialmath import Quaternion, SE3, SO3

from ood_gen.transformations import assert_fully_parsed

from ood_gen.configuration import DatasetConfigProtocol
from ood_gen.parser import BaseParser
from .data_generator_configuration_protocol import GeneratorConfiguration  

class BaseMWParser(BaseParser):

    def __init__(
            self,
            config: (DatasetConfigProtocol | GeneratorConfiguration),
            **kwargs) -> None:
        super().__init__(config, **kwargs)
        
        # Backwards compatible handling of the clipped dims configuration value
        # In the case of none the vector is clipped in all dimensions
        if hasattr(config, "clipped_dims"):
            self.W_clipped_dims = config.clipped_dims
        else:
            self.W_clipped_dims = None

        return None

    @staticmethod
    @assert_fully_parsed
    def _parse_action(
            action: npt.NDArray[np.float64]
            ) -> Dict[str, npt.NDArray[np.float64]]:
        """
        Parses the action into a dictionary with named keys.

        The action must have the following dimensions:
        (x, y, n), where n is the dimension of the observation space and x and y
        are optional batch and time dimensions. These dimensions can have size 1.

        Ensures single source of truth for parsing actions.

        Parameters
        ----------
        action : npt.NDArray[np.float64]
            The action to be parsed. It conforms to env.action_space.
        """
        named_action_dict = {
            "delta_pos": action[:, :, :3],
            "grab_effort": action[:, :, 3:4]
        }

        return named_action_dict
    
    ############################################################################
    # Clipping functions
    ############################################################################
    # TODO: Remove uses in inherited classes and replace with the clipping 
    # functions from the transformations.py file.
    
    def _clip_data(
            self,
            data: npt.NDArray[np.float64],
            clipping_value: float,
            frame_orientation: npt.NDArray[np.float64] | None = None
        ) -> npt.NDArray[np.float64]:
        """
        Clips the data based on the clipping value. For each vector, if the 
        norm of the vector is greater than the clipping value, it is scaled
        down to the clipping value.

        Handles if the data is clipped in all dimensions or only two dimensions.
        One dimension is not handled yet.

        If the data is batched, it handles the clipping for each vector in the
        batch.
        """
        if (self.W_clipped_dims is None 
                or len(self.W_clipped_dims) == 0
                or len(self.W_clipped_dims) == 3):
            return self._clip_data_all_dims(data, clipping_value)
        elif len(self.W_clipped_dims) == 2:
            if frame_orientation is None:
                raise ValueError("Frame orientation is required for clipping "
                                 "only two dimensions.")
            E_clipped_dims = self._transform_clipped_dims_3D(
                frame_orientation, self.W_clipped_dims)
            return self._clip_data_certain_dims(
                data, clipping_value, E_clipped_dims)
        else:
            raise ValueError(f"Invalid clipped dims: {self.W_clipped_dims}. "
                             "Can only be None, 0, 2 or 3."
                             "The case for 1 dim needs to be thought through "
                             "before allowing it to be used with current "
                             "implementation.")

    def _clip_data_all_dims(
            self,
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
            self,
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
            self,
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
    ############################################################################
    # Action transformation functions (env -> policy and policy -> env)
    ############################################################################  
    
    def _action_transformation_env_policy_base_case(
            self,
            action: npt.NDArray[np.float64],
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Adjusts the action based on the base case configuration.
        """
        # The action is already in the format the policy expects
        return action
    
    def _action_transformation_policy_env_base_case(
            self,
            action: npt.NDArray[np.float64],
            obs: npt.NDArray[np.float64],
            **kwargs) -> npt.NDArray[np.float64]:
        """
        Adjusts the action based on the base case configuration.
        """
        # The action is already in the format the environment expects
        return action