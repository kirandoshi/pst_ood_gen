from typing import Any

import numpy as np
import numpy.typing as npt
from spatialmath import SO3 

from gymnasium.spaces import Box
from metaworld.types import InitConfigDict

from metaworld.envs.mujoco.sawyer_xyz.v2.sawyer_pick_place_v2 \
    import SawyerPickPlaceEnvV2

class SawyerPickPlaceEnvV2Modified(SawyerPickPlaceEnvV2):
    """
    Modifications to the SawyerPickPlaceEnvV2 class. Done in this class to avoid
    modifying the original class.

    Inherits the full functionality of the SawyerPickPlaceEnvV2 class. Only 
    reimplements the __init__ method. Mostly by copying from the original 
    __init__ but doesn't call the super constructor of the parent class, but of 
    the grandparent class. 
    The main modification is the redefinition of the high and low values of the
    state space values.
    """
    def __init__(
        self,
        render_mode: str | None = None,
        camera_name: str | None = None,
        camera_id: int | None = None,
    ) -> None:
        """
        Modified constructor for the SawyerPickPlaceEnvV2 class.
        Changes the goal_low, goal_high and obj_low, obj_high values.
        """
        goal_low = (-0.5, 0.4, 0.05)
        goal_high = (0.5, 0.7, 0.3)
        hand_low = (-0.52, 0.38, 0.05)
        hand_high = (0.52, 1, 0.5)
        obj_low = (-0.5, 0.4, 0.02)
        obj_high = (0.5, 0.7, 0.02)

        # Call the constructor of the grandparent class (i.e. the same class as
        # the parent class calls in its constructor)
        super(SawyerPickPlaceEnvV2, self).__init__(
            hand_low=hand_low,
            hand_high=hand_high,
            render_mode=render_mode,
            camera_name=camera_name,
            camera_id=camera_id,
        )

        self.init_config: InitConfigDict = {
            "obj_init_angle": 0.3,
            "obj_init_pos": np.array([0, 0.6, 0.02]),
            "hand_init_pos": np.array([0, 0.6, 0.2]),
        }

        self.goal = np.array([0.1, 0.8, 0.2])

        self.obj_init_angle = self.init_config["obj_init_angle"]
        self.obj_init_pos = self.init_config["obj_init_pos"]
        self.hand_init_pos = self.init_config["hand_init_pos"]

        self._random_reset_space = Box(
            np.hstack((obj_low, goal_low)),
            np.hstack((obj_high, goal_high)),
            dtype=np.float64,
        )
        self.goal_space = Box(np.array(goal_low), np.array(goal_high), dtype=np.float64)

        self.num_resets = 0
        self.obj_init_pos = None
    
    def reset_model(self) -> npt.NDArray[np.float64]:
        """
        Overwrites the reset_model method of the parent class.

        This is done to modify the check on the distance between the goal and
        the object position. 
        """
        self._reset_hand()
        self._target_pos = self.goal.copy()
        self.obj_init_pos = self.fix_extreme_obj_pos(self.init_config["obj_init_pos"])
        self.obj_init_angle = self.init_config["obj_init_angle"]

        goal_pos = self._get_state_rand_vec()
        self._target_pos = goal_pos[3:]
        ##############################
        # MODIFICATION STARTS HERE
        ##############################
        while np.linalg.norm(goal_pos[:3] - self._target_pos[:3]) < 0.15:
            goal_pos = self._get_state_rand_vec()
            self._target_pos = goal_pos[3:]
        ##############################
        # ORIGINAL CODE
        ##############################
        # while np.linalg.norm(goal_pos[:2] - self._target_pos[:2]) < 0.15:
        #     goal_pos = self._get_state_rand_vec()
        #     self._target_pos = goal_pos[3:]
        self._target_pos = goal_pos[-3:]
        self.obj_init_pos = goal_pos[:3]
        self.init_tcp = self.tcp_center
        self.init_left_pad = self.get_body_com("leftpad")
        self.init_right_pad = self.get_body_com("rightpad")

        self._set_obj_xyz(self.obj_init_pos)
        self.model.site("goal").pos = self._target_pos
        return self._get_obs()
    
    def _get_quat_objects(self) -> npt.NDArray[Any]:
        """
        Overwrites the _get_quat_objects method of the parent class.

        This is done because the parent class uses a package that uses a 
        quaternion convention that is different from the one used by mujoco and 
        by spatialmath. 
        """
        ##############################
        # ORIGINAL CODE
        ##############################
        # return Rotation.from_matrix(
        #     self.data.geom("objGeom").xmat.reshape(3, 3)
        # ).as_quat()
        ##############################
        ##############################
        # REIMPLEMENTATION
        ##############################
        return SO3(
            self.data.geom("objGeom").xmat.reshape(3,3)
        ).UnitQuaternion().vec