from typing import Any

import numpy.typing as npt
from spatialmath import SO3

from metaworld.envs.mujoco.sawyer_xyz.v2.sawyer_assembly_peg_v2 \
    import SawyerNutAssemblyEnvV2
# from metaworld.envs.mujoco.sawyer_xyz.sawyer_xyz_env import RenderMode

class SawyerNutAssemblyEnvV2Modified(SawyerNutAssemblyEnvV2):
    """
    Modifications to the SawyerNutAssemblyEnvV2 class. Done in this class to 
    avoid modifying the original class.
    """
    def __init__(
        self,
        render_mode: str | None = None,
        camera_name: str | None = None,
        camera_id: int | None = None,
    ) -> None:
        # Just call the constructor of the parent class for now
        super().__init__(
            render_mode=render_mode,
            camera_name=camera_name,
            camera_id=camera_id,
        )
        return None