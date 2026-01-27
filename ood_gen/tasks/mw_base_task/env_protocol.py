from typing import Protocol, Any, SupportsFloat

import numpy as np
import numpy.typing as npt

from metaworld.types import Task

class ModifiedMWEnv(Protocol):
    """
    Protocol for the modified metaworld environment classes.
    """
    def step(
            self, 
            action: npt.NDArray[np.float32]
        ) -> tuple[npt.NDArray[np.float64], SupportsFloat, bool, bool, dict[str, Any]]:
        """
        Step function for the environment.
        """
        ...
    
    def reset(
            self, 
            seed: int | None = None, 
            options: dict[str, Any] | None = None
        ) -> tuple[npt.NDArray[np.float64], dict[str, Any]]:
        """
        Reset function for the environment.
        """
        ...
    
    def render(self) -> np.ndarray | None:
        """
        Render function for the environment.
        """
        ...
    
    def set_task(self, task: Task) -> None:
        """
        Set the task for the environment.
        """
        ...