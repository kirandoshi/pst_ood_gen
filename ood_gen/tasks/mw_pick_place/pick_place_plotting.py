from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import scipy.interpolate

def plot_error_over_is_distance(
        distance_to_target: npt.NDArray[np.float64],
        initial_states: npt.NDArray[np.float64],
        in_dist_interval: List[List[float]] | None,
        object_idx_slice: slice | None,
        plot_save_dir: Path) -> None:
    """
    Plot the error over the distance to the target.

    Parameters
    ----------
    distance_to_target : npt.NDArray[np.float64]
        Array containing the distance to the target for each episode.
    initial_states : npt.NDArray[np.float64]
        Array containing the initial states for each episode.
    in_dist_interval : List[List[float]] | None
        In distribution interval as defined in the PickPlaceDatasetConfig.
    object_idx_slice : slice | None
        Slice of the object index as defined in the PickPlaceDatasetConfig.
    plot_save_dir : Path
        Directory where the plot should be saved.
    """
    # 2D Plot of the initial state position in the x-y plane with the distance
    # to the target as a smooth color gradient
    fig, ax = plt.subplots()
    ax.set_aspect('equal')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Distance to target over initial state position')

    # Create a grid of points
    xi = np.linspace(initial_states[:, 0].min(), initial_states[:, 0].max(), 100)
    yi = np.linspace(initial_states[:, 1].min(), initial_states[:, 1].max(), 100)
    zi = scipy.interpolate.griddata(initial_states[:, :2], distance_to_target,
                                    (xi[None,:], yi[:,None]),
                                    method='linear')

    contour = ax.contourf(xi, yi, zi)
    fig.colorbar(contour, ax=ax, label='Distance to target')

    # Plot the in distribution region if available
    if in_dist_interval is not None:
        assert object_idx_slice is not None, 'Object index slice must be ' \
            'provided if in distribution interval is provided.'
        in_dist_box = in_dist_interval[object_idx_slice]
        in_dist_box_xy = in_dist_box[:2]

        # Plot the in distribution region
        in_dist_box_xy = np.array(in_dist_box_xy)

        # Plot a rectangle
        rect = plt.Rectangle((in_dist_box_xy[0][0], in_dist_box_xy[1][0]),
                            in_dist_box_xy[0][1] - in_dist_box_xy[0][0],
                            in_dist_box_xy[1][1] - in_dist_box_xy[1][0],
                            edgecolor='r', facecolor='none', label='In distribution region')
        ax.add_patch(rect)

    # Add legend outside of plot
    ax.legend(loc='upper left', bbox_to_anchor=(0.2, -0.5))

    plt.savefig(plot_save_dir / 'error_over_distance.png')

    return None