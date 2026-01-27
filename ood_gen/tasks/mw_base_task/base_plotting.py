from pathlib import Path
from typing import List
import copy

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import numpy.typing as npt
import scipy.interpolate

def plot_error_over_is_distance(
        distance_to_target: npt.NDArray[np.float64],
        initial_states: npt.NDArray[np.float64],
        in_dist_interval: List[List[float]] | None,
        object_idx_slice: slice | None,
        plot_save_dir: Path,
        color_extremes: list[float] | None = None,
        error_or_reward: bool = True,
        switch_sign_y_axis: bool = True,
        **kwargs) -> None:
    """
    Plot the error over the distance to the target.

    Parameters
    ----------
    distance_to_target : npt.NDArray[np.float64]
        Array containing the distance to the target for each episode.
    initial_states : npt.NDArray[np.float64]
        Array containing the initial states for each episode.
    in_dist_interval : List[List[float]] | None
        In distribution interval as defined in the GeneratorConfiguration.
    object_idx_slice : slice | None
        Slice of the object index as defined in the GeneratorConfiguration.
    plot_save_dir : Path
        Directory where the plot should be saved.
    color_extremes : list[float], optional
        List containing the color extremes for the plot. The first entry is the
        minimum value and the second entry is the maximum value. The default is
        None, they are set by the data automatically.
    error_or_reward : bool, optional
        Provides information if the data statistics provided are error values or
        reward values. If True, the data is error values. If False, the data is
        reward values. The default is True.
    switch_sign_y_axis : bool, optional
        Used to turn error into reward or vice versa. If True, the sign of the
        y axis is switched. The default is True.
    """
    ##################################################
    # Check the kwargs
    ##################################################
    legend = kwargs.get('legend', True)
    save_as_pdf = kwargs.get('save_as_pdf', False)
    ##################################################
    # 2D Plot of the initial state position in the x-y plane with the distance
    # to the target as a smooth color gradient
    fig, ax = plt.subplots()
    ax.set_aspect('equal')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    # ax.set_title('Distance to target over initial state position')

    colorbar_label = _error_or_reward_decider(
        error_or_reward, switch_sign_y_axis, 'Task Error',
        'Reward')

    if switch_sign_y_axis:
        # Make the error a reward
        plot_value = -distance_to_target
    else:
        # Keep the error as an error
        plot_value = distance_to_target

    # Create a grid of points
    xi = np.linspace(initial_states[:, 0].min(), initial_states[:, 0].max(), 
                     100)
    yi = np.linspace(initial_states[:, 1].min(), initial_states[:, 1].max(), 
                     100)
    zi = scipy.interpolate.griddata(initial_states[:, :2], plot_value,
                                    (xi[None,:], yi[:,None]),
                                    method='linear')

    # Set color extremes
    if color_extremes is None:
        set_vmin = np.min(plot_value)
        set_vmax = np.max(plot_value)
    else:
        set_vmin = color_extremes[0]
        set_vmax = color_extremes[1]
    
    # if np.max(plot_value) < set_vmax:
    #     set_vmax = np.max(plot_value)
    
    # if np.min(plot_value) > set_vmin:
    #     set_vmin = np.min(plot_value)

    levels = MaxNLocator(nbins=15).tick_values(set_vmin, set_vmax)

    contour = ax.contourf(xi, yi, zi,
                          levels=levels,
                          extend='both')
    fig.colorbar(contour, ax=ax, label=colorbar_label, orientation='horizontal')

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
                            edgecolor='r', facecolor='none', 
                            label='In distribution region')
        ax.add_patch(rect)

    # Add legend outside of plot
    if legend:
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.3),)

    # Save as png and pdf
    plt.savefig(plot_save_dir / 'error_over_distance.png')
    if save_as_pdf:
        plt.savefig(plot_save_dir / 'error_over_distance.pdf', format='pdf')

    return None

def _error_or_reward_decider(
        error_or_reward: bool,
        switch_sign_y_axis: bool,
        error_value: any,
        reward_value: any) -> any:
    """
    Basic helper - a bit ugly...
    """
    if error_or_reward:
        # Data is error
        if switch_sign_y_axis:
            # After switching sign, data is reward
            return reward_value
        else:
            return error_value
    else:
        # Data is reward
        if switch_sign_y_axis:
            # After switching sign, data is error
            return error_value
        else:
            return reward_value

def box_plot_reward_over_is_pos_1D(
    final_distance_to_target: npt.NDArray[np.float64],
    initial_state: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    main_dir: Path,
    in_dist_interval: list[list[float]] | None,
    out_dist_interval: list[list[float]] | None,
    object_idx_slice: slice | None,
    group_name: str | None = None,
    n_out_dist_bins: int = 25,
    **kwargs,
) -> None:
    ##################################################
    # Check the kwargs
    ##################################################
    legend = kwargs.get('legend', True)
    save_as_pdf = kwargs.get('save_as_pdf', False)
    ##################################################

    ##################################################
    # Bin the data
    ##################################################
    # Compute the x and y half bin size based on the number of bins
    # x
    in_dist_box = in_dist_interval[object_idx_slice]
    out_dist_box = out_dist_interval[object_idx_slice]
    length_in_dist_x = in_dist_box[0][1] - in_dist_box[0][0]
    centre_in_dist_x = (in_dist_box[0][1] + in_dist_box[0][0]) / 2
    length_out_dist_x = out_dist_box[0][1] - out_dist_box[0][0]
    diff_x = length_out_dist_x - length_in_dist_x
    x_bin_size = diff_x / n_out_dist_bins
    x_bin_half_size = x_bin_size / 2
    # y
    length_in_dist_y = in_dist_box[1][1] - in_dist_box[1][0]
    centre_in_dist_y = (in_dist_box[1][1] + in_dist_box[1][0]) / 2
    length_out_dist_y = out_dist_box[1][1] - out_dist_box[1][0]
    diff_y = length_out_dist_y - length_in_dist_y
    y_bin_size = diff_y / n_out_dist_bins
    y_bin_half_size = y_bin_size / 2
    
    # Bin the error data based on the distance to the target
    error_data = _bin_data_rectangle(
        initial_state[:, :2], 
        final_distance_to_target,
        bin_half_size_x=x_bin_half_size,
        bin_half_size_y=y_bin_half_size,
        in_dist_rect_center=np.array([centre_in_dist_x, centre_in_dist_y]),
        in_dist_rect_size=np.array([length_in_dist_x, length_in_dist_y]),
        n_bins=n_out_dist_bins)
    
    # Ensure that the outer rectangle is equal to the out_dist_interval
    # outer_rectangle_final = error_data['outer_rectangles']
    # Check that all datapoints are assigned to a bin
    assert (np.sum(error_data['number_of_entries_per_bin']) 
            == len(final_distance_to_target)), (
                'Not all datapoints are assigned to a bin.')

    ##################################################
    # Plot the results as a box plots
    ##################################################
    _, ax = plt.subplots(1, 1)

    separated_data_dist = error_data['allocated_values_bin']

    # Construct x axis labels
    # First entry is in distribution, the rest is out distribution
    # The axis is a normalized initial state distance to in distribution
    x = np.linspace(0, 1, n_out_dist_bins+1)
    
    # X axis is distance to target
    bplot = ax.boxplot(separated_data_dist,
                  positions=x, widths=0.6*(1/n_out_dist_bins),
                  manage_ticks=False, flierprops=dict(marker='_', markersize=3),
                  patch_artist=True)
    # Fill with colors
    for patch in bplot['boxes']:
        patch.set_facecolor('lightblue')
    # Make y axis log scale
    # ax.set_yscale('log')

    # Plot in_dist_interval outer border if available
    ax.axvline((x[1]-x[0])/2, color='black', linestyle='--',
                   label='In-distribution border')

    ax.set_xlabel('Normalized Distance to In-Distribution Border')
    ax.set_ylabel('Task Error (Distance to Target)')
    ax.set_title('Task Error Statistics over Obj IS Distance to Target')

    if legend:
        ax.legend()

    save_path = main_dir / 'error_over_distance_1D_box_plots.png'
    plt.savefig(save_path)
    # Save as pdf
    if save_as_pdf:
        plt.savefig(main_dir / 'error_over_distance_1D_box_plots.pdf', 
                    format='pdf')

    return None

def multi_group_median_iqr_error_plot_over_is_pos_1D(
        final_distance_to_target_groups: dict[str, np.ndarray],
        initial_state_distance_to_target_groups: dict[str, np.ndarray],
        in_dist_interval_dict: dict[list[int]],
        out_dist_interval_dict: dict[list[int]],
        object_idx_slice_dict: dict[slice],
        main_dir: Path,
        n_out_dist_bins: int = 10,
        y_plot_lims: list = [0, 10],
        error_or_reward: bool = True,
        **kwargs) -> None:
    """
    Plot the error over the distance to the target for the evaluation results as
    a median and IQR plot.

    Parameters
    ----------
    final_distance_to_target_groups : dict[str, np.ndarray]
        Dictionary with the group name as key and the numpy array of the final 
        distance to the target as value.
    initial_state_distance_to_target_groups : dict[str, np.ndarray]
        Dictionary with the group name as key and the numpy array of the initial 
        state distance to the target as value.
    in_dist_interval_dict : dict[list[int]]
        Dictionary with the group name as key and the in distribution interval 
        as value.
    out_dist_interval_dict : dict[list[int]]
        Dictionary with the group name as key and the out distribution interval
        as value.
    object_idx_slice_dict : dict[slice]
        Dictionary with the group name as key and the object index slice as
        value.
    main_dir : Path
        Path to the main directory.
    n_out_dist_bins : int, optional
        Number of out distribution bins. The default is 10.
    y_plot_lims : list, optional
        Y axis limits. The default is [0, 10].
    error_or_reward : bool, optional
        Controls if the y axis is labled as an error or as a reward. If True, 
        the plot is for error. If False, the plot is for reward. The default is 
        True.
    """
    ##################################################
    # Check the kwargs
    ##################################################
    legend = kwargs.get('legend', True)
    save_as_pdf = kwargs.get('save_as_pdf', False)
    ##################################################

    # Define plot
    _, ax = plt.subplots(1, 1)
    plot_in_dist_border = True
    # Loop over the groups and populate the plot
    for group_name in final_distance_to_target_groups.keys():
        ax = _median_iqr_error_plot_over_is_pos_1D_inner(
            final_distance_to_target_groups[group_name],
            initial_state_distance_to_target_groups[group_name],
            ax,
            group_name,
            in_dist_interval_dict[group_name],
            out_dist_interval_dict[group_name],
            object_idx_slice_dict[group_name],
            n_out_dist_bins,
            plot_in_dist_border=plot_in_dist_border,
        )
        if plot_in_dist_border:
            plot_in_dist_border = False
    
    # Final plot settings
    ax.set_ylim(y_plot_lims)

    ax.set_xlabel('Normalized Distance to In-Distribution Border [-]')
    if error_or_reward:
        ax.set_ylabel('Task Error (Distance to Target in [m])')
    else:
        ax.set_ylabel('Task Reward [-]')
    # ax.set_title('Task Error Statistics over Obj IS Distance to Target')
    if legend:
        ax.legend()

    save_path = main_dir / 'error_over_distance_1D_median_iqr.png'
    plt.savefig(save_path)
    # Save as pdf
    if save_as_pdf:
        plt.savefig(main_dir / 'error_over_distance_1D_median_iqr.pdf',
                format='pdf')
    
    return None

def multi_group_per_seed_avg_dev_error_plot_over_is_pos_1D(
        final_distance_to_target_groups: dict[str, list[np.ndarray]],
        initial_state_distance_to_target_groups: dict[str, list[np.ndarray]],
        in_dist_interval_dict: dict[list[int]],
        out_dist_interval_dict: dict[list[int]],
        object_idx_slice_dict: dict[slice],
        main_dir: Path,
        per_bin_avg_type: str,
        n_out_dist_bins: int = 10,
        y_plot_lims: list = [0, 10],
        error_or_reward: bool = True,
        switch_sign_y_axis: bool = True,
        title: str | None = None,
        **kwargs) -> None:
    """
    Compute the average error for each distance bin for every seed and plot the
    mean and standard deviation of this average error.
    The average error can be computed as the median or the mean.

    Parameters
    ----------
    final_distance_to_target_groups : dict[str, list[np.ndarray]]
        Dictionary with the group name as key and a list of numpy arrays of the
        final distance to the target as value, where each list element is a
        the result of a different seed.
    initial_state_distance_to_target_groups : dict[str, list[np.ndarray]]
        Dictionary with the group name as key and a list of numpy arrays of the
        initial state distance to the target as value, where each list element 
        is a the result of a different seed (but the initial states are the
        same for all seeds).
    in_dist_interval_dict : dict[list[int]]
        Dictionary with the group name as key and the in distribution interval 
        as value.
    out_dist_interval_dict : dict[list[int]]
        Dictionary with the group name as key and the out distribution interval
        as value.
    object_idx_slice_dict : dict[slice]
        Dictionary with the group name as key and the object index slice as
        value.
    main_dir : Path
        Path to the main directory.
    per_bin_avg_type : str
        Type of average to compute per bin. Can be 'median' or 'mean'.
    n_out_dist_bins : int, optional
        Number of out distribution bins. The default is 10.
    y_plot_lims : list, optional
        Y axis limits. The default is [0, 10].
    error_or_reward : bool, optional
        Provides information if the data statistics provided are error values or
        reward values. If True, the data is error values. If False, the data is
        reward values. The default is True.
    switch_sign_y_axis : bool, optional
        Used to turn error into reward or vice versa. If True, the sign of the
        y axis is switched. The default is True.
    title : str | None, optional
        Title of the plot. The default is None.
    """
    ##################################################
    # Check the kwargs
    ##################################################
    legend = kwargs.get('legend', True)
    save_as_pdf = kwargs.get('save_as_pdf', False)
    ##################################################

    # Define plot
    _, ax = plt.subplots(1, 1)
    plot_in_dist_border = False
    # Loop over the groups and populate the plot
    for group_name in final_distance_to_target_groups.keys():
        binning_config = _compute_rect_vals_from_dist_intervals(
            in_dist_interval_dict[group_name],
            out_dist_interval_dict[group_name],
            object_idx_slice_dict[group_name],
            n_out_dist_bins)

        _per_seed_avg_std_error_plot_over_is_pos_1D_inner(
            final_distance_to_target_groups[group_name],
            initial_state_distance_to_target_groups[group_name],
            binning_config,
            ax,
            group_name,
            n_out_dist_bins,
            per_bin_avg_type=per_bin_avg_type,
            plot_in_dist_border=plot_in_dist_border,
            switch_sign_y_axis=switch_sign_y_axis,
            title=title)
        if plot_in_dist_border:
            plot_in_dist_border = False
        if title is not None:
            title = None
    
    # Final plot settings
    ax.set_ylim(y_plot_lims)

    ax.set_xlabel('Distance to in-distribution manifold')

    # Set the y axis label based on the error_or_reward and switch_sign_y_axis
    if error_or_reward:
        # Data is error
        if switch_sign_y_axis:
            # After switching sign, data is reward
            ax.set_ylabel('Reward')
        else:
            ax.set_ylabel('Task Error (Distance to Target in [m])')
    else:
        # Data is reward
        if switch_sign_y_axis:
            # After switching sign, data is error
            ax.set_ylabel('Task Error (Distance to Target in [m])')
        else:
            ax.set_ylabel('Reward')

    if legend:
        ax.legend()

    save_path = main_dir / 'error_over_distance_1D_per_seed_stats_mean_std.png'
    plt.savefig(save_path)
    # Save as pdf
    if save_as_pdf:
        plt.savefig(main_dir / 
                    'error_over_distance_1D_per_seed_stats_mean_std.pdf', 
                    format='pdf')
    
    return None

def _per_seed_avg_std_error_plot_over_is_pos_1D_inner(
    final_distance_to_target: list[npt.NDArray],
    initial_state: list[npt.NDArray],
    binning_config: dict[str, float],
    ax: plt.Axes,
    group_name: str,
    n_out_dist_bins: int = 10,
    per_bin_avg_type: str = 'mean',
    plot_in_dist_border: bool = False,
    switch_sign_y_axis: bool = True,
    title: str | None = None) -> plt.Axes:
    """
    Compute the average error for each distance bin for every seed and plot the
    mean and standard deviation of this average error.
    The average error can be computed as the median or the mean.

    Parameters
    ----------
    final_distance_to_target : list[npt.NDArray]
        List of numpy arrays containing the final distance to the target for 
        each seed.
    initial_state : list[npt.NDArray]
        List of numpy arrays containing the initial states for each seed. (The
        initial states should the same for all seeds, but this is not checked.)
    binning_config : dict[str, float]
        Dictionary containing the binning configuration for rectangle binning.
        (To be computed with _compute_rect_vals_from_dist_intervals.)
    ax : plt.Axes
        Axis to plot to.
    group_name : str
        Name of the group.
    n_out_dist_bins : int, optional
        Number of out distribution bins. The default is 10.
    per_bin_avg_type : str, optional
        Type of average to compute per bin. Can be 'median' or 'mean'. The 
        default is 'mean'.
    plot_in_dist_border : bool, optional
        If True, the in distribution border is plotted. The default is False.
    switch_sign_y_axis : bool, optional
        Used to turn error into reward or vice versa. If True, the sign of the 
        y axis is switched. The default is True.

    Returns
    -------
    plt.Axes
        Axis with the plot.
    """
    ##################################################
    # Bin the data per seed
    ##################################################
    error_data_per_seed = []
    for final_distance_to_target_el, initial_state_el in zip(
            final_distance_to_target, initial_state):
        error_data = _bin_data_rectangle(
            initial_state_el[:, :2], 
            final_distance_to_target_el,
            bin_half_size_x=binning_config['x_bin_half_size'],
            bin_half_size_y=binning_config['y_bin_half_size'],
            in_dist_rect_center=np.array(
                [binning_config['centre_in_dist_x'], 
                 binning_config['centre_in_dist_y']]),
            in_dist_rect_size=np.array(
                [binning_config['length_in_dist_x'], 
                 binning_config['length_in_dist_y']]),
            n_bins=n_out_dist_bins)
        # Ensure that the outer rectangle is equal to the out_dist_interval
        # outer_rectangle_final = error_data['outer_rectangles']
        # Check that all datapoints are assigned to a bin
        assert (np.sum(error_data['number_of_entries_per_bin']) 
                == len(final_distance_to_target_el)), (
                    'Not all datapoints are assigned to a bin.')
        error_data_per_seed.append(error_data)
    
    ##################################################
    # Plot to axis
    ##################################################

    # Construct x axis labels
    # First entry is in distribution, the rest is out distribution
    # The axis is a normalized initial state distance to in distribution
    x = np.linspace(0, 1, n_out_dist_bins+1)
    
    if plot_in_dist_border:
        ax.axvline((x[1]-x[0])/2, color='black', linestyle='--',
                   label='In-distribution border')
        
    # Compute the per seed average
    avg_values = []
    for err_data_p_seed in error_data_per_seed:
        avg_values_per_seed = []
        separated_data_dist = err_data_p_seed['allocated_values_bin']
        for data_packet in separated_data_dist:
            if per_bin_avg_type == 'median':
                avg = np.percentile(data_packet, 50)
            elif per_bin_avg_type == 'mean':
                avg = np.mean(data_packet)
            else:
                raise ValueError(f'Unknown average type {per_bin_avg_type}.')
            avg_values_per_seed.append(avg)
        avg_values.append(np.array(avg_values_per_seed))
    
    # Make arrays
    avg_values = np.array(avg_values)

    # Get the mean and std for each bin
    mean = np.mean(avg_values, axis=0)
    std = np.std(avg_values, axis=0)

    if switch_sign_y_axis:
        mean = -mean

    ax.plot(x, mean, label=group_name)
    ax.fill_between(x, mean-std, mean+std, alpha=0.3)

    # Set title
    if title is not None:
        ax.set_title(title)
    return None

def _median_iqr_error_plot_over_is_pos_1D_inner(
    final_distance_to_target: npt.NDArray[np.float64],
    initial_state: npt.NDArray[np.float64],
    ax: plt.Axes,
    group_name: str,
    in_dist_interval: list[list[float]] | None,
    out_dist_interval: list[list[float]] | None,
    object_idx_slice: slice | None,
    n_out_dist_bins: int = 25,
    plot_in_dist_border: bool = False,) -> plt.Axes:
    ##################################################
    # Bin the data
    ##################################################
    # Compute the x and y half bin size based on the number of bins
    # x
    binning_config = _compute_rect_vals_from_dist_intervals(
            in_dist_interval, out_dist_interval, object_idx_slice, 
            n_out_dist_bins)
    
    # Bin the error data based on the distance to the target
    error_data = _bin_data_rectangle(
        initial_state[:, :2], 
        final_distance_to_target,
        bin_half_size_x=binning_config['x_bin_half_size'],
        bin_half_size_y=binning_config['y_bin_half_size'],
        in_dist_rect_center=np.array(
            [binning_config['centre_in_dist_x'], 
             binning_config['centre_in_dist_y']]),
        in_dist_rect_size=np.array(
            [binning_config['length_in_dist_x'], 
             binning_config['length_in_dist_y']]),
        n_bins=n_out_dist_bins)
    
    # Ensure that the outer rectangle is equal to the out_dist_interval
    # outer_rectangle_final = error_data['outer_rectangles']
    # Check that all datapoints are assigned to a bin
    assert (np.sum(error_data['number_of_entries_per_bin']) 
            == len(final_distance_to_target)), (
                'Not all datapoints are assigned to a bin.')

    ##################################################
    # Plot to axis
    ##################################################
    separated_data_dist = error_data['allocated_values_bin']

    # Construct x axis labels
    # First entry is in distribution, the rest is out distribution
    # The axis is a normalized initial state distance to in distribution
    x = np.linspace(0, 1, n_out_dist_bins+1)
    
    if plot_in_dist_border:
        ax.axvline((x[1]-x[0])/2, color='black', linestyle='--',
                   label='In-distribution border')

    # Get the median and IQR for each bin
    median = []
    q1 = []
    q3 = []
    for data_packet in separated_data_dist:
        median.append(np.percentile(data_packet, 50))
        q1.append(np.percentile(data_packet, 25))
        q3.append(np.percentile(data_packet, 75))

    # Make arrays
    median = np.array(median)
    q1 = np.array(q1)
    q3 = np.array(q3)

    ax.plot(x, median, label=group_name)
    ax.fill_between(x, q1, q3, alpha=0.3)

    return ax

def _compute_rect_vals_from_dist_intervals(
        in_dist_interval: list[list[float]],
        out_dist_interval: list[list[float]],
        object_idx_slice: slice,
        n_out_dist_bins: int) -> dict[str, float]:
    """
    Compute the rectangle binning configuration based on the in and out
    distribution intervals.

    Parameters
    ----------
    in_dist_interval : list[list[float]]
        In distribution interval as defined in the GeneratorConfiguration.
    out_dist_interval : list[list[float]]
        Out distribution interval as defined in the GeneratorConfiguration.
    object_idx_slice : slice
        Slice of the object index as defined in the GeneratorConfiguration.
    n_out_dist_bins : int
        Number of out distribution bins.
    """
    # Compute the x and y half bin size based on the number of bins
    # x
    in_dist_box = in_dist_interval[object_idx_slice]
    out_dist_box = out_dist_interval[object_idx_slice]
    length_in_dist_x = in_dist_box[0][1] - in_dist_box[0][0]
    centre_in_dist_x = (in_dist_box[0][1] + in_dist_box[0][0]) / 2
    length_out_dist_x = out_dist_box[0][1] - out_dist_box[0][0]
    diff_x = length_out_dist_x - length_in_dist_x
    x_bin_size = diff_x / n_out_dist_bins
    x_bin_half_size = x_bin_size / 2
    # y
    length_in_dist_y = in_dist_box[1][1] - in_dist_box[1][0]
    centre_in_dist_y = (in_dist_box[1][1] + in_dist_box[1][0]) / 2
    length_out_dist_y = out_dist_box[1][1] - out_dist_box[1][0]
    diff_y = length_out_dist_y - length_in_dist_y
    y_bin_size = diff_y / n_out_dist_bins
    y_bin_half_size = y_bin_size / 2

    return {
        'x_bin_half_size': x_bin_half_size,
        'y_bin_half_size': y_bin_half_size,
        'centre_in_dist_x': centre_in_dist_x,
        'centre_in_dist_y': centre_in_dist_y,
        'length_in_dist_x': length_in_dist_x,
        'length_in_dist_y': length_in_dist_y,
    }

def _bin_data_rectangle(
        sample_key: npt.NDArray[np.float64],
        sample_value: npt.NDArray[np.float64],
        bin_half_size_x: float,
        bin_half_size_y: float,
        in_dist_rect_center: npt.NDArray[np.float64],
        in_dist_rect_size: npt.NDArray[np.float64],
        n_bins,) -> dict[str, any]:
    """
    Bin the data based on a rectangle donut shape.

    The first bin is the in distribution rectangle. The rest of the bins are
    created by increasing the size of the outer rectangle. The outer rectangle
    is increased by the size of the 2*bin_half_size in x and y direction.

    Parameters
    ----------
    sample_key : npt.NDArray[np.float64]
        Array containing the key values according to which the sample value is 
        to be binned.
    sample_value : npt.NDArray[np.float64]
        Array containing the values to be binned.
    bin_half_size_x : float
        Half size of the bin in x direction.
    bin_half_size_y : float
        Half size of the bin in y direction.
    in_dist_rect_center : npt.NDArray[np.float64]
        Center of the in distribution rectangle.
    in_dist_rect_size : npt.NDArray[np.float64]
        Size of the in distribution rectangle.
    n_bins : int
        Number of bins to create.
    """

    # Initialize the donut defining rectangles
    outer_rec = Rectangle(
        low=in_dist_rect_center - in_dist_rect_size / 2,
        high=in_dist_rect_center + in_dist_rect_size / 2)
    inner_rec = None
    
    # Initialize the containers for the binned data
    mean_value_bin = []
    std_value_bin = []
    allocated_values_bin = []
    current_outer_rec = []
    number_of_entries_per_bin = []
    assigned_to_a_bin_cont = np.zeros_like(sample_value, dtype=bool)

    debug = False
    if debug:
        _, ax = plt.subplots()

    # Loop over the bins
    max_iterations = n_bins + 1
    for i in range(max_iterations):
        # Outside of the inner rectangle and inside the outer rectangle
        if inner_rec is None:
            mask = outer_rec.contains(sample_key)
        else:
            mask = np.logical_and(
                np.logical_not(inner_rec.contains_strict(sample_key)),
                outer_rec.contains(sample_key))
            
        current_selection = sample_value[mask]
        if len(current_selection) == 0:
            mean_value_bin.append(0)
            std_value_bin.append(0)
            allocated_values_bin.append([0])
        else:
            mean_value_bin.append(np.mean(current_selection))
            std_value_bin.append(np.std(current_selection))
            allocated_values_bin.append(current_selection)
        
        # Append the current bin container
        current_outer_rec.append(outer_rec)

        # Count the number of entries in the bin
        number_of_entries_per_bin.append(len(current_selection))

        # Assign the data to a bin
        assigned_to_a_bin_cont[mask] = True

        if debug:
            outer_rec.plot(ax, i)
            if inner_rec is not None:
                inner_rec.plot(ax, i, ec='red')

        # Update the rectangles
        if i < max_iterations - 1:
            inner_rec = copy.deepcopy(outer_rec)
            outer_rec.low -= np.array([bin_half_size_x, bin_half_size_y])
            outer_rec.high += np.array([bin_half_size_x, bin_half_size_y])
    
    # Check that there is no data outside of the outer rectangle
    assert outer_rec.contains(sample_key).all(), 'Data outside of the outer ' \
        'rectangle.'
    
    assert assigned_to_a_bin_cont.all(), 'Not all data is assigned to a bin.'

    out_dict = dict()
    out_dict['allocated_values_bin'] = allocated_values_bin
    out_dict['mean_value_bin'] = np.array(mean_value_bin)
    out_dict['std_value_bin'] = np.array(std_value_bin)
    out_dict['bin_size_x'] = bin_half_size_x
    out_dict['bin_size_y'] = bin_half_size_y
    out_dict['number_of_entries_per_bin'] = number_of_entries_per_bin
    out_dict['outer_rectangles'] = current_outer_rec

    if debug:
        ax.legend()
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(0, 1)
        plt.savefig('/home/kiran/debug/rectangle_bins.png')

    return out_dict

class Rectangle:
    def __init__(
            self, low: npt.NDArray[np.float64], high: npt.NDArray[np.float64]):
        self.low = low
        self.high = high

        return None
    
    def __repr__(self) -> str:
        return f'Rectangle(low={self.low}, high={self.high})'

    def contains(
            self, points: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
        """
        Determines if 2D points are inside a given rectangle.
        """
        # Check that the points are 2D
        assert points.shape[1] == 2, 'Points must be 2D.'
        x, y = points[:, 0], points[:, 1]

        # Check if points are within the rectangle
        inside_x = (x >= self.low[0]) & (x <= self.high[0])
        inside_y = (y >= self.low[1]) & (y <= self.high[1])

        # Combine the conditions
        inside = inside_x & inside_y

        return inside
    
    def contains_strict(
            self, points: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
        """
        Determines if 2D points are strictly inside a given rectangle.
        """
        # Check that the points are 2D
        assert points.shape[1] == 2, 'Points must be 2D.'
        x, y = points[:, 0], points[:, 1]

        # Check if points are within the rectangle
        inside_x = (x > self.low[0]) & (x < self.high[0])
        inside_y = (y > self.low[1]) & (y < self.high[1])

        # Combine the conditions
        inside = inside_x & inside_y

        return inside
    
    def plot(
            self, 
            ax: plt.Axes,
            n: int,
            ec: str = 'black') -> None:
        """
        Plot the rectangle.
        """
        # Plot a rectangle
        rect = plt.Rectangle((self.low[0], self.low[1]),
                            self.high[0] - self.low[0],
                            self.high[1] - self.low[1], 
                            facecolor='none',
                            edgecolor=ec,
                            label=f'Rec Bin {n}')
        
        ax.add_patch(rect)

        return None