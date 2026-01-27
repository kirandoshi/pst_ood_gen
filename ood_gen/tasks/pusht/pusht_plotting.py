from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import numpy.typing as npt
import scipy.interpolate

def _bin_data(
        sample_key: npt.NDArray[np.float64],
        sample_value: npt.NDArray[np.float64],
        in_dist_size: float,
        n_bins: int = 10,) -> dict[str, any]:
    """
    Bin the data based on the key values.

    Parameters
    ----------
    sample_key : npt.NDArray[np.float64]
        Array containing the key values according to which the sample value is 
        to be binned.
    sample_value : npt.NDArray[np.float64]
        Array containing the values to be binned.
    bin_size : int, optional
        Size of the bins
    
    Returns
    -------
    dict[str, npt.NDArray[np.float64]]
        Dictionary containing the following
        - key_bins : npt.NDArray[np.float64]
            Bins of the key values
        - allocated_values_bin : list[npt.NDArray[np.float64]]
            List of the values allocated to each bin
        - mean_value_bin : npt.NDArray[np.float64]
            Mean value of the sample_value for each bin
        - std_value_bin : npt.NDArray[np.float64]
            Standard deviation of the sample_value for each bin
    """
    
    # Calculate the mean task error for each distance bin
    # Max value of the bin 
    max_key = np.ceil(np.max(sample_key))
    
    # Create the bins
    key_bins_ood = np.linspace(in_dist_size, max_key, n_bins + 1)
    key_bins = np.concatenate((np.array([0]), key_bins_ood))

    # Initialize the containers for the mean and std values for each bin
    mean_value_bin = []
    std_value_bin = []
    allocated_values_bin = []
    number_of_entries_per_bin = []
    assigned_to_a_bin_cont = np.zeros_like(sample_value, dtype=bool)

    for i in range(len(key_bins) - 1):
        mask = ((sample_key >= key_bins[i]) & (sample_key < key_bins[i + 1]))
        current_selection = sample_value[mask]
        if len(current_selection) == 0:
            mean_value_bin.append(0)
            std_value_bin.append(0)
            allocated_values_bin.append([0])
        else:
            mean_value_bin.append(np.mean(current_selection))
            std_value_bin.append(np.std(current_selection))
            allocated_values_bin.append(current_selection)
        
        # Count the number of entries in the bin
        number_of_entries_per_bin.append(len(current_selection))

        # Assign the data to a bin
        assigned_to_a_bin_cont[mask] = True
    
    assert assigned_to_a_bin_cont.all(), 'Not all data is assigned to a bin.'
    
    out_dict = dict()
    out_dict['key_bins'] = key_bins
    out_dict['allocated_values_bin'] = allocated_values_bin
    out_dict['mean_value_bin'] = np.array(mean_value_bin)
    out_dict['std_value_bin'] = np.array(std_value_bin)
    out_dict['number_of_entries_per_bin'] = number_of_entries_per_bin

    return out_dict

def box_plot_abs_error_over_is_pos_1D(
    final_distance_to_target: npt.NDArray[np.float64],
    initial_state_distance_to_target: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    main_dir: Path,
    in_dist_interval: list[float] | None,
    group_name: str | None = None,
    n_out_dist_bins: int = 10,
    **kwargs,
) -> None:
    ##################################################
    # Check the kwargs
    ##################################################
    legend = kwargs.get('legend', True)
    save_as_pdf = kwargs.get('save_as_pdf', False)
    ##################################################
    # Bin the data
    ##################################################
    # Bin the error data based on the distance to the target
    error_data = _bin_data(initial_state_distance_to_target, 
                           final_distance_to_target,
                           in_dist_interval[1],
                           n_bins=n_out_dist_bins)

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
    ax.set_ylim([0, 750])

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

def median_iqr_error_plot_over_is_pos_1D_inner(
        final_distance_to_target: npt.NDArray[np.float64],
        initial_state_distance_to_target: npt.NDArray[np.float64],
        ax: plt.Axes,
        group_name: str,
        in_dist_interval: list[float] | None,
        n_out_dist_bins: int = 10,
        plot_in_dist_border: bool = False,
) -> plt.Axes:
    ##################################################
    # Bin the data
    ##################################################
    # Bin the error data based on the distance to the target
    error_data = _bin_data(initial_state_distance_to_target, 
                           final_distance_to_target,
                           in_dist_interval[1],
                           n_bins=n_out_dist_bins)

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

def per_seed_avg_std_error_plot_over_is_pos_1D_inner(
        final_distance_to_target: list[npt.NDArray],
        initial_state_distance_to_target: list[npt.NDArray],
        ax: plt.Axes,
        group_name: str,
        in_dist_interval: list[float] | None,
        n_out_dist_bins: int = 10,
        per_bin_avg_type: str = 'mean',
        plot_in_dist_border: bool = False,
        make_error_to_reward: bool = True,
        title: str | None = None) -> plt.Axes:
    """
    Compute the average error for each distance bin for every seed and plot the
    mean and standard deviation of this average error.
    The average error can be computed as the median or the mean.

    Parameters
    ----------
    final_distance_to_target : list[npt.NDArray]
        List of arrays containing the final distance to the target for each 
        seed.
    initial_state_distance_to_target : list[npt.NDArray]
        List of arrays containing the initial state distance to the target for 
        each seed. (The initial state distances should the same for all seeds, 
        but this is not checked.)
    ax : plt.Axes
        Axis to plot to.
    group_name : str
        Name of the group.
    in_dist_interval : list[float] | None
        In distribution interval as defined in the GeneratorConfiguration.
        The first element is the inner radius, the second element is the outer
        radius.
    n_out_dist_bins : int, optional
        Number of bins for the out distribution. The in distribution is the 
        first bin. The default is 10.
    per_bin_avg_type : str, optional
        Type of average to compute for each bin. Can be 'median' or 'mean'.
        The default is 'mean'.
    plot_in_dist_border : bool, optional
        Plot the in distribution border. The default is False.
    make_error_to_reward : bool, optional
        The basic statistics are reported as an error. If True, make the error
        values reward values by multiplying by -1. The default is True.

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
            final_distance_to_target, initial_state_distance_to_target):
        error_data = _bin_data(initial_state_el, 
                               final_distance_to_target_el,
                               in_dist_interval[1],
                               n_bins=n_out_dist_bins)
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

    # Get the mean and std over the seeds
    mean = np.mean(avg_values, axis=0)
    std = np.std(avg_values, axis=0)

    # Make y values negative to invert error values
    if make_error_to_reward:
        mean = -mean

    ax.plot(x, mean, label=group_name)
    ax.fill_between(x, mean-std, mean+std, alpha=0.3)

    if title is not None:
        ax.set_title(title)

    return ax

def per_seed_avg_std_error_data(
    final_distance_to_target: list[npt.NDArray],
    initial_state_distance_to_target: list[npt.NDArray],
    in_dist_interval: list[float] | None,
    n_out_dist_bins: int = 10,
    per_bin_avg_type: str = 'mean',
    make_error_to_reward: bool = True,) -> tuple[npt.NDArray[np.float64], 
                                                 npt.NDArray[np.float64]]:
    """
    Compute the average error for each distance bin for every seed and return 
    the mean and standard deviation of this average error.
    The average error can be computed as the median or the mean.

    Parameters
    ----------
    final_distance_to_target : list[npt.NDArray]
        List of arrays containing the final distance to the target for each 
        seed.
    initial_state_distance_to_target : list[npt.NDArray]
        List of arrays containing the initial state distance to the target for 
        each seed. (The initial state distances should the same for all seeds, 
        but this is not checked.)
    in_dist_interval : list[float] | None
        In distribution interval as defined in the GeneratorConfiguration.
        The first element is the inner radius, the second element is the outer
        radius.
    n_out_dist_bins : int, optional
        Number of bins for the out distribution. The in distribution is the 
        first bin. The default is 10.
    per_bin_avg_type : str, optional
        Type of average to compute for each bin. Can be 'median' or 'mean'.
        The default is 'mean'.
    make_error_to_reward : bool, optional
        The basic statistics are reported as an error. If True, make the error
        values reward values by multiplying by -1. The default is True.
    """
    ##################################################
    # Bin the data per seed
    ##################################################
    error_data_per_seed = []
    for final_distance_to_target_el, initial_state_el in zip(
            final_distance_to_target, initial_state_distance_to_target):
        error_data = _bin_data(initial_state_el, 
                               final_distance_to_target_el,
                               in_dist_interval[1],
                               n_bins=n_out_dist_bins)
        error_data_per_seed.append(error_data)
    
    ##################################################
    # Compute the per seed average 
    ##################################################
    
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

    # Get the mean and std over the seeds
    mean = np.mean(avg_values, axis=0)
    std = np.std(avg_values, axis=0)

    # Make y values negative to invert error values
    if make_error_to_reward:
        mean = -mean
    
    return mean, std

def plot_error_over_is_distance(
        distance_to_target: npt.NDArray[np.float64],
        initial_states: npt.NDArray[np.float64],
        in_dist_interval_radii: list[float] | None,
        in_dist_centre: npt.NDArray[np.float64] | None,
        plot_save_dir: Path,
        make_error_to_reward: bool = True,
        **kwargs) -> None:
    """
    Plot the error over the distance to the target.

    Parameters
    ----------
    distance_to_target : npt.NDArray[np.float64]
        Array containing the distance to the target for each episode.
    initial_states : npt.NDArray[np.float64]
        Array containing the initial states for each episode.
    in_dist_interval_radii : list[float] | None
        In distribution interval as defined in the GeneratorConfiguration.
        The first element is the inner radius, the second element is the outer
        radius.
    in_dist_centre : npt.NDArray[np.float64] | None
        Centre of the in distribution interval as defined in the
        GeneratorConfiguration.
        2D array with the x and y coordinates of the centre.
    object_idx_slice : slice | None
        Slice of the object index as defined in the GeneratorConfiguration.
    plot_save_dir : Path
        Directory where the plot should be saved.
    make_error_to_reward : bool, optional
        The basic statistics are reported as an error. If True, make the error
        values reward values by multiplying by -1. The default is True. 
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

    # Handle all values that need to change sign
    if make_error_to_reward:
        # Make the error a reward
        plot_value = -distance_to_target
        set_vmax = 0
        set_vmin = -400
        colorbar_label = 'Reward'
    else:
        # Keep the error as an error
        plot_value = distance_to_target
        set_vmax = 400
        set_vmin = 0
        colorbar_label = 'Distance to target'

    # Create a grid of points
    xi = np.linspace(initial_states[:, 0].min(), initial_states[:, 0].max(), 
                     100)
    yi = np.linspace(initial_states[:, 1].min(), initial_states[:, 1].max(), 
                     100)
    zi = scipy.interpolate.griddata(initial_states[:, :2], plot_value,
                                    (xi[None,:], yi[:,None]),
                                    method='linear')

    levels = MaxNLocator(nbins=15).tick_values(set_vmin, set_vmax)

    contour = ax.contourf(xi, yi, zi, 
                          levels=levels,
                          extend='both')
    fig.colorbar(contour, ax=ax, label=colorbar_label)

    # Plot the in distribution region if available
    if (in_dist_interval_radii is not None and in_dist_centre is not None):
        # In distribution interval is a circle
        in_dist_circle_inner = plt.Circle(
            (in_dist_centre[0], in_dist_centre[1]), 
            in_dist_interval_radii[0], 
            color='red', 
            fill=False, )
        in_dist_circle_outer = plt.Circle(
            (in_dist_centre[0], in_dist_centre[1]), 
            in_dist_interval_radii[1], 
            color='red', 
            fill=False, 
            label='In-distribution region')
        ax.add_patch(in_dist_circle_inner)
        ax.add_patch(in_dist_circle_outer)

    # Add legend outside of plot
    if legend:
        ax.legend()

    plt.savefig(plot_save_dir / 'error_over_distance_2D.png')
    # Save as pdf
    if save_as_pdf:
        plt.savefig(plot_save_dir / 'error_over_distance_2D.pdf', format='pdf')

    return None