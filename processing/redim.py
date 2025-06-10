def downsample(scalogram, target_time=300):
    """
    Downsample using average pooling
    Args:
        scalogram: (freq_bins, time_points) tensor
        target_time: desired output time dimension
    Returns:
        (freq_bins, target_time) tensor
    """
    # Calculate pool size
    pool_size = scalogram.shape[1] // target_time
    
    # Reshape and average pool
    return scalogram.unfold(1, pool_size, pool_size).mean(dim=2)
