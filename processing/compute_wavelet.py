import numpy as np
import pywt

def frequency_to_scale(freqs, wavelet, dt):
    """Convert frequencies to scales for a given wavelet."""
    central_freq = pywt.central_frequency(wavelet)
    return central_freq / (freqs * dt)

def scale_to_frequency(scales, wavelet, dt):
    """Convert scales to frequencies for a given wavelet."""
    central_freq = pywt.central_frequency(wavelet)
    return central_freq / (scales * dt)

def compute_multilead_cwt_mexh(exam_id,raw_signals, fs=150):
    """
    Compute the CWT scalogram for each of the 12 leads using the Mexican Hat wavelet.

    Parameters:
    - record: a wfdb Record object that has `.p_signal` of shape (time, 12)
    - fs: Sampling frequency (default 400 Hz)

    Returns:
    - scalograms: numpy array of shape (12, num_scales, num_timepoints)
    """
      # Shape: (time, 12)
    sampling_period = 1 / fs
    wavelet = "mexh"

    desired_freqs = np.linspace(0.5, 60, 60)
    scales = frequency_to_scale(desired_freqs, wavelet, sampling_period)

    lead_scalograms = []

    for lead_idx in range(raw_signals.shape[1]):
        signal = raw_signals[:, lead_idx]
        if np.all(signal == 0):
            print(f"Lead {lead_idx} of exam {exam_id} is all zeros before CWT")
            
        cwt_coeffs, _ = pywt.cwt(signal, scales, wavelet, sampling_period)
        magnitude = np.abs(cwt_coeffs)

        max_val = np.max(magnitude)
        if max_val == 0:
            print(f"CWT max magnitude is zero in exam {exam_id}, lead {lead_idx}")
            magnitude = np.zeros_like(magnitude)
        else:
            magnitude /= max_val

        lead_scalograms.append(magnitude)


    scalograms = np.stack(lead_scalograms, axis=0)  # Shape: (12, scales, time)
    return scalograms
