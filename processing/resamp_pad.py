from scipy.signal import resample
import numpy as np


def pad_signal_to_1536(signal_150hz, target_length=1536):
    current_length = signal_150hz.shape[0]
    if current_length >= target_length:
        return signal_150hz[:target_length]
    padding_needed = target_length - current_length
    pad_array = np.zeros((padding_needed, signal_150hz.shape[1]))
    padded_signal = np.vstack([signal_150hz, pad_array])
    return padded_signal

def resample_and_pad(signal, original_fs, target_fs=150, target_length=1536):
    duration_original = signal.shape[0] / original_fs
    samples_after_resample = int(duration_original * target_fs)
    signal_150hz = resample(signal, samples_after_resample, axis=0)
    signal_padded = pad_signal_to_1536(signal_150hz, target_length)
    return signal_padded