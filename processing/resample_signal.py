import wfdb
from scipy.signal import resample
import numpy as np

def pad_signal_to_4096(signal_400hz, target_length=4096):
    current_length = signal_400hz.shape[0]
    if current_length >= target_length:
        return signal_400hz[:target_length]
    
    padding_needed = target_length - current_length
    pad_array = np.zeros((padding_needed, signal_400hz.shape[1]))
    padded_signal = np.vstack([signal_400hz, pad_array])
    return padded_signal

def process_record(record_path):
    try:
        original_record = wfdb.rdrecord(record_path)
        original_signal = original_record.p_signal
        original_fs = original_record.fs

        fs_target = 400
        duration_original = original_signal.shape[0] / original_fs
        samples_after_resample = int(duration_original * fs_target)
        signal_400hz = resample(original_signal, samples_after_resample, axis=0)
        signal_final = pad_signal_to_4096(signal_400hz)
        
        return signal_final


    except Exception as e:
        print(f"Error processing {record_path}: {e}")

