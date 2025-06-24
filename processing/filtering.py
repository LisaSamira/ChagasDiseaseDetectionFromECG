from scipy import signal
import numpy as np

# --- Filters ---


def apply_bandpass_filter(signal_in, samp_freq, lowcut=0.5, highcut=60.0, order=5):
    b_bandpass, a_bandpass = signal.butter(order, [lowcut, highcut], btype='bandpass', fs=samp_freq)
    return signal.filtfilt(b_bandpass, a_bandpass, signal_in)

def apply_notch_filter(signal_in, samp_freq, notch_freq=50.0, quality_factor=30.0):
    b_notch, a_notch = signal.iirnotch(notch_freq, quality_factor, samp_freq)
    return signal.filtfilt(b_notch, a_notch, signal_in)



def process_single_signal(raw_signal, exam_id=None):
    fs = 150
    ecg = raw_signal
    n_leads = ecg.shape[1]
    filtered = []

    for i in range(n_leads):
        sig = ecg[:, i]

        if not np.all(np.isfinite(sig)):
            print(f"[Exam {exam_id}] Lead {i}: contains NaN or Inf values.")

        # Log before filtering
        if np.all(sig == 0):
            print(f"[Exam {exam_id}] Lead {i}: is all zeros before filtering.")

        # Apply filters
        sig_bandpassed = apply_bandpass_filter(sig, fs)
        sig_notched = apply_notch_filter(sig_bandpassed, fs)

        # Log after filtering
        if np.all(sig_notched == 0):
            print(f"[Exam {exam_id}] Lead {i}: is all zeros after filtering.")

        filtered.append(sig_notched)

    signal_filtered = np.vstack(filtered).T
    return signal_filtered
