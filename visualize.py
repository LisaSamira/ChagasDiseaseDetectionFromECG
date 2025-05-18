import wfdb
import matplotlib.pyplot as plt
from scipy.signal import welch

# Load one ECG record (e.g., '1234') from your output path
record = wfdb.rdrecord('processed/4991')  # Replace '1234' with actual exam_id

# Get signals and metadata
signals = record.p_signal  # shape: (n_samples, 12)
fs = record.fs             # sampling frequency
# Plot 10 seconds (first 5000 samples at 500 Hz)
print(f"Signal length: {signals.shape[0]} samples")
print(f"Sampling rate: {fs} Hz")
print(f"Duration: {signals.shape[0]/fs:.2f} seconds")

samples_to_plot = int(2 * fs)
time_axis = [i / fs for i in range(samples_to_plot)]

plt.figure(figsize=(12, 6))
for i in range(12):
    plt.plot(time_axis, signals[:samples_to_plot, i] + i * 1.5, label=record.sig_name[i])  # vertical offset for clarity

plt.title(f"ECG Record: {record.record_name}")
plt.xlabel("Time (s)")
plt.ylabel("ECG Leads (offset)")
plt.legend(loc='upper right')
plt.grid(True)
plt.tight_layout()
plt.show()

# import numpy as np

# lead = 2
# # Lead II is typically index 1
# ecg_signal = signals[:, lead]
# n = len(ecg_signal)
# frequencies = np.fft.rfftfreq(n, d=1/fs)
# fft_magnitude = np.abs(np.fft.rfft(ecg_signal))

# plt.figure(figsize=(10, 4))
# plt.plot(frequencies, fft_magnitude)
# plt.title(f"Frequency Spectrum of Lead {record.sig_name[lead]}")
# plt.xlabel("Frequency (Hz)")
# plt.ylabel("Magnitude")
# plt.xlim(0, 100)  # ECG is mostly <50 Hz
# plt.grid(True)
# plt.show()


# lead_index = 1
# ecg_signal = signals[:, lead_index]

# # Compute Power Spectral Density using Welch’s method
# frequencies, psd = welch(ecg_signal, fs=fs, nperseg=1024)

# # Plot
# plt.figure(figsize=(10, 4))
# plt.semilogy(frequencies, psd)
# plt.title(f"Power Spectral Density (PSD) of Lead {record.sig_name[lead_index]}")
# plt.xlabel("Frequency (Hz)")
# plt.ylabel("Power/Frequency (V²/Hz)")
# plt.xlim(0, 100)  # ECG mostly within 0-50 Hz
# plt.grid(True)
# plt.tight_layout()
# plt.show()