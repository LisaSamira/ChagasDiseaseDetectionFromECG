import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft
import os
# Load HDF5 file
hdf5_file = h5py.File('exams_part0.hdf5', 'r')

# See what's inside
print("Keys:", list(hdf5_file.keys()))

print(hdf5_file['tracings'][0].shape)


# Get one ECG and transpose
ecg = hdf5_file['tracings'][0].T  # shape: (12, 4096)

# Plot first 3 leads
# plt.figure(figsize=(12, 6))
# for i in range(3):
#     plt.plot(ecg[i][:4096], label=f"Lead {i+1}")
# plt.title("First 3 ECG Leads (First 2 seconds)")
# plt.xlabel("Samples")
# plt.ylabel("mV")
# plt.legend()
# plt.grid()
# plt.show()

import numpy as np
import pywt
import matplotlib.pyplot as plt

# Create the signal
signal = np.array([0, 1, 0, -1, 0])
scales = np.arange(1, 10)

# Perform CWT using the Mexican hat wavelet (good for spikes)
coefficients, frequencies = pywt.cwt(signal, scales, 'mexh')

# Plot signal and its scalogram side-by-side
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Plot the raw signal
axes[0].plot(signal, marker='o')
axes[0].set_title("Input Signal")
axes[0].set_xlabel("Time Index")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True)

# Plot the scalogram
im = axes[1].imshow(coefficients, extent=[0, len(signal), 1, max(scales)],
                    cmap='magma', aspect='auto', origin='lower')
axes[1].set_title("Wavelet Scalogram")
axes[1].set_xlabel("Time Index")
axes[1].set_ylabel("Scale (Inverse Frequency)")

# Add colorbar
fig.colorbar(im, ax=axes[1], label="Coefficient Magnitude")

plt.tight_layout()
plt.show()

