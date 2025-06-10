from helper_code import is_integer, is_boolean, sanitize_boolean_value
from processing.filtering import process_single_signal
from processing.compute_wavelet import compute_multilead_cwt_mexh
from processing.redim import downsample
import torch
from torch.utils.data import Dataset
import h5py
import pandas as pd
import numpy as np


class SamiTropDataset(Dataset):
    def __init__(self, signal_file, demographics_file, labels_file, fs=400, max_len=4096):
        self.signal_file = signal_file
        self.fs = fs
        self.max_len = max_len

        self.exam_ids = []
        self.exam_id_to_age = {}
        self.exam_id_to_sex = {}
        self.exam_id_to_chagas = {}

        df_demo = pd.read_csv(demographics_file)
        df_labels = pd.read_csv(labels_file)

        chagas_map = df_labels.set_index("exam_id")["chagas"].apply(sanitize_boolean_value).to_dict()

        self.exam_index_map = {}
        for i, row in df_demo.iterrows():
            exam_id = int(row["exam_id"])
            self.exam_index_map[exam_id] = i  # Store index in HDF5
            if exam_id not in chagas_map:
                continue


            age = int(row["age"])
            sex = "Male" if sanitize_boolean_value(row["is_male"]) else "Female"
            chagas = bool(chagas_map[exam_id])

            self.exam_ids.append(exam_id)
            self.exam_id_to_age[exam_id] = age
            self.exam_id_to_sex[exam_id] = sex
            self.exam_id_to_chagas[exam_id] = chagas

    def __len__(self):
        return len(self.exam_ids)

    def __getitem__(self, idx):
        exam_id = self.exam_ids[idx]

        # Get the index of the current exam_id in the HDF5 file
        exam_index = self.exam_index_map[exam_id]
        with h5py.File(self.signal_file, 'r') as f:
            raw_signal = np.array(f['tracings'][exam_index], dtype=np.float32)

        if np.all(raw_signal == 0):
            print(f"⚠️ Warning: All-zero signal for exam_id {exam_id}")

        if raw_signal.shape[0] > self.max_len:
            raw_signal = raw_signal[:self.max_len, :]
        elif raw_signal.shape[0] < self.max_len:
            pad = self.max_len - raw_signal.shape[0]
            raw_signal = np.pad(raw_signal, ((0, pad), (0, 0)), mode='constant')
            
        if np.all(raw_signal == 0):
            print(f"⚠️ Warning: All-zero signal for exam_id {exam_id}")

        gain = 1000
        num_bits = 16
        digital_signal = np.round(gain * raw_signal)
        digital_signal = np.clip(digital_signal, -2**(num_bits-1)+1, 2**(num_bits-1)-1)
        digital_signal[~np.isfinite(digital_signal)] = -2**(num_bits-1)
        digital_signal = digital_signal.astype(np.int32)
        
        for i in range(digital_signal.shape[1]):
            lead = digital_signal[:, i]
            if np.all(lead == 0):
                print(f"⚠️ Lead {i} is all-zero BEFORE filtering for exam_id {exam_id}")


        filtered = process_single_signal(digital_signal)
        scalogram = compute_multilead_cwt_mexh(exam_id, filtered, fs=self.fs)
        downsampled_scalogram=torch.stack([downsample(lead) for lead in scalogram])


        patient_id = f"SAMITROP_{str(exam_id).zfill(6)}"
        chagas_label = self.exam_id_to_chagas[exam_id]

        return {
            "scalogram": torch.tensor(downsampled_scalogram, dtype=torch.float32),
            "exam_id": exam_id,
            "patient_id": patient_id,
            "label": torch.tensor(int(chagas_label), dtype=torch.long),
            "raw_signal": digital_signal
        }
