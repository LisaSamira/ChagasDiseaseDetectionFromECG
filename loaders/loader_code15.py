import h5py
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from helper_code import sanitize_boolean_value
from processing.filtering import process_single_signal
from processing.compute_wavelet import compute_multilead_cwt_mexh
from processing.redim import downsample


class Code15Dataset(Dataset):
    def __init__(self, signal_files, demographics_file, labels_file, fs=400, max_len=4096):
        self.signal_files = signal_files if isinstance(signal_files, list) else [signal_files]
        self.fs = fs
        self.max_len = max_len

        df_demo = pd.read_csv(demographics_file)
        df_labels = pd.read_csv(labels_file)
        
        # Store the actual patient ID mapping
        # Correct patient ID mapping from file
        self.exam_id_to_patient_id = {
            int(row['exam_id']): f"CODE15_{str(row['patient_id']).zfill(6)}"
            for _, row in df_demo.iterrows()
            if not pd.isnull(row['patient_id'])
        }


        chagas_map = df_labels.set_index("exam_id")["chagas"].apply(sanitize_boolean_value).to_dict()
        age_map = df_demo.set_index("exam_id")["age"].to_dict()
        sex_map_raw = df_demo.set_index("exam_id")["is_male"].apply(sanitize_boolean_value).to_dict()

        self.exam_id_to_age = {}
        self.exam_id_to_sex = {}
        self.exam_id_to_chagas = {}
        self.exam_index_map = {}

        total_samples = 0
        dropped_samples = 0

        for file_idx, file_path in enumerate(self.signal_files):
            with h5py.File(file_path, 'r') as f:
                file_exam_ids = list(f['exam_id'])

                for row_idx, exam_id_raw in enumerate(file_exam_ids):
                    exam_id = int(exam_id_raw)
                    if exam_id not in chagas_map:
                        continue

                    raw_signal = np.array(f['tracings'][row_idx], dtype=np.float32)
                    total_samples += 1

                    if np.any([np.all(raw_signal[:, i] == 0) for i in range(raw_signal.shape[1])]):
                        dropped_samples += 1
                        continue  # ⛔ skip if any lead is all-zero

                    self.exam_index_map[exam_id] = (file_idx, row_idx)

        self.exam_ids = sorted(self.exam_index_map.keys())

        for exam_id in self.exam_ids:
            self.exam_id_to_age[exam_id] = int(age_map.get(exam_id, -1))
            is_male = sex_map_raw.get(exam_id, None)
            sex = "Unknown" if is_male is None else ("Male" if is_male else "Female")
            self.exam_id_to_sex[exam_id] = sex
            self.exam_id_to_chagas[exam_id] = bool(chagas_map[exam_id])

        print(f"✅ Total samples found: {total_samples}")
        print(f"⚠️ Dropped due to all-zero lead(s): {dropped_samples}")
        print(f"✅ Final usable samples: {len(self.exam_ids)}")

    def __len__(self):
        return len(self.exam_ids)

    def __getitem__(self, idx):
        exam_id = self.exam_ids[idx]
        file_idx, row_idx = self.exam_index_map[exam_id]

        with h5py.File(self.signal_files[file_idx], 'r') as f:
            raw_signal = np.array(f['tracings'][row_idx], dtype=np.float32)

        if np.all(raw_signal == 0):
            print(f"⚠️ Warning: All-zero signal for exam_id {exam_id}")

        if raw_signal.shape[0] > self.max_len:
            raw_signal = raw_signal[:self.max_len, :]
        elif raw_signal.shape[0] < self.max_len:
            pad = self.max_len - raw_signal.shape[0]
            raw_signal = np.pad(raw_signal, ((0, pad), (0, 0)), mode='constant')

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
        scalogram = [torch.from_numpy(lead) if isinstance(lead, np.ndarray) else lead for lead in scalogram]
        downsampled_scalogram=torch.stack([downsample(lead) for lead in scalogram])


        assert exam_id in self.exam_id_to_patient_id, f"❌ Missing patient_id for exam_id {exam_id}"
        patient_id = self.exam_id_to_patient_id[exam_id]
        chagas_label = self.exam_id_to_chagas[exam_id]

        return {
            "scalogram": torch.tensor(downsampled_scalogram, dtype=torch.float32),
            "exam_id": exam_id,
            "patient_id": patient_id,
            "label": torch.tensor(int(chagas_label), dtype=torch.long),
        }
