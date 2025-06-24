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
        self.samples = []

        df_demo = pd.read_csv(demographics_file)
        df_labels = pd.read_csv(labels_file)

        chagas_map = df_labels.set_index("exam_id")["chagas"].apply(sanitize_boolean_value).to_dict()
        patient_map = df_demo.set_index("exam_id")["patient_id"].to_dict()

        total = 0
        dropped = 0

        for file_idx, file_path in enumerate(self.signal_files):
            with h5py.File(file_path, 'r') as f:
                file_exam_ids = list(f['exam_id'])

                for row_idx, exam_id_raw in enumerate(file_exam_ids):
                    exam_id = int(exam_id_raw)
                    total += 1

                    if exam_id not in chagas_map or pd.isna(patient_map.get(exam_id)):
                        continue

                    signal = np.array(f['tracings'][row_idx], dtype=np.float32)
                    signal = self._pad_or_trim(signal)

                    if any(np.all(signal[:, lead] == 0) for lead in range(signal.shape[1])):
                        dropped += 1
                        continue  # drop invalid

                    label = bool(chagas_map[exam_id])
                    patient_id = f"CODE15_{str(int(patient_map[exam_id])).zfill(6)}"

                    self.samples.append({
                        "exam_id": exam_id,
                        "index": row_idx,
                        "file_index": file_idx,
                        "label": label,
                        "patient_id": patient_id
                    })

        print(f"✅ Total samples: {total}")
        print(f"⚠️ Dropped samples (zero-lead): {dropped}")
        print(f"✅ Usable samples: {len(self.samples)}")

    def _pad_or_trim(self, signal):
        if signal.shape[0] > self.max_len:
            return signal[:self.max_len, :]
        elif signal.shape[0] < self.max_len:
            pad = self.max_len - signal.shape[0]
            return np.pad(signal, ((0, pad), (0, 0)), mode='constant')
        return signal

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        file_idx = sample["file_index"]
        row_idx = sample["index"]
        exam_id = sample["exam_id"]

        with h5py.File(self.signal_files[file_idx], 'r') as f:
            raw_signal = np.array(f['tracings'][row_idx], dtype=np.float32)

        raw_signal = self._pad_or_trim(raw_signal)

        gain = 1000
        num_bits = 16
        digital_signal = np.round(gain * raw_signal)
        digital_signal = np.clip(digital_signal, -2**(num_bits-1)+1, 2**(num_bits-1)-1)
        digital_signal[~np.isfinite(digital_signal)] = -2**(num_bits-1)
        digital_signal = digital_signal.astype(np.int32)
        print(digital_signal.shape)
        

        filtered = process_single_signal(digital_signal)
        scalogram = compute_multilead_cwt_mexh(exam_id, filtered, fs=self.fs)
        scalogram = [torch.from_numpy(lead) if isinstance(lead, np.ndarray) else lead for lead in scalogram]
        downsampled_scalogram = torch.stack([downsample(lead) for lead in scalogram])

        return {
            "scalogram": downsampled_scalogram.float(),
            "exam_id": exam_id,
            "patient_id": sample["patient_id"],
            "label": torch.tensor(int(sample["label"]), dtype=torch.long)
        }

    def get_patient_ids(self):
        return [sample["patient_id"] for sample in self.samples]

    def get_labels(self):
        return [sample["label"] for sample in self.samples]

    def get_exam_ids(self):
        return [sample["exam_id"] for sample in self.samples]
