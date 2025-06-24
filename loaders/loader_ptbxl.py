import os
import wfdb
import numpy as np
import pandas as pd
from scipy.signal import resample
from torch.utils.data import Dataset
from processing.filtering import process_single_signal
from processing.compute_wavelet import compute_multilead_cwt_mexh
from processing.redim import downsample
from processing.resamp_pad import resample_and_pad
import torch


class PTBXL_Dataset(Dataset):
    def __init__(self, ptbxl_database_file, data_folder):
        self.metadata = pd.read_csv(ptbxl_database_file, index_col='ecg_id')

        self.samples = []
        total, dropped = 0, 0

        for root, _, files in os.walk(data_folder):
            for file in files:
                if not file.endswith('.hea'):
                    continue
                total += 1
                record_path = os.path.join(root, file[:-4])  # Strip .hea
                try:
                    record = wfdb.rdrecord(record_path)
                    signal = record.p_signal
                    original_fs = record.fs

                    # Just check validity; no processing
                    processed_signal = resample_and_pad(signal, original_fs)
                    if np.any([np.all(processed_signal[:, lead] == 0) for lead in range(processed_signal.shape[1])]):
                        dropped += 1
                        continue

                    # Extract patient ID and label
                    ecg_id = int(os.path.basename(record_path).split('_')[0])
                    if ecg_id not in self.metadata.index:
                        dropped += 1
                        continue

                    patient_id = f"PTBXL_{str(int(self.metadata.loc[ecg_id, 'patient_id'])).zfill(6)}"
                    label = False  # Placeholder for real label logic

                    self.samples.append({
                        'record_path': record_path,
                        'ecg_id': ecg_id,
                        'patient_id': patient_id,
                        'label': label
                    })

                except Exception as e:
                    print(f"❌ Error reading {record_path}: {e}")
                    dropped += 1
                    continue

        print(f"✅ Total: {total} | ✅ Usable: {len(self.samples)} | ⚠️ Dropped: {dropped}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        record = wfdb.rdrecord(sample['record_path'])
        signal = record.p_signal
        fs = record.fs
        
        signal = signal[:, [4, 6, 11]] #Taking three leads as per discussion 
               
        
        filtered = process_single_signal(signal)
        processed_signal = resample_and_pad(filtered, fs)
        scalogram = compute_multilead_cwt_mexh(sample['ecg_id'], processed_signal, fs=150)
        scalogram = torch.stack([downsample(torch.from_numpy(lead)) for lead in scalogram])

        return {
            "scalogram": scalogram,
            "exam_id": sample['ecg_id'],
            "patient_id": sample['patient_id'],
            "label": torch.tensor(int(sample['label']), dtype=torch.long),
        }

    def get_patient_ids(self):
        return [sample['patient_id'] for sample in self.samples]

    def get_labels(self):
        return [sample['label'] for sample in self.samples]

    def get_record_paths(self):
        return [sample['record_path'] for sample in self.samples]
