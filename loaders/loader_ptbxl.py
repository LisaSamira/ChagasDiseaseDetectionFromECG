import os
import wfdb
import numpy as np
import pandas as pd
from scipy.signal import resample
from torch.utils.data import Dataset
from processing.filtering import process_single_signal
from processing.compute_wavelet import compute_multilead_cwt_mexh
from processing.redim import downsample
import torch

def pad_signal_to_4096(signal_400hz, target_length=4096):
    current_length = signal_400hz.shape[0]
    if current_length >= target_length:
        return signal_400hz[:target_length]
    padding_needed = target_length - current_length
    pad_array = np.zeros((padding_needed, signal_400hz.shape[1]))
    padded_signal = np.vstack([signal_400hz, pad_array])
    return padded_signal

def resample_and_pad(signal, original_fs, target_fs=400, target_length=4096):
    duration_original = signal.shape[0] / original_fs
    samples_after_resample = int(duration_original * target_fs)
    signal_400hz = resample(signal, samples_after_resample, axis=0)
    signal_padded = pad_signal_to_4096(signal_400hz, target_length)
    return signal_padded

class PTBXL_Dataset(Dataset):
    def __init__(self, ptbxl_database_file, data_folder):
        # Load metadata CSV
        self.metadata = pd.read_csv(ptbxl_database_file, index_col='ecg_id')
        self.patient_ids = []

        # Find all record paths by looking for .hea files
        self.records = []
        for root, _, files in os.walk(data_folder):
            for file in files:
                if file.endswith('.hea'):
                    record_path = os.path.join(root, file[:-4])  # Remove .hea
                    self.records.append(record_path)

        # Pre-filtering and bookkeeping
        self.usable_records = []
        self.labels = []
        total_samples = 0
        dropped_samples = 0

        for record_path in self.records:
            total_samples += 1
            try:
                record = wfdb.rdrecord(record_path)
                signal = record.p_signal
                original_fs = record.fs

                # Resample and pad
                processed_signal = resample_and_pad(signal, original_fs)

                # Check for any all-zero leads
                if np.any([np.all(processed_signal[:, lead] == 0) for lead in range(processed_signal.shape[1])]):
                    dropped_samples += 1
                    continue

                # Save info for usable records
                self.usable_records.append(record_path)

                # Extract label info from metadata if needed (example: sex)
                ecg_id = int(os.path.basename(record_path).split('_')[0])
                if ecg_id in self.metadata.index:
                    label = False  # As written in PhysioNet Page
                else:
                    raise ValueError(f"❌ Missing ecg_id {ecg_id} in metadata.")
                self.labels.append(label)
                
                if ecg_id not in self.metadata.index:
                    raise ValueError(f"❌ Missing ecg_id {ecg_id} in metadata.")

                raw_patient_id = str(int(self.metadata.loc[ecg_id, 'patient_id']))
                patient_id = f"PTBXL_{raw_patient_id.zfill(6)}"
                self.patient_ids.append(patient_id)


            except Exception as e:
                print(f"Error loading record {record_path}: {e}")
                dropped_samples += 1
                continue

        print(f"✅ Total samples found: {total_samples}")
        print(f"⚠️ Dropped samples (zero lead or errors): {dropped_samples}")
        print(f"✅ Usable samples: {len(self.usable_records)}")

    def __len__(self):
        return len(self.usable_records)

    def __getitem__(self, idx):
        record_path = self.usable_records[idx]
        basename = os.path.basename(record_path)
        
        try:
            # Extract correct ecg_id (exam_id)
            exam_id = int(basename.split('_')[0])  # Matches how it was done in `run()`
        except Exception as e:
            raise ValueError(f"Could not extract ecg_id from {basename}: {e}")
        
        record = wfdb.rdrecord(record_path)
        digital_signal = record.p_signal
        original_fs = record.fs

        # Resample and pad
        processed_signal = resample_and_pad(digital_signal, original_fs)

        # Process signal
        filtered = process_single_signal(processed_signal)
        scalogram = compute_multilead_cwt_mexh(exam_id, filtered, fs=400)
        downsampled_scalogram=torch.stack([downsample(lead) for lead in scalogram])


        # Get label
        chagas_label = self.labels[idx]
        patient_id = self.patient_ids[idx]

        return {
            "scalogram": torch.tensor(downsampled_scalogram, dtype=torch.float32),
            "exam_id": exam_id,
            "patient_id": patient_id,
            "label": torch.tensor(int(chagas_label), dtype=torch.long),
            "raw_signal": digital_signal
        }

