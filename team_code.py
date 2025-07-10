#!/usr/bin/env python

# Edit this script to add your team's code. Some functions are *required*, but you can edit most parts of the required functions,
# change or remove non-required functions, and add your own functions.

################################################################################
#
# Optional libraries, functions, and variables. You can change or remove them.
#
################################################################################

import joblib
import numpy as np
import os
import sys
import torch
from helper_code import *
import numpy as np
import pywt
from scipy import signal
from scipy.signal import resample
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader, random_split
from sklearn.metrics import precision_recall_curve

################################################################################
#
# Required functions. Edit these functions to add your code, but do not change the arguments for the functions.
#
################################################################################

# Train your models. This function is *required*. You should edit this function to add your code, but do *not* change the arguments
# of this function. If you do not train one of the models, then you can return None for the model.

# ------------------------------------------------------------
# helpers you wrote earlier (unchanged)
# ------------------------------------------------------------
def _pad_or_trim(sig, max_len):
    if sig.shape[0] > max_len:
        return sig[:max_len, :]
    if sig.shape[0] < max_len:
        pad = max_len - sig.shape[0]
        return np.pad(sig, ((0, pad), (0, 0)), mode='constant')
    return sig

def frequency_to_scale(freqs, wavelet, dt):
    """Convert frequencies to scales for a given wavelet."""
    central_freq = pywt.central_frequency(wavelet)
    return central_freq / (freqs * dt)

def scale_to_frequency(scales, wavelet, dt):
    """Convert scales to frequencies for a given wavelet."""
    central_freq = pywt.central_frequency(wavelet)
    return central_freq / (scales * dt)

def compute_multilead_cwt_mexh(raw_signals, fs=150):
    """
    Compute the CWT scalogram for each of the 12 leads using the Mexican Hat wavelet.

    Parameters:
    - record: a wfdb Record object that has `.p_signal` of shape (time, 12)
    - fs: Sampling frequency (default 400 Hz)

    Returns:
    - scalograms: numpy array of shape (12, num_scales, num_timepoints)
    """
      # Shape: (time, 12)
    sampling_period = 1 / fs
    wavelet = "mexh"

    desired_freqs = np.linspace(0.5, 60, 60)
    scales = frequency_to_scale(desired_freqs, wavelet, sampling_period)

    lead_scalograms = []

    for lead_idx in range(raw_signals.shape[1]):
        signal = raw_signals[:, lead_idx]
        
        if np.all(signal == 0):
            print(f"Lead {lead_idx} of exam is all zeros before CWT")
            
        cwt_coeffs, _ = pywt.cwt(signal, scales, wavelet, sampling_period)
        magnitude = np.abs(cwt_coeffs)

        max_val = np.max(magnitude)
        if max_val == 0:
            print(f"CWT max magnitude is zero in exam {exam_id}, lead {lead_idx}")
            magnitude = np.zeros_like(magnitude)
        else:
            magnitude /= max_val

        lead_scalograms.append(magnitude)


    scalograms = np.stack(lead_scalograms, axis=0)  # Shape: (12, scales, time)
    return scalograms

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

def downsample(scalogram, target_time=300):
    """
    Downsample using average pooling
    Args:
        scalogram: (freq_bins, time_points) tensor
        target_time: desired output time dimension
    Returns:
        (freq_bins, target_time) tensor
    """
    # Calculate pool size
    pool_size = scalogram.shape[1] // target_time
    
    # Reshape and average pool
    return scalogram.unfold(1, pool_size, pool_size).mean(dim=2)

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

def make_scalogram(raw_signal, original_fs,target_fs=150):

        digital_signal = raw_signal - np.mean(raw_signal, axis=0)
        digital_signal = digital_signal / np.std(digital_signal, axis=0)  # Normalize the mean-centered signal
        
        digital_signal=digital_signal[:, [4, 6, 11]]


        filtered = process_single_signal(digital_signal)
        processed_signal = resample_and_pad(filtered, original_fs=original_fs)
        scalogram = compute_multilead_cwt_mexh(processed_signal)
        scalogram = [torch.from_numpy(lead) if isinstance(lead, np.ndarray) else lead for lead in scalogram]
        downsampled_scalogram = torch.stack([downsample(lead) for lead in scalogram])   
        
        return downsampled_scalogram   


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                                   stride=stride, padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class MiniECGNetWithNormalConv(nn.Module):
    def __init__(self, num_classes, dropout_rate=0.3):
        super(MiniECGNetWithNormalConv, self).__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),  # normal conv
            nn.BatchNorm2d(32),
            nn.ReLU(),
            DepthwiseSeparableConv(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(dropout_rate * 0.7)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),  # normal conv
            nn.BatchNorm2d(64),
            nn.ReLU(),
            DepthwiseSeparableConv(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(dropout_rate * 0.7)
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),  # normal conv
            nn.BatchNorm2d(128),
            nn.ReLU(),
            DepthwiseSeparableConv(128, 128),
            nn.AdaptiveAvgPool2d((2, 2))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, num_classes)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        out = self.classifier(x)
        return out



# Train your model.
def train_model(data_folder, model_folder, verbose):
    # Find the data files.
    if verbose:
        print('Finding the Challenge data...')

    records = find_records(data_folder)
    num_records = len(records)


    if num_records == 0:
        raise FileNotFoundError('No data were provided.')

    # Extract the features and labels from the data.
    if verbose:
        print('Extracting features and labels from the data...')

    # Iterate over the records to extract the features and labels.
    features, labels = [], []

    for i in range(num_records):
        if verbose:
            width = len(str(num_records))
            print(f'- {i+1:>{width}}/{num_records}: {records[i]}...')

        record_path = os.path.join(data_folder, records[i])
        source, signal = extract_features(record_path)   # <‑‑ keeps your logic
        label = load_label(record_path)
        
        print(source)
        
        if any(np.all(signal[:, lead] == 0) for lead in range(signal.shape[1])):
                    continue 
        
        if source == "SaMi-Trop":
            signal=_pad_or_trim(signal,max_len=4096)
            scalogram = make_scalogram(signal, original_fs=400) 
            features.append(scalogram)                   
            labels.append(label)
        
        elif source == "PTB-XL":
            signal=_pad_or_trim(signal,max_len=5120)
            scalogram = make_scalogram(signal, original_fs=500)
            features.append(scalogram)                   
            labels.append(label)
        
        elif source == "CODE-15%":
        
            signal=_pad_or_trim(signal,max_len=4096)
            scalogram = make_scalogram(signal, original_fs=400)
            
            features.append(scalogram)                   
            labels.append(label)
            
        else:
            print("Invalid source")

    features = torch.stack(features)        # shape: (N, 3, H, T)
    labels   = torch.tensor(labels).long()
    
    
   # Split into train/val sets
    dataset = TensorDataset(features, labels)
    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Init model
    model = MiniECGNetWithNormalConv(2)
    model = model.to(device)

    # Compute class weights
    num_pos = (labels == 1).sum().item()
    num_neg = (labels == 0).sum().item()
    total = num_pos + num_neg

    weight_pos = total / (1 * num_pos)
    weight_neg = total / (5 * num_neg)
    class_weights = torch.tensor([weight_neg, weight_pos], dtype=torch.float).to(device)

    # Loss, optimizer, scheduler
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # Metrics
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    num_epochs = 50
    best_val_acc = 0.0
    patience = 7
    epochs_no_improve = 0
    early_stop = False
    model_dir = model_folder
    os.makedirs(model_dir, exist_ok=True)  # Make sure the directory exists
    best_model_path = os.path.join(model_dir, "best_model.pth")

    # ---------- TRAINING ----------
    for epoch in range(num_epochs):
        print(f"\nEpoch [{epoch+1}/{num_epochs}]")

        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs = inputs.float().to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # ---------- VALIDATION ----------
        model.eval()
        val_loss_total = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.float().to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss_total += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss_total / val_total
        val_acc = val_correct / val_total
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        scheduler.step()

        if val_acc > best_val_acc:
                best_val_acc = val_acc
                epochs_no_improve = 0
                torch.save(model.state_dict(), best_model_path)
                print(f"Validation accuracy improved. Saving model.")
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve} epoch(s).")

            if epochs_no_improve >= patience:
                print("Early stopping triggered!")
                early_stop = True
                break

        # LOAD BEST MODEL
    model.load_state_dict(torch.load(best_model_path))

    # ---------- THRESHOLD SELECTION ----------
    print("\nFinding best threshold on validation set...")
    model.eval()
    y_true = []
    y_scores = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.float().to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            y_scores.extend(probs.cpu().numpy())
            y_true.extend(labels.cpu().numpy())

    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    best_idx = f1_scores.argmax()
    best_threshold = thresholds[best_idx]

    print(f"📌 Best threshold: {best_threshold:.3f} with F1: {f1_scores[best_idx]:.3f}")

    # ---------- SAVE ----------
    # if best_model_state is not None:
    #     model.load_state_dict(best_model_state)
    # else:
    #     print("Warning: best_model_state was never assigned. Using last model state.")
        
    model.cpu()

    os.makedirs(model_folder, exist_ok=True)

    # Save model as expected in submission
    save_model(model_folder, model)

    # Save threshold separately
    np.save(os.path.join(model_folder, "threshold.npy"), best_threshold)

    print("\n✅ Training completed.")
    print(f"📈 Best validation accuracy: {best_val_acc:.4f}")


# Load your trained models. This function is *required*. You should edit this function to add your code, but do *not* change the
# arguments of this function. If you do not train one of the models, then you can return None for the model.
def load_model(model_folder, verbose):
    model_filename = os.path.join(model_folder, 'model.sav')
    model = joblib.load(model_filename)
    threshold = np.load(os.path.join(model_folder, 'threshold.npy'))
    
    return {'model': model, 'threshold': threshold}


# Run your trained model. This function is *required*. You should edit this function to add your code, but do *not* change the
# arguments of this function.

def run_model(record, model, verbose):
    
    threshold = model['threshold']      # Extract threshold first
    model = model['model']['model']

    source, signal = extract_features(record)
    
    print(source)
    if source == "SaMi-Trop":
        signal=_pad_or_trim(signal,max_len=4096)
        scalogram = make_scalogram(signal, original_fs=400) 
        
    elif source == "PTB-XL":
        signal=_pad_or_trim(signal,max_len=5120)
        scalogram = make_scalogram(signal, original_fs=500)

    elif source == "CODE-15%":

        signal=_pad_or_trim(signal,max_len=4096)
        scalogram = make_scalogram(signal, original_fs=400)

    else:
        print("Invalid source")
        
    features = torch.tensor(scalogram).unsqueeze(0).float()  # Use scalogram here!
    model.eval()

    with torch.no_grad():
        outputs = model(features)
        prob = torch.softmax(outputs, dim=1)[0, 1].item()

    binary_output = int(prob >= threshold)
    return binary_output, prob

################################################################################
#
# Optional functions. You can change or remove these functions and/or add new functions.
#
################################################################################

# Extract your features.
def extract_features(record):
    header = load_header(record)

    # Extract the source from the record (but do not use it as a feature).
    source = get_source(header)

    # Load the signal data and fields. Try fields.keys() to see the fields, e.g., fields['fs'] is the sampling frequency.
    signal, fields = load_signals(record)
    channels = fields['sig_name']

    # Reorder the channels in case they are in a different order in the signal data.
    reference_channels = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    signal = reorder_signal(signal, channels, reference_channels)
    
    return source,signal

# Save your trained model.
def save_model(model_folder, model):
    d = {'model': model}
    filename = os.path.join(model_folder, 'model.sav')
    joblib.dump(d, filename, protocol=0)
    
    
