import os
from pathlib import Path
import numpy as np
import mne
import torch
from torch.utils.data import Dataset

# ============================================================
# Konfiguration & Verzeichnisse
# ============================================================
script_dir = Path(__file__).resolve().parent
data_dir = script_dir.parent / "BCICIV_1_asc"

all_epochs = []
all_labels = []

sampling_rate = 100  # Hz
n_channels = 3       # Nur C3, Cz und C4
window_duration = 4.0  
window_samples = int(window_duration * sampling_rate)  # 400 Samples

subjects = ['a', 'b', 'c', 'd', 'e', 'f', 'g']

# ============================================================
# Schleife über alle Teilnehmer
# ============================================================
for sub in subjects:
    print(f"\nVorverarbeitung für Teilnehmer: ds1{sub}...")
    
    cnt_file = data_dir / f"BCICIV_calib_ds1{sub}_cnt.txt"
    mrk_file = data_dir / f"BCICIV_calib_ds1{sub}_mrk.txt"
    nfo_file = data_dir / f"BCICIV_calib_ds1{sub}_nfo.txt"
    
    if not cnt_file.exists() or not mrk_file.exists() or not nfo_file.exists():
        print(f"--> [INFO] Dateien für ds1{sub} unvollständig. Überspringe...")
        continue

    # 1. Kanäle dynamisch aus NFO-Datei parsen
    with open(nfo_file, "r") as f:
        content = f.read().replace(",", " ").replace(";", " ").replace("\n", " ")
        tokens = content.split()
    
    # Bereinige Tokens von Doppelpunkten etc.
    tokens = [t.strip(":") for t in tokens]
    
    # Finde die 59 Kanäle nach dem 'clab' Eintrag
    try:
        clab_idx = [i for i, t in enumerate(tokens) if "clab" in t.lower()][0]
        all_channel_names = [t.strip("'\",[]") for t in tokens[clab_idx + 1 : clab_idx + 1 + 59]]
        
        target_channels = ["C3", "Cz", "C4"]
        target_indices = [all_channel_names.index(ch) for ch in target_channels]
    except Exception as e:
        print(f"--> [FEHLER] Konnte Kanäle für ds1{sub} nicht parsen: {e}")
        continue

    # 2. Daten laden und direkt auf die 3 Zielkanäle filtern
    raw_data = np.loadtxt(cnt_file)
    raw_data = raw_data[:, target_indices]  # Reduktion auf [Zeit x 3]
    
    markers = np.loadtxt(mrk_file)
    cnt_scaled = raw_data * 0.1  # In Mikrovolt umrechnen

    # 3. Filtern mit MNE (8 - 30 Hz)
    info = mne.create_info(ch_names=target_channels, sfreq=sampling_rate, ch_types='eeg')
    mne_raw = mne.io.RawArray(cnt_scaled.T, info, verbose=False)
    mne_raw.filter(l_freq=8.0, h_freq=30.0, fir_design='firwin', verbose=False)
    filtered_data = mne_raw.get_data()

    # 4. Epoching (4-Sekunden-Fenster)
    subject_epochs_count = 0
    for row in markers:
        cue_pos = int(row[0])
        cue_label = row[1]
        
        start_idx = cue_pos
        end_idx = start_idx + window_samples
        
        if end_idx <= filtered_data.shape[1]:
            epoch = filtered_data[:, start_idx:end_idx]
            all_epochs.append(epoch)
            all_labels.append(cue_label)
            subject_epochs_count += 1
            
    print(f"--> Erfolgreich! {subject_epochs_count} Epochen für C3, Cz, C4 extrahiert.")

# ============================================================
# Zusammenführung für PyTorch
# ============================================================
X = np.array(all_epochs)  # Shape: [Gesamt_Trials, 3, 400]
Y = np.array(all_labels)  
Y_transformed = np.where(Y == -1, 0, 1)

class BCIDataset(Dataset):
    def __init__(self, data, labels):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]
