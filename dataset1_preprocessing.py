import os
import numpy as np
import pandas as pd
import mne
import torch
from torch.utils.data import Dataset, DataLoader

class SkipSubjectError(Exception):
    pass

class BCIVDataset1_100Hz_Preprocessing(Dataset):
    def __init__(self, cnt_path, l_freq=8.0, h_freq=30.0, tmin=0.0, tmax=4.0, unsqueeze_channel=True, exclude_foot=False):

        self.cnt_path = cnt_path
        self.sfreq = 100.0  
        self.l_freq = l_freq
        self.h_freq = h_freq
        self.tmin = tmin
        self.tmax = tmax
        self.unsqueeze_channel = unsqueeze_channel
        self.exclude_foot = exclude_foot
        
        if "cnt.txt" in cnt_path:
            self.mrk_path = cnt_path.replace("cnt.txt", "mrk.txt")
            self.nfo_path = cnt_path.replace("cnt.txt", "nfo.txt")
        else:
            raise ValueError("Der Dateiname muss auf 'cnt.txt' enden, um die Marker zuzuordnen.")
            
        self.X, self.y = self._process_100hz_data()

    def _process_100hz_data(self):
        # 1. Kanalnamen und Klassennamen aus nfo.txt auslesen
        ch_names = None
        class_names = None
        if os.path.exists(self.nfo_path):
            with open(self.nfo_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.strip().startswith("clab:"):
                        raw_clab = line.split(":", 1)[1]
                        ch_names = raw_clab.replace(",", " ").split()
                    elif line.strip().startswith("classes:"):
                        raw_classes = line.split(":", 1)[1]
                        class_names = raw_classes.replace(",", " ").split()

        # Überprüfen, ob Fuß (foot/feet) dabei ist und ggf. abbrechen
        if class_names is not None:
            has_foot = any(c.lower().strip() in ['foot', 'feet'] for c in class_names)
            if self.exclude_foot and has_foot:
                raise SkipSubjectError(f"Subjekt enthält Klasse 'foot' ({class_names}).")

        # 2. Laden der 100 Hz EEG-Daten
        print(f"Lade 100 Hz EEG-Daten: {os.path.basename(self.cnt_path)}")
        df_cnt = pd.read_csv(self.cnt_path, sep=r'\s+', header=None)
        
        # Transponieren und mit 1e-7 skalieren (Konvertierung von 0.1 μV ADC-Einheiten in Volt)
        data = df_cnt.values.T * 1e-7  
        n_channels, n_samples = data.shape
        
        # Fallback für Kanalnamen, falls nfo-Datei fehlt
        if ch_names is None or len(ch_names) != n_channels:
            print("-> Info-Datei nicht gefunden oder unvollständig. Nutze anonyme Kanalnamen.")
            ch_names = [f"EEG_{i+1}" for i in range(n_channels)]
            
        print(f"{n_channels} Kanäle mit {n_samples} Zeitschritten.")
        
        # 3. MNE Raw-Objekt mit echten Kanalnamen erstellen
        info = mne.create_info(ch_names=ch_names, sfreq=self.sfreq, ch_types="eeg")
        raw = mne.io.RawArray(data, info, verbose=False)
        
        # 4. Frequenzfilterung (Mu/Beta Band)
        print(f"Filtere Daten zwischen {self.l_freq} Hz und {self.h_freq} Hz...")
        raw.filter(l_freq=self.l_freq, h_freq=self.h_freq, fir_design='firwin', verbose=False)

        # Z-Standardisierung pro Kanal
        # Bringt alle Probanden auf den gleichen Amplituden-Maßstab
        eeg_data = raw.get_data()
        means = np.mean(eeg_data, axis=1, keepdims=True)
        stds = np.std(eeg_data, axis=1, keepdims=True)
        eeg_data = (eeg_data - means) / (stds + 1e-8)
        raw = mne.io.RawArray(eeg_data, raw.info, verbose=False)
        
        # 5. Marker laden & 4-Klassen-System bauen (0: Rest, 1: left, 2: right, 3: foot)
        print(f"Lade Event-Marker: {os.path.basename(self.mrk_path)}")
        df_mrk = pd.read_csv(self.mrk_path, sep=r'\s+', header=None)

        raw_indices = df_mrk[0].values.astype(int)
        raw_labels = df_mrk[1].values

        # Globales Wörterbuch für die ID-Zuweisung aller Probanden
        global_mapping = {
            "left": 1,
            "right": 2,
            "foot": 3,
            "feet": 3
        }

        # Dynamisches Mapping basierend auf der nfo-Datei des aktuellen Subjekts
        if class_names is not None and len(class_names) == 2:
            # Marker -1 entspricht der ersten genannten Klasse, Marker 1 der zweiten
            label_neg1_mapped = global_mapping.get(class_names[0].lower().strip(), 1)
            label_pos1_mapped = global_mapping.get(class_names[1].lower().strip(), 2)
            print(f"-> Mapping für dieses Subjekt: Marker -1 = {class_names[0]} (ID {label_neg1_mapped}), Marker 1 = {class_names[1]} (ID {label_pos1_mapped})")
        else:
            raise ValueError(
                f"Keine oder unvollständige Klassen-Informationen in '{os.path.basename(self.nfo_path)}' gefunden! "
                f"Erwartet wurden genau 2 Klassen, gefunden: {class_names}"
            )

        # Labels global umschlüsseln
        adjusted_labels = np.where(raw_labels == -1, label_neg1_mapped, label_pos1_mapped)

        # Rest-Marker 4 Sekunden nach dem Motor-Imagery-Cue setzen
        rest_indices = raw_indices + int(4.0 * self.sfreq)

        # Sicherstellen, dass die Rest-Epochen nicht über das Datenende hinausragen
        samples_needed = int(self.tmax * self.sfreq)
        valid_rest_mask = rest_indices < (n_samples - samples_needed)

        rest_indices = rest_indices[valid_rest_mask]
        rest_labels = np.zeros(len(rest_indices), dtype=int)

        # Events zusammenführen
        mi_events = np.column_stack((raw_indices, np.zeros_like(raw_indices), adjusted_labels))
        rest_events = np.column_stack((rest_indices, np.zeros_like(rest_indices), rest_labels))
        events = np.vstack((mi_events, rest_events))

        # Chronologisch sortieren
        events = events[events[:, 0].argsort()]
        
        # 6. Slicing in Epochen
        print(f"Schneide Fenster von {self.tmin}s bis {self.tmax}s nach dem Cue...")
        epochs = mne.Epochs(raw, events, tmin=self.tmin, tmax=self.tmax, 
                            baseline=None, preload=True, verbose=False)
        
        # Extrahieren als Numpy-Arrays
        X_np = epochs.get_data(copy=True)  # Form: [Epochen, EEG-Kanäle, Zeitpunkte]
        y_np = epochs.events[:, 2]         # Form: [Epochen]
        
        # 7. Konvertierung in PyTorch-Tensoren
        X_tensor = torch.tensor(X_np, dtype=torch.float32)
        y_tensor = torch.tensor(y_np, dtype=torch.long)
        
        # Dimension für 2D-CNNs anpassen [Epochen, Kanäle, Höhe, Breite]
        if self.unsqueeze_channel:
            X_tensor = X_tensor.unsqueeze(1)

        # Kanalnamen als Attribut speichern (Reihenfolge entspricht X_tensor-Kanalachse,
        # da MNE die Ordnung durch Filter/Epoching hindurch beibehält)
        self.ch_names = ch_names
            
        print("-> Pipeline erfolgreich abgeschlossen!")
        print(f"   Features (X) Form: {X_tensor.shape}, [Epochen, Kanäle, EEG-Kanäle, Zeitpunkte]")
        print(f"   Labels (y) Form:   {y_tensor.shape}, Enthält Klassen: {np.unique(y_np)}\n")
        
        return X_tensor, y_tensor

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# --- Testlauf ---
if __name__ == "__main__":
    path_100hz = "Datensatz/BCICIV_1_asc/BCICIV_calib_ds1a_cnt.txt"
    
    if os.path.exists(path_100hz):
        eeg_dataset = BCIVDataset1_100Hz_Preprocessing(
            cnt_path=path_100hz,
            l_freq=8.0, 
            h_freq=30.0,
            tmin=0.0,       
            tmax=4.0,   
            unsqueeze_channel=True
        )
        
        train_loader = DataLoader(eeg_dataset, batch_size=32, shuffle=True)
        
        for X_batch, y_batch in train_loader:
            print(f"  X_batch Form: {X_batch.shape} -> [Batchgröße, Kanäle, Höhe, Breite]")
            print(f"  Amplituden-Check (Max-Wert im Batch): {X_batch.max().item():.6f} V")
            break