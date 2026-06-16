import numpy as np
import mne
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader

class BCIC_IV_Dataset1_Prep:
    def __init__(self, cnt_path, mrk_path, nfo_path, sfreq=100, window_len_sec=4.0):
        self.cnt_path = cnt_path
        self.mrk_path = mrk_path
        self.nfo_path = nfo_path
        self.sfreq = sfreq  # Datensatz gibt es als 100Hz Downsample-Version
        self.window_len = int(window_len_sec * sfreq) # 4 Sekunden Fenster = 400 Samples
        
    def load_and_filter(self):
        print("Lade kontinuierliche EEG-Daten...")
        # Spalten = Kanäle (59), Zeilen = Zeitpunkte
        raw_data = np.loadtxt(self.cnt_path, dtype=np.float32)
        
        # In Volt umrechnen (laut Beschreibung: 0.1 uV pro Einheit -> in Volt für MNE)
        raw_data = raw_data * 0.1 * 1e-6 
        
        # Channel Labels generieren (59 Kanäle)
        num_channels = raw_data.shape[1]
        ch_names = [f"EEG_{i}" for i in range(num_channels)]
        
        # Erstelle ein MNE Raw-Objekt
        info = mne.create_info(ch_names=ch_names, sfreq=self.sfreq, ch_types='eeg')
        raw = mne.io.RawArray(raw_data.T, info)
        
        print("Wende Bandpassfilter (7 - 32 Hz) für Mu/Beta-Rhythmen an...")
        # Wichtig für Motor Imagery (Bewegungsvorstellung)
        raw.filter(l_freq=7.0, h_freq=32.0, fir_design='firwin', verbose=False)
        
        return raw

    def epoch_data(self, raw_obj):
        print("Lade Marker und schneide Epochen...")
        # Marker laden: 1. Spalte = Sample-Index, 2. Spalte = Klasse (-1 oder 1)
        # Erst als Float laden, um das wissenschaftliche Format zu verdauen, dann zu Int konvertieren
        markers_float = np.loadtxt(self.mrk_path, dtype=np.float64)
        markers = markers_float.astype(np.int32)
                
        X, y = [], []
        data = raw_obj.get_data() # [channels x time]
        
        for pos, label in markers:
            # Prüfen, ob das vollständige Fenster innerhalb des Signals liegt
            if pos + self.window_len <= data.shape[1]:
                window = data[:, pos:pos + self.window_len] # [channels x time_steps]
                X.append(window)
                # Label für Cross-Entropy im Fine-Tuning anpassen: -1 zu 0, 1 zu 1
                y.append(0 if label == -1 else 1)
                
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int64)
        
        # Z-Score Standardisierung über den gesamten Datensatz (entlang der Zeit)
        print("Führe Z-Score Standardisierung durch...")
        num_epochs, num_channels, num_times = X.shape
        X_reshaped = X.transpose(0, 2, 1).reshape(-1, num_channels) # [Epochs*Time, Channels]
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_reshaped)
        
        # Zurückformen in [Epochs, Channels, Time]
        X = X_scaled.reshape(num_epochs, num_times, num_channels).transpose(0, 2, 1)
        
        return X, y

# --- PyTorch Dataset Klasse für das Modell ---
class EEGTransformerDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# Ersetze den Block unter if __name__ == "__main__": in preprocessing.py:
if __name__ == "__main__":
    from pathlib import Path
    
    # Findet den Ordner "techlabs_test" (3 Ebenen über dieser Datei)
    BASE_DIR = Path(__file__).resolve().parents[3] 
    
    CNT_FILE = str(BASE_DIR / "BCICIV_1_asc" / "BCICIV_calib_ds1a_cnt.txt")
    MRK_FILE = str(BASE_DIR / "BCICIV_1_asc" / "BCICIV_calib_ds1a_mrk.txt")
    NFO_FILE = str(BASE_DIR / "BCICIV_1_asc" / "BCICIV_calib_ds1a_nfo.txt")

    
    # Pipeline initialisieren (Abtastrate 100 Hz, 4 Sekunden Fenster)
    pipeline = BCIC_IV_Dataset1_Prep(
        cnt_path=CNT_FILE, 
        mrk_path=MRK_FILE, 
        nfo_path=NFO_FILE, 
        sfreq=100, 
        window_len_sec=4.0
    )
    
    # Vorverarbeitung starten (Filtern)
    raw_filtered = pipeline.load_and_filter()
    
    # In Epochen schneiden und Z-Standardisierung anwenden
    X_numpy, y_numpy = pipeline.epoch_data(raw_filtered)
    
    # In das PyTorch Dataset stecken
    dataset = EEGTransformerDataset(X_numpy, y_numpy)
    
    # Erste Epoche herausholen
    erster_input_tensor, erstes_label = dataset[0]
    
    print("\n" + "="*50)
    print("      ERFOLGREICH GELADEN! HIER IST DEIN TENSOR:")
    print("="*50)
    print(f"Anzahl aller geladenen Epochen (Trials): {len(dataset)}")
    print(f"Tensor Shape einer einzelnen Epoche (Kanäle x Zeit): {erster_input_tensor.shape}")
    print(f"Zugehöriges Label: {erstes_label.item()} (0 = erste Klasse, 1 = zweite Klasse)")
    print("\nEin kleiner Ausschnitt aus Kanal 0 (die ersten 5 Datenpunkte):")
    print(erster_input_tensor[0, :5])
    print("="*50)