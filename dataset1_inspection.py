from pathlib import Path
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Datensatz Pfade
# ============================================================
dir_path = Path("Datensatz/BCICIV_1_asc")
nfo_path = dir_path / "BCICIV_calib_ds1a_nfo.txt"
cnt_path = dir_path / "BCICIV_calib_ds1a_cnt.txt"
mrk_path = dir_path / "BCICIV_calib_ds1a_mrk.txt"

# ============================================================
# Metadaten aus der nfo.txt auslesen
# ============================================================
if nfo_path.exists():
    print(f"Lese Metadaten aus: {nfo_path.name}...")
    with open(nfo_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
        for line in lines:
            line = line.strip()
            if line.startswith("fs:"):
                sfreq = float(line.split(":")[1].strip())
            elif line.startswith("clab:"):
                raw_clab = line.split(":", 1)[1]
                ch_names = raw_clab.replace(",", " ").split()
            elif line.startswith("classes:"):
                raw_classes = line.split(":", 1)[1]
                class_names = raw_classes.replace(",", " ").split()
else:
    print(f"WARNUNG: Metadaten-Datei {nfo_path} nicht gefunden.")

print(f"-> Erkannte Samplingrate: {sfreq} Hz")
print(f"-> Erkannte Klassen: {class_names}")
print(f"-> Anzahl Kanäle: {len(ch_names)}")


# ============================================================
# Kontinuierliche Daten laden & MNE Raw-Objekt erstellen
# ============================================================
print(f"\nLade kontinuierliche Daten aus: {cnt_path.name}...")
df_cnt = pd.read_csv(cnt_path, sep=r'\s+', header=None)

# Struktur: [Zeitschritte x Kanäle] -> Transponieren für MNE zu [Kanäle x Zeitschritte]
# Multiplikation mit 1e-7 konvertiert die ADC-Einheiten (0.1 uV) in Volt
data = df_cnt.values.T * 1e-7 

# MNE Info und RawArray initialisieren
info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
raw = mne.io.RawArray(data, info, verbose=False)

print("\nAllgemeine Informationen")
print("-" * 50)
print(f"Samplingrate : {raw.info['sfreq']} Hz")
print(f"Dauer        : {raw.times[-1]:.1f} s")
print(f"Kanäle       : {raw.ch_names}")


# ============================================================
# Kanaltypen überprüfen
# ============================================================
print("\nKanaltypen")
print("-" * 50)
eeg_counts = raw.get_channel_types().count("eeg")
print(f"EEG-Kanäle   : {eeg_counts}")


# ============================================================
# NaN-Blöcke untersuchen
# ============================================================
n_nan = np.isnan(raw.get_data()).sum()
print("\nNaN-Werte")
print("-" * 50)
print(f"Anzahl NaN-Werte: {n_nan}")


# ============================================================
# Events auslesen (aus der mrk.txt)
# ============================================================
print(f"\nLade Event-Marker aus: {mrk_path.name}...")
df_mrk = pd.read_csv(mrk_path, sep=r'\s+', header=None)

event_samples = df_mrk[0].values.astype(int)
event_labels = df_mrk[1].values.astype(int)

# Umwandlung von [-1, 1] zu [1, 2], da MNE positive Ganzzahlen für Marker verlangt
mne_labels = np.where(event_labels == -1, 1, 2)

events = np.zeros((len(event_samples), 3), dtype=int)
events[:, 0] = event_samples
events[:, 2] = mne_labels

event_id_mapping = {
    f"{class_names[0]} (-1)": 1,
    f"{class_names[1]} (1)": 2
}

print("\nEvent-Typen")
print("-" * 50)
for name, code in event_id_mapping.items():
    print(f"{name:25s} -> MNE Code {code}")


# ============================================================
# Motor-Imagery-Trials identifizieren
# ============================================================
class1_events = events[events[:, 2] == 1]
class2_events = events[events[:, 2] == 2]

print("\nMotor-Imagery-Trials")
print("-" * 50)
print(f"{class_names[0]:15s} : {len(class1_events)}")
print(f"{class_names[1]:15s} : {len(class2_events)}")

# Nur EEG-Kanäle auswählen
raw_eeg = raw.copy().pick("eeg")


# ============================================================
# Rohdaten visualisieren (MNE Plot)
# ============================================================
raw_eeg.plot(
    duration=10,
    scalings="auto",
    title="EEG-Rohdaten (Dataset 1)",
    n_channels=20,  # Zeigt 20 Kanäle gleichzeitig an
    show=True
)


# ============================================================
# Statistiken der EEG-Kanäle
# ============================================================
eeg_matrix = raw_eeg.get_data()

stats = pd.DataFrame({
    "channel": raw_eeg.ch_names,
    "mean": np.nanmean(eeg_matrix, axis=1),
    "std": np.nanstd(eeg_matrix, axis=1),
    "min": np.nanmin(eeg_matrix, axis=1),
    "max": np.nanmax(eeg_matrix, axis=1)
})

print("\nEEG-Statistiken (Auszug der ersten 10 Kanäle)")
print("-" * 50)
print(stats.head(10))


# ============================================================
# Power Spectral Density (PSD)
# ============================================================
# Filterung für Frequenzanalyse
fmax_psd = 45.0 if sfreq == 100.0 else 100.0
raw_eeg.filter(l_freq=1.0, h_freq=fmax_psd, fir_design='firwin', verbose=False)

print("\nBerechne und plotte Power Spectral Density...")
psd = raw_eeg.compute_psd(fmin=1, fmax=fmax_psd)
# Zeigt das spektrale Verhalten gemittelt über alle EEG-Kanäle
psd.plot(average=True, picks="eeg")
plt.show()


# ============================================================
# Mu- und Beta-Bänder bestimmen
# ============================================================
psds, freqs = psd.get_data(return_freqs=True)

bands = {
    "mu": (8, 13),
    "beta": (13, 30)
}

print("\nMittlere Bandleistung (Auszug erste 5 Kanäle)")
print("-" * 50)

for band_name, (fmin, fmax) in bands.items():
    mask = (freqs >= fmin) & (freqs <= fmax)
    power = psds[:, mask].mean(axis=1)

    print(f"\n{band_name.upper()}")
    for ch, p in list(zip(raw_eeg.ch_names, power))[:5]:
        print(f"{ch:5s}: {p:.4e}")


# ============================================================
# Einteilung in Epochen
# ============================================================
event_dict = {
    class_names[0]: 1,
    class_names[1]: 2
}

# Visuelle Cues wurden für 4 Sekunden eingeblendet
epochs = mne.Epochs(
    raw_eeg,
    events,
    event_id=event_dict,
    tmin=0.0,
    tmax=4.0,
    baseline=None,
    preload=True,
    verbose=False
)

print("\nEpochen")
print("-" * 50)
print(epochs)


# ============================================================
# Gemittelte Verläufe
# ============================================================
class1_avg = epochs[class_names[0]].average()
class2_avg = epochs[class_names[1]].average()

class1_avg.plot(window_title=f"Gemittelt: {class_names[0]}")
class2_avg.plot(window_title=f"Gemittelt: {class_names[1]}")


# ============================================================
# Vergleich der motorischen Kanäle C3, Cz und C4
# ============================================================
# Überprüfung, ob die Kanäle im Datensatz existieren (ausgelesen über clab)
target_channels = [ch for ch in ["C3", "Cz", "C4"] if ch in raw_eeg.ch_names]

if target_channels:
    fig, axes = plt.subplots(len(target_channels), 1, figsize=(10, 8), sharex=True)
    if len(target_channels) == 1: 
        axes = [axes]

    for ax, channel in zip(axes, target_channels):
        idx = raw_eeg.ch_names.index(channel)
        
        # Multiplikation mit 1e6 zur Skalierung von Volt in Mikrovolt
        ax.plot(class1_avg.times, class1_avg.data[idx] * 1e6, label=class_names[0])
        ax.plot(class2_avg.times, class2_avg.data[idx] * 1e6, label=class_names[1])
        
        ax.set_title(f"Kanal {channel}")
        ax.set_ylabel("Amplitude [μV]")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()

    axes[-1].set_xlabel("Zeit [s]")
    plt.suptitle("Vergleich der motorischen Kernkanäle (Dataset 1)", fontsize=12)
    plt.tight_layout()
    plt.show()
else:
    print(f"\nDie Fokuskanäle C3, Cz oder C4 wurden in diesem Datensatz nicht gefunden.")
    print(f"Verfügbare Kanäle sind: {raw_eeg.ch_names[:10]} ...")