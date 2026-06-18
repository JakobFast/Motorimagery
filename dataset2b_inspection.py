"""
EEG-Kanäle:
    C3, Cz, C4

EOG-Kanäle:
    EOG:ch01, EOG:ch02, EOG:ch03

Samplingrate:
    250 Hz

Klassen:
    769 -> linke Hand
    770 -> rechte Hand
"""

from pathlib import Path
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Datensatz laden
# ============================================================

# Proband 1, Session 1
file_path = Path("Datensatz/BCICIV_2b_gdf/B0101T.gdf")

raw = mne.io.read_raw_gdf(
    file_path,
    preload=True
)

raw.rename_channels({
    "EEG:C3": "C3",
    "EEG:Cz": "Cz",
    "EEG:C4": "C4",
    "EOG:ch01": "EOG1",
    "EOG:ch02": "EOG2",
    "EOG:ch03": "EOG3",
})

print(raw)

print("\nAllgemeine Informationen")
print("-" * 50)
print(f"Samplingrate : {raw.info['sfreq']} Hz")
print(f"Dauer        : {raw.times[-1]:.1f} s")
print(f"Kanäle       : {raw.ch_names}")


# ============================================================
# Kanaltypen setzen
# ============================================================

# Die ersten drei Kanäle sind EEG: Dynamikbereich von ±100μV
# Die letzten drei Kanäle sind EOG: Dynamikbereich von ±1mV

channel_types = {
    raw.ch_names[0]: "eeg",
    raw.ch_names[1]: "eeg",
    raw.ch_names[2]: "eeg",
    raw.ch_names[3]: "eog",
    raw.ch_names[4]: "eog",
    raw.ch_names[5]: "eog",
}

raw.set_channel_types(channel_types)

print("\nKanaltypen")
print("-" * 50)

for name, ch_type in zip(
        raw.ch_names,
        raw.get_channel_types()):
    print(f"{name:12s} {ch_type}")


# ============================================================
# NaN-Blöcke zwischen Runs untersuchen
# ============================================================

# Moderne MNE Reader lösen NaN automatisch auf
data = raw.get_data()

n_nan = np.isnan(data).sum()

print("\nNaN-Werte")
print("-" * 50)
print(f"Anzahl NaN-Werte: {n_nan}")


# ============================================================
# Events auslesen
# ============================================================

event_id_mapping = {
    "769": 769,    # Linke Hand
    "770": 770,    # Rechte Hand
    "1023": 1023   # Artefakt
}
 
# Andere Events werden ignoriert
events, event_id = mne.events_from_annotations(raw, event_id=event_id_mapping)

print("\nEvent-Typen")
print("-" * 50)
for name, code in event_id.items():
    print(f"{name:20s} -> {code}")


# ============================================================
# Linke und rechte Hand identifizieren
# ============================================================

left_events = events[events[:, 2] == 769]
right_events = events[events[:, 2] == 770]
artifact_events = events[events[:, 2] == 1023]

print("\nMotor-Imagery-Trials")
print("-" * 50)
print(f"Linke Hand  : {len(left_events)}")
print(f"Rechte Hand : {len(right_events)}")
print(f"Artefakte   : {len(artifact_events)}")


# ============================================================
# Nur EEG-Kanäle auswählen
# ============================================================

raw_eeg = raw.copy().pick("eeg")

print("\nEEG-Kanäle")
print("-" * 50)
print(raw_eeg.ch_names)


# ============================================================
# Rohdaten visualisieren
# ============================================================

raw_eeg.plot(
    duration=10,
    scalings="auto",
    title="EEG-Rohdaten"
)


# ============================================================
# EOG separat betrachten
# ============================================================

raw_eog = raw.copy().pick("eog")

raw_eog.plot(
    duration=10,
    scalings="auto",
    title="EOG-Signale"
)


# ============================================================
# Statistiken der EEG-Kanäle
# ============================================================

eeg = raw_eeg.get_data()

stats = pd.DataFrame({
    "channel": raw_eeg.ch_names,
    "mean": np.nanmean(eeg, axis=1),
    "std": np.nanstd(eeg, axis=1),
    "min": np.nanmin(eeg, axis=1),
    "max": np.nanmax(eeg, axis=1)
})

print("\nEEG-Statistiken")
print("-" * 50)
print(stats)


# ============================================================
# Histogramm der EEG-Werte
# ============================================================

plt.figure(figsize=(8, 5))

plt.hist(
    eeg.ravel(),
    bins=200
)

plt.xlabel("Amplitude")
plt.ylabel("Häufigkeit")
plt.title("Verteilung der EEG-Amplituden")
plt.tight_layout()
plt.show()


# ============================================================
# Power Spectral Density
# ============================================================

# Frequenzen außerhalb des Zielbereichs dämpfen
raw_eeg.filter(l_freq=1.0, h_freq=40.0)
psd = raw_eeg.compute_psd(fmin=1, fmax=40)

psd.plot(average=True)


# ============================================================
# Mu- und Beta-Bänder bestimmen
# ============================================================

psds, freqs = psd.get_data(return_freqs=True)

bands = {
    "mu": (8, 13),
    "beta": (13, 30)
}

print("\nMittlere Bandleistung")
print("-" * 50)

for band_name, (fmin, fmax) in bands.items():

    mask = (freqs >= fmin) & (freqs <= fmax)

    power = psds[:, mask].mean(axis=1)

    print(f"\n{band_name.upper()}")

    for ch, p in zip(raw_eeg.ch_names, power):
        print(f"{ch:5s}: {p:.4e}")


# ============================================================
# Einteilung in Epochen
# ============================================================

event_dict = {
    "left": 769,
    "right": 770
}

# 120 Trials, je 4 Sekunden
# Zerlege das kontinuierliche Signal in 120 Zeitfenster, die am Startzeitpunkt des Auslösers ausgerichtet sind

epochs = mne.Epochs(
    raw_eeg,
    events,
    event_id=event_dict,
    tmin=0.0,
    tmax=4.0,
    baseline=None,
    preload=True,
    reject_by_annotation=True
)

print("\nEpochen")
print("-" * 50)
print(epochs)


# ============================================================
# Gemittelte Verläufe
# ============================================================

left_avg = epochs["left"].average()
right_avg = epochs["right"].average()

left_avg.plot(
    window_title="Linke Hand"
)

right_avg.plot(
    window_title="Rechte Hand"
)


# ============================================================
# Vergleich C3 und C4
# ============================================================

fig, axes = plt.subplots(
    2,
    1,
    figsize=(10, 6),
    sharex=True
)

for ax, channel in zip(axes, ["C3", "C4"]):
    idx = raw_eeg.ch_names.index(channel)

    ax.plot(
        left_avg.times,
        left_avg.data[idx],
        label="Linke Hand"
    )

    ax.plot(
        right_avg.times,
        right_avg.data[idx],
        label="Rechte Hand"
    )

    ax.set_title(channel)
    ax.legend()

axes[-1].set_xlabel("Zeit [s]")
plt.tight_layout()
plt.show()