from pathlib import Path
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Datensatz laden
# ============================================================

data_dir = Path("BCICIV_1_asc")

# Teilnehmer 1
cnt_file = data_dir / "BCICIV_calib_ds1a_cnt.txt"
mrk_file = data_dir / "BCICIV_calib_ds1a_mrk.txt"
nfo_file = data_dir / "BCICIV_calib_ds1a_nfo.txt"

raw = np.loadtxt(cnt_file) 
#print(raw.shape)

markers = np.loadtxt(mrk_file)
#print(markers.shape)



# ============================================================
# Epochen
# ============================================================

sfreq = 100
duration = 4
window_size = sfreq * duration

cue_samples = markers[:, 0].astype(int)
cue_labels = markers[:, 1]

epochs_list = []
labels_list = []

# Schleife über alle Cues, um die Zeitfenster herauszuschneiden
for i in range(len(cue_samples)):
    start_idx = cue_samples[i]
    end_idx = start_idx + window_size
    
    # Sicherstellen, dass wir nicht über das Ende des Datensatzes hinausschneiden
    if end_idx <= len(raw):
        # Slice extrahieren: Form [400, 59] -> 400 Zeitschritte, 59 Kanäle
        epoch = raw[start_idx:end_idx, :]
        
        epochs_list.append(epoch)
        labels_list.append(cue_labels[i])

# In finale NumPy-Arrays umwandeln
X = np.array(epochs_list)  # Form: [Anzahl_Trials, 400, 59]
y = np.array(labels_list)  # Form: [Anzahl_Trials]

#Anpassen der Labels: 
X = np.transpose(X, (0, 2, 1))
y = np.where(y == -1, 0, 1)





# ============================================================
# Splitten der Sets 
# ============================================================

from sklearn.model_selection import train_test_split

# Wir teilen die Daten auf: 80% für das Training, 20% für den Test.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)



# ============================================================
# PyTorch Datasets & DataLoader
# ============================================================
import torch
from torch.utils.data import TensorDataset, DataLoader

# 1. NumPy Arrays in PyTorch Tensoren umwandeln
# X muss float32 sein (für die Gewichte des Netzwerks), y muss long sein (für Cross-Entropy Loss)
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)

X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)


# 2. In ein PyTorch TensorDataset packen (verbindet Daten und Labels)
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)


# 3. DataLoader erstellen
# Eine Batch Size von 16 oder 32 ist bei 160 Trials ein guter Startwert.
# shuffle=True ist nur fürs Training wichtig, damit das Modell nicht die Reihenfolge lernt.
batch_size = 16

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


# ============================================================
# Testen des Loaders
# ============================================================
# Wir holen uns testweise die erste Ladung (Batch) Daten ab
first_batch_X, first_batch_y = next(iter(train_loader))

print("--- DataLoader einsatzbereit! ---")
print(f"Form einer Trainings-Batch X: {first_batch_X.shape}") # Erwartet: [16, 59, 400]
print(f"Form einer Trainings-Batch y: {first_batch_y.shape}") # Erwartet: [16]


# ============================================================
# Deep Learning Modell (Einfaches 1D-CNN)
# ============================================================
import torch.nn as nn
import torch.optim as optim

class SimpleEEGNet(nn.Module):
    def __init__(self):
        super(SimpleEEGNet, self).__init__()
        
        # 1. Convolutional Layer: Scannt die Zeitachse ab
        # Wir starten mit 59 Kanälen (In-Channels) und machen daraus 16 Features (Out-Channels)
        self.conv1 = nn.Conv1d(in_channels=59, out_channels=16, kernel_size=15, stride=2, padding=7)
        self.bn1 = nn.BatchNorm1d(16)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2) # Halbiert die Zeitachse
        
        # Nach Conv1 und Pooling ist die Zeitachse von 400 auf 100 geschrumpft (400 / 2 / 2)
        # 16 Features * 100 Zeitschritte = 1600 Neuronen im Flatten-Layer
        self.flatten = nn.Flatten()
        
        # 2. Fully Connected Layer (Ausgabe für 2 Klassen: Links vs. Rechts)
        self.fc = nn.Linear(16 * 100, 2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

# Modell instanziieren
model = SimpleEEGNet()


# ============================================================
# Loss-Funktion & Optimizer definieren
# ============================================================
# CrossEntropyLoss ist der Standard für Klassifikation (Klasse 0 oder 1)
criterion = nn.CrossEntropyLoss()

# Adam ist der unkomplizierteste Optimizer für den Einstieg
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("--- Modell, Loss und Optimizer erfolgreich erstellt! ---")
print(model)


# ============================================================
# Trainingsschleife (Training Loop)
# ============================================================
epochs = 20  # Wie oft das Modell den gesamten Datensatz sieht

print("--- Starte Training ---")
for epoch in range(epochs):
    model.train()  # Modell in Trainingsmodus versetzen
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Schleife über alle Batches aus dem DataLoader
    for batch_X, batch_y in train_loader:
        # 1. Gradienten zurücksetzen
        optimizer.zero_grad()
        
        # 2. Vorwärtslauf (Forward Pass): Vorhersage berechnen
        outputs = model(batch_X)
        
        # 3. Fehler berechnen (Loss)
        loss = criterion(outputs, batch_y)
        
        # 4. Rückwärtslauf (Backward Pass): Gradienten berechnen
        loss.backward()
        
        # 5. Gewichte anpassen (Optimierungsschritt)
        optimizer.step()
        
        # Statistiken sammeln
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += batch_y.size(0)
        correct += (predicted == batch_y).sum().item()
    
    # Berechne Durchschnittswerte für die Epoche
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = (correct / total) * 100
    
    print(f"Epoche [{epoch+1}/{epochs}] -> Loss: {epoch_loss:.4f} | Genauigkeit (Train): {epoch_acc:.2f}%")


# ============================================================
# Auswertung auf dem Testset
# ============================================================
model.eval()  # Modell in Evaluierungsmodus versetzen (schaltet BatchNorm um)
test_correct = 0
test_total = 0

with torch.no_grad():  # Keine Gradientenberechnung beim Testen (spart Speicher)
    for batch_X, batch_y in test_loader:
        outputs = model(batch_X)
        _, predicted = torch.max(outputs.data, 1)
        test_total += batch_y.size(0)
        test_correct += (predicted == batch_y).sum().item()

test_acc = (test_correct / test_total) * 100
print("\n--- Training Beendet ---")
print(f"Finale Genauigkeit auf den ungelernten Testdaten: {test_acc:.2f}%")
