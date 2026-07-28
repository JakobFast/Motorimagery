"""
Analysiert die Wichtigkeit einzelner EEG-Elektroden für die Motor-Imagery-Klassifikation.

Enthält zwei Ansätze:

1. DIREKTER VERGLEICH (run_channel_comparison_pipeline)
   Trainiert das EEGNet einmal mit allen Kanälen und einmal nur mit C3/Cz/C4
   auf identischem Train/Val/Test-Split -> direkter Accuracy-Vergleich.

2. PERMUTATION IMPORTANCE (channel_permutation_importance)
   Nimmt ein bereits trainiertes Modell (z.B. das "Alle Kanäle"-Modell aus Schritt 1),
   mischt pro Kanal die Werte über die Test-Samples hinweg zufällig durch und misst
   den Accuracy-Abfall. Größerer Abfall = wichtigerer Kanal.

"""

import os
import glob
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from torch.utils.data import Dataset, DataLoader, random_split, ConcatDataset

from architektur import EEGNet, train_model
from evaluation import evaluate_model


# ============================================================
# 1. Hilfsklasse: Dataset auf eine Kanal-Teilmenge reduzieren
# ============================================================
class ChannelSubsetDataset(Dataset):
    """
    Reduziert jeden Sample eines Datensatzes auf eine bestimmte Teilmenge von Kanälen.

    Erwartet X in der Form (1, chans, samples) - also mit der Channel-Dimension
    an Index 1.
    """

    def __init__(self, base_dataset, channel_indices):
        self.base_dataset = base_dataset
        self.channel_indices = channel_indices

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        X, y = self.base_dataset[idx]
        X_sub = X[:, self.channel_indices, :]
        return X_sub, y


def find_channel_indices(ch_names, wanted=("C3", "CZ", "C4")):
    """Findet die Indizes der gewünschten Kanäle, case-insensitive."""
    ch_names_upper = [c.upper() for c in ch_names]
    indices = []
    for w in wanted:
        if w.upper() not in ch_names_upper:
            raise ValueError(
                f"Kanal '{w}' nicht gefunden. Verfügbare Kanäle: {ch_names}"
            )
        indices.append(ch_names_upper.index(w.upper()))
    return indices


def assert_consistent_channel_order(individual_datasets):
    """
    Prüft, ob alle Subjekt-Dateien dieselbe Kanalreihenfolge haben.
    Wichtig, weil wir sie zu einem ConcatDataset zusammenführen und
    danach global per Index (nicht per Name) auf Kanäle zugreifen.
    """
    reference = individual_datasets[0].ch_names
    for i, ds in enumerate(individual_datasets):
        if ds.ch_names != reference:
            raise ValueError(
                f"Kanal-Reihenfolge von Datei #{i} ({ds.cnt_path}) weicht von der "
                f"Referenz (Datei #0) ab. Referenz: {reference}\n"
                f"Abweichend: {ds.ch_names}\n"
                f"-> ConcatDataset würde hier stillschweigend falsche Kanäle vergleichen."
            )
    print(f"Kanal-Reihenfolge über alle {len(individual_datasets)} Subjekte konsistent "
          f"({len(reference)} Kanäle).")
    return reference


# ============================================================
# 2. Direkter Vergleich: Alle Kanäle vs. nur C3/Cz/C4
# ============================================================
def run_channel_comparison_pipeline(
    data_dir, epochs=50, lr=0.0005, seed=42
):
    """
    Trainiert das EEGNet zweimal auf demselben Split:
      - mit allen verfügbaren Kanälen
      - nur mit C3, Cz, C4

    Gibt ein dict mit Ergebnissen (Loss, Accuracy, trainiertes Modell) zurück.
    """
    from dataset1_preprocessing import BCIVDataset1_100Hz_Preprocessing

    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"=== Kanal-Vergleichs-Pipeline gestartet ({device}) ===")

    # --- Daten laden ---
    calib_pattern = os.path.join(data_dir, "*_calib_*_cnt.txt")
    calib_files = sorted(glob.glob(calib_pattern))

    individual_datasets = []
    for filepath in calib_files:
        try:
            dataset = BCIVDataset1_100Hz_Preprocessing(
                cnt_path=filepath, l_freq=8.0, h_freq=30.0,
                tmin=0.0, tmax=4.0, unsqueeze_channel=True
            )
            individual_datasets.append(dataset)
        except Exception as e:
            print(f"❌ Fehler bei {os.path.basename(filepath)}: {e}")

    # Kanalreihenfolge über alle Subjekte prüfen, bevor wir sie zusammenführen
    ch_names = assert_consistent_channel_order(individual_datasets)

    global_dataset = ConcatDataset(individual_datasets)
    _, _, n_channels, n_samples = individual_datasets[0].X.shape

    # --- Gleicher Split für beide Varianten ---
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set, test_set = random_split(
        global_dataset, [0.70, 0.15, 0.15], generator=generator
    )

    motor_indices = find_channel_indices(ch_names, wanted=("C3", "CZ", "C4"))
    print(f"Motor-Kanäle: {[ch_names[i] for i in motor_indices]} "
          f"(Indizes: {motor_indices})")

    configs = [
        ("Alle Kanäle", n_channels, None),
        ("Nur C3/Cz/C4", len(motor_indices), motor_indices),
    ]

    results = {}
    for label, chans_used, indices in configs:
        print(f"\n{'=' * 60}\nTraining: {label}\n{'=' * 60}")

        if indices is not None:
            train_loader = DataLoader(ChannelSubsetDataset(train_set, indices), batch_size=32, shuffle=True)
            val_loader = DataLoader(ChannelSubsetDataset(val_set, indices), batch_size=32, shuffle=False)
            test_loader = DataLoader(ChannelSubsetDataset(test_set, indices), batch_size=32, shuffle=False)
        else:
            train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
            val_loader = DataLoader(val_set, batch_size=32, shuffle=False)
            test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

        model = EEGNet(nb_classes=4, chans=chans_used, samples=n_samples, dropout_rate=0.25)
        trained_model, train_losses, val_losses = train_model(
            model=model, train_loader=train_loader, val_loader=val_loader,
            epochs=epochs, lr=lr, device=device
        )
        avg_loss, avg_acc = evaluate_model(trained_model, test_loader, device)

        results[label] = {
            "loss": avg_loss, "acc": avg_acc,
            "model": trained_model, "test_loader": test_loader,
        }

    print(f"\n{'=' * 60}\nVERGLEICH: Alle Kanäle vs. nur C3/Cz/C4\n{'=' * 60}")
    for label, res in results.items():
        print(f"{label:20s} -> Accuracy: {res['acc']*100:.2f}%  |  Loss: {res['loss']:.4f}")

    return results


# ============================================================
# 3. Permutation Importance: Rangliste ALLER Kanäle
# ============================================================
def _compute_accuracy(model, X, y, device):
    model.eval()
    with torch.no_grad():
        outputs = model(X.to(device))
        preds = torch.argmax(outputs, dim=1)
        return (preds == y.to(device)).float().mean().item()


def channel_permutation_importance(model, test_loader, device, ch_names, n_repeats=5):
    """
    Misst pro Kanal den Accuracy-Abfall, wenn dessen Werte über die
    Test-Samples hinweg zufällig durchmischt werden (Permutation Importance).

    Größerer Abfall = wichtigerer Kanal für das trainierte Modell.
    """
    model.eval()

    # Alle Test-Batches einmal einsammeln, damit wir nicht mehrfach iterieren müssen
    all_X, all_y = [], []
    for X_batch, y_batch in test_loader:
        all_X.append(X_batch)
        all_y.append(y_batch)
    all_X = torch.cat(all_X, dim=0)
    all_y = torch.cat(all_y, dim=0)

    n_channels = all_X.shape[2]  # X shape: (N, 1, chans, samples)
    baseline_acc = _compute_accuracy(model, all_X, all_y, device)
    print(f"Baseline-Accuracy (ohne Permutation): {baseline_acc*100:.2f}%")

    importances = np.zeros(n_channels)
    for ch in range(n_channels):
        drops = []
        for _ in range(n_repeats):
            X_perm = all_X.clone()
            perm_idx = torch.randperm(X_perm.size(0))
            X_perm[:, :, ch, :] = X_perm[perm_idx][:, :, ch, :]
            acc = _compute_accuracy(model, X_perm, all_y, device)
            drops.append(baseline_acc - acc)
        importances[ch] = np.mean(drops)

    # Ranking ausgeben
    order = np.argsort(importances)[::-1]
    print(f"\n{'=' * 60}\nKANAL-WICHTIGKEIT (Permutation Importance)\n{'=' * 60}")
    for rank, ch in enumerate(order[:15], start=1):
        marker = " <-- Motor-Kanal" if ch_names[ch].upper() in ("C3", "CZ", "C4") else ""
        print(f"{rank:2d}. {ch_names[ch]:6s}  Accuracy-Abfall: {importances[ch]*100:6.2f}%{marker}")

    return baseline_acc, importances, order


# ============================================================
# 4. Plot-Funktionen
# ============================================================
def plot_channel_comparison(results):
    """Plot für den direkten Vergleich der Accuracy."""
    labels = list(results.keys())
    accuracies = [results[label]['acc'] * 100 for label in labels]

    plt.figure(figsize=(8, 6))
    bars = plt.bar(labels, accuracies, color=['#4C72B0', '#55A868'], width=0.5, edgecolor='black')
    
    plt.ylabel('Test Accuracy (%)', fontsize=12)
    plt.title('Direkter Vergleich: Alle Kanäle vs. Motor-Kanäle (C3/Cz/C4)', fontsize=14)
    plt.ylim(0, max(accuracies) + 15) # Etwas Platz nach oben für die Text-Labels lassen

    # Prozentwerte auf den Balken anzeigen
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1, 
                 f'{yval:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)

    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("output/channel_comparison_accuracy.png", dpi=300)
    plt.show()

def plot_permutation_importance(importances, order, ch_names, top_n=20):
    """Balkendiagramm der wichtigsten Kanäle laut Permutation Importance."""
    top_indices = order[:top_n]
    top_names = [ch_names[i] for i in top_indices]
    top_importances = [importances[i] * 100 for i in top_indices]

    # Motor-Kanäle farblich abheben
    motor_channels = ["C3", "CZ", "C4"]
    colors = ['#C44E52' if name.upper() in motor_channels else '#4C72B0' for name in top_names]

    plt.figure(figsize=(12, 6))
    bars = plt.bar(top_names, top_importances, color=colors, edgecolor='black')
    
    plt.ylabel('Accuracy-Abfall in % (höher = wichtiger)', fontsize=12)
    plt.title(f'Permutation Importance: Die {top_n} wichtigsten Kanäle', fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=11)
    
    # Legende hinzufügen
    legend_elements = [
        Patch(facecolor='#C44E52', edgecolor='black', label='Motor-Kanäle (C3, Cz, C4)'),
        Patch(facecolor='#4C72B0', edgecolor='black', label='Sonstige Kanäle')
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=11)

    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("output/permutation_importance.png", dpi=300)
    plt.show()


# ============================================================
# 5. Beispiel-Aufruf
# ============================================================
if __name__ == "__main__":
    DATA_DIRECTORY = "Datensatz/BCICIV_1_asc"

    # Schritt 1: Direkter Vergleich (alle Kanäle vs. C3/Cz/C4)
    results = run_channel_comparison_pipeline(DATA_DIRECTORY, epochs=50, lr=0.0005)
    
    # Plot 1 aufrufen
    plot_channel_comparison(results)

    # Schritt 2: Wichtigkeit aller Kanäle, basierend auf dem
    # "Alle Kanäle"-Modell aus Schritt 1
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    full_model = results["Alle Kanäle"]["model"]
    full_test_loader = results["Alle Kanäle"]["test_loader"]

    # ch_names erneut aus einem Subjekt laden (gleiche Reihenfolge wie beim Training,
    # da assert_consistent_channel_order das bereits verifiziert hat)
    from dataset1_preprocessing import BCIVDataset1_100Hz_Preprocessing
    _first_file = sorted(glob.glob(os.path.join(DATA_DIRECTORY, "*_calib_*_cnt.txt")))[0]
    _tmp_dataset = BCIVDataset1_100Hz_Preprocessing(
        cnt_path=_first_file, l_freq=8.0, h_freq=30.0, tmin=0.0, tmax=4.0, unsqueeze_channel=True
    )
    ch_names = _tmp_dataset.ch_names

    baseline_acc, importances, order = channel_permutation_importance(
        full_model, full_test_loader, device, ch_names, n_repeats=5
    )
    
    # Plot 2 aufrufen
    plot_permutation_importance(importances, order, ch_names, top_n=20)