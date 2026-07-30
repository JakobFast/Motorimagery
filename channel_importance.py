"""
Analysiert die Wichtigkeit einzelner EEG-Elektroden für die Motor-Imagery-Klassifikation.

Enthält drei Ansätze:

1. DIREKTER VERGLEICH (run_channel_comparison_pipeline)
   Trainiert das EEGNet einmal mit allen Kanälen und einmal nur mit C3/Cz/C4
   auf identischem Train/Val/Test-Split -> direkter Accuracy-Vergleich.

2. PERMUTATION IMPORTANCE (channel_permutation_importance)
   Nimmt ein bereits trainiertes Modell (z.B. das "Alle Kanäle"-Modell aus Schritt 1),
   mischt pro Kanal die Werte über die Test-Samples hinweg zufällig durch und misst
   den Accuracy-Abfall. Größerer Abfall = wichtigerer Kanal.

3. CAPTUM-EXPLAINABILITY (channel_attribution_captum)
   Saliency: Berechnet den Gradienten der Modell-Ausgabe bezüglich des Inputs.
   Integrated Gradients (IG): Nicht nur ein einzelner Gradient an einem Punkt,
   sondern der Mittelwert über einen Pfad von einem Eingang zum echten Input.
   Das ist feiner als Permutation Importance, weil es nicht nur
   einen Gesamt-Effekt pro Kanal, sondern eine Beitrag
   pro Sample und Zeitpunkt liefert.
"""

import os
import glob
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from torch.utils.data import Dataset, DataLoader, random_split, ConcatDataset

try:
    from scipy.stats import spearmanr
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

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
# 2. Allgemeine Hilfsfunktionen
# ============================================================
def _collect_loader(loader):
    """Sammelt alle Batches eines DataLoaders in Tensoren."""
    all_X, all_y = [], []
    for X, y in loader:
        all_X.append(X)
        all_y.append(y)
    return torch.cat(all_X, dim=0), torch.cat(all_y, dim=0)


def _ensure_output_dir():
    os.makedirs("output", exist_ok=True)


def _motor_channel_colors(names):
    """Farbkodierung für Motor-Kanäle (C3/Cz/C4)."""
    motor_channels = {"C3", "CZ", "C4"}
    return ["#C44E52" if str(name).upper() in motor_channels else "#4C72B0" for name in names]


def _save_figure(filename):
    _ensure_output_dir()
    plt.savefig(os.path.join("output", filename), dpi=300)


# ============================================================
# 3. Direkter Vergleich: Alle Kanäle vs. nur C3/Cz/C4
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
# 4. Permutation Importance: Rangliste ALLER Kanäle
# ============================================================
def _compute_accuracy(model, X, y, device):
    model.eval()
    with torch.no_grad():
        outputs = model(X.to(device))
        preds = torch.argmax(outputs, dim=1)
        return (preds == y.to(device)).float().mean().item()


def channel_permutation_importance(model, test_loader, device, ch_names, n_repeats=15):
    """
    Misst pro Kanal den Accuracy-Abfall, wenn dessen Werte über die
    Test-Samples hinweg zufällig durchmischt werden (Permutation Importance).

    Größerer Abfall = wichtigerer Kanal für das trainierte Modell.
    """
    model.eval()

    all_X, all_y = _collect_loader(test_loader)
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
        importances[ch] = np.median(drops)

    # Ranking ausgeben
    order = np.argsort(importances)[::-1]
    print(f"\n{'=' * 60}\nKANAL-WICHTIGKEIT (Permutation Importance)\n{'=' * 60}")
    for rank, ch in enumerate(order[:15], start=1):
        marker = " <-- Motor-Kanal" if ch_names[ch].upper() in ("C3", "CZ", "C4") else ""
        print(f"{rank:2d}. {ch_names[ch]:6s}  Accuracy-Abfall: {importances[ch]*100:6.2f}%{marker}")

    return baseline_acc, importances, order


# ============================================================
# 5. Captum-basierte Kanal-Attribution
# ============================================================
def _average_saliency_over_noise(explainer, X_batch, target_batch,
                                 n_noise_samples=10, noise_scale=0.01):
    """Saliency über mehrere verrauschte Varianten mitteln."""
    base_std = X_batch.std().detach().clamp(min=1e-6)
    noise_std = noise_scale * base_std

    attributions = []
    for _ in range(n_noise_samples):
        X_noisy = X_batch + torch.randn_like(X_batch) * noise_std
        attr = explainer.attribute(X_noisy, target=target_batch, abs=True)
        attributions.append(attr)

    return torch.stack(attributions, dim=0).mean(dim=0)


def _average_ig_over_baselines(explainer, X_batch, target_batch,
                               n_baselines=5, baseline_scale=0.01, ig_steps=50):
    """Integrated Gradients über mehrere Baselines mitteln."""
    baselines = [torch.zeros_like(X_batch)]

    if n_baselines > 1:
        base_std = X_batch.std().detach().clamp(min=1e-6)
        scale = baseline_scale * base_std
        for _ in range(n_baselines - 1):
            baselines.append(torch.randn_like(X_batch) * scale)

    attributions = []
    for baseline in baselines:
        attr = explainer.attribute(
            X_batch,
            baselines=baseline,
            target=target_batch,
            n_steps=ig_steps,
        )
        attributions.append(attr.abs())

    return torch.stack(attributions, dim=0).mean(dim=0)


def channel_attribution_captum(
    model, test_loader, device, ch_names, method="ig",
    batch_size=32, ig_steps=50,
    saliency_noise_samples=10, saliency_noise_scale=0.01,
    ig_baselines=5, ig_baseline_scale=0.01
):
    """
    method: "saliency" oder "ig" (Integrated Gradients).

    Saliency wird über mehrere Noise-Varianten gemittelt.
    IG wird über mehrere Baselines gemittelt.
    """
    from captum.attr import Saliency, IntegratedGradients

    model.eval()
    all_X, _ = _collect_loader(test_loader)
    all_X = all_X.to(device)

    with torch.no_grad():
        preds = torch.argmax(model(all_X), dim=1)

    if method == "saliency":
        explainer = Saliency(model)
    elif method == "ig":
        explainer = IntegratedGradients(model)
    else:
        raise ValueError(f"Unbekannte Methode: '{method}'. Nutze 'saliency' oder 'ig'.")

    n_channels = all_X.shape[2]
    channel_scores = np.zeros(n_channels)

    for i in range(0, all_X.size(0), batch_size):
        X_batch = all_X[i:i + batch_size].clone().detach().requires_grad_(True)
        target_batch = preds[i:i + batch_size]

        if method == "saliency":
            attr = _average_saliency_over_noise(
                explainer,
                X_batch,
                target_batch,
                n_noise_samples=saliency_noise_samples,
                noise_scale=saliency_noise_scale,
            )
        else:
            attr = _average_ig_over_baselines(
                explainer,
                X_batch,
                target_batch,
                n_baselines=ig_baselines,
                baseline_scale=ig_baseline_scale,
                ig_steps=ig_steps,
            )

        channel_scores += attr.sum(dim=(0, 1, 3)).detach().cpu().numpy()

    channel_scores /= all_X.size(0)

    order = np.argsort(channel_scores)[::-1]
    label = "Saliency" if method == "saliency" else "Integrated Gradients"
    print(f"\n{'=' * 60}\nKANAL-WICHTIGKEIT ({label})\n{'=' * 60}")
    for rank, ch in enumerate(order[:15], start=1):
        marker = " <-- Motor-Kanal" if ch_names[ch].upper() in ("C3", "CZ", "C4") else ""
        print(f"{rank:2d}. {ch_names[ch]:6s}  Attribution: {channel_scores[ch]:8.4f}{marker}")

    return channel_scores, order


def compare_importance_rankings(ch_names, ranking_dict):
    """
    ranking_dict: {"Permutation": order_array, "IG": order_array, ...}
    Jeder order_array ist eine Kanal-Index-Rangliste wie von den obigen
    Funktionen zurückgegeben (order[0] = wichtigster Kanal).

    Gibt paarweise Spearman-Rangkorrelationen aus.
    """
    labels = list(ranking_dict.keys())
    print(f"\n{'=' * 60}\nVERGLEICH DER METHODEN (Top-10 Kanäle)\n{'=' * 60}")
    for label, order in ranking_dict.items():
        top10 = [ch_names[i] for i in order[:10]]
        print(f"{label:15s}: {top10}")

    if not _HAS_SCIPY or len(labels) < 2:
        if not _HAS_SCIPY:
            print("\n(scipy nicht installiert - keine Rangkorrelation berechnet)")
        return

    print(f"\nSpearman-Rangkorrelation zwischen den Methoden:")
    n_channels = len(ch_names)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            rank_i = np.argsort(ranking_dict[labels[i]])
            rank_j = np.argsort(ranking_dict[labels[j]])
            corr, _ = spearmanr(rank_i, rank_j)
            print(f"  {labels[i]:15s} <-> {labels[j]:15s}: rho = {corr:.3f}")


# ============================================================
# 6. Plot-Funktionen
# ============================================================
def plot_channel_comparison(results):
    """Plot für den direkten Vergleich der Accuracy."""
    labels = list(results.keys())
    accuracies = [results[label]['acc'] * 100 for label in labels]

    plt.figure(figsize=(8, 6))
    bars = plt.bar(labels, accuracies, color=['#4C72B0', '#55A868'], width=0.5, edgecolor='black')

    plt.ylabel('Test Accuracy (%)', fontsize=12)
    plt.title('Direkter Vergleich: Alle Kanäle vs. Motor-Kanäle (C3/Cz/C4)', fontsize=14)
    plt.ylim(0, max(accuracies) + 15)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1,
                 f'{yval:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)

    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    _save_figure("channel_comparison_accuracy.png")
    plt.show()


def plot_permutation_importance(importances, order, ch_names, top_n=20):
    """Balkendiagramm der wichtigsten Kanäle laut Permutation Importance."""
    top_indices = order[:top_n]
    top_names = [ch_names[i] for i in top_indices]
    top_importances = [importances[i] * 100 for i in top_indices]

    plt.figure(figsize=(12, 6))
    bars = plt.bar(top_names, top_importances, color=_motor_channel_colors(top_names), edgecolor='black')

    plt.ylabel('Accuracy-Abfall in % (höher = wichtiger)', fontsize=12)
    plt.title(f'Permutation Importance: Die {top_n} wichtigsten Kanäle', fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=11)

    legend_elements = [
        Patch(facecolor='#C44E52', edgecolor='black', label='Motor-Kanäle (C3, Cz, C4)'),
        Patch(facecolor='#4C72B0', edgecolor='black', label='Sonstige Kanäle')
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=11)

    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    _save_figure("permutation_importance.png")
    plt.show()


def plot_attribution_importance(scores, order, ch_names, method_label, top_n=20):
    """Balkendiagramm der wichtigsten Kanäle laut Captum-Attribution."""
    top_indices = order[:top_n]
    top_names = [ch_names[i] for i in top_indices]
    top_scores = [scores[i] for i in top_indices]

    plt.figure(figsize=(12, 6))
    bars = plt.bar(top_names, top_scores, color=_motor_channel_colors(top_names), edgecolor='black')

    plt.ylabel(f'{method_label}-Attribution (höher = wichtiger)', fontsize=12)
    plt.title(f'{method_label}: Die {top_n} wichtigsten Kanäle', fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=11)

    legend_elements = [
        Patch(facecolor='#C44E52', edgecolor='black', label='Motor-Kanäle (C3, Cz, C4)'),
        Patch(facecolor='#4C72B0', edgecolor='black', label='Sonstige Kanäle')
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=11)

    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    safe_name = method_label.lower().replace(" ", "_")
    _save_figure(f"{safe_name}_importance.png")
    plt.show()


def plot_methods_side_by_side(ch_names, results_dict, top_n=15):
    """
    results_dict: {"Permutation": (scores, order), "IG": (scores, order), ...}
    Zeigt alle Methoden in Subplots nebeneinander, normiert auf [0, 1] pro
    Methode, damit die unterschiedlichen Skalen (Accuracy-Abfall vs.
    Gradienten-Attribution) vergleichbar sind.
    """
    n_methods = len(results_dict)
    fig, axes = plt.subplots(1, n_methods, figsize=(6 * n_methods, 6), sharey=True)
    if n_methods == 1:
        axes = [axes]

    for ax, (label, (scores, order)) in zip(axes, results_dict.items()):
        top_indices = order[:top_n]
        top_names = [ch_names[i] for i in top_indices]
        raw = np.array([scores[i] for i in top_indices], dtype=float)
        normed = raw / raw.max() if raw.max() > 0 else raw
        colors = _motor_channel_colors(top_names)

        ax.bar(top_names, normed, color=colors, edgecolor='black')
        ax.set_title(label, fontsize=13)
        ax.set_xticks(range(len(top_names)))
        ax.set_xticklabels(top_names, rotation=45, ha='right', fontsize=10)
        ax.grid(axis='y', linestyle='--', alpha=0.7)

    axes[0].set_ylabel('Normierte Wichtigkeit', fontsize=12)
    fig.suptitle('Methodenvergleich: Kanal-Wichtigkeit', fontsize=15)
    plt.tight_layout()
    _save_figure("methods_comparison.png")
    plt.show()


# ============================================================
# 7. Aufruf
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
        full_model, full_test_loader, device, ch_names, n_repeats=10
    )

    # Plot 2 aufrufen
    plot_permutation_importance(importances, order, ch_names, top_n=20)

    # Integrated Gradients
    ig_scores, ig_order = channel_attribution_captum(
        full_model, full_test_loader, device, ch_names, method="ig"
    )
    plot_attribution_importance(ig_scores, ig_order, ch_names, "Integrated Gradients")

    # Saliency
    sal_scores, sal_order = channel_attribution_captum(
        full_model, full_test_loader, device, ch_names, method="saliency"
    )
    plot_attribution_importance(sal_scores, sal_order, ch_names, "Saliency")

    # Ranglisten vergleichen
    rankings = {
        "Permutation": order,
        "Integrated Gradients": ig_order,
        "Saliency": sal_order,
    }
    compare_importance_rankings(ch_names, rankings)

    # Seite an Seite plotten
    results_for_plot = {
        "Permutation": (importances, order),
        "Integrated Gradients": (ig_scores, ig_order),
        "Saliency": (sal_scores, sal_order),
    }
    plot_methods_side_by_side(ch_names, results_for_plot)