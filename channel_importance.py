"""
Analysiert die Wichtigkeit einzelner EEG-Elektroden für die Motor-Imagery-Klassifikation.
Führt das Training und die Evaluation über 11 verschiedene Seeds aus und
mittelt am Ende die Ergebnisse, um robustere Aussagen zu erhalten.

Enthält drei Ansätze:

1. DIREKTER VERGLEICH (run_channel_comparison_pipeline)
   Trainiert das EEGNet einmal mit allen Kanälen und einmal nur mit C3/Cz/C4
   auf identischem Train/Val/Test-Split

2. PERMUTATION IMPORTANCE (channel_permutation_importance)
   Nimmt ein bereits trainiertes Modell, mischt pro Kanal die Werte über die
   Test-Samples hinweg zufällig durch und misst den Accuracy-Abfall.

3. CAPTUM-EXPLAINABILITY (channel_attribution_captum)
   Saliency: Berechnet den Gradienten der Modell-Ausgabe bezüglich des Inputs.
   Integrated Gradients (IG): Nicht nur ein einzelner Gradient an einem Punkt,
   sondern der Mittelwert über einen Pfad von einem Eingang zum echten Input.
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
from dataset1_preprocessing import BCIVDataset1_100Hz_Preprocessing, SkipSubjectError

# ============================================================
# 1. Hilfsklasse: Dataset auf eine Kanal-Teilmenge reduzieren
# ============================================================
class ChannelSubsetDataset(Dataset):
    """
    Reduziert jeden Sample eines Datensatzes auf eine bestimmte Teilmenge von Kanälen.
    Erwartet X in der Form (1, chans, samples).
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
            raise ValueError(f"Kanal '{w}' nicht gefunden. Verfügbare Kanäle: {ch_names}")
        indices.append(ch_names_upper.index(w.upper()))
    return indices

def assert_consistent_channel_order(individual_datasets):
    """Prüft, ob alle Subjekt-Dateien dieselbe Kanalreihenfolge haben."""
    reference = individual_datasets[0].ch_names
    for i, ds in enumerate(individual_datasets):
        if ds.ch_names != reference:
            raise ValueError(f"Kanal-Reihenfolge weicht ab.")
    print(f"Kanal-Reihenfolge über alle {len(individual_datasets)} Subjekte konsistent ({len(reference)} Kanäle).")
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
def run_channel_comparison_pipeline(global_dataset, ch_names, n_samples, device, epochs=50, lr=0.0008, seed=42, nb_classes=2):
    """
    Trainiert das EEGNet zweimal auf demselben Split:
      - mit allen verfügbaren Kanälen
      - nur mit C3, Cz, C4
    """
    n_channels = len(ch_names)
    torch.manual_seed(seed)
    np.random.seed(seed)

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set, test_set = random_split(
        global_dataset, [0.70, 0.15, 0.15], generator=generator
    )

    motor_indices = find_channel_indices(ch_names, wanted=("C3", "CZ", "C4"))
    
    configs = [
        ("Alle Kanäle", n_channels, None),
        ("Nur C3/Cz/C4", len(motor_indices), motor_indices),
    ]

    results = {}
    for label, chans_used, indices in configs:
        print(f"--- Training: {label} ---")
        if indices is not None:
            train_loader = DataLoader(ChannelSubsetDataset(train_set, indices), batch_size=16, shuffle=True)
            val_loader = DataLoader(ChannelSubsetDataset(val_set, indices), batch_size=16, shuffle=False)
            test_loader = DataLoader(ChannelSubsetDataset(test_set, indices), batch_size=16, shuffle=False)
        else:
            train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
            val_loader = DataLoader(val_set, batch_size=16, shuffle=False)
            test_loader = DataLoader(test_set, batch_size=16, shuffle=False)

        model = EEGNet(nb_classes=nb_classes, chans=chans_used, samples=n_samples, dropout_rate=0.25)
        trained_model, _, _ = train_model(
            model=model, train_loader=train_loader, val_loader=val_loader,
            epochs=epochs, lr=lr, device=device
        )
        
        avg_loss, avg_acc, *_ = evaluate_model(trained_model, test_loader, device, num_classes=nb_classes)

        results[label] = {
            "loss": avg_loss, "acc": avg_acc,
            "model": trained_model, "test_loader": test_loader,
        }

    return results


# ============================================================
# 4. Permutation Importance
# ============================================================
def _compute_accuracy(model, X, y):
    outputs = model(X)
    preds = torch.argmax(outputs, dim=1)
    return (preds == y).float().mean().item()

@torch.no_grad()
def channel_permutation_importance(model, test_loader, device, ch_names, n_repeats=30):
    model.eval()
    all_X, all_y = _collect_loader(test_loader)
    all_X = all_X.to(device)
    all_y = all_y.to(device)
    
    n_channels = all_X.shape[2]
    baseline_acc = _compute_accuracy(model, all_X, all_y)

    importances = np.zeros(n_channels)
    for ch in range(n_channels):
        drops = []
        for _ in range(n_repeats):
            X_perm = all_X.clone()
            
            perm_idx = torch.randperm(X_perm.size(0), device=device)
            
            X_perm[:, :, ch, :] = X_perm[perm_idx][:, :, ch, :]
            acc = _compute_accuracy(model, X_perm, all_y)
            drops.append(baseline_acc - acc)
        importances[ch] = np.median(drops)

    order = np.argsort(importances)[::-1]
    return baseline_acc, importances, order


# ============================================================
# 5. Captum-basierte Kanal-Attribution
# ============================================================
def _average_saliency_over_noise(explainer, X_batch, target_batch, n_noise_samples=10, noise_scale=0.01):
    base_std = X_batch.std().detach().clamp(min=1e-6)
    noise_std = noise_scale * base_std
    attributions = []
    for _ in range(n_noise_samples):
        X_noisy = X_batch + torch.randn_like(X_batch) * noise_std
        attr = explainer.attribute(X_noisy, target=target_batch, abs=True)
        attributions.append(attr)
    return torch.stack(attributions, dim=0).mean(dim=0)

def _average_ig_over_baselines(explainer, X_batch, target_batch, n_baselines=5, baseline_scale=0.01, ig_steps=100):
    baselines = [torch.zeros_like(X_batch)]
    if n_baselines > 1:
        base_std = X_batch.std().detach().clamp(min=1e-6)
        scale = baseline_scale * base_std
        for _ in range(n_baselines - 1):
            baselines.append(torch.randn_like(X_batch) * scale)
    attributions = []
    for baseline in baselines:
        attr = explainer.attribute(X_batch, baselines=baseline, target=target_batch, n_steps=ig_steps)
        attributions.append(attr.abs())
    return torch.stack(attributions, dim=0).mean(dim=0)

def channel_attribution_captum(model, test_loader, device, ch_names, method="ig",
                               batch_size=32, ig_steps=100, saliency_noise_samples=10, 
                               saliency_noise_scale=0.01, ig_baselines=5, ig_baseline_scale=0.01):
    from captum.attr import Saliency, IntegratedGradients

    model.eval()
    all_X, _ = _collect_loader(test_loader)
    all_X = all_X.to(device)

    with torch.no_grad():
        preds = torch.argmax(model(all_X), dim=1)

    explainer = Saliency(model) if method == "saliency" else IntegratedGradients(model)
    n_channels = all_X.shape[2]
    channel_scores = np.zeros(n_channels)

    for i in range(0, all_X.size(0), batch_size):
        X_batch = all_X[i:i + batch_size].clone().detach().requires_grad_(True)
        target_batch = preds[i:i + batch_size]

        if method == "saliency":
            attr = _average_saliency_over_noise(explainer, X_batch, target_batch, n_noise_samples=saliency_noise_samples, noise_scale=saliency_noise_scale)
        else:
            attr = _average_ig_over_baselines(explainer, X_batch, target_batch, n_baselines=ig_baselines, baseline_scale=ig_baseline_scale, ig_steps=ig_steps)

        channel_scores += attr.sum(dim=(0, 1, 3)).detach().cpu().numpy()

    channel_scores /= all_X.size(0)
    order = np.argsort(channel_scores)[::-1]
    return channel_scores, order

def compare_importance_rankings(ch_names, ranking_dict):
    labels = list(ranking_dict.keys())
    print(f"\n{'=' * 60}\nVERGLEICH DER METHODEN (Top-10 Kanäle nach Mittelung)\n{'=' * 60}")
    for label, order in ranking_dict.items():
        top10 = [ch_names[i] for i in order[:10]]
        print(f"{label:20s}: {top10}")

    if not _HAS_SCIPY or len(labels) < 2:
        return

    print(f"\nSpearman-Rangkorrelation zwischen den gemittelten Methoden:")
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            rank_i = np.argsort(ranking_dict[labels[i]])
            rank_j = np.argsort(ranking_dict[labels[j]])
            corr, _ = spearmanr(rank_i, rank_j)
            print(f"  {labels[i]:20s} <-> {labels[j]:20s}: rho = {corr:.3f}")


# ============================================================
# 6. Plot-Funktionen
# ============================================================
def plot_channel_comparison(results_mean, results_std):
    labels = list(results_mean.keys())
    accuracies = [results_mean[label]['acc'] * 100 for label in labels]
    stds = [results_std[label]['acc'] * 100 for label in labels]

    plt.figure(figsize=(8, 6))
    bars = plt.bar(labels, accuracies, yerr=stds, capsize=6, color=['#4C72B0', '#55A868'], width=0.5, edgecolor='black')
    plt.ylabel('Test Accuracy (%)', fontsize=12)
    plt.title('Direkter Vergleich', fontsize=14)
    plt.ylim(0, max(accuracies) + max(stds) + 15)

    for bar, std_val in zip(bars, stds):
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + std_val + 2, f'{yval:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    _save_figure("channel_comparison_accuracy.png")
    plt.show()

def plot_permutation_importance(importances, stds, order, ch_names, top_n=20):
    top_indices = order[:top_n]
    top_names = [ch_names[i] for i in top_indices]
    top_importances = [importances[i] * 100 for i in top_indices]
    top_stds = [stds[i] * 100 for i in top_indices]

    plt.figure(figsize=(12, 6))
    plt.bar(top_names, top_importances, yerr=top_stds, capsize=4, color=_motor_channel_colors(top_names), edgecolor='black')
    plt.ylabel('Accuracy-Abfall in % (höher = wichtiger)', fontsize=12)
    plt.title(f'Permutation Importance (Mittelwert ± Std): Die {top_n} wichtigsten Kanäle', fontsize=14)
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

def plot_attribution_importance(scores, stds, order, ch_names, method_label, top_n=20):
    top_indices = order[:top_n]
    top_names = [ch_names[i] for i in top_indices]
    top_scores = [scores[i] for i in top_indices]
    top_stds = [stds[i] for i in top_indices]

    plt.figure(figsize=(12, 6))
    plt.bar(top_names, top_scores, yerr=top_stds, capsize=4, color=_motor_channel_colors(top_names), edgecolor='black')
    plt.ylabel(f'{method_label}-Attribution (höher = wichtiger)', fontsize=12)
    plt.title(f'{method_label} (Mittelwert ± Std): Die {top_n} wichtigsten Kanäle', fontsize=14)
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
    n_methods = len(results_dict)
    fig, axes = plt.subplots(1, n_methods, figsize=(6 * n_methods, 6), sharey=True)
    if n_methods == 1: axes = [axes]

    for ax, (label, (scores, stds, order)) in zip(axes, results_dict.items()):
        top_indices = order[:top_n]
        top_names = [ch_names[i] for i in top_indices]
        
        raw = np.array([scores[i] for i in top_indices], dtype=float)
        raw_stds = np.array([stds[i] for i in top_indices], dtype=float)
        
        max_val = raw.max() if raw.max() > 0 else 1.0
        normed = raw / max_val
        normed_stds = raw_stds / max_val
        
        ax.bar(top_names, normed, yerr=normed_stds, capsize=3, color=_motor_channel_colors(top_names), edgecolor='black')
        ax.set_title(label, fontsize=13)
        ax.set_xticks(range(len(top_names)))
        ax.set_xticklabels(top_names, rotation=45, ha='right', fontsize=10)
        ax.grid(axis='y', linestyle='--', alpha=0.7)

    axes[0].set_ylabel('Normierte Wichtigkeit', fontsize=12)
    fig.suptitle('Methodenvergleich (Mittelwert ± Std)', fontsize=15)
    plt.tight_layout()
    _save_figure("methods_comparison.png")
    plt.show()


def plot_permutation_vs_ig(ch_names, perm_scores, perm_stds, perm_order, ig_scores, ig_stds, ig_order, top_n=15):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, (label, scores, stds, order) in zip(
        axes,
        [
            ("Permutation Importance", perm_scores, perm_stds, perm_order),
            ("Integrated Gradients", ig_scores, ig_stds, ig_order),
        ],
    ):
        top_indices = order[:top_n]
        top_names = [ch_names[i] for i in top_indices]
        top_scores = np.array([scores[i] for i in top_indices], dtype=float)
        top_stds = np.array([stds[i] for i in top_indices], dtype=float)

        # Skalierung auf [0, 1] normieren
        max_val = top_scores.max() if top_scores.max() > 0 else 1.0
        normed_scores = top_scores / max_val
        normed_stds = top_stds / max_val

        ax.bar(top_names, normed_scores, yerr=normed_stds, capsize=4, color=_motor_channel_colors(top_names), edgecolor='black')
        ax.set_title(label, fontsize=13)
        ax.set_xticks(range(len(top_names)))
        ax.set_xticklabels(top_names, rotation=45, ha='right', fontsize=10)
        ax.grid(axis='y', linestyle='--', alpha=0.7)

    axes[0].set_ylabel('Normierte Wichtigkeit', fontsize=12)
    axes[0].set_ylim(0, 1.34)

    fig.suptitle('Top 15 EEG-Kanäle: Permutation Importance vs. Integrated Gradients', fontsize=15)
    plt.tight_layout()
    _save_figure("permutation_vs_ig_top15.png")
    plt.show()


# ============================================================
# 7. Aufruf
# ============================================================
if __name__ == "__main__":
    DATA_DIRECTORY = "Datensatz/BCICIV_1_asc"
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Starte Multi-Seed Pipeline ({device}) ===")

    EXCLUDE_FOOT = True 

    # 1. Daten einmalig laden & filtern
    print(f"\nLade Datensatz (Exclude Foot: {EXCLUDE_FOOT})...")
    calib_files = sorted(glob.glob(os.path.join(DATA_DIRECTORY, "*_calib_*_cnt.txt")))
    individual_datasets = []
    
    for filepath in calib_files:
        try:
            ds = BCIVDataset1_100Hz_Preprocessing(
                cnt_path=filepath, l_freq=8.0, h_freq=30.0,
                tmin=0.0, tmax=4.0, unsqueeze_channel=True,
                exclude_foot=EXCLUDE_FOOT
            )
            individual_datasets.append(ds)
            print(f"  -> Füge {os.path.basename(filepath)} hinzu.")
            
        except SkipSubjectError as e:
            print(f"  -> Überspringe {os.path.basename(filepath)}: {e}")
        except Exception as e:
            print(f"❌ Fehler bei {os.path.basename(filepath)}: {e}")

    if len(individual_datasets) == 0:
        raise ValueError("Keine Subjekte übrig! Bitte Datensatz oder 'EXCLUDE_FOOT' überprüfen.")

    ch_names = assert_consistent_channel_order(individual_datasets)
    global_dataset = ConcatDataset(individual_datasets)
    _, _, n_channels, n_samples = individual_datasets[0].X.shape

    # Dynamische Klassenanzahl berechnen
    num_classes = 3 if EXCLUDE_FOOT else 4

    # 2. Definiere Seeds
    seeds = [42, 101, 2024, 777, 999, 1234, 5678, 9876, 1111, 5555, 188]
    num_runs = len(seeds)

    # 3. Speicher für Ergebnisse initialisieren (für Mean & Std)
    comparison_acc_all = {"Alle Kanäle": [], "Nur C3/Cz/C4": []}
    
    importances_perm_all = []
    scores_ig_all = []
    scores_sal_all = []

    # 4. Hauptschleife über die Runs
    for i, seed in enumerate(seeds):
        print(f"\n{'=' * 60}\nRUN {i+1}/{num_runs} (Seed: {seed})\n{'=' * 60}")
        
        # A) Direkter Vergleich trainieren
        results = run_channel_comparison_pipeline(
            global_dataset, ch_names, n_samples, device, 
            epochs=50, lr=0.0008, seed=seed, 
            nb_classes=num_classes
        )
        
        for label in comparison_acc_all:
            comparison_acc_all[label].append(results[label]["acc"])

        # Modell mit allen Kanälen für Explainability extrahieren
        full_model = results["Alle Kanäle"]["model"]
        full_test_loader = results["Alle Kanäle"]["test_loader"]

        # B) Permutation Importance
        print("\nBerechne Permutation Importance...")
        _, importances, _ = channel_permutation_importance(
            full_model, full_test_loader, device, ch_names, n_repeats=30 
        )
        importances_perm_all.append(importances)

        # C) Captum Integrated Gradients
        print("Berechne Integrated Gradients...")
        ig_scores, _ = channel_attribution_captum(
            full_model, full_test_loader, device, ch_names, method="ig",
            ig_steps=100, ig_baselines=1
        )
        scores_ig_all.append(ig_scores)

        # D) Captum Saliency
        print("Berechne Saliency...")
        sal_scores, _ = channel_attribution_captum(
            full_model, full_test_loader, device, ch_names, method="saliency",
            saliency_noise_samples=30, saliency_noise_scale=0.05
        )
        scores_sal_all.append(sal_scores)

        # Speicher freigeben am Ende jedes Seeds
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()

    # ============================================================
    # 5. Mittelwerte und Standardabweichung berechnen
    # ============================================================
    print(f"\n{'=' * 60}\nBERECHNE DURCHSCHNITTSWERTE ÜBER {num_runs} RUNS\n{'=' * 60}")
    
    avg_comparison = {}
    std_comparison = {}
    for label in comparison_acc_all:
        avg_comparison[label] = {"acc": np.mean(comparison_acc_all[label])}
        std_comparison[label] = {"acc": np.std(comparison_acc_all[label])}
        print(f"{label:20s} -> Avg Accuracy: {avg_comparison[label]['acc']*100:.2f}% (± {std_comparison[label]['acc']*100:.2f}%)")

    avg_importances_perm = np.mean(importances_perm_all, axis=0)
    std_importances_perm = np.std(importances_perm_all, axis=0)

    avg_scores_ig = np.mean(scores_ig_all, axis=0)
    std_scores_ig = np.std(scores_ig_all, axis=0)

    avg_scores_sal = np.mean(scores_sal_all, axis=0)
    std_scores_sal = np.std(scores_sal_all, axis=0)

    # Rankings anhand der Durchschnittswerte erstellen
    order_perm = np.argsort(avg_importances_perm)[::-1]
    order_ig = np.argsort(avg_scores_ig)[::-1]
    order_sal = np.argsort(avg_scores_sal)[::-1]

    # Ergebnisse speichern
    _ensure_output_dir()
    np.savez(
        "output/importance_results.npz",
        ch_names=np.array(ch_names),
        comparison_acc_all=np.array([comparison_acc_all["Alle Kanäle"], comparison_acc_all["Nur C3/Cz/C4"]]),
        importances_perm_all=importances_perm_all,
        scores_ig_all=scores_ig_all,
        scores_sal_all=scores_sal_all,
    )
    print("Ergebnisse erfolgreich unter 'output/importance_results.npz' gespeichert!")

    # ============================================================
    # 6. Ergebnisse plotten
    # ============================================================
    plot_channel_comparison(avg_comparison, std_comparison)
    
    plot_permutation_importance(avg_importances_perm, std_importances_perm, order_perm, ch_names, top_n=20)
    plot_attribution_importance(avg_scores_ig, std_scores_ig, order_ig, ch_names, "Integrated Gradients")
    plot_attribution_importance(avg_scores_sal, std_scores_sal, order_sal, ch_names, "Saliency")
    plot_permutation_vs_ig(
        ch_names,
        avg_importances_perm,
        std_importances_perm,
        order_perm,
        avg_scores_ig,
        std_scores_ig,
        order_ig,
        top_n=15,
    )

    rankings = {
        "Permutation": order_perm,
        "Integrated Gradients": order_ig,
        "Saliency": order_sal,
    }
    compare_importance_rankings(ch_names, rankings)

    results_for_plot = {
        "Permutation": (avg_importances_perm, std_importances_perm, order_perm),
        "Integrated Gradients": (avg_scores_ig, std_scores_ig, order_ig),
        "Saliency": (avg_scores_sal, std_scores_sal, order_sal),
    }
    plot_methods_side_by_side(ch_names, results_for_plot)