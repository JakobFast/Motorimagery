import os
import glob
import torch
from torch.utils.data import DataLoader, random_split, ConcatDataset

from dataset1_preprocessing import BCIVDataset1_100Hz_Preprocessing, SkipSubjectError
from architektur import EEGNet, SimpleEEGCNN, train_model
from evaluation import evaluate_model, plot_training_history, plot_evaluation_results

def run_global_pipeline(data_dir, exclude_foot=False):
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Globale Pipeline gestartet ({device}) | Exclude Foot: {exclude_foot} ===")
    
    # 1. Daten laden und zusammenführen
    calib_pattern = os.path.join(data_dir, "*_calib_*_cnt.txt")
    calib_files = sorted(glob.glob(calib_pattern))
    
    individual_datasets = []
    for filepath in calib_files:
        try:
            dataset = BCIVDataset1_100Hz_Preprocessing(
                cnt_path=filepath, l_freq=8.0, h_freq=30.0, tmin=0.0, tmax=4.0, unsqueeze_channel=True,
                exclude_foot=exclude_foot
            )
            individual_datasets.append(dataset)
        except SkipSubjectError as e:
            print(f"Info: Überspringe {os.path.basename(filepath)} -> {e}")
        except Exception as e:
            print(f"❌ Fehler bei {os.path.basename(filepath)}: {e}")
            
    if not individual_datasets:
        print("❌ Keine Datensätze nach dem Filtern übrig!")
        return

    global_dataset = ConcatDataset(individual_datasets)
    
    # 2. Train / Val / Test Splits (70% / 15% / 15%)
    train_set, val_set, test_set = random_split(global_dataset, [0.70, 0.15, 0.15])
    
    train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=16, shuffle=False)
    
    # 3. Modell-Initialisierung
    _, _, n_channels, n_samples = individual_datasets[0].X.shape
    
    # Anzahl der Klassen dynamisch berechnen
    num_classes = 3 if exclude_foot else 4 
    
    model = EEGNet(nb_classes=num_classes, chans=n_channels, samples=n_samples, dropout_rate=0.25)

    # 4. Training
    trained_model, train_losses, val_losses = train_model(
        model=model, train_loader=train_loader, val_loader=val_loader, epochs=50, lr=0.0008, device=device
    )
    
    # 5. Plot der Loss-Historie
    plot_training_history(train_losses, val_losses)
    
    # 6. Evaluation
    avg_loss, avg_acc, precision, recall, f1_score = evaluate_model(
            trained_model, test_loader, device, num_classes=num_classes
    )

    class_names = {
        0: "KLASSE 0 (Ruhe)",
        1: "KLASSE 1 (Linke Hand)",
        2: "KLASSE 2 (Rechte Hand)",
        3: "KLASSE 3 (Fuß)"
    }
    
    plot_evaluation_results(
        avg_loss=avg_loss,
        avg_acc=avg_acc,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        class_names=class_names,
        save_path="output/eval_results.png"
    )

    import json

    metrics = {
        "avg_loss": avg_loss,
        "avg_acc": avg_acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score
    }

    with open("output/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

if __name__ == "__main__":
    DATA_DIRECTORY = "Datensatz/BCICIV_1_asc"
    
    # Steuern, ob Fuß ignoriert werden soll
    EXCLUDE_FOOT = True 
    
    run_global_pipeline(DATA_DIRECTORY, exclude_foot=EXCLUDE_FOOT)