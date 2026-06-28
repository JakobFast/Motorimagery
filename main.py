import os
import glob
import torch
from torch.utils.data import DataLoader, random_split, ConcatDataset

from dataset1_preprocessing import BCIVDataset1_100Hz_Preprocessing
from architektur import EEGNet, SimpleEEGCNN, train_model
from evaluation import evaluate_model, plot_training_history 

def run_global_pipeline(data_dir):
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Globale Pipeline gestartet ({device}) ===")
    
    # 1. Daten laden und zusammenführen
    calib_pattern = os.path.join(data_dir, "*_calib_*_cnt.txt")
    calib_files = sorted(glob.glob(calib_pattern))
    
    individual_datasets = []
    for filepath in calib_files:
        try:
            dataset = BCIVDataset1_100Hz_Preprocessing(
                cnt_path=filepath, l_freq=8.0, h_freq=30.0, tmin=0.0, tmax=4.0, unsqueeze_channel=True
                # cnt_path=filepath, l_freq=0, h_freq=49, tmin=0.0, tmax=4.0, unsqueeze_channel=True
            )
            individual_datasets.append(dataset)
        except Exception as e:
            print(f"❌ Fehler bei {os.path.basename(filepath)}: {e}")
            
    global_dataset = ConcatDataset(individual_datasets)
    
    # 2. Train / Val / Test Splits (70% / 15% / 15%)
    train_set, val_set, test_set = random_split(global_dataset, [0.70, 0.15, 0.15])
    
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=32, shuffle=False)
    
    # 3. Modell-Initialisierung
    _, _, n_channels, n_samples = individual_datasets[0].X.shape
    model = EEGNet(nb_classes=4, chans=n_channels, samples=n_samples, dropout_rate=0.25)
    # model = SimpleEEGCNN(nb_classes=4, chans=n_channels, samples=n_samples, dropout_rate=0.25)

    # 4. Training
    trained_model, train_losses, val_losses = train_model(
        model=model, train_loader=train_loader, val_loader=val_loader, epochs=50, lr=0.0005, device=device
    )
    
    # 5. Plot der Loss-Historie
    plot_training_history(train_losses, val_losses)
    
    # 6. Evaluation
    evaluate_model(trained_model, test_loader, device)

if __name__ == "__main__":
    DATA_DIRECTORY = "Datensatz/BCICIV_1_asc"
    run_global_pipeline(DATA_DIRECTORY)