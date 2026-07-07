import os
import torch
import pandas as pd

# Imports aus deinen Modulen
from preprocessing.preprocessingBCICIV_1_asc import BCIDataset, X, Y_transformed
from models.eegnet import EEGNet
from train import train_model

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Ausführung auf Gerät: {device}")

    # 1. Dataset initialisieren
    print("Initialisiere Dataset...")
    dataset = BCIDataset(X, Y_transformed)

    # 2. EEGNet laden (WICHTIG: n_channels=3)
    model = EEGNet().to(device)

    # 3. Training starten
    trained_model, history = train_model(
        model=model, 
        dataset=dataset, 
        device=device, 
        epochs=30,  # Da es weniger Kanäle sind, kannst du ruhig 30 Epochen trainieren
        batch_size=32, 
        lr=0.001
    )

    # 4. Ergebnisse abspeichern
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Gewichte sichern
    torch.save(trained_model.state_dict(), "models/eegnet_3ch_model.pth")
    print("\n[SPEICHERN] Modell unter 'models/eegnet_3ch_model.pth' gesichert.")

    # CSV-Metriken sichern
    df_metrics = pd.DataFrame(history)
    df_metrics.to_csv("results/eegnet_3ch_metrics.csv", index=False)
    print("[SPEICHERN] Metriken unter 'results/eegnet_3ch_metrics.csv' gesichert.")

if __name__ == "__main__":
    main()
