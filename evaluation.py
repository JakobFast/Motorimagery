import torch
import torch.nn as nn
import matplotlib.pyplot as plt

def plot_training_history(train_losses, val_losses):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss', color='#1f77b4', linewidth=2)
    plt.plot(val_losses, label='Validation Loss', color='#ff7f0e', linewidth=2)
    plt.title('Loss über den Trainingsverlauf', fontsize=14, pad=15)
    plt.xlabel('Epoche', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

def evaluate_model(model, test_loader, device, num_classes=4):
    model.eval()   # deaktiviert Dropout-Layer und Batch-Normalization
    criterion = nn.CrossEntropyLoss()
    test_loss = 0.0
    test_correct = 0
    
    # Tensoren passen sich jetzt dynamisch der Klassenanzahl an
    tp_tensor = torch.zeros(num_classes, device=device)
    fp_tensor = torch.zeros(num_classes, device=device)
    fn_tensor = torch.zeros(num_classes, device=device)
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            
            test_loss += loss.item() * X_batch.size(0)
            _, preds = torch.max(outputs, 1)
            test_correct += torch.sum(preds == y_batch.data)
            
            # One-vs-All Berechnung für jede vorhandene Klasse
            for c in range(num_classes):
                tp_tensor[c] += torch.sum((preds == c) & (y_batch == c))
                fp_tensor[c] += torch.sum((preds == c) & (y_batch != c))
                fn_tensor[c] += torch.sum((preds != c) & (y_batch == c))
                
    avg_loss = test_loss / len(test_loader.dataset)
    avg_acc = test_correct.item() / len(test_loader.dataset)
    
    # Listen für die finalen Berechnungen pro Klasse
    precision = []
    recall = []
    f1_score = []
    
    for c in range(num_classes):
        tp = tp_tensor[c].item()
        fp = fp_tensor[c].item()
        fn = fn_tensor[c].item()
        
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0.0
        
        precision.append(p)
        recall.append(r)
        f1_score.append(f1)
        
    # Globales Namens-Mapping für die Auswertung (wird bis num_classes iteriert)
    class_names = {
        0: "KLASSE 0 (Rest)",
        1: "KLASSE 1 (Left Hand)",
        2: "KLASSE 2 (Right Hand)",
        3: "KLASSE 3 (Foot)"
    }
    
    print("\n" + "=" * 60)
    print(f"EVALUATIONSERGEBNISSE (TEST-SET):")
    print(f"   Gesamt-Accuracy:               {avg_acc*100:.2f}%")
    print(f"   Durchschnittlicher Test Loss:  {avg_loss:.4f}")
    
    # Iteriert nur über die tatsächliche Anzahl (0, 1, 2, wenn num_classes=3)
    for c in range(num_classes):
        print("-" * 60)
        print(f"   {class_names[c]}:")
        print(f"      Precision:                   {precision[c]*100:.2f}%")
        print(f"      Recall (Sensitivität):       {recall[c]*100:.2f}%")
        print(f"      F1-Score:                    {f1_score[c]*100:.2f}%")
    print("=" * 60)
    
    return avg_loss, avg_acc