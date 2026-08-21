import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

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
        0: "KLASSE 0 (Ruhe)",
        1: "KLASSE 1 (Linke Hand)",
        2: "KLASSE 2 (Rechte Hand)",
        3: "KLASSE 3 (Fuß)"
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
        print(f"      Recall:                      {recall[c]*100:.2f}%")
        print(f"      F1-Score:                    {f1_score[c]*100:.2f}%")
    print("=" * 60)
    
    return avg_loss, avg_acc, precision, recall, f1_score

def plot_evaluation_results(avg_loss, avg_acc, precision, recall, f1_score, class_names=None, save_path="output/eval_results.png"):

    num_classes = len(precision)
    
    if class_names is None:
        names = [f"Klasse {i}" for i in range(num_classes)]
    elif isinstance(class_names, dict):
        names = [class_names.get(i, f"Klasse {i}") for i in range(num_classes)]
    else:
        names = class_names

    # Umwandlung in Prozentwerte
    precision_pct = [p * 100 for p in precision]
    recall_pct = [r * 100 for r in recall]
    f1_pct = [f * 100 for f in f1_score]
    macro_f1 = np.mean(f1_pct)
    acc_pct = avg_acc * 100

    # Layout
    fig = plt.figure(figsize=(8, 5.2), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.9, 4.2], hspace=0.08)

    ax_top = fig.add_subplot(gs[0])
    ax_main = fig.add_subplot(gs[1])

    # --- TOP PANEL: Key Metrics ---
    ax_top.axis('off')
    cards = [
        ("Gesamt-Accuracy", f"{acc_pct:.2f}%", "#1f2937", "#f3f4f6"),
        ("Macro F1-Score", f"{macro_f1:.2f}%", "#ea580c", "#eff6ff"),
    ]

    card_positions = [0.28, 0.72]
    for pos, (title, val, text_col, bg_col) in zip(card_positions, cards):
        bbox = dict(boxstyle='round,pad=0.45', facecolor=bg_col, edgecolor='#e5e7eb', linewidth=1.1)
        ax_top.text(pos, 0.5, f"{title}\n{val}", transform=ax_top.transAxes,
                    fontsize=10.5, fontweight='bold', ha='center', va='center',
                    color=text_col, bbox=bbox, multialignment='center')

    # --- MAIN PANEL: Balkendiagramm ---
    x = np.arange(num_classes)
    width = 0.22
    x_center = x.astype(float)

    col_prec = '#2563eb'
    col_rec  = '#0d9488'
    col_f1   = '#ea580c'

    rects1 = ax_main.bar(x_center - width, precision_pct, width, label='Precision', color=col_prec,
                         edgecolor='#ffffff', linewidth=0.8, zorder=3)
    rects2 = ax_main.bar(x_center, recall_pct, width, label='Recall', color=col_rec,
                         edgecolor='#ffffff', linewidth=0.8, zorder=3)
    rects3 = ax_main.bar(x_center + width, f1_pct, width, label='F1-Score', color=col_f1,
                         edgecolor='#ffffff', linewidth=0.8, zorder=3)

    # Werte über den Balken einblenden
    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            h = rect.get_height()
            ax_main.annotate(f'{h:.1f}%',
                             xy=(rect.get_x() + rect.get_width() / 2, h),
                             xytext=(0, 4), textcoords="offset points",
                             ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#374151')

    ax_main.set_ylabel('Prozent', fontsize=12, color='#1f2937', labelpad=6)
    ax_main.set_xticks(x_center)
    formatted_labels = [n.replace(' (', '\n(') for n in names]
    ax_main.set_xticklabels(formatted_labels, fontsize=11, color='#1f2937')

    ax_main.set_xlim(-0.55, num_classes - 0.45)
    ax_main.set_ylim(0, 112)
    ax_main.set_yticks(np.arange(0, 101, 20))
    ax_main.tick_params(axis='both', which='major', labelsize=9.5)

    ax_main.grid(axis='y', linestyle='--', alpha=0.4, color='#9ca3af', zorder=0)
    ax_main.grid(axis='x', visible=False)

    for spine in ['top', 'right']:
        ax_main.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax_main.spines[spine].set_color('#cbd5e1')

    ax_main.legend(frameon=True, facecolor='#ffffff', edgecolor='#e2e8f0',
                   fontsize=10, loc='upper right', ncol=3)

    fig.suptitle('Evaluationsergebnisse der Modellklassifikation (Test-Set)',
                 fontsize=15, color='#111827', y=0.97)

    fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.12)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()