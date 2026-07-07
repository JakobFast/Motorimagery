import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

def train_model(model, dataset, device, epochs=20, batch_size=32, lr=0.001):
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_acc": []}

    print("\n=== Starte Training mit EEGNet (C3, Cz, C4) ===")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for batch_X, batch_Y in train_loader:
            batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_Y)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * batch_X.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += batch_Y.size(0)
            correct_train += (predicted == batch_Y).sum().item()
            
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = (correct_train / total_train) * 100
        
        # Validierung
        model.eval()
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for batch_X, batch_Y in val_loader:
                batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
                outputs = model(batch_X)
                _, predicted = torch.max(outputs.data, 1)
                total_val += batch_Y.size(0)
                correct_val += (predicted == batch_Y).sum().item()
                
        val_acc = (correct_val / total_val) * 100
        print(f"Epoche [{epoch+1}/{epochs}] -> Loss: {epoch_loss:.4f} | Train-Acc: {epoch_acc:.2f}% | Val-Acc: {val_acc:.2f}%")
        
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(epoch_loss)
        history["train_acc"].append(epoch_acc)
        history["val_acc"].append(val_acc)
    
    return model, history
