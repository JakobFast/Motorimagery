import torch
import torch.nn as nn
import torch.optim as optim

class EEGNet(nn.Module):
    """
    EEGNet-Architektur nach Lawhern et al. (2018).

    PARAMETER:
    ------------------------
    nb_classes : int (Standard: 4)
        Anzahl der Zielklassen für die Klassifikation.
        Bestimmt die Anzahl der Ausgangsneuronen im finalen Linear-Layer.

    chans : int (Standard: 59)
        Anzahl der EEG-Kanäle im Datensatz.

    samples : int (Standard: 401)
        Anzahl der Datenpunkte (Zeitschritte) pro EEG-Epoche. 
        (4 Sekunden Aufzeichnung bei 100 Hz Samplingrate = 401 Samples).

    dropout_rate : float (Standard: 0.25)
        Wahrscheinlichkeit, mit der Neuronen während des Trainings zufällig abgeschaltet werden.
        Bei Overfitting erhöhen.

    kernel_length : int (Standard: 50)
        Die zeitliche Breite des ersten Convolution-Filters (Block 1a).
        Faustregel der Autoren: Sollte etwa der halben Samplingrate der Daten entsprechen.

    pool_size_1 : int (Standard: 4)
        Faktor für das erste Average Pooling (zeitliche Glättung) in Block 1.

    pool_size_2 : int (Standard: 8)
        Faktor für das zweite Average Pooling in Block 2. 

    f1 : int (Standard: 8)
        Anzahl der gelernten zeitlichen Filter im ersten Block.
        Wenn das Modell zu simpel ist, erhöhen.

    d : int (Standard: 2)
        Der räumliche Multiplikator (Depthwise-Faktor). Bestimmt, wie viele räumliche Filter 
        pro zeitlichem Filter (f1) gelernt werden. Die Gesamtzahl räumlicher Filter ist f1 * d.
    """

    def __init__(self, nb_classes=4, chans=59, samples=401, dropout_rate=0.25, 
                 kernel_length=50, pool_size_1=4, pool_size_2=8, f1=8, d=2):
        super(EEGNet, self).__init__()
        
        # ----------------------------------------------------
        # BLOCK 1: Zeitliche & Räumliche Faltung
        # ----------------------------------------------------
        # 1a. Zeitliche Faltung (lerne Frequenzfilter, nur ein Kanal)
        self.block1_conv = nn.Conv2d(1, f1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False)
        self.block1_bn1 = nn.BatchNorm2d(f1)
        
        # 1b. Räumliche Faltung (alle Kanäle, ein Zeitpunkt)
        # Groups=f1 sorgt dafür, dass für jedes gelernte Frequenzband eigene räumliche Gewichte gelernt werden.
        self.block1_depthwise = nn.Conv2d(f1, f1 * d, (chans, 1), groups=f1, bias=False)
        self.block1_bn2 = nn.BatchNorm2d(f1 * d)
        self.block1_elu = nn.ELU()  # exponential linear unit
        self.block1_pool = nn.AvgPool2d((1, pool_size_1))
        self.block1_dropout = nn.Dropout(dropout_rate)
        
        # ----------------------------------------------------
        # BLOCK 2: Separable Convolution
        # ----------------------------------------------------
        # Kombination von einer Faltung in der Zeit (1 x 16) und einer anschließenden Punkt-Faltung (1 x 1)
        # fasst die in Block 1 gewonnenen Informationen (Frequenzen + räumliche Muster) zusammen
        f2 = f1 * d
        self.block2_separable = nn.Sequential(
            nn.Conv2d(f2, f2, (1, 16), padding=(0, 8), groups=f2, bias=False),
            nn.Conv2d(f2, f2, (1, 1), bias=False)
        )
        self.block2_bn = nn.BatchNorm2d(f2)   
        self.block2_elu = nn.ELU()
        self.block2_pool = nn.AvgPool2d((1, pool_size_2))
        self.block2_dropout = nn.Dropout(dropout_rate)
        
        # ----------------------------------------------------
        # CLASSIFIER LAYER
        # ----------------------------------------------------
        # Dynamische Berechnung der Feature-Größe nach den Faltungen
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, chans, samples)
            x = self.block1_conv(dummy_input)
            x = self.block1_bn1(x)
            x = self.block1_depthwise(x)
            x = self.block1_bn2(x)
            x = self.block1_elu(x)
            x = self.block1_pool(x)
            x = self.block1_dropout(x)
            x = self.block2_separable(x)
            x = self.block2_bn(x)
            x = self.block2_elu(x)
            x = self.block2_pool(x)
            x = self.block2_dropout(x)
            self.flatten_size = x.numel()

        # Projiziere Markmale auf zwei Klassen            
        self.classifier = nn.Linear(self.flatten_size, nb_classes)
        
    def forward(self, x):
        # Block 1
        x = self.block1_conv(x)
        x = self.block1_bn1(x)
        x = self.block1_depthwise(x)
        x = self.block1_bn2(x)
        x = self.block1_elu(x)
        x = self.block1_pool(x)
        x = self.block1_dropout(x)
        
        # Block 2
        x = self.block2_separable(x)
        x = self.block2_bn(x)
        x = self.block2_elu(x)
        x = self.block2_pool(x)
        x = self.block2_dropout(x)
        
        # Flatten & Klassifikation
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    

class SimpleEEGCNN(nn.Module):

    def __init__(self, nb_classes=4, chans=59, samples=401, dropout_rate=0.3, f1=16, f2=32):
        super(SimpleEEGCNN, self).__init__()
        
        # ----------------------------------------------------
        # Convolutional Layer
        # ----------------------------------------------------
        # kernel_size=(3, 3) schaut sich 3 benachbarte Kanäle und 3 Zeitschritte gleichzeitig an
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=f1, kernel_size=(3, 3), padding=(1, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(f1)
        self.relu1 = nn.ReLU()
        # MaxPool verkleinert sowohl die Kanal- als auch die Zeitachse um die Hälfte
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 2))
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # ----------------------------------------------------
        # Convolutional Layer
        # ----------------------------------------------------
        # Erhöht die Feature-Tiefe (f2) für komplexere Musterkombinationen
        self.conv2 = nn.Conv2d(in_channels=f1, out_channels=f2, kernel_size=(3, 3), padding=(1, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(f2)
        self.relu2 = nn.ReLU()
        # Pooling nur noch auf der Zeitachse (1, 4)
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 4))
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # ----------------------------------------------------
        # Classifier Layer
        # ----------------------------------------------------
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, chans, samples)
            x = self.conv1(dummy_input)
            x = self.bn1(x)
            x = self.relu1(x)
            x = self.pool1(x)
            x = self.dropout1(x)
            x = self.conv2(x)
            x = self.bn2(x)
            x = self.relu2(x)
            x = self.pool2(x)
            x = self.dropout2(x)
            self.flatten_size = x.numel()
            
        self.classifier = nn.Linear(self.flatten_size, nb_classes)
        
    def forward(self, x):
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.dropout2(x)
        
        # Flatten & Klassifikation
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def train_model(model, train_loader, val_loader, epochs=45, lr=0.0005, device="mps"):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)
    # Verhindert das Springen der Loss-Funktion gegen Ende des Trainings
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    
    model.to(device)
    print(f"Starte Training auf {device}...\n")
    
    # Aufzeichnen der Loss-Historie
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # --- TRAININGSMODUS ---
        model.train()
        train_loss, train_correct = 0.0, 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += torch.sum(preds == y_batch.data)
            
        # --- VALIDIERUNGSMODUS ---
        model.eval()
        val_loss, val_correct = 0.0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item() * X_batch.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == y_batch.data)
                
        # Metriken berechnen
        epoch_train_loss = train_loss / len(train_loader.dataset)
        epoch_train_acc = train_correct.item() / len(train_loader.dataset)
        epoch_val_loss = val_loss / len(val_loader.dataset)
        epoch_val_acc = val_correct.item() / len(val_loader.dataset)
        
        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        # --- SCHEDULER UPDATE ---
        # Der Scheduler analysiert den aktuellen Val-Loss. Wenn er sich 5 Epochen (patience=5) 
        # lang nicht verbessert, wird die Lernrate halbiert (factor=0.5).
        scheduler.step(epoch_val_loss)
        
        print(f"Epoch {epoch+1:02d}/{epochs} | "
              f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f}")
        
    # Gibt das Modell und die Loss-Historie zurück
    return model, train_losses, val_losses