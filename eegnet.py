import torch
import torch.nn as nn


# wie sieht das Netzwerk aus, also EEGNet?!
# Also wir haben einen ersten Block mit 2 Layern, jeweils zeitlich und dann räumlich
# Dann Block 2 hat ebenfalls 2 Layer, der zweite kreutz sich iwie
# Und bLock 3 ist dann der Klassfizer, der die Features in die 2 Klassen (Links vs. Rechts) einordnet


class EEGNet(nn.Module):
    def __init__(self):
        super(EEGNet, self).__init__()


        # BLOCK 1: 
        # Zuerst kommt die zeiltiche Faltung (horizontal)
            
        self.temporal_conv = nn.Conv2d(
            in_channels=1, # weil schwarz weiß Bild, also nur eine Farbe
            out_channels=16, # Hyperparameter, willkürlicher Wert 
            kernel_size=(1,50), # dadurch horizontaler Filter
            stride = 1,
            padding=(0, 25),
            bias= False
        )

        # Jetzt kommt die räumliche Glättung in Block 1, dazu ein zweiter Layer:

        self.spatial_conv = nn.Conv2d(
            in_channels=16,
            out_channels=32, # Für jeden der 16 INputs darf das Netzwerk 2 räumliche Muster lernen -> DEN HIER VLLT ERHÖHEN?!
            kernel_size=(3,1), # Das ist jetzt die Anzahl der EEG_Channel, ich nehme hier nur 3 zentrale Channel (siehe Preprocessing)
            groups=16,   # Anscheinend Kernmerkmal für Depthwise Convolution
            bias=False)
        
        self.batch_norm = nn.BatchNorm2d(32)
        self.elu = nn.ELU()
        self.pool = nn.AvgPool2d(kernel_size=(1, 4))  # Zeitachse von 400 auf 100 herunterskalieren
        self.dropout = nn.Dropout(0.25)


        # BLOCK 2: Separable Convolution
        # Dieser Block besteht aus zwei Convolutional Layers, die zusammen die Separable Convolution bilden:
        self.separable_conv = nn.Conv2d(
            in_channels = 32,
            out_channels = 32,
            kernel_size=(1,16),
            padding=(0,8),
            groups=32,
            bias=False
        )

        # Jetzt so eine Pointwise Schaltung -> Kreuzpunkte im Bild
        # Kernelsize = (1,1) -> nur ein Pixel wird betrachtet, also nur die Kreuzungspunkte der vorherigen Filter
        self.separable_pointwise = nn.Conv2d(
            in_channels=32,
            out_channels=32,
            kernel_size=(1,1),
            bias=False
        )

        self.batch_norm2 = nn.BatchNorm2d(32)
        self.elu2 = nn.ELU()
        self.pool2 = nn.AvgPool2d(kernel_size=(1, 8)) # Zeitachse nochmals drastisch verkleinern (100 -> 12)
        self.dropout2 = nn.Dropout(0.25)



        # BLOCK 3: JETZT IWIE KLASSIFIZIEREN ...

        self.flatten = nn.Flatten()
        self.classifier = nn.Sequential(
            nn.Linear(
                in_features=384,
                out_features=2),  # 2 Klassen (z.B. Links vs. Rechts)
           
        )


    def forward(self, x):
        # x kommt rein mit Shape: [Batch, 3, 400]
        
        # 1. Den Dimensionstrick anwenden für das 2D-Faltungsnetzwerk
        x = x.unsqueeze(1) # Shape: [Batch, 1, 3, 400]
        
        # 2. Block 1 (Zeit & Raum)
        x = self.temporal_conv(x)
        x = self.spatial_conv(x)
        x = self.batch_norm(x)
        x = self.elu(x)
        x = self.pool(x)
        x = self.dropout(x) # Shape hier: [Batch, 32, 1, 100]
        
        # 3. Block 2 (Separable Conv)
        x = self.separable_conv(x)
        x = self.separable_pointwise(x)
        x = self.batch_norm2(x)
        x = self.elu2(x)
        x = self.pool2(x)
        x = self.dropout2(x) # Shape hier: [Batch, 32, 1, 12]
        
        # 4. Klassifikation
        x = self.flatten(x)  # Macht aus [Batch, 32, 1, 12] -> [Batch, 384]
        x = self.classifier(x)
        
        return x
