import torch
import torch.nn as nn
import torch.nn.functional as F

# Squeeze-and-Excitation Block
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        batch, channels, _, _ = x.size()
        y = x.mean(dim=[2, 3])  # Global Average Pooling
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y))
        y = y.view(batch, channels, 1, 1)
        return x * y

# Residual Block
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride) \
            if stride != 1 or in_channels != out_channels else None

    def forward(self, x):
        identity = x
        if self.downsample:
            identity = self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)

class VehicleCNN(nn.Module):
    def __init__(self, num_classes):
        super(VehicleCNN, self).__init__()

        # Define convolutional layers with batch normalization
        self.conv1 = nn.Conv2d(3, 128, kernel_size=8, stride=3)
        self.bn1 = nn.BatchNorm2d(128)

        self.conv2 = nn.Conv2d(128, 256, kernel_size=5, stride=1, padding=2)
        self.bn2 = nn.BatchNorm2d(256)
        self.pool2 = nn.MaxPool2d(kernel_size=3)

        self.conv3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.conv4 = nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0)
        self.bn4 = nn.BatchNorm2d(256)
        self.conv5 = nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0)
        self.bn5 = nn.BatchNorm2d(256)

        self.conv6 = nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1)
        self.bn6 = nn.BatchNorm2d(512)
        self.pool6 = nn.MaxPool2d(kernel_size=2)

        self.conv7 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)
        self.bn7 = nn.BatchNorm2d(512)

        self.res2 = ResidualBlock(512, 512)
        self.se2 = SEBlock(512)

        self.conv8 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)
        self.bn8 = nn.BatchNorm2d(512)
        self.pool8 = nn.MaxPool2d(kernel_size=2)

        self.conv9 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)
        self.bn9 = nn.BatchNorm2d(512)
        self.pool9 = nn.MaxPool2d(kernel_size=2)

        self.flatten_size = self.calculate_flatten_size()

        self.fc1 = nn.Linear(self.flatten_size, 1024)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(1024, 1024)
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(1024, num_classes)

        # Initialize weights
        self.initialize_weights()

    def calculate_flatten_size(self):
        with torch.no_grad():
            x = torch.zeros(1, 3, 224, 224)
            x = F.relu(self.bn1(self.conv1(x)))
            print(f"After conv1: {x.shape}")
            x = F.relu(self.bn2(self.conv2(x)))
            print(f"After conv2: {x.shape}")
            x = self.pool2(x)
            print(f"After pool2: {x.shape}")
            x = F.relu(self.bn3(self.conv3(x)))
            print(f"After conv3: {x.shape}")
            x = F.relu(self.bn4(self.conv4(x)))
            print(f"After conv4: {x.shape}")
            x = F.relu(self.bn5(self.conv5(x)))
            print(f"After conv5: {x.shape}")
            x = F.relu(self.bn6(self.conv6(x)))
            print(f"After conv6: {x.shape}")
            x = self.pool6(x)
            print(f"After pool6: {x.shape}")
            x = self.res2(x)
            print(f"After res2: {x.shape}")
            x = self.se2(x)
            print(f"After se2: {x.shape}")
            x = F.relu(self.bn7(self.conv7(x)))
            print(f"After conv7: {x.shape}")
            x = F.relu(self.bn8(self.conv8(x)))
            print(f"After conv8: {x.shape}")
            x = self.pool8(x)
            print(f"After pool8: {x.shape}")
            x = F.relu(self.bn9(self.conv9(x)))
            print(f"After conv9: {x.shape}")
            x = self.pool9(x)
            print(f"After pool9: {x.shape}")
            print(f"Final shape: {x.shape}")
            return x.numel()

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.pool6(x)
        x = self.res2(x)
        x = self.se2(x)
        x = F.relu(self.bn7(self.conv7(x)))
        x = F.relu(self.bn8(self.conv8(x)))
        x = self.pool8(x)
        x = F.relu(self.bn9(self.conv9(x)))
        x = self.pool9(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x  # Thêm dòng này