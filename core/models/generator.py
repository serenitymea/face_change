import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, identity_dim=512, motion_dim=64):
        super().__init__()
        self.fc = nn.Linear(identity_dim + motion_dim, 512 * 16 * 16)
        self.deconv_layers = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, identity_embedding, motion_representation):
        z = torch.cat([identity_embedding, motion_representation], dim=1)
        x = self.fc(z)
        x = x.view(x.size(0), 512, 16, 16)
        x = self.deconv_layers(x)
        return x
