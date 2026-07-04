"""U-Net for brain MRI tumor segmentation (BraTS / Medical Segmentation Decathlon).

2D U-Net operating on axial slices with multi-modal input channels
(FLAIR, T1, T1ce, T2). Supports binary (whole tumor) or multi-class output.
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """(Conv -> InstanceNorm -> LeakyReLU) x 2"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """Standard encoder-decoder U-Net with skip connections.

    Args:
        in_channels: number of MRI modalities (4 for BraTS).
        num_classes: 1 for binary whole-tumor, 4 for BraTS subregions.
        base_filters: width of the first encoder stage.
    """

    def __init__(self, in_channels: int = 4, num_classes: int = 1, base_filters: int = 32):
        super().__init__()
        f = base_filters
        self.enc1 = DoubleConv(in_channels, f)
        self.enc2 = DoubleConv(f, f * 2)
        self.enc3 = DoubleConv(f * 2, f * 4)
        self.enc4 = DoubleConv(f * 4, f * 8)
        self.bottleneck = DoubleConv(f * 8, f * 16)
        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(f * 16, f * 8, 2, stride=2)
        self.dec4 = DoubleConv(f * 16, f * 8)
        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, 2, stride=2)
        self.dec3 = DoubleConv(f * 8, f * 4)
        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, 2, stride=2)
        self.dec2 = DoubleConv(f * 4, f * 2)
        self.up1 = nn.ConvTranspose2d(f * 2, f, 2, stride=2)
        self.dec1 = DoubleConv(f * 2, f)
        self.head = nn.Conv2d(f, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


if __name__ == "__main__":
    model = UNet(in_channels=4, num_classes=1)
    x = torch.randn(2, 4, 240, 240)
    print("Output shape:", model(x).shape)  # (2, 1, 240, 240)
    print("Params (M):", sum(p.numel() for p in model.parameters()) / 1e6)
