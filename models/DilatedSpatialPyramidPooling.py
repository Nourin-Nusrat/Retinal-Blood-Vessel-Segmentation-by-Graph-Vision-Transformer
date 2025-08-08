import torch
import torch.nn as nn
import torch.nn.functional as F 

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels=256, kernel_size=3, dilation=1, use_bias=False):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=dilation,
            bias=use_bias
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class DilatedSpatialPyramidPooling(nn.Module):
    def __init__(self, in_channels, out_channels=256):
        super(DilatedSpatialPyramidPooling, self).__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.pool_conv = ConvBlock(in_channels, out_channels, kernel_size=1, use_bias=True)

        self.conv_1 = ConvBlock(in_channels, out_channels, kernel_size=1, dilation=1)
        self.conv_6 = ConvBlock(in_channels, out_channels, kernel_size=3, dilation=6)
        self.conv_12 = ConvBlock(in_channels, out_channels, kernel_size=3, dilation=12)
        self.conv_18 = ConvBlock(in_channels, out_channels, kernel_size=3, dilation=18)

        self.project = ConvBlock(out_channels * 5, out_channels, kernel_size=1)

    def forward(self, x):
      size = x.shape[2:]  # H, W

      # Global average pooling path
      pooled = self.pool(x)                        # [B, C, 1, 1]
      pooled = self.pool_conv(pooled)              # [B, 256, 1, 1]
      pooled = F.interpolate(pooled, size=size, mode='bilinear', align_corners=False)

      # Dilated convolutions (output may slightly vary in spatial size)
      out1 = self.conv_1(x)
      out6 = self.conv_6(x)
      out12 = self.conv_12(x)
      out18 = self.conv_18(x)

      # Align all outputs to same size
      out1 = F.interpolate(out1, size=size, mode='bilinear', align_corners=False)
      out6 = F.interpolate(out6, size=size, mode='bilinear', align_corners=False)
      out12 = F.interpolate(out12, size=size, mode='bilinear', align_corners=False)
      out18 = F.interpolate(out18, size=size, mode='bilinear', align_corners=False)

      # Concatenate and project
      x = torch.cat([pooled, out1, out6, out12, out18], dim=1)
      return self.project(x)