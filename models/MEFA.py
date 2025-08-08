import torch
import torch.nn as nn
import torch.nn.functional as F

class DilatedConvPaths(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DilatedConvPaths, self).__init__()
        self.dconv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, dilation=1)
        self.dconv3 = nn.Conv2d(in_channels, out_channels, 3, padding=3, dilation=3)
        self.dconv5 = nn.Conv2d(in_channels, out_channels, 3, padding=5, dilation=5)

    def forward(self, x):
        out1 = self.dconv1(x)
        out3 = self.dconv3(x)
        out5 = self.dconv5(x)
        return out1 + out3 + out5  # element-wise addition

class MEFA(nn.Module):
    def __init__(self, in_ch_i, in_ch_i1, out_ch):
        super(MEFA, self).__init__()

        self.conv_i = nn.Sequential(
            nn.Conv2d(in_ch_i, out_ch, kernel_size=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.conv_i1 = nn.Sequential(
            nn.Conv2d(in_ch_i1, out_ch, kernel_size=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

        self.dilated_conv = DilatedConvPaths(out_ch * 2, out_ch)

        # Sobel edge detection with depthwise convs (fixed kernels)
        self.sobel_x = nn.Conv2d(out_ch * 2, out_ch * 2, kernel_size=3, padding=1, bias=False, groups=out_ch * 2)
        self.sobel_y = nn.Conv2d(out_ch * 2, out_ch * 2, kernel_size=3, padding=1, bias=False, groups=out_ch * 2)

        sobel_kernel_x = torch.tensor([[[-1, 0, 1],
                                        [-2, 0, 2],
                                        [-1, 0, 1]]], dtype=torch.float32)
        sobel_kernel_y = torch.tensor([[[-1, -2, -1],
                                        [ 0,  0,  0],
                                        [ 1,  2,  1]]], dtype=torch.float32)

        self.sobel_x.weight.data = sobel_kernel_x.expand(out_ch * 2, 1, 3, 3).clone()
        self.sobel_y.weight.data = sobel_kernel_y.expand(out_ch * 2, 1, 3, 3).clone()

        # Freeze Sobel weights (no training)
        for p in self.sobel_x.parameters():
            p.requires_grad = False
        for p in self.sobel_y.parameters():
            p.requires_grad = False

        self.w_from_d = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(out_ch, out_ch * 2, kernel_size=1),
            nn.BatchNorm2d(out_ch * 2),
            nn.Sigmoid()
        )

        self.w_from_e = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(out_ch * 2, out_ch * 2, kernel_size=1),
            nn.BatchNorm2d(out_ch * 2),
            nn.Sigmoid()
        )
        self.channel_reduce = nn.Sequential(
            nn.Conv2d(out_ch * 2, out_ch, kernel_size=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x_i, x_i1):
        # Step 1: 1x1 conv reduce channels
        x_i = self.conv_i(x_i)
        x_i1 = self.conv_i1(x_i1)

        # Step 2: Upsample x_i1 and concat
        x_i1_up = F.interpolate(x_i1, size=x_i.shape[2:], mode='bilinear', align_corners=False)
        x_c = torch.cat([x_i, x_i1_up], dim=1)

        # Step 3: Multi-scale dilated conv
        x_d = self.dilated_conv(x_c)

        # Step 4: Sobel edge detection using depthwise convs
        grad_x = self.sobel_x(x_c)
        grad_y = self.sobel_y(x_c)
        x_e = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)

        # Step 5: Generate weight maps
        w_d = self.w_from_d(x_d)
        w_e = self.w_from_e(x_e)

        # Step 6: Combine weight maps
        w = w_d + w_e

        # Step 7: Apply weight
        x_out = x_c * w

        # Reduce channels to out_ch
        x_out = self.channel_reduce(x_out)  
        return x_out
