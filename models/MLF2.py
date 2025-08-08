import torch
import torch.nn as nn
import torch.nn.functional as F

class MLF2(nn.Module):
    def __init__(self, in_channels_coarse=256, in_channels_fine1=256, in_channels_fine2=256, seg_out_channels=2):
        super(MLF2, self).__init__()

        # Coarse Feature Fusion (CFF)
        self.cff_conv1x1 = nn.Conv2d(in_channels_coarse, in_channels_coarse, kernel_size=1)

        # Fine Feature Fusion (FFF)
        self.f3_conv1x1 = nn.Conv2d(in_channels_fine1, in_channels_fine1, kernel_size=1)
        self.f4_conv1x1 = nn.Conv2d(in_channels_fine2, in_channels_fine1, kernel_size=1)  # Convert to same dim
        self.fuse_conv1x1 = nn.Conv2d(in_channels_fine1, in_channels_fine1, kernel_size=1)
        self.final_fine_conv = nn.Conv2d(in_channels_fine1 * 2, in_channels_coarse, kernel_size=1)

        self.bn_f3 = nn.BatchNorm2d(in_channels_fine1)
        self.bn_f4 = nn.BatchNorm2d(in_channels_fine1)
        self.bn_fuse = nn.BatchNorm2d(in_channels_fine1)

        # Final MLF2 fusion
        self.final_mlf2_conv = nn.Conv2d(in_channels_coarse, in_channels_coarse, kernel_size=1)

        # Final segmentation head
        self.seg_head = nn.Conv2d(in_channels_coarse, seg_out_channels, kernel_size=1)

    def forward(self, F1_large, F2_large, F3_large, F4_large):
        # Coarse Feature Fusion (CFF)
        X_CFF = self.cff_conv1x1(F1_large + F2_large)

        # Fine Feature Fusion (FFF)
        F3_ = self.bn_f3(self.f3_conv1x1(F3_large))
        F4_ = self.bn_f4(self.f4_conv1x1(F4_large))

        F_sum = torch.sigmoid(self.bn_fuse(self.fuse_conv1x1(F.relu(F3_ + F4_))))
        F_fused = torch.cat((F_sum * F3_, F_sum * F4_), dim=1)
        X_FFF = self.final_fine_conv(F_fused)
                            # (B, 256, H, W)

        # Merge CFF and FFF
        X_MLF2 = self.final_mlf2_conv(X_CFF + X_FFF)              # (B, 256, H, W)

        # Final segmentation map
        Y = self.seg_head(X_MLF2)                                 # (B, num_classes, H, W)
        return Y
