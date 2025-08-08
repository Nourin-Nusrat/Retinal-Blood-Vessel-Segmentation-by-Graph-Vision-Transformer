import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import knn_graph
from torchvision import models
from models import DilatedSpatialPyramidPooling as DSPP
from models import GNNBlock as gnnb
from models import MEFA
from models import MLF2

class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes=2, backbone='resnet50', pretrained=True, name='DeepLabV3Plus', GNN_in_channels=256):
        super(DeepLabV3Plus, self).__init__()
        self.name = name

        # Backbone
        resnet = models.resnet50(pretrained=pretrained)
        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1  # Low-level features (256 channels)
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4  # High-level features (2048 channels)

        # DSPP + GNN
        self.dspp = DSPP.DilatedSpatialPyramidPooling(in_channels=2048, out_channels=GNN_in_channels)
        self.gnn = gnnb.GNNBlock(in_channels=GNN_in_channels)

        # Low-level reduce channels for fusion
        self.low_level_reduce = DSPP.ConvBlock(256, 48, kernel_size=1)  # 256 → 48

        # MEFA fusion block (fuses high-level GNN and low-level features)
        self.mefa = MEFA.MEFA(in_ch_i=GNN_in_channels, in_ch_i1=48, out_ch=256)
        
        from models import MLF2  # ensure MLF2.py is in models/

        self.mlf2 = MLF2.MLF2(
            in_channels_coarse=256,
            in_channels_fine1=256,   # for x1_up
            in_channels_fine2=48,    # for x1_reduced_up
            seg_out_channels=num_classes
        )

        # Decoder conv blocks after MEFA
        self.decoder_conv1 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.decoder_conv2 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        # Final classifier after decoder
        self.classifier = nn.Conv2d(128, num_classes, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[2:]

        # Backbone forward
        x0 = self.layer0(x)
        x1 = self.layer1(x0)  # Low-level (B,256,H/4,W/4)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)  # High-level (B,2048,H/32,W/32)

        # DSPP + GNN on high-level features
        x = self.dspp(x4)  # (B, GNN_in_channels, H/32, W/32)
        B, C, H, W = x.shape

        gnn_outs = []
        for i in range(B):
            node_feats = x[i].view(C, -1).permute(1, 0)  # [H*W, C]
            edge_index = knn_graph(node_feats, k=8, loop=False).to(x.device)
            gnn_feats = self.gnn(node_feats, edge_index)  # [H*W, C]
            gnn_feats = gnn_feats.permute(1, 0).view(C, H, W)
            gnn_outs.append(gnn_feats)
        x = torch.stack(gnn_outs)  # [B, C, H, W]

        # Upsample GNN output to low-level feature spatial size
        x = F.interpolate(x, size=x1.shape[2:], mode='bilinear', align_corners=False)

        # Reduce low-level feature channels
        x1_reduced = self.low_level_reduce(x1)
        x1_reduced = F.interpolate(x1_reduced, size=x.shape[2:], mode='bilinear', align_corners=False)

        # MEFA fusion of high-level GNN features and low-level features
        x = self.mefa(x, x1_reduced)  # Output shape: (B, 256, H/4, W/4)
        # Decoder conv blocks
        x = self.decoder_conv1(x)  # (B, 256, H/4, W/4)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)  # (B, 256, H/2, W/2)
        x = self.decoder_conv2(x)  # (B, 128, H/2, W/2)
        x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=False)  # (B, 128, H, W)
        # Final classifier
        x = self.classifier(x)  # (B, num_classes, H, W)
        
        # MEFA fusion
        # x_mefa = self.mefa(x, x1_reduced)  # (B, 256, H/4, W/4)
        # x_decoder = self.decoder_conv1(x_mefa)  # (B, 256, H/4, W/4)

        # # Fine features: raw and reduced low-level
        # x1_up = F.interpolate(x1, size=x_decoder.shape[2:], mode='bilinear', align_corners=False)
        # x1_reduced_up = F.interpolate(x1_reduced, size=x_decoder.shape[2:], mode='bilinear', align_corners=False)

        # # MLF2
        # x = self.mlf2(x_mefa, x_decoder, x1_up, x1_reduced_up)  # (B, num_classes, H/4, W/4)
        # x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=False)  # (B, num_classes, H, W)
        

        return x
