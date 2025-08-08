import torch
from einops import rearrange, reduce


def extract_patches_runtime(image, patch_size=128, stride=64):
    B, C, H, W = image.shape
    assert B == 1, "Only supports single image input"

    patches = image.unfold(2, patch_size, stride).unfold(3, patch_size, stride)  # [B, C, nH, nW, ph, pw]
    nH, nW = patches.shape[2], patches.shape[3]
    coords = [(i * stride, j * stride) for i in range(nH) for j in range(nW)]

    patches = rearrange(patches, 'b c nh nw ph pw -> (b nh nw) c ph pw')  # [N, C, ph, pw]
    return patches, coords, (H, W)

def stitch_patches(patch_preds, coords, full_size, patch_size=128):
    device = patch_preds.device
    N, C, _, _ = patch_preds.shape
    H, W = full_size
    output = torch.zeros((1, C, H, W), device=device)
    count = torch.zeros((1, 1, H, W), device=device)

    for patch, (y, x) in zip(patch_preds, coords):
        output[:, :, y:y+patch_size, x:x+patch_size] += patch.unsqueeze(0)
        count[:, :, y:y+patch_size, x:x+patch_size] += 1

    return output / (count + 1e-8)  # avoid divide-by-zero


# def extract_patches_runtime(img, patch_size=128, stride=64):
#     B, C, H, W = img.shape
#     patches = img.unfold(2, patch_size, stride).unfold(3, patch_size, stride)  # [B, C, nH, nW, pH, pW]
#     nH = patches.size(2)
#     nW = patches.size(3)
#     patches = patches.contiguous().view(B, C, -1, patch_size, patch_size)
#     patches = patches.permute(0, 2, 1, 3, 4).reshape(-1, C, patch_size, patch_size)  # [B*N, C, H_p, W_p]

#     # Calculate coordinates
#     coords = [(i, j) for i in range(0, H - patch_size + 1, stride)
#                      for j in range(0, W - patch_size + 1, stride)]
#     return patches, coords, (H, W)


# def stitch_patches(patch_preds, coords, full_size, patch_size=128):

#     is_logits = patch_preds.dim() == 4
#     device = patch_preds.device

#     if is_logits:
#         num_classes = patch_preds.size(1)
#         output = torch.zeros((1, num_classes, *full_size), device=device)
#         count = torch.zeros((1, 1, *full_size), device=device)
#     else:
#         output = torch.zeros((1, *full_size), device=device)
#         count = torch.zeros((1, *full_size), device=device)

#     for patch, (y, x) in zip(patch_preds, coords):
#         if is_logits:
#             output[:, :, y:y+patch_size, x:x+patch_size] += patch.unsqueeze(0)
#             count[:, :, y:y+patch_size, x:x+patch_size] += 1
#         else:
#             output[:, y:y+patch_size, x:x+patch_size] += patch
#             count[:, y:y+patch_size, x:x+patch_size] += 1

#     return output / count