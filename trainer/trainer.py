
# import numpy as np
# import torch
# import torch.optim as optim
# from torch.amp import autocast, GradScaler
# from trainer import trainingComputation as tc
# import torch.nn.functional as F
# from einops import rearrange
# from trainer import patching as p
# import time

# def train(model, train_loader, val_loader, epochs, learning_rate, device, patience=500, version='XX', path='save_models', patching = False,patch_size=128):
#     criterion = tc.ComboLoss(ce_weight=0.4)
#     optimizer = optim.Adam(model.parameters(), lr=learning_rate)
#     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
#     scaler = GradScaler(device=device)
#     epochs_no_improve = 0
#     val_losses, val_ious= [np.inf], [-np.inf]

#     for epoch in range(epochs):
#         model.train()
#         train_loss, correct, total, iou_sum, iou_count = 0, 0, 0, 0, 0,
        
#         start_time = time.time()
#         for images, masks in (train_loader):
#             images = images.to(device)
#             masks = masks.to(device).squeeze(1).long()  # [B, 1, H, W] → [B, H, W]

#             optimizer.zero_grad()
#             batch_outputs = []

#             with autocast(device_type=device.type):
#                 if patching:
#                     B, C, H, W = images.shape
#                     stride = patch_size
#                     assert H % patch_size == 0 and W % patch_size == 0, "Image must be divisible by patch size"
#                     # Extract patches
#                     image_patches = rearrange(images, 'b c (h ph) (w pw) -> (b h w) c ph pw', ph=patch_size, pw=patch_size)
#                     mask_patches = rearrange(masks, 'b (h ph) (w pw) -> (b h w) ph pw', ph=patch_size, pw=patch_size)
#                     outputs = model(image_patches)  # [B*num_patches, C, ph, pw]
#                     loss = criterion(outputs, mask_patches)

#                 else:
#                     outputs = model(images)  # [B, C, H, W]
#                     loss = criterion(outputs, masks)

#             scaler.scale(loss).backward()
#             scaler.step(optimizer)
#             scaler.update()
#             train_loss += loss.item()
#             preds = torch.argmax(outputs, dim=1)
#             if patching:
#                 correct += (preds == mask_patches).sum().item()
#                 total += mask_patches.numel()
#                 iou_sum += tc.compute_mean_iou(outputs, mask_patches)
#             else:
#                 correct += (preds == masks).sum().item()
#                 total += masks.numel()
#                 iou_sum += tc.compute_mean_iou(outputs, masks)

#         train_acc = correct / total
#         train_iou = iou_sum / len(train_loader)
#         # scheduler.step()
        
#         val_acc, val_iou, val_loss = validation(model, val_loader, device, show_metrics=False)
#         print(f"Epoch {epoch+1}/{epochs}({time.time() - start_time:.2f}s): acc: {train_acc:.4f}, loss: {train_loss / len(train_loader):.4f}, iou: {train_iou:.4f} | val_acc: {val_acc:.4f}, val_loss: {val_loss:.4f}, val_iou: {val_iou:.4f}")

#         #early stopping
#         if val_iou > max(val_ious):
#             epochs_no_improve = 0
#             val_ious.append(val_iou)
#             torch.save(model.state_dict(), f"{path}/{model.name}_{version}.pth")
#         else:
#             epochs_no_improve += 1  
#         if epochs_no_improve >= patience:
#             print(f"Early stopping at epoch {epoch+1} with patience {patience}.")
#             break
#     model.load_state_dict(torch.load(f"{path}/{model.name}_{version}.pth"))

# def validation(model, test_loader, device, patching=False, patch_size=128, show_metrics=True):
#     model.eval()
#     criterion = tc.ComboLoss(ce_weight=0.4)
#     val_loss, correct, total, iou_sum = 0.0, 0, 0, 0

#     with torch.no_grad():
#         for images, masks in test_loader:
#             images = images.to(device)
#             masks = masks.to(device).squeeze(1).long()  # [B, H, W]

#             B, C, H, W = images.shape

#             with autocast(device_type=device.type):
#                 if patching:
#                     B, C, H, W = images.shape
#                     stride = patch_size
#                     assert H % patch_size == 0 and W % patch_size == 0, "Image must be divisible by patch size"
#                     # Extract patches
#                     image_patches = rearrange(images, 'b c (h ph) (w pw) -> (b h w) c ph pw', ph=patch_size, pw=patch_size)
#                     mask_patches = rearrange(masks, 'b (h ph) (w pw) -> (b h w) ph pw', ph=patch_size, pw=patch_size)
#                     outputs = model(image_patches)  
#                     loss = criterion(outputs, mask_patches)

#                 else:
#                     outputs = model(images)  # [B, C, H, W]
#                     loss = criterion(outputs, masks)
#             val_loss += loss.item()
#             preds = torch.argmax(outputs, dim=1)
#             if patching:
#                 correct += (preds == mask_patches).sum().item()
#                 total += mask_patches.numel()
#                 iou_sum += tc.compute_mean_iou(outputs, mask_patches)
#             else:
#                 correct += (preds == masks).sum().item()
#                 total += masks.numel()
#                 iou_sum += tc.compute_mean_iou(outputs, masks)

#     val_acc = correct / total
#     avg_loss = val_loss / len(test_loader)
#     val_iou = iou_sum / len(test_loader)

#     if show_metrics:
#         print(f"Accuracy: {val_acc:.4f}, Val_loss: {avg_loss:.4f}, Mean IoU: {val_iou:.4f}")

#     return val_acc, val_iou, avg_loss

import numpy as np
import torch
import torch.optim as optim
from torch.amp import autocast, GradScaler
from trainer import trainingComputation as tc
import torch.nn.functional as F
from einops import rearrange
from trainer import patching as p
import time

def train(model, train_loader, val_loader, epochs, learning_rate, device, patience=500, version='XX', path='save_models', patching=False, patch_size=128):
    criterion = tc.ComboLoss(ce_weight=0.4)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = GradScaler(device=device)
    epochs_no_improve = 0
    val_losses, val_ious = [np.inf], [-np.inf]

    for epoch in range(epochs):
        model.train()
        train_loss, correct, total, iou_sum = 0, 0, 0, 0
        start_time = time.time()

        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device).squeeze(1).long()

            optimizer.zero_grad()

            with autocast(device_type=device.type):
                if patching:
                    B, C, H, W = images.shape
                    ph, pw = patch_size, patch_size
                    assert H % ph == 0 and W % pw == 0, "Image must be divisible by patch size"
                    h_patches, w_patches = H // ph, W // pw

                    image_patches = rearrange(images, 'b c (h ph) (w pw) -> (b h w) c ph pw', ph=ph, pw=pw)
                    patch_outputs = model(image_patches)

                    # Reconstruct full image
                    patch_outputs = patch_outputs.view(B, h_patches, w_patches, -1, ph, pw)
                    outputs = rearrange(patch_outputs, 'b h w c ph pw -> b c (h ph) (w pw)')
                else:
                    outputs = model(images)

                loss = criterion(outputs, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == masks).sum().item()
            total += masks.numel()
            iou_sum += tc.compute_mean_iou(outputs, masks)

        train_acc = correct / total
        train_iou = iou_sum / len(train_loader)

        val_acc, val_iou, val_loss = validation(model, val_loader, device, show_metrics=False, patching=patching, patch_size=patch_size)

        print(f"Epoch {epoch+1}/{epochs} ({time.time() - start_time:.2f}s): acc: {train_acc:.4f}, loss: {train_loss / len(train_loader):.4f}, iou: {train_iou:.4f} | val_acc: {val_acc:.4f}, val_loss: {val_loss:.4f}, val_iou: {val_iou:.4f}")

        if val_iou > max(val_ious):
            epochs_no_improve = 0
            val_ious.append(val_iou)
            torch.save(model.state_dict(), f"{path}/{model.name}_{version}.pth")
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1} with patience {patience}.")
            break

    model.load_state_dict(torch.load(f"{path}/{model.name}_{version}.pth"))

def validation(model, test_loader, device, patching=False, patch_size=128, show_metrics=True):
    model.eval()
    criterion = tc.ComboLoss(ce_weight=0.4)
    val_loss, correct, total, iou_sum = 0.0, 0, 0, 0

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            masks = masks.to(device).squeeze(1).long()

            with autocast(device_type=device.type):
                if patching:
                    B, C, H, W = images.shape
                    ph, pw = patch_size, patch_size
                    assert H % ph == 0 and W % pw == 0, "Image must be divisible by patch size"
                    h_patches, w_patches = H // ph, W // pw

                    image_patches = rearrange(images, 'b c (h ph) (w pw) -> (b h w) c ph pw', ph=ph, pw=pw)
                    patch_outputs = model(image_patches)

                    # Reconstruct full image
                    patch_outputs = patch_outputs.view(B, h_patches, w_patches, -1, ph, pw)
                    outputs = rearrange(patch_outputs, 'b h w c ph pw -> b c (h ph) (w pw)')
                else:
                    outputs = model(images)

                loss = criterion(outputs, masks)

            val_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == masks).sum().item()
            total += masks.numel()
            iou_sum += tc.compute_mean_iou(outputs, masks)

    val_acc = correct / total
    avg_loss = val_loss / len(test_loader)
    val_iou = iou_sum / len(test_loader)

    if show_metrics:
        print(f"Accuracy: {val_acc:.4f}, Val_loss: {avg_loss:.4f}, Mean IoU: {val_iou:.4f}")

    return val_acc, val_iou, avg_loss
