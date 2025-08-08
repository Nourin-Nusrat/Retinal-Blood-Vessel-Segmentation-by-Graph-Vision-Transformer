# import os
# import torch
# import numpy as np
# from PIL import Image

# def tensor_to_pil(tensor):
#     """Convert tensor to a PIL image (uint8, RGB or grayscale)."""
#     arr = tensor.detach().cpu().numpy()
#     if arr.ndim == 3:
#         arr = np.transpose(arr, (1, 2, 0))  # CHW to HWC
#         arr = (arr * 255).clip(0, 255).astype(np.uint8)
#         return Image.fromarray(arr)
#     elif arr.ndim == 2:
#         arr = (arr * 255).clip(0, 255).astype(np.uint8)
#         return Image.fromarray(arr)
#     else:
#         raise ValueError("Invalid tensor shape for conversion to image")

# def prediction(model, test_loader, device, save_dir='images', img_name='predictions.png'):
#     model.eval()

#     triplet_rows = []
#     count = 0

#     for i, (image_tensor, mask_tensor) in enumerate(test_loader):

#         image_tensor = image_tensor.to(device)  # [B, 3, H, W]
#         mask_tensor = mask_tensor.to(device)    # [B, 1, H, W]

#         with torch.no_grad():
#             output = model(image_tensor)  # [B, C, H, W]
#             preds = torch.argmax(output, dim=1).cpu()  # [B, H, W]

#         for b in range(image_tensor.size(0)):

#             input_img = tensor_to_pil(image_tensor[b])
#             mask_img = tensor_to_pil(mask_tensor[b][0])
#             pred_img = tensor_to_pil(preds[b])

#             # Convert masks to RGB to match input image
#             mask_img = mask_img.convert("RGB")
#             pred_img = pred_img.convert("RGB")

#             # Horizontal triplet: input | ground truth | prediction
#             triplet = Image.new("RGB", (input_img.width * 3, input_img.height))
#             triplet.paste(input_img, (0, 0))
#             triplet.paste(mask_img, (input_img.width, 0))
#             triplet.paste(pred_img, (input_img.width * 2, 0))

#             triplet_rows.append(triplet)
#             count += 1

#     if triplet_rows:
#         grid_width = triplet_rows[0].width
#         grid_height = sum(img.height for img in triplet_rows)
#         final_image = Image.new("RGB", (grid_width, grid_height))

#         y_offset = 0
#         for row in triplet_rows:
#             final_image.paste(row, (0, y_offset))
#             y_offset += row.height
            
#         save_path = os.path.join(save_dir, f'{img_name}')
#         final_image.save(save_path)
#         print(f"Saved full grid image to {save_path}")
#     else:
#         print("No images to display.")


import os
import torch
import numpy as np
from PIL import Image
from einops import rearrange

def tensor_to_pil(tensor):
    arr = tensor.detach().cpu().numpy()
    if arr.ndim == 3:
        arr = np.transpose(arr, (1, 2, 0))  # CHW to HWC
        arr = (arr * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    elif arr.ndim == 2:
        arr = (arr * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    else:
        raise ValueError("Invalid tensor shape for conversion to image")

def prediction(model, test_loader, device, save_dir='images', img_name='predictions.png', patching=False, patch_size=128, stride=128):
    model.eval()
    triplet_rows = []
    count = 0

    for i, (image_tensor, mask_tensor) in enumerate(test_loader):
        image_tensor = image_tensor.to(device)  # [B, 3, H, W]
        mask_tensor = mask_tensor.to(device)    # [B, 1, H, W]

        B, C, H, W = image_tensor.shape

        with torch.no_grad():
            if patching:
                assert H % patch_size == 0 and W % patch_size == 0, "Image must be divisible by patch size"
                patches = rearrange(image_tensor, 'b c (h ph) (w pw) -> (b h w) c ph pw',ph=patch_size, pw=patch_size)
                outputs = []
                for i in range(0, patches.shape[0], 16): 
                    out = model(patches[i:i+16])
                    outputs.append(out)
                outputs = torch.cat(outputs, dim=0)  
                preds = torch.argmax(outputs, dim=1)  
                preds = rearrange(preds, '(b h w) ph pw -> b (h ph) (w pw)', b=B, h=H//patch_size, w=W//patch_size)
            else:
                output = model(image_tensor) 
                preds = torch.argmax(output, dim=1).cpu() 

        for b in range(image_tensor.size(0)):
            input_img = tensor_to_pil(image_tensor[b])
            mask_img = tensor_to_pil(mask_tensor[b][0])
            pred_img = tensor_to_pil(preds[b])

            mask_img = mask_img.convert("RGB")
            pred_img = pred_img.convert("RGB")

            triplet = Image.new("RGB", (input_img.width * 3, input_img.height))
            triplet.paste(input_img, (0, 0))
            triplet.paste(mask_img, (input_img.width, 0))
            triplet.paste(pred_img, (input_img.width * 2, 0))

            triplet_rows.append(triplet)
            count += 1

    if triplet_rows:
        grid_width = triplet_rows[0].width
        grid_height = sum(img.height for img in triplet_rows)
        final_image = Image.new("RGB", (grid_width, grid_height))

        y_offset = 0
        for row in triplet_rows:
            final_image.paste(row, (0, y_offset))
            y_offset += row.height

        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f'{img_name}')
        final_image.save(save_path)
        print(f"Saved full grid image to {save_path}")
    else:
        print("No images to display.")
