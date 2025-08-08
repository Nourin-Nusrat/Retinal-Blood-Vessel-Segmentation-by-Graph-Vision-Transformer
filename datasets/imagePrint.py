import os
import numpy as np
import matplotlib.pyplot as plt

def show_sample_batch(dataloader, dataset_name=""):
    print(f"\nShowing sample from {dataset_name} dataset:")
    for images, masks in dataloader:
        print("Image batch shape:", images.shape)  # [B, 3, H, W]
        print("Mask batch shape:", masks.shape)    # [B, 1, H, W]

        # Convert first sample to numpy for visualization
        img = images[0].permute(1, 2, 0).numpy()         # [H, W, 3]
        mask = masks[0][0].numpy()                       # [H, W]

        print(f"Image dtype: {img.dtype}, min: {img.min()}, max: {img.max()}")
        print(f"Mask unique values: {np.unique(mask)}")

        # Plot
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.imshow(img)
        plt.title("Image")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(mask, cmap="gray")
        plt.title("Mask")
        plt.axis("off")

        save_path = os.path.join(f"{dataset_name}_sample.png")
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved sample to {save_path}")
        plt.close()

        break  # Only show one batch


# Use the function for both datasets
# show_sample_batch(train_loader, "Training")
# show_sample_batch(val_loader, "Validation")