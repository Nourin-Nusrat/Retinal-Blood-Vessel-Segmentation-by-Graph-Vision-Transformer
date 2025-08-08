import os
import random
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms

from PIL import Image
from datasets import data_processing as dp

base_dir = "/home/cse/Documents/NP/nourin/Retinal-Blood-Vessel-Segmentation-by-Graph-Vision-Transformer/DRIVE"
batch_size = 4


train_dir = os.path.join(base_dir, "training")
train_img_dir = os.path.join(train_dir, "aug_images")
train_mask_dir = os.path.join(train_dir, "aug_1st_manual")

test_dir = os.path.join(base_dir, "test")
test_img_dir = os.path.join(test_dir, "images")
test_mask_dir = os.path.join(test_dir, "1st_manual")

input_img_paths, target_img_paths = dp.get_image_paths(img_dir = train_img_dir, mask_dir=train_mask_dir, img_ext="png", mask_ext="png")
test_img_paths, test_mask_paths = dp.get_image_paths(img_dir = test_img_dir, mask_dir=test_mask_dir, img_ext="tif", mask_ext="tif")

# Shuffle and split
combined = list(zip(input_img_paths, target_img_paths))
random.seed(42)
random.shuffle(combined)
input_img_paths, target_img_paths = zip(*combined)
split_idx = int(0.9 * len(input_img_paths))

train_dataset = dp.RetinalDataset(input_paths=input_img_paths[:split_idx], target_paths=target_img_paths[:split_idx], img_transform=dp.transform_img, mask_transform=dp.transform_mask)

val_dataset = dp.RetinalDataset(input_paths=input_img_paths[split_idx:], target_paths=target_img_paths[split_idx:], img_transform=dp.transform_img, mask_transform=dp.transform_mask)

test_dataset = dp.RetinalDataset(input_paths=test_img_paths, target_paths=test_mask_paths, img_transform=dp.transform_img, mask_transform=dp.transform_mask)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

from datasets import imagePrint 
def show_images():
    imagePrint.show_sample_batch(train_loader, "Training")
    imagePrint.show_sample_batch(val_loader, "Validation")
    imagePrint.show_sample_batch(test_loader, "Testing")