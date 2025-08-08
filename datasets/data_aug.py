import os
import numpy as np
import cv2
from glob import glob
import imageio
from albumentations import HorizontalFlip, VerticalFlip, Rotate

import data_processing as dp

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def augment_data(images, masks, save_path, augment=True):
    np.random.seed(42)
    size = (512, 512)
    for idx, (x, y) in enumerate(zip(images, masks)):
        """ Extracting the name """
        name = x.split("/")[-1].split(".")[0]

        """ Reading image and mask """
        x = cv2.imread(x, cv2.IMREAD_COLOR)
        y = imageio.mimread(y)[0]

        if augment == True:
            aug = HorizontalFlip(p=1.0)
            augmented = aug(image=x, mask=y)
            x1 = augmented["image"]
            y1 = augmented["mask"]

            aug = VerticalFlip(p=1.0)
            augmented = aug(image=x, mask=y)
            x2 = augmented["image"]
            y2 = augmented["mask"]

            aug = Rotate(limit=45, p=1.0)
            augmented = aug(image=x, mask=y)
            x3 = augmented["image"]
            y3 = augmented["mask"]

            X = [x, x1, x2, x3]
            Y = [y, y1, y2, y3]

        else:
            X = [x]
            Y = [y]

        index = 0
        for i, m in zip(X, Y):
            # i = cv2.resize(i, size)
            # m = cv2.resize(m, size)

            tmp_image_name = f"{name}_{index}.png"
            tmp_mask_name = f"{name}_{index}.png"

            image_path = os.path.join(save_path, "aug_images", tmp_image_name)
            mask_path = os.path.join(save_path, "aug_1st_manual", tmp_mask_name)

            cv2.imwrite(image_path, i)
            cv2.imwrite(mask_path, m)

            index += 1

if __name__ == "__main__":
    base_dir = "/home/cse/Documents/NP/nourin/Retinal-Blood-Vessel-Segmentation-by-Graph-Vision-Transformer/DRIVE"
    
    train_dir = os.path.join(base_dir, "training")
    train_img_dir = os.path.join(train_dir, "images")
    train_mask_dir = os.path.join(train_dir, "1st_manual")

    test_dir = os.path.join(base_dir, "test")
    test_img_dir = os.path.join(test_dir, "images")
    test_mask_dir = os.path.join(test_dir, "1st_manual")

    input_img_paths, target_img_paths = dp.get_image_paths(img_dir = train_img_dir, mask_dir=train_mask_dir, img_ext="tif", mask_ext="gif")
    test_img_paths, test_mask_paths = dp.get_image_paths(img_dir = test_img_dir, mask_dir=test_mask_dir, img_ext="tif", mask_ext="tif")

    create_dir("/home/cse/Documents/NP/nourin/Retinal-Blood-Vessel-Segmentation-by-Graph-Vision-Transformer/DRIVE/training/aug_images")
    create_dir("/home/cse/Documents/NP/nourin/Retinal-Blood-Vessel-Segmentation-by-Graph-Vision-Transformer/DRIVE/training/aug_1st_manual")
    create_dir("/home/cse/Documents/NP/nourin/Retinal-Blood-Vessel-Segmentation-by-Graph-Vision-Transformer/DRIVE/test/aug_images")
    create_dir("/home/cse/Documents/NP/nourin/Retinal-Blood-Vessel-Segmentation-by-Graph-Vision-Transformer/DRIVE/test/aug_1st_manual")


    augment_data(input_img_paths, target_img_paths, "/home/cse/Documents/NP/nourin/Retinal-Blood-Vessel-Segmentation-by-Graph-Vision-Transformer/DRIVE/training", augment=True)
    augment_data(test_img_paths, test_mask_paths, "/home/cse/Documents/NP/nourin/Retinal-Blood-Vessel-Segmentation-by-Graph-Vision-Transformer/DRIVE/test", augment=False)