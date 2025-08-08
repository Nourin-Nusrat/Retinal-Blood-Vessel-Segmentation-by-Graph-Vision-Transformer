import os
from datasets import data_aug as da
from datasets import DRIVE as ds

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

train_dataset = ds.train_dataset

# print train_dataset 
# train_images, train_masks = [], []
# for img, mask in train_dataset:
#     train_images.append(img)
#     train_masks.append(mask)
# print(img.shape, mask.shape)
train_images, train_masks = ds.input_img_paths, ds.target_img_paths
test_images, test_masks = ds.test_img_paths, ds.test_mask_paths

create_dir("new_data/train/image/")
create_dir("new_data/train/mask/")
create_dir("new_data/test/image/")
create_dir("new_data/test/mask/")

da.augment_data(test_images, test_masks, "new_data/test/", augment=False)
da.augment_data(train_images, train_masks, "new_data/train/", augment=True)