from torch.utils.data import DataLoader, Dataset
from PIL import Image
import os
from torchvision import transforms

img_size = (512, 512)

transform_img = transforms.Compose([
    transforms.Resize(img_size),
    transforms.ToTensor(),
])

transform_mask = transforms.Compose([
    transforms.Resize(img_size, interpolation=Image.NEAREST),
    transforms.ToTensor(),
])

class RetinalDataset(Dataset):
    def __init__(self, input_paths, target_paths, img_transform, mask_transform):
        self.input_paths = input_paths
        self.img_transform = img_transform
        self.target_paths = target_paths
        self.mask_transform = mask_transform

    def __len__(self):
        return len(self.input_paths)

    def __getitem__(self, idx):
        img = Image.open(self.input_paths[idx]).convert("RGB")
        img = self.img_transform(img)

        mask = Image.open(self.target_paths[idx]).convert("L")
        mask = self.mask_transform(mask)
        mask = (mask > 0).float()  # Binary mask

        return img, mask
    
def get_image_paths(img_dir, mask_dir, img_ext=".tif", mask_ext=".tif"):
    input_paths = sorted([
        os.path.join(img_dir, fname)
        for fname in os.listdir(img_dir)
        if fname.endswith(img_ext)
    ])
    target_paths = sorted([
        os.path.join(mask_dir, fname)
        for fname in os.listdir(mask_dir)
        if fname.endswith(mask_ext)
    ])
    assert len(input_paths) == len(target_paths), "Mismatch between input and target image counts."
    return input_paths, target_paths
