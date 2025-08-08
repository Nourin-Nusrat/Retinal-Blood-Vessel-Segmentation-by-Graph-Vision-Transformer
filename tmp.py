import torch
import os
import globalSeed
from datasets import DRIVE as ds
# from datasets import chase as ds
from models import DeepLabV3Plus 
from trainer import trainer
import prediction

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
globalSeed.set_global_seed(42)
# ds.show_images()

model = DeepLabV3Plus.DeepLabV3Plus(num_classes=2, backbone='resnet18').to(device)

# epochs = 200
# patching = True


model.load_state_dict(torch.load(f"save_models/DeepLabV3Plus_GNN_99.pth"))


trainer.validation(model=model, test_loader=ds.test_loader, device=device, patching=False, show_metrics=True)