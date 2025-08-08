import globalSeed
globalSeed.set_global_seed(42)

import torch
import os
from datasets import DRIVE as ds
from models import DeepLabV3Plus 
from trainer import trainer
import prediction

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = DeepLabV3Plus.DeepLabV3Plus(num_classes=2, backbone='resnet18').to(device)

epochs = 349
patching = True

trainer.train(model = model, train_loader=ds.train_loader, val_loader=ds.val_loader, epochs= epochs, learning_rate= 3e-3, device=device, patience=500, version=f'GNN_P128_{epochs}', path='save_models', patching=patching)

trainer.validation(model=model, test_loader=ds.test_loader, device=device, patching=patching, show_metrics=True)

prediction.prediction(model=model, test_loader=ds.test_loader, device=device, img_name=f'GNN_P128_{epochs}.png', patching=patching, patch_size=128)
# Accuracy: 0.9305, Val_loss: 0.2122, Mean IoU: 0.7216