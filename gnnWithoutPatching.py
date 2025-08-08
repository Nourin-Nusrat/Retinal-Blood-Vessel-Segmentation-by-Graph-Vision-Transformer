import torch
import os
import globalSeed
from datasets import DRIVE as ds
from models import DeepLabV3Plus 
from trainer import trainer
import prediction

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
globalSeed.set_global_seed(42)

model = DeepLabV3Plus.DeepLabV3Plus(num_classes=2, backbone='resnet18').to(device)
epochs = 95

trainer.train(model = model, train_loader=ds.train_loader, val_loader=ds.val_loader, epochs= epochs, learning_rate= 3e-3, device=device, patience=500, version=f'GNN_{epochs}', path='save_models', patching=False)

trainer.validation(model=model, test_loader=ds.test_loader, device=device, patching=False, show_metrics=True)

prediction.prediction(model=model, test_loader=ds.test_loader, device=device, img_name=f'GNN_{epochs}.png')
