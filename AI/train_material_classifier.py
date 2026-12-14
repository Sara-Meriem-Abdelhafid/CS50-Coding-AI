"""
Material classifier: plastic, paper, organic, glass, metal, wood, e-waste, fabric
Transfer learning with EfficientNet-B0 (PyTorch / torchvision).

Folder layout expected:
data/
  train/<class_name>/*.jpg
  val/<class_name>/*.jpg
  test/<class_name>/*.jpg

Install:  pip install torch torchvision scikit-learn
Run:      python train_material_classifier.py
"""


#### EfficientNet-B0 is a deep neural network. It was pretrained on ImageNet, about 1.2 million images,

import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR = "data"
EPOCHS_HEAD, EPOCHS_FINETUNE = 5, 15
BATCH = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])

train_ds = datasets.ImageFolder(f"{DATA_DIR}/train", train_tf)
val_ds = datasets.ImageFolder(f"{DATA_DIR}/val", eval_tf)
test_ds = datasets.ImageFolder(f"{DATA_DIR}/test", eval_tf)
classes = train_ds.classes
print("Classes:", classes)

train_dl = DataLoader(train_ds, BATCH, shuffle=True, num_workers=4)
val_dl = DataLoader(val_ds, BATCH, num_workers=4)
test_dl = DataLoader(test_ds, BATCH, num_workers=4)

# Class weights to handle imbalance (e.g. fewer e-waste images)
counts = torch.bincount(torch.tensor(train_ds.targets))
weights = (counts.sum() / (len(classes) * counts)).float().to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
model = model.to(DEVICE)


def run_epoch(dl, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for x, y in dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / total, correct / total


best_val = 0.0

def fit(epochs, lr):
    global best_val
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        tl, ta = run_epoch(train_dl, opt)
        vl, va = run_epoch(val_dl)
        sched.step()
        print(f"ep {ep+1}/{epochs}  train {ta:.3f}  val {va:.3f}")
        if va > best_val:
            best_val = va
            torch.save({"state": model.state_dict(), "classes": classes}, "material_classifier.pt")

# Stage 1: train only the new head
for p in model.features.parameters():
    p.requires_grad = False
fit(EPOCHS_HEAD, lr=1e-3)

# Stage 2: unfreeze everything, fine-tune with a small LR
for p in model.parameters():
    p.requires_grad = True
fit(EPOCHS_FINETUNE, lr=1e-4)

# Final evaluation on the untouched test set
ckpt = torch.load("material_classifier.pt", map_location=DEVICE)
model.load_state_dict(ckpt["state"])
model.eval()
ys, ps = [], []
with torch.no_grad():
    for x, y in test_dl:
        ps += model(x.to(DEVICE)).argmax(1).cpu().tolist()
        ys += y.tolist()
print(classification_report(ys, ps, target_names=classes))
print(confusion_matrix(ys, ps))


def predict(path):
    """Classify a single image file."""
    from PIL import Image
    img = eval_tf(Image.open(path).convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(img), 1)[0]
    top = probs.argmax().item()
    return classes[top], probs[top].item()
