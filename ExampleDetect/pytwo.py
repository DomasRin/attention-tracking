import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ---------- 1. Data ----------
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
eval_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder('../dataset/train', transform=train_tf)
val_ds   = datasets.ImageFolder('../dataset/val',   transform=eval_tf)
test_ds  = datasets.ImageFolder('../dataset/test',  transform=eval_tf)
print("Classes:", train_ds.classes)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=16, shuffle=False)
test_loader  = DataLoader(test_ds,  batch_size=16, shuffle=False)

# ---------- 2. Model ----------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(train_ds.classes))

# ---------- 3. Freeze backbone, train head only ----------
for p in model.parameters():
    p.requires_grad = False
for p in model.fc.parameters():
    p.requires_grad = True

model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

# ---------- 4. Train ----------
EPOCHS = 25
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

for epoch in range(EPOCHS):
    model.train()
    tl, tc, tt = 0, 0, 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        tl += loss.item() * imgs.size(0)
        tc += (out.argmax(1) == labels).sum().item()
        tt += labels.size(0)

    model.eval()
    vl, vc, vt = 0, 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            vl += loss.item() * imgs.size(0)
            vc += (out.argmax(1) == labels).sum().item()
            vt += labels.size(0)

    history['train_loss'].append(tl / tt)
    history['train_acc'].append(tc / tt)
    history['val_loss'].append(vl / vt)
    history['val_acc'].append(vc / vt)
    print(f"Epoch {epoch+1}/{EPOCHS}: "
          f"train_loss={tl/tt:.4f} train_acc={tc/tt:.3f} | "
          f"val_loss={vl/vt:.4f} val_acc={vc/vt:.3f}")

# ---------- 5. Evaluate on test set ----------
model.eval()
y_true, y_pred, y_conf, test_imgs_list = [], [], [], []
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs_dev = imgs.to(device)
        out = model(imgs_dev)
        probs = torch.softmax(out, dim=1)
        conf, pred = probs.max(1)
        y_pred.extend(pred.cpu().numpy())
        y_true.extend(labels.numpy())
        y_conf.extend(conf.cpu().numpy())
        test_imgs_list.extend(imgs.cpu())

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_conf = np.array(y_conf)

print("\nClassification report:")
print(classification_report(y_true, y_pred, target_names=test_ds.classes))

cm = confusion_matrix(y_true, y_pred)
print("Confusion matrix:\n", cm)

# ---------- 6. Figures ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history['train_loss'], label='train')
ax[0].plot(history['val_loss'], label='val')
ax[0].set_title('Loss'); ax[0].set_xlabel('Epoch'); ax[0].legend()
ax[1].plot(history['train_acc'], label='train')
ax[1].plot(history['val_acc'], label='val')
ax[1].set_title('Accuracy'); ax[1].set_xlabel('Epoch'); ax[1].legend()
plt.tight_layout()
plt.savefig('training_curves.png', dpi=150)
plt.close()

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=test_ds.classes, yticklabels=test_ds.classes)
plt.xlabel('Predicted'); plt.ylabel('True'); plt.title('Confusion matrix')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.close()

mean = np.array([0.485, 0.456, 0.406])
std  = np.array([0.229, 0.224, 0.225])
n_per_class = 5
fig, axes = plt.subplots(len(test_ds.classes), n_per_class,
                         figsize=(n_per_class * 2.5, len(test_ds.classes) * 2.5))
for ci, cname in enumerate(test_ds.classes):
    idxs = [i for i in range(len(y_true)) if y_true[i] == ci][:n_per_class]
    for j, idx in enumerate(idxs):
        img = test_imgs_list[idx].permute(1, 2, 0).numpy()
        img = np.clip(img * std + mean, 0, 1)
        ax = axes[ci, j]
        ax.imshow(img)
        correct = y_true[idx] == y_pred[idx]
        ax.set_title(f"T: {cname}\nP: {test_ds.classes[y_pred[idx]]}\n"
                     f"{y_conf[idx]:.2f}",
                     color='green' if correct else 'red', fontsize=8)
        ax.axis('off')
plt.tight_layout()
plt.savefig('test_examples.png', dpi=150)
plt.close()

print("\nSaved: training_curves.png, confusion_matrix.png, test_examples.png")