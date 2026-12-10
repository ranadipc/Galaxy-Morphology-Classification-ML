from __future__ import annotations


import numpy as np


import torch


import torch.nn as nn


import torch.nn.functional as F


from torch.utils.data import DataLoader, Dataset


from . import config


class GalaxyDataset(Dataset):
    """Images already in memory as uint8 (N, H, W, C), labels as ints."""

    def __init__(self, images, labels, augment=False):
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.images[i]
        if img.ndim == 2:
            img = img[..., None]

        if self.augment:
            k = np.random.randint(4)              # 0, 90, 180, 270 degrees
            if k:
                img = np.rot90(img, k)
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
            if np.random.rand() < 0.5:
                img = img[::-1, :]

        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        x = x.float().div_(255.0)
        # Centre on zero -- networks train faster when inputs are not all positive.
        x = (x - 0.5) / 0.5
        return x, int(self.labels[i])


def make_loaders(images, labels, splits, batch_size=64, workers=0):
    """Train / val / test DataLoaders. Only the training set gets augmented."""
    out = {}
    for name in ("train", "val", "test"):
        m = splits == name
        if m.sum() == 0:
            continue
        ds = GalaxyDataset(images[m], labels[m], augment=(name == "train"))
        out[name] = DataLoader(ds, batch_size=batch_size,
                               shuffle=(name == "train"),
                               num_workers=workers, drop_last=False)
    return out


class SmallCNN(nn.Module):
    """A compact convolutional network, trained from scratch.

    Four blocks, each: convolution -> batch-norm -> ReLU -> convolution ->
    batch-norm -> ReLU -> halve the image size. Channels double each block
    (32, 64, 128, 256) as the spatial size shrinks -- the standard shape for a
    classifier, and the same broad idea as the paper's GoogLeNet, just smaller.

    What the blocks learn, roughly:
        block 1   edges and blobs
        block 2   textures, local curvature
        block 3   arm segments, bar-like bright ridges
        block 4   whole-galaxy layout
    """

    def __init__(self, in_channels=3, n_classes=2, width=32, dropout=0.3):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        w = width
        self.features = nn.Sequential(
            block(in_channels, w), block(w, 2 * w),
            block(2 * w, 4 * w), block(4 * w, 8 * w),
        )
        # Global average pooling instead of a big flatten: far fewer parameters,
        # and it makes the network work at any input size.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(8 * w, n_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))

    def feature_maps(self, x):
        """Last convolutional activations -- what Grad-CAM needs."""
        return self.features(x)


def train(model, loaders, epochs=30, lr=1e-3, weight_decay=1e-4,
          class_weights=None, device="cpu", patience=8, verbose=True):
    """Standard training loop with early stopping on validation accuracy.

    Early stopping is the thing that stops the model memorising the training set:
    we keep the weights from the epoch that scored best on data it never trained
    on, and give up if that stops improving for `patience` epochs.
    """
    model = model.to(device)
    if class_weights is not None:
        class_weights = torch.tensor(class_weights, dtype=torch.float32,
                                     device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc, best_state, best_epoch, history = -1.0, None, -1, []

    for epoch in range(epochs):
        model.train()
        tot_loss = tot_n = tot_correct = 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
            tot_loss += float(loss) * len(y)
            tot_correct += int((out.argmax(1) == y).sum())
            tot_n += len(y)
        sched.step()

        train_acc = tot_correct / max(tot_n, 1)
        val_acc, val_loss = (evaluate_loader(model, loaders["val"], device)
                             if "val" in loaders else (np.nan, np.nan))
        history.append({"epoch": epoch + 1, "train_loss": tot_loss / max(tot_n, 1),
                        "train_acc": train_acc, "val_loss": val_loss,
                        "val_acc": val_acc,
                        "lr": opt.param_groups[0]["lr"]})

        if verbose:
            print(f"    epoch {epoch+1:3d}/{epochs}  "
                  f"train_loss={history[-1]['train_loss']:.4f} "
                  f"train_acc={train_acc:.4f}  val_acc={val_acc:.4f}", flush=True)

        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch + 1
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        elif epoch + 1 - best_epoch >= patience:
            if verbose:
                print(f"    early stop: no improvement for {patience} epochs")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, {"best_val_acc": best_acc, "best_epoch": best_epoch}


@torch.no_grad()
def evaluate_loader(model, loader, device="cpu"):
    model.eval()
    crit = nn.CrossEntropyLoss()
    correct = n = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += float(crit(out, y)) * len(y)
        correct += int((out.argmax(1) == y).sum())
        n += len(y)
    return correct / max(n, 1), loss_sum / max(n, 1)


@torch.no_grad()
def predict(model, loader, device="cpu"):
    """Predicted classes and full probability vectors for a whole loader."""
    model.eval().to(device)
    probs, trues = [], []
    for x, y in loader:
        p = F.softmax(model(x.to(device)), dim=1)
        probs.append(p.cpu().numpy())
        trues.append(y.numpy())
    probs = np.concatenate(probs)
    return probs.argmax(1), probs, np.concatenate(trues)
