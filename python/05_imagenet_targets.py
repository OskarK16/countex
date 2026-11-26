import argparse
import json
import shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from countex.data import load_imagenet_samples
from countex.paths import CHECKPOINTS_DIR, FEATURES_DIR, RESULTS_DIR
from countex.utils import get_device, set_seed


SEED = 2026
EPOCHS = 10
BATCH_SIZE = 256
LINEAR_LR = 1e-3              # must match linear probe in 01_train_classifier.py
CLIP_NORMALIZE = False        # must match 01_train_classifier.py
TRAIN_EXAMPLES_PER_CLASS = 10
RESNET18_PROJECTOR_SOURCE = "resnet18_awa2"   # frozen ImageNet backbone -> the same f_bottom as ResNet18 ImageNet
RESULTS_FILE = RESULTS_DIR / "accuracies.txt"


def accuracy(fc, features, labels):
    """
    :param fc: linear layer on device
    :param features: embeddings (half precision) on device, shape (n, d)
    :param labels: class indices on device, shape (n,)
    :return: top-1 accuracy
    """

    correct = 0
    with torch.no_grad():
        for start in range(0, len(features), 4096):
            correct += (fc(features[start:start + 4096].float()).argmax(dim = 1) == labels[start:start + 4096]).sum().item()

    return correct / len(features)


def save_target(out_dir, display_name, checkpoint, split, history = None):
    out_dir.mkdir(parents = True, exist_ok = True)
    torch.save(checkpoint, out_dir / "classifier.pt")
    with open(out_dir / "split.json", "w") as f:
        json.dump(split, f)
    if history is not None:
        with open(out_dir / "history.json", "w") as f:
            json.dump(history, f, indent = 2)

    RESULTS_FILE.parent.mkdir(parents = True, exist_ok = True)
    with open(RESULTS_FILE, "a") as f:
        f.write(f"{display_name} ImageNet: {100 * checkpoint['test_acc']:.2f}%\n")
    print(f"saved to {out_dir}  (test acc {checkpoint['test_acc']:.4f})")


def main(args):
    set_seed(SEED)
    device = get_device()
    features_dir, checkpoints_dir = Path(args.features_dir), Path(args.checkpoints_dir)

    def load(split, name):
        return torch.load(features_dir / f"imagenet_{split}_{name}.pt", weights_only = False)

    class_names = models.ResNet18_Weights.IMAGENET1K_V1.meta["categories"]   # ordered by wnid, as the labels of 03_extract_features.py

    # split.json: "test" = the whole validation set; "train" = a few images per class, only shown as target class examples
    val_samples, wnids = load_imagenet_samples(args.imagenet_root, "val")
    train_samples, _ = load_imagenet_samples(args.imagenet_root, "train")
    assert len(wnids) == len(class_names) == 1000, f"found {len(wnids)} classes"
    shown, examples = {}, []
    for path, label in train_samples:
        if shown.get(label, 0) < TRAIN_EXAMPLES_PER_CLASS:
            shown[label] = shown.get(label, 0) + 1
            examples.append([str(path), label])
    split = {"train": examples, "test": [[str(path), label] for path, label in val_samples]}

    # ResNet18 ImageNet (Fig. 5a): the torchvision classifier as it is. Its f_bottom is the frozen backbone of
    # ResNet18 AwA2, so the features and the projector / inverse projector of that model are reused.
    val = load("val", RESNET18_PROJECTOR_SOURCE)
    assert val["labels"].tolist() == [label for _, label in val_samples], "validation labels do not match the extracted features"
    fc = models.resnet18(weights = models.ResNet18_Weights.IMAGENET1K_V1).fc.to(device)
    out_dir = checkpoints_dir / "resnet18_imagenet"
    save_target(out_dir, "ResNet18", {
        "model_name": "resnet18",
        "dataset": "imagenet",
        "mode": "pretrained",
        "clip_normalize": CLIP_NORMALIZE,
        "class_names": class_names,
        "fc": fc.state_dict(),
        "model": None,
        "test_acc": accuracy(fc, val["features"].to(device), val["labels"].to(device)),
    }, split)
    shutil.copy(checkpoints_dir / RESNET18_PROJECTOR_SOURCE / "projector.pt", out_dir / "projector.pt")

    # CLIP+linear ImageNet (Fig. A1): linear probe on the frozen CLIP image encoder, trained on the extracted embeddings
    train, val = load("train", "clip"), load("val", "clip")
    features, labels = train["features"].to(device), train["labels"].to(device)
    val_features, val_labels = val["features"].to(device), val["labels"].to(device)
    print(f"CLIP+linear: train images: {len(features)}  val images: {len(val_features)}  CLIP dim: {features.shape[1]}")

    fc = nn.Linear(features.shape[1], len(class_names)).to(device)
    optimizer = torch.optim.Adam(fc.parameters(), lr = LINEAR_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = EPOCHS)

    history = []
    for epoch in range(1, EPOCHS + 1):
        permutation = torch.randperm(len(features), device = device)
        total_loss, correct = 0.0, 0
        for start in range(0, len(features), BATCH_SIZE):
            idx = permutation[start:start + BATCH_SIZE]
            z = features[idx].float()
            logits = fc(F.normalize(z, dim = -1) if CLIP_NORMALIZE else z)
            loss = F.cross_entropy(logits, labels[idx])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
            correct += (logits.argmax(dim = 1) == labels[idx]).sum().item()
        scheduler.step()

        test_acc = accuracy(fc, val_features, val_labels)
        history.append(dict(epoch = epoch, train_loss = total_loss / len(features), train_acc = correct / len(features), test_acc = test_acc))
        print(f"epoch {epoch:3d}  train loss {history[-1]['train_loss']:.4f} acc {history[-1]['train_acc']:.4f}  test acc {test_acc:.4f}")

    save_target(checkpoints_dir / "clip_linear_imagenet", "CLIP+linear", {
        "model_name": "clip_linear",
        "dataset": "imagenet",
        "mode": "linear",
        "clip_normalize": CLIP_NORMALIZE,
        "class_names": class_names,
        "fc": fc.state_dict(),
        "model": None,
        "test_acc": history[-1]["test_acc"],
    }, split, history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagenet-root", required = True, help = "e.g. /shared/sets/datasets/ImageNet")
    parser.add_argument("--features-dir", default = str(FEATURES_DIR))
    parser.add_argument("--checkpoints-dir", default = str(CHECKPOINTS_DIR))

    main(parser.parse_args())
