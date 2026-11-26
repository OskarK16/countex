import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from countex.data import ImageListDataset, load_imagenet_samples
from countex.models import build_classifier, load_classifier
from countex.paths import CHECKPOINTS_DIR, FEATURES_DIR
from countex.utils import get_device


BATCH_SIZE = 128
NUM_WORKERS = 4
TARGET_MODELS = ("resnet18_awa2", "resnet50_awa2", "resnet18_cub", "resnet50_cub")


def main(args):
    device = get_device()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents = True, exist_ok = True)

    clip_model, _, clip_transforms = build_classifier("clip_linear", 1, clip_normalise = False)
    encoders = {"clip": clip_model.visual.to(device).eval()}

    for name in TARGET_MODELS:
        model, resnet_transforms, _ = load_classifier(Path(args.checkpoints_dir) / name / "classifier.pt")
        model.fc = nn.Identity()
        encoders[name] = model.to(device).eval()

    for split in args.splits:
        samples, wnids = load_imagenet_samples(args.imagenet_root, split)
        print(f"{split}: {len(samples)} images, {len(wnids)} classes")

        dataset = ImageListDataset(samples, wnids, transform = lambda image: (clip_transforms(image), resnet_transforms(image)))
        loader = DataLoader(dataset, batch_size = BATCH_SIZE, num_workers = NUM_WORKERS, pin_memory = device.type == "cuda")

        features = {name: [] for name in encoders}
        with torch.no_grad():
            for (clip_images, resnet_images), _ in tqdm(loader, desc = f"imagenet {split}"):
                clip_images = clip_images.to(device, non_blocking = True)
                resnet_images = resnet_images.to(device, non_blocking = True)
                for name, encoder in encoders.items():
                    inputs = clip_images if name == "clip" else resnet_images
                    features[name].append(encoder(inputs).half().cpu())

        labels = torch.tensor([label for _, label in samples])
        for name, chunks in features.items():
            torch.save({"features": torch.cat(chunks), "labels": labels, "wnids": wnids}, out_dir / f"imagenet_{split}_{name}.pt")
            print(f"  saved {out_dir / f'imagenet_{split}_{name}.pt'}  {tuple(torch.cat(chunks).shape)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagenet-root", required = True, help = "e.g. /shared/sets/datasets/ImageNet")
    parser.add_argument("--checkpoints-dir", default = str(CHECKPOINTS_DIR))
    parser.add_argument("--output-dir", default = str(FEATURES_DIR))
    parser.add_argument("--splits", nargs = "+", default = ["train", "val"], choices = ("train", "val"))

    main(parser.parse_args())
