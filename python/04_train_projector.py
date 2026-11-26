import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from countex.models import build_projector
from countex.paths import CHECKPOINTS_DIR, FEATURES_DIR, RESULTS_DIR
from countex.utils import get_device, set_seed


SEED = 2026
BATCH_SIZE = 256
LR = 1e-3
EPOCHS = 50
JOINT_EPOCHS = 5
BASELINE_IMAGES_PER_CLASS = 10


def distance(a, b):
    """
    ||a - b||_2 per image, averaged over the batch.

    :param a: embeddings, shape (n, d)
    :param b: embeddings, shape (n, d)
    :return: scalar loss
    """

    return (a - b).norm(dim = 1).mean()


def nmse(z, z_hat):
    return ((z - z_hat).pow(2).sum(dim = 1) / z.pow(2).sum(dim = 1)).mean().item()


def intra_class_nmse(z, labels, generator):
    values = []
    for label in labels.unique():
        idx = (labels == label).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator = generator)[:BASELINE_IMAGES_PER_CLASS]]
        if len(idx) < 2:
            continue
        first, second = torch.meshgrid(idx, idx, indexing = "ij")
        mask = first != second
        values.append(nmse(z[first[mask]], z[second[mask]]))

    return sum(values) / len(values)


def main(args):
    set_seed(SEED)
    device = get_device()
    features_dir = Path(args.features_dir)

    def load(split, name):
        return torch.load(features_dir / f"imagenet_{split}_{name}.pt", weights_only = False)

    train_bottom, train_clip = load("train", args.target_model), load("train", "clip")
    bottom, clip, labels = train_bottom["features"], train_clip["features"], train_bottom["labels"]

    # Stats for Table in the paper (10, 50 MLP)
    if args.images_per_class is not None:
        generator = torch.Generator().manual_seed(SEED)
        keep = []
        for label in labels.unique():
            idx = (labels == label).nonzero().flatten()
            keep.append(idx[torch.randperm(len(idx), generator = generator)[:args.images_per_class]])
        keep = torch.cat(keep)
        bottom, clip = bottom[keep], clip[keep]

    bottom, clip = bottom.to(device), clip.to(device)
    print(f"target: {args.target_model}  train images: {len(bottom)}  f_bottom dim: {bottom.shape[1]}  CLIP dim: {clip.shape[1]}")

    g_proj = build_projector(bottom.shape[1], clip.shape[1]).to(device)
    g_inv = build_projector(clip.shape[1], bottom.shape[1]).to(device)
    optimizer = torch.optim.Adam(list(g_proj.parameters()) + list(g_inv.parameters()), lr = LR)

    for epoch in range(1, EPOCHS + JOINT_EPOCHS + 1):
        joint = epoch > EPOCHS
        permutation = torch.randperm(len(bottom), device = device)
        total = 0.0
        for start in tqdm(range(0, len(bottom), BATCH_SIZE), desc = f"epoch {epoch}", leave = False):
            idx = permutation[start:start + BATCH_SIZE]
            b, c = bottom[idx].float(), clip[idx].float()

            projected = g_proj(b)
            loss = distance(projected, c) + distance(g_inv(c), b)
            if joint:
                loss = loss + distance(g_inv(projected), b)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)

        print(f"epoch {epoch:3d}  {'joint' if joint else 'separate'}  loss {total / len(bottom):.4f}")

    # Save before evaluation, so a failure there does not lose the trained projectors
    suffix = "" if args.images_per_class is None else f"_{args.images_per_class}"
    out_file = Path(args.checkpoints_dir) / args.target_model / f"projector{suffix}.pt"
    torch.save({
        "target_model": args.target_model,
        "images_per_class": args.images_per_class,
        "bottom_dim": bottom.shape[1],
        "clip_dim": clip.shape[1],
        "g_proj": g_proj.state_dict(),
        "g_inv": g_inv.state_dict(),
    }, out_file)
    print(f"saved to {out_file}")

    val_bottom, val_clip = load("val", args.target_model), load("val", "clip")
    v_bottom, v_clip, v_labels = val_bottom["features"].float().to(device), val_clip["features"].float().to(device), val_bottom["labels"]
    with torch.no_grad():
        projector_nmse = nmse(v_clip, g_proj(v_bottom))
        inverse_nmse = nmse(v_bottom, g_inv(v_clip))
    generator = torch.Generator().manual_seed(SEED)
    projector_baseline = intra_class_nmse(v_clip.cpu(), v_labels, generator)
    inverse_baseline = intra_class_nmse(v_bottom.cpu(), v_labels, generator)

    size = "full" if args.images_per_class is None else f"{args.images_per_class} per class"
    line = (f"{args.target_model} ({size}): projector NMSE {projector_nmse:.4f} (intra-class {projector_baseline:.4f})  "
            f"inverse NMSE {inverse_nmse:.4f} (intra-class {inverse_baseline:.4f})")
    print(line)

    results_file = RESULTS_DIR / "nmse.txt"
    results_file.parent.mkdir(parents = True, exist_ok = True)
    with open(results_file, "a") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-model", required = True, choices = ("resnet18_awa2", "resnet50_awa2", "resnet18_cub", "resnet50_cub"))
    parser.add_argument("--images-per-class", type = int, default = None, help = "Table 3 variants (10, 50); default: all images")
    parser.add_argument("--features-dir", default = str(FEATURES_DIR))
    parser.add_argument("--checkpoints-dir", default = str(CHECKPOINTS_DIR))

    main(parser.parse_args())
