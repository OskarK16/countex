import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from countex.data import ImageListDataset
from countex.explanation import LR, MAX_ITERATIONS, explain
from countex.models import load_target
from countex.paths import RESULTS_DIR
from countex.utils import get_device, set_seed


SEED = 2026
BATCH_SIZE = 64
NUM_WORKERS = 4

# cub's attributes are denoted as %
CUB_ATTRIBUTE_THRESHOLD = 50


def auroc(positive, negative):
    """
    Area under the ROC curve from ranks.

    :param positive: scores of the concepts with ground truth 1, numpy array
    :param negative: scores of the concepts with ground truth -1, numpy array
    :return: probability that a positive concept is ranked above a negative one
    """

    _, inverse, counts = np.unique(np.concatenate([positive, negative]), return_inverse = True, return_counts = True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return (ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative))


def main(args):
    set_seed(SEED)
    device = get_device()
    checkpoint_dir = Path(args.checkpoint_dir)

    embed, f_top, classify, eval_transforms, checkpoint = load_target(checkpoint_dir, device)
    num_classes = len(checkpoint["class_names"])

    concepts = torch.load(args.concepts, weights_only = False)
    directions = concepts["directions"].to(device)

    if checkpoint["dataset"] == "awa2":
        attributes = np.loadtxt(Path(args.data_root) / "predicate-matrix-binary.txt")
    else:
        attributes = np.loadtxt(Path(args.data_root) / "attributes" / "class_attribute_labels_continuous.txt")
        attributes = attributes >= CUB_ATTRIBUTE_THRESHOLD

    attributes = torch.tensor(attributes, dtype = torch.float32)
    assert attributes.shape == (num_classes, len(directions)), \
        f"attributes {tuple(attributes.shape)} do not match {num_classes} classes x {len(directions)} concepts"

    with open(checkpoint_dir / "split.json") as f:
        test_samples = [(Path(p), y) for p, y in json.load(f)["test"]]

    loader = DataLoader(ImageListDataset(test_samples, checkpoint["class_names"], eval_transforms), batch_size = BATCH_SIZE, num_workers = NUM_WORKERS)
    embeddings, predictions = [], []
    with torch.no_grad():
        for images, _ in tqdm(loader, desc = "embedding test images"):
            images = images.to(device)
            embeddings.append(embed(images))
            predictions.append(classify(images).argmax(dim = 1)) # y_o: prediction of the original classifier
    embeddings, predictions = torch.cat(embeddings), torch.cat(predictions).tolist()

    rng = random.Random(SEED)
    aurocs, num_reached, num_skipped, num_round_trip = [], 0, 0, 0
    all_positive, all_negative = [], []

    for z, prediction in tqdm(zip(embeddings, predictions), total = len(predictions), desc = "explaining"):
        z = z[None]
        with torch.no_grad():
            num_round_trip += f_top(z).argmax(dim = 1).item() == prediction   # same class after g_proj -> g_inv?
        target = rng.choice([c for c in range(num_classes) if c != prediction])
        w, _, reached = explain(z, f_top, directions, target, lr = args.lr)
        num_reached += reached

        ground_truth = attributes[target] - attributes[prediction]
        positive = w.cpu()[ground_truth == 1].numpy()
        negative = w.cpu()[ground_truth == -1].numpy()
        if len(positive) == 0 or len(negative) == 0:
            num_skipped += 1
            continue

        aurocs.append(auroc(positive, negative))
        all_positive.append(positive)
        all_negative.append(negative)

    mean_auroc = float(np.mean(aurocs))
    pooled_auroc = auroc(np.concatenate(all_positive), np.concatenate(all_negative))
    line = (f"{checkpoint_dir.name} / {Path(args.concepts).stem}: AUROC {mean_auroc:.4f}  pooled AUROC {pooled_auroc:.4f}  "
            f"({len(aurocs)} explanations, {num_skipped} skipped, "
            f"target reached in {100 * num_reached / len(embeddings):.1f}%, "
            f"round-trip prediction kept in {100 * num_round_trip / len(embeddings):.1f}%, lr={args.lr}, max_iterations={MAX_ITERATIONS})")
    print(line)

    results_file = RESULTS_DIR / "auroc.txt"
    results_file.parent.mkdir(parents = True, exist_ok = True)
    with open(results_file, "a") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required = True, help = "e.g. results/checkpoints/clip_linear_awa2")
    parser.add_argument("--concepts", required = True, help = "e.g. results/concepts/awa2.pt")
    parser.add_argument("--data-root", required = True, help = "AwA2/ or CUB_200_2011/ (class attributes)")
    parser.add_argument("--lr", type = float, default = LR, help = "SGD learning rate of the explanation (the paper reports 1e-10)")

    main(parser.parse_args())
