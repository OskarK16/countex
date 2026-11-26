import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

from pathlib import Path
from torchvision import transforms

matplotlib.use("Agg")


DATASET_TITLES = {"awa2": "AwA2", "cub": "CUB", "imagenet": "ImageNet"}
MODEL_TITLES = {"clip_linear": "CLIP+linear", "resnet18": "ResNet18", "resnet50": "ResNet50"}

DISPLAY = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224)])


def class_title(name, dataset):
    """
    Readable class name, e.g. "german+shepherd" -> "German shepherd", "037.Acadian_Flycatcher" -> "Acadian Flycatcher".

    :param name: raw class name from the dataset
    :param dataset: "awa2", "cub" or "imagenet"
    :return: cleaned class name
    """

    if dataset == "cub":
        return name.split(".", 1)[-1].replace("_", " ")

    name = name.replace("+", " ")
    return name[0].upper() + name[1:]


def load_concepts(paths, device):
    """
    Load one concept library, or the union of several (e.g. C_AwA2 and C_BRODEN).
    In a union, a concept with the same source and target prompt as an earlier one is the same direction and is kept once;
    concepts that share only the name get the library appended, e.g. "tree (awa2)" and "tree (broden)".

    :param paths: list of concept files saved by 02_build_concepts.py
    :param device: torch device
    :return: (directions V_CLIP of shape (N, d), list of concept names, library name such as "awa2+broden")
    """

    directions, names, libraries, seen = [], [], [], set()
    for path in paths:
        concepts = torch.load(path, weights_only = False)
        for i, name in enumerate(concepts["concepts"]):
            prompts = (concepts["source_prompts"][i], concepts["target_prompts"][i])
            if prompts in seen:
                continue
            seen.add(prompts)
            directions.append(concepts["directions"][i])
            names.append(name)
            libraries.append(Path(path).stem)

    if len(paths) > 1:
        shared = {name for name, library in zip(names, libraries)
                  if any(n == name and l != library for n, l in zip(names, libraries))}
        names = [f"{name} ({library})" if name in shared else name for name, library in zip(names, libraries)]

    return torch.stack(directions).to(device), names, "+".join(Path(path).stem for path in paths)


def plot_example(image, target_images, left_name, right_name, concept_names, scores, k, row_title, mode, path):
    """
    Draw one counterfactual explanation in the layout of Fig. 5/6.

    :param image: input image (PIL)
    :param target_images: list of PIL training images of the target class
    :param left_name: original prediction
    :param right_name: target class
    :param concept_names: list of concept names, aligned with scores
    :param scores: concept importance scores w, numpy array
    :param k: number of positive and of negative concepts shown
    :param row_title: dataset and model, written to the left of the input image
    :param mode: "correct" or "misclassified"
    :param path: output file
    :return: void
    """

    k = min(k, len(scores) // 2)
    order = np.argsort(scores)
    top, bottom = order[::-1][:k], order[:k][::-1]
    shown = np.concatenate([top, bottom])
    values = scores[shown] / np.abs(scores).max()
    colours = list(plt.cm.Reds(np.linspace(0.85, 0.35, k))) + list(plt.cm.Blues(np.linspace(0.35, 0.85, k)))

    left_header, right_header = ("Original input", "Target class") if mode == "correct" else ("Misclassified as", "Correct answer")

    fig = plt.figure(figsize = (10.5, 2.6 + 0.12 * k))
    grid = fig.add_gridspec(1, 5, width_ratios = [1, 0.18, 1, 0.85, 1.1], wspace = 0.05)   # column 3: room for concept names

    ax = fig.add_subplot(grid[0])
    ax.imshow(image)
    ax.set_title(f"{left_header}\n“{left_name}”", fontsize = 10)
    ax.axis("off")
    ax.text(-0.08, 0.5, row_title, transform = ax.transAxes, rotation = 90, ha = "right", va = "center", fontsize = 10, fontweight = "bold")

    ax = fig.add_subplot(grid[1])
    ax.text(0.5, 0.5, "→", ha = "center", va = "center", fontsize = 18)
    ax.axis("off")

    cells = grid[2].subgridspec(2, 2, wspace = 0.03, hspace = 0.03)
    for i in range(4):
        ax = fig.add_subplot(cells[i // 2, i % 2])
        if i < len(target_images):
            ax.imshow(target_images[i])
        ax.axis("off")
        if i == 0:
            ax.text(1.02, 1.08, f"{right_header}\n“{right_name}”", transform = ax.transAxes, ha = "center", va = "bottom", fontsize = 10)

    ax = fig.add_subplot(grid[4])
    positions = np.arange(len(shown))[::-1]
    ax.barh(positions, values, color = colours, height = 0.75)
    ax.set_yticks(positions)
    ax.set_yticklabels([concept_names[i] for i in shown], fontsize = 8)
    ax.set_xlim(-1, 1)
    ax.set_xticks([-1, 0, 1])
    ax.tick_params(axis = "x", labelsize = 8)
    ax.axvline(0, color = "grey", linewidth = 0.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis = "y", length = 0)
    ax.set_title("Counterfactual", fontsize = 10)

    fig.savefig(path, dpi = 150, bbox_inches = "tight")
    plt.close(fig)
