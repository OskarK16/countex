import argparse
import json
import random
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import open_clip
import torch

from PIL import Image
from tqdm import tqdm
from pathlib import Path

from countex.concepts import CLIP_NAME, CLIP_PRETRAINED, SOURCE_PROMPT, TARGET_TEMPLATES, concept_directions, load_broden
from countex.explanation import explain
from countex.models import load_target
from countex.paths import PROMPT_ROBUSTNESS_DIR, RESULTS_DIR
from countex.utils import get_device, set_seed

matplotlib.use("Agg")

SEED = 2026
NUM_IMAGES = 500

CONFIGURATIONS = {
    "table1": {k: TARGET_TEMPLATES[k] for k in ("color", "texture", "scene", "material", "part", "object")},
    "config1": {
        "color": "A photo of {} object",
        "texture": "A photo of {} object",
        "scene": "A photo of object in {}",
        "material": "A photo of object made with {}",
        "part": "A photo of object containing {}",
        "object": "A photo of {}",
    },
    "config2": {
        "color": "A photo of {} color object",
        "texture": "A photo of {} object",
        "scene": "A photo of object with {} background",
        "material": "A photo of object made of {}",
        "part": "A photo of object having {}",
        "object": "A photo of {}",
    },
}


def spearman(a, b):
    """
    Spearman's rank correlation of two score vectors.

    :param a: tensor of shape (n,)
    :param b: tensor of shape (n,)
    :return: correlation, or None if one of the vectors is constant
    """

    rank_a = a.argsort().argsort().float()
    rank_b = b.argsort().argsort().float()

    if a.std() == 0 or b.std() == 0:
        return None
    return torch.corrcoef(torch.stack([rank_a, rank_b]))[0, 1].item()


def plot_distribution(correlations, title, path):
    """
    Distribution of the rank correlation between explanations generated with different prompt templates.

    :param correlations: dict (configuration a, configuration b) -> list of Spearman correlations, one per explanation
    :param title: figure title
    :param path: output file
    :return: void
    """
    fig, ax = plt.subplots(figsize = (4.5, 3))
    bins = np.linspace(-1, 1, 81)
    for (a, b), values in correlations.items():
        ax.hist(values, bins = bins, density = True, alpha = 0.5, label = f"{a} vs {b}")
    ax.axvline(1, color = "black", linestyle = "--", linewidth = 1)
    ax.text(0.99, 0.97, "Ideal case", transform = ax.get_xaxis_transform(), ha = "right", va = "top", fontsize = 8)
    ax.set_xlim(-1, 1.02)
    ax.set_xlabel("Rank correlation")
    ax.set_ylabel("Density")
    ax.set_title(title, fontsize = 10)
    ax.legend(fontsize = 7, loc = "upper left")
    fig.savefig(path, dpi = 150, bbox_inches = "tight")
    plt.close(fig)


def main(args):
    set_seed(SEED)
    device = get_device()
    checkpoint_dir = Path(args.checkpoint_dir)

    # One concept direction bank per template configuration
    concepts = load_broden(Path(args.broden_root) / "label.csv")
    clip_model = open_clip.create_model(CLIP_NAME, pretrained = CLIP_PRETRAINED).to(device).eval()
    tokenizer = open_clip.get_tokenizer(CLIP_NAME)
    banks = {}
    for name, templates in CONFIGURATIONS.items():
        prompts = [templates[category].format(concept) for concept, category in concepts]
        banks[name] = concept_directions(clip_model, tokenizer, [SOURCE_PROMPT], prompts, device)
    del clip_model

    embed, f_top, classify, eval_transforms, checkpoint = load_target(checkpoint_dir, device)
    num_classes = len(checkpoint["class_names"])

    with open(checkpoint_dir / "split.json") as f:
        test_samples = json.load(f)["test"]
    rng = random.Random(SEED)

    pairs = [("table1", "config1"), ("table1", "config2"), ("config1", "config2")]
    correlations = {pair: [] for pair in pairs}

    for path, _ in tqdm(rng.sample(test_samples, NUM_IMAGES), desc = "explaining"):
        image = eval_transforms(Image.open(path).convert("RGB"))[None].to(device)
        with torch.no_grad():
            z = embed(image)
            prediction = classify(image).argmax(dim = 1).item()
        # Same image and same target class for every configuration: only the prompts differ
        target = rng.choice([c for c in range(num_classes) if c != prediction])
        scores = {name: explain(z, f_top, directions, target)[0].cpu() for name, directions in banks.items()}

        for a, b in pairs:
            correlation = spearman(scores[a], scores[b])
            if correlation is not None:
                correlations[(a, b)].append(correlation)

    lines = []
    for (a, b), values in correlations.items():
        values = np.array(values)
        lines.append(f"{checkpoint_dir.name} / broden: Spearman {a} vs {b}: mean {values.mean():.4f}  median {np.median(values):.4f}  "
                     f"std {values.std():.4f}  ({len(values)} explanations)")
    text = "\n".join(lines)
    print(text)

    PROMPT_ROBUSTNESS_DIR.mkdir(parents = True, exist_ok = True)
    with open(RESULTS_DIR / "prompt_robustness.txt", "a") as f:
        f.write(text + "\n")

    torch.save({f"{a}_vs_{b}": values for (a, b), values in correlations.items()},
               PROMPT_ROBUSTNESS_DIR / f"prompt_robustness_{checkpoint_dir.name}.pt")
    plot_distribution(correlations, checkpoint_dir.name, PROMPT_ROBUSTNESS_DIR / f"prompt_robustness_{checkpoint_dir.name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required = True, help = "e.g. results/checkpoints/clip_linear_awa2")
    parser.add_argument("--broden-root", required = True, help = "broden1_224/ with label.csv")

    main(parser.parse_args())
