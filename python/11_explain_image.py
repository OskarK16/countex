import argparse
import json
import random

import numpy as np
import torch

from pathlib import Path
from PIL import Image

from countex.explanation import explain
from countex.figures import DATASET_TITLES, DISPLAY, MODEL_TITLES, class_title, load_concepts, plot_example
from countex.models import load_target
from countex.paths import IMAGE_EXAMPLES_DIR
from countex.utils import get_device, set_seed


SEED = 2026
TOP_K = 5
NUM_TARGET_EXAMPLES = 4


def main(args):
    set_seed(SEED)
    device = get_device()
    checkpoint_dir = Path(args.checkpoint_dir)
    image_path = Path(args.image)

    embed, f_top, classify, eval_transforms, checkpoint = load_target(checkpoint_dir, device)
    dataset = checkpoint["dataset"]
    class_names = checkpoint["class_names"]
    titles = [class_title(name, dataset) for name in class_names]
    row_title = f"{DATASET_TITLES[dataset]}\n{MODEL_TITLES[checkpoint['model_name']]}"

    directions, concept_names, library = load_concepts(args.concepts, device)

    # Target class by its readable name, e.g. "bobcat", "killer whale", "Red winged Blackbird"
    wanted = args.target.replace("_", " ").replace("+", " ").lower()
    matches = [i for i, title in enumerate(titles) if title.lower() == wanted]
    assert len(matches) == 1, f"target class '{args.target}' matches {len(matches)} classes of {checkpoint_dir.name}"
    target = matches[0]

    with open(checkpoint_dir / "split.json") as f:
        split = json.load(f)
    train_by_class = {}
    for path, label in split["train"]:
        train_by_class.setdefault(label, []).append(path)

    # Was the image used to train the classifier?
    membership = "unknown"
    for name in ("train", "test"):
        if any(Path(path).name == image_path.name for path, _ in split[name]):
            membership = name

    image = Image.open(image_path).convert("RGB")
    x = eval_transforms(image)[None].to(device)
    with torch.no_grad():
        z = embed(x)
        prediction = classify(x).argmax(dim = 1).item()

    if prediction == target:
        print(f"{image_path.name}: already predicted as {titles[target]}, nothing to explain")
        return

    w, steps, reached = explain(z, f_top, directions, target)
    scores = w.cpu().numpy()

    rng = random.Random(SEED)
    target_images = [DISPLAY(Image.open(p).convert("RGB"))
                     for p in rng.sample(train_by_class[target], min(NUM_TARGET_EXAMPLES, len(train_by_class[target])))]

    out_dir = IMAGE_EXAMPLES_DIR / f"{checkpoint_dir.name}_{library}"
    out_dir.mkdir(parents = True, exist_ok = True)
    stem = f"{image_path.stem}_to_{titles[target].replace(' ', '_')}"
    plot_example(DISPLAY(image), target_images, titles[prediction], titles[target], concept_names, scores,
                 TOP_K, row_title, "correct", out_dir / f"{stem}_top{TOP_K}.png")

    order = np.argsort(scores)
    lines = [f"classifier: {checkpoint_dir}  concepts: {library} ({len(concept_names)})",
             f"image: {image_path}  (classifier split: {membership})",
             f"predicted: {titles[prediction]}  target: {titles[target]}  (reached target: {reached}, {steps} steps)"]
    lines += [f"  + {scores[i]:+.4f}  {concept_names[i]}" for i in order[::-1][:TOP_K]]
    lines += [f"  - {scores[i]:+.4f}  {concept_names[i]}" for i in order[:TOP_K][::-1]]
    text = "\n".join(lines)
    print(text)

    with open(out_dir / f"{stem}.txt", "w") as f:
        f.write(text + "\n")
    print(f"saved to {out_dir / f'{stem}_top{TOP_K}.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required = True, help = "e.g. results/checkpoints/resnet18_awa2")
    parser.add_argument("--concepts", required = True, nargs = "+", help = "e.g. results/concepts/broden.pt; several files = union of the libraries")
    parser.add_argument("--image", required = True, help = "path to the image to explain")
    parser.add_argument("--target", required = True, help = "target class name, e.g. bobcat or 'Horned Grebe'")

    main(parser.parse_args())
