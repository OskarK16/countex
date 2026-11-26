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
from countex.paths import EXAMPLES_DIR
from countex.utils import get_device, set_seed


SEED = 2026
NUM_IMAGES = 25
TOP_K = 5
NUM_TARGET_EXAMPLES = 4

MODES = ("correct", "misclassified")


def main(args):
    set_seed(SEED)
    device = get_device()
    checkpoint_dir = Path(args.checkpoint_dir)

    embed, f_top, classify, eval_transforms, checkpoint = load_target(checkpoint_dir, device)
    dataset = checkpoint["dataset"]
    class_names = checkpoint["class_names"]
    titles = [class_title(name, dataset) for name in class_names]
    row_title = f"{DATASET_TITLES[dataset]}\n{MODEL_TITLES[checkpoint['model_name']]}"

    directions, concept_names, library = load_concepts(args.concepts, device)

    with open(checkpoint_dir / "split.json") as f:
        split = json.load(f)

    train_by_class = {}
    for path, label in split["train"]:
        train_by_class.setdefault(label, []).append(path)

    rng = random.Random(SEED)
    test_samples = list(split["test"])
    rng.shuffle(test_samples)

    for mode in MODES:
        out_dir = EXAMPLES_DIR / f"{checkpoint_dir.name}_{library}" / mode
        out_dir.mkdir(parents = True, exist_ok = True)
        lines = [f"classifier: {checkpoint_dir}  concepts: {library} ({len(concept_names)})  mode: {mode}", ""]
        found = 0

        for path, label in test_samples:
            if found == NUM_IMAGES:
                break
            image = Image.open(path).convert("RGB")
            x = eval_transforms(image)[None].to(device)
            with torch.no_grad():
                z = embed(x)
                prediction = classify(x).argmax(dim = 1).item()

            if mode == "correct":
                if prediction != label:
                    continue
                target = rng.choice([c for c in range(len(class_names)) if c != prediction])
            else:
                if prediction == label:
                    continue
                target = label

            w, steps, reached = explain(z, f_top, directions, target)
            scores = w.cpu().numpy()
            if not np.abs(scores).max() > 0:
                continue
            found += 1

            target_images = [DISPLAY(Image.open(p).convert("RGB"))
                             for p in rng.sample(train_by_class[target], min(NUM_TARGET_EXAMPLES, len(train_by_class[target])))]
            stem = f"{found:02d}_{Path(path).stem}"
            plot_example(DISPLAY(image), target_images, titles[prediction], titles[target], concept_names, scores,
                         TOP_K, row_title, mode, out_dir / f"{stem}_top{TOP_K}.png")

            order = np.argsort(scores)
            lines.append(f"{stem}  true: {titles[label]}  predicted: {titles[prediction]}  target: {titles[target]}  "
                         f"(reached target: {reached}, {steps} steps)")
            lines += [f"  + {scores[i]:+.4f}  {concept_names[i]}" for i in order[::-1][:TOP_K]]
            lines += [f"  - {scores[i]:+.4f}  {concept_names[i]}" for i in order[:TOP_K][::-1]]
            lines.append("")

        with open(out_dir / "explanations.txt", "w") as f:
            f.write("\n".join(lines))
        print(f"{checkpoint_dir.name} / {library} / {mode}: {found} examples -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required = True, help = "e.g. results/checkpoints/resnet18_awa2")
    parser.add_argument("--concepts", required = True, nargs = "+", help = "e.g. results/concepts/broden.pt; several files = union of the libraries")

    main(parser.parse_args())
