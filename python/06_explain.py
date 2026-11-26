import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image

from countex.explanation import ALPHA, BETA, LR, MAX_ITERATIONS, explain
from countex.models import load_target
from countex.paths import EXPLANATIONS_DIR
from countex.utils import get_device, set_seed


NUM_IMAGES = 5
SEED = 2026
TOP_K = 3


def main(args):
    set_seed(SEED)
    device = get_device()
    checkpoint_dir = Path(args.checkpoint_dir)

    embed, f_top, classify, eval_transforms, checkpoint = load_target(checkpoint_dir, device)
    class_names = checkpoint["class_names"]

    concepts = torch.load(args.concepts, weights_only = False)
    directions = concepts["directions"].to(device)
    concept_names = concepts["concepts"]

    lines = [f"classifier: {checkpoint_dir}  concepts: {args.concepts} ({len(concept_names)})  "
             f"lr={LR}  max_iterations={MAX_ITERATIONS}  alpha={ALPHA}  beta={BETA}", ""]

    with open(checkpoint_dir / "split.json") as f:
        test_samples = json.load(f)["test"]
    rng = random.Random(SEED)

    for path, label in rng.sample(test_samples, NUM_IMAGES):
        image = eval_transforms(Image.open(path).convert("RGB"))[None].to(device)
        with torch.no_grad():
            z = embed(image)
            prediction = classify(image).argmax(dim = 1).item()
            round_trip = f_top(z).argmax(dim = 1).item()

        # Target: a random class different from the current prediction.
        target = rng.choice([c for c in range(len(class_names)) if c != prediction])
        w, iterations, reached = explain(z, f_top, directions, target)

        perturbation = w @ directions
        with torch.no_grad():
            logits_before = f_top(z)[0]
            logits_after = f_top(z + perturbation)[0]
        margin_before = (logits_before[prediction] - logits_before[target]).item()
        margin_after = (logits_after[prediction] - logits_after[target]).item()

        order = w.argsort(descending = True).tolist()
        lines.append(f"{Path(path).name}  true: {class_names[label]}  predicted: {class_names[prediction]}  "
                     f"target: {class_names[target]}  (round-trip prediction: {class_names[round_trip]})")
        lines.append(f"  reached target: {reached}  after {iterations} steps  |w|_max = {w.abs().max().item():.4f}")
        lines.append(f"  ||z|| = {z.norm().item():.3f}  ||w V|| = {perturbation.norm().item():.4f}  "
                     f"margin (predicted - target): {margin_before:.3f} -> {margin_after:.3f}")
        for i in order[:TOP_K]:
            lines.append(f"  + {w[i].item():+.4f}  {concept_names[i]}")
        for i in order[-TOP_K:]:
            lines.append(f"  - {w[i].item():+.4f}  {concept_names[i]}")
        lines.append("")

    text = "\n".join(lines)
    print(text)

    results_file = EXPLANATIONS_DIR / f"explanations_{checkpoint_dir.name}_{Path(args.concepts).stem}.txt"
    results_file.parent.mkdir(parents = True, exist_ok = True)
    with open(results_file, "w") as f:
        f.write(text)
    print(f"saved to {results_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required = True, help = "e.g. results/checkpoints/clip_linear_awa2")
    parser.add_argument("--concepts", required = True, help = "e.g. results/concepts/awa2.pt")

    main(parser.parse_args())
