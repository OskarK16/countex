import argparse
from pathlib import Path

import open_clip
import pandas as pd
import torch

from countex.concepts import (CLIP_NAME, CLIP_PRETRAINED, CUB_SOURCE_PROMPT, CUB_TARGET_TEMPLATE, NORMALISE_TEXT_EMBEDDINGS, SOURCE_PROMPT, TARGET_TEMPLATES, concept_directions, load_awa2, load_broden, load_cub)
from countex.paths import CONCEPTS_DIR
from countex.utils import get_device


def main(args):
    device = get_device()

    if args.library == "cub":
        cub = load_cub(args.data_root)
        names = [f"{attribute_type}: {value}" for attribute_type, value in cub]
        categories = [attribute_type for attribute_type, _ in cub]

        source_prompts = [CUB_SOURCE_PROMPT] * len(cub)
        target_prompts = [CUB_TARGET_TEMPLATE.format(value, attribute_type) for attribute_type, value in cub]
    else:
        concepts = load_broden(Path(args.broden_root) / "label.csv") if args.library == "broden" else load_awa2(args.data_root)
        names = [name for name, _ in concepts]
        categories = [category for _, category in concepts]

        source_prompts = [SOURCE_PROMPT] * len(concepts)
        target_prompts = [TARGET_TEMPLATES[category].format(name) for name, category in concepts]

    # v_c = CLIP_text(t_trg) - CLIP_text(t_src), normalised to a unit vector
    model = open_clip.create_model(CLIP_NAME, pretrained = CLIP_PRETRAINED).to(device).eval()
    tokenizer = open_clip.get_tokenizer(CLIP_NAME)
    directions = concept_directions(model, tokenizer, source_prompts, target_prompts, device).cpu()   # V_CLIP: N x 512

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents = True, exist_ok = True)
    torch.save({
        "library": args.library,
        "clip": f"{CLIP_NAME}/{CLIP_PRETRAINED}",
        "normalise_text_embeddings": NORMALISE_TEXT_EMBEDDINGS,
        "concepts": names,
        "categories": categories,
        "source_prompts": source_prompts,
        "target_prompts": target_prompts,
        "directions": directions,
    }, out_dir / f"{args.library}.pt")

    with open(out_dir / f"{args.library}_prompts.txt", "w") as f:
        for name, category, target_prompt in zip(names, categories, target_prompts):
            f.write(f"{name}\t{category}\t{target_prompt}\n")

    print(f"{args.library}: {len(names)} concepts, V_CLIP {tuple(directions.shape)} -> {out_dir / f'{args.library}.pt'}")

    print(" === === === === === ===\n")
    print("Categories: ", pd.Series(categories).value_counts().to_dict())
    print(" === === === === === ===\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required = True, choices = ("awa2", "cub", "broden"))
    parser.add_argument("--data-root", default = None, help = "AwA2/ or CUB_200_2011/ (libraries awa2, cub)")
    parser.add_argument("--broden-root", default = None, help = "broden1_224/ with label.csv (library broden)")
    parser.add_argument("--output-dir", default = str(CONCEPTS_DIR))

    main(parser.parse_args())
