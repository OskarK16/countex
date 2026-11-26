import re
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F


CLIP_NAME = "ViT-B-32-quickgelu" # must match ClipLinear in countex/models.py
CLIP_PRETRAINED = "openai"

# Paper: only the difference vector is normalised. True := also normalise both text embeddings first.
NORMALISE_TEXT_EMBEDDINGS = False

SOURCE_PROMPT = "A photo of object"
TARGET_TEMPLATES = {
    "color": "A photo of {} object",
    "texture": "A photo of {} object",
    "scene": "A photo of object on {}",
    "material": "A photo of object made of {}",
    "part": "A photo of object containing {}",
    "object": "A photo of object along with {}",
    "size": "A photo of {} object",
    "food": "A photo of object eating {}",
    "abstract": "A photo of {} object",
}

CUB_SOURCE_PROMPT = "A photo of a bird"
CUB_TARGET_TEMPLATE = "A photo of a bird with {} {}"

AWA2_CATEGORIES = {
    "color": ("black", "white", "blue", "brown", "gray", "orange", "red", "yellow"),
    "texture": ("patches", "spots", "stripes", "furry", "hairless", "toughskin"),
    "size": ("big", "small"),
    "part": ("flippers", "hands", "hooves", "pads", "paws", "longleg", "longneck", "tail", "chewteeth", "meatteeth",
             "buckteeth", "strainteeth", "horns", "claws", "tusks"),
    "food": ("fish", "meat", "plankton", "vegetation", "insects"),
    "scene": ("desert", "bush", "plains", "forest", "fields", "jungle", "mountains", "ocean", "ground", "water", "tree", "cave"),
}


def clean_name(name):
    """
    Turn a raw concept name into plain text

    :param name: raw name, e.g. "mountain_snowy-s" or "curved_(up_or_down)"
    :return: cleaned name, e.g. "mountain snowy" or "curved (up or down)"
    """

    name = re.sub(r"-[a-z]$", "", name)
    return name.replace("_", " ").strip()


def load_broden(label_csv):
    """
    Read C_BRODEN from broden1_224/label.csv.

    :param label_csv: path to label.csv (columns: number, name, category, frequency, coverage, syns)
    :return: list of (concept, category); the category is the one with the largest count, e.g. "object(2391);part(64)" -> "object"
    """

    table = pd.read_csv(label_csv)
    concepts = []
    for name, category in zip(table["name"], table["category"]):
        if name == "-":
            continue
        counts = {c.split("(")[0]: int(c.split("(")[1].rstrip(")")) for c in category.split(";")}
        category = max(counts, key = counts.get)
        name = clean_name(name)
        if category == "scene":
            name = name.replace("-", " ")
        concepts.append((name, category))

    return concepts


def load_awa2(root):
    """
    Read C_AwA2 from predicates.txt and assign every attribute a category (AWA2_CATEGORIES).

    :param root: AwA2 root directory
    :return: list of (concept, category)
    """

    category_of = {name: category for category, names in AWA2_CATEGORIES.items() for name in names}
    with open(Path(root) / "predicates.txt") as f:
        names = [clean_name(line.split()[1]) for line in f if line.strip()]

    concepts = [(name, category_of.get(name, "abstract")) for name in names]
    return concepts


def load_cub(root):
    """
    Read C_CUB from attributes/attributes.txt, e.g. "has_bill_shape::curved_(up_or_down)".

    :param root: CUB_200_2011 root directory
    :return: list of (attribute type, attribute value), e.g. ("bill shape", "curved (up or down)")
    """

    concepts = []
    with open(Path(root) / "attributes" / "attributes.txt") as f:
        for line in f:
            if not line.strip():
                continue
            attribute_type, value = line.split()[1].split("::")
            concepts.append((clean_name(attribute_type.removeprefix("has_")), clean_name(value)))

    return concepts


def concept_directions(clip_model, tokenizer, source_prompts, target_prompts, device):
    """
    v_c = CLIP_text(t_trg) - CLIP_text(t_src), normalised to a unit vector.

    :param clip_model: open_clip model on device, in eval mode
    :param tokenizer: open_clip tokenizer of that model
    :param source_prompts: list with one source prompt per concept, or with a single prompt shared by all concepts
    :param target_prompts: list with one target prompt per concept
    :param device: torch device
    :return: concept direction bank V_CLIP, shape (N, d), on device
    """

    with torch.no_grad():
        source = clip_model.encode_text(tokenizer(source_prompts).to(device), normalize = NORMALISE_TEXT_EMBEDDINGS)
        target = clip_model.encode_text(tokenizer(target_prompts).to(device), normalize = NORMALISE_TEXT_EMBEDDINGS)

    return F.normalize(target - source, dim = -1)
