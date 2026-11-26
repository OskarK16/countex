from pathlib import Path

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms


# ResNet stats
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# CLIP (OpenAI) stats
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

MODEL_NAMES = ("clip_linear", "resnet18", "resnet50")


class ClipLinear(nn.Module):
    """
        CLIP ViT-B/32 image encoder followed by a linear layer. (Linear probe)
    """

    def __init__(self, num_classes, normalize):
        super().__init__()

        # OpenAI weights were trained with QuickGELU; plain "ViT-B-32" would build GELU and only warn
        clip_model = open_clip.create_model("ViT-B-32-quickgelu", pretrained = "openai")
        self.visual = clip_model.visual # CLIP image encoder, CLIP text is useless for fine-tuning in our case
        self.normalize = normalize

        # Classifier (Linear head)
        self.fc = nn.Linear(self.visual.output_dim, num_classes)

    def forward(self, x):
        z = self.visual(x)
        if self.normalize:
            z = F.normalize(z, dim = -1)
        return self.fc(z)


def build_classifier(name, num_classes, clip_normalise):
    """
    Build a classifier with a linear layer and the image transforms it expects.

    :param name: one of MODEL_NAMES
    :param num_classes: number of output classes
    :param clip_normalise: L2-normalise CLIP image embeddings before the linear layer
    :return: (model, train_transform, eval_transform)
    """

    if name in ("resnet18", "resnet50"):
        if name == "resnet18":
            model = models.resnet18(weights = models.ResNet18_Weights.IMAGENET1K_V1) # z: 512
        else:
            model = models.resnet50(weights = models.ResNet50_Weights.IMAGENET1K_V1) # z: 2048

        # New classifier (Linear head)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

        train_transforms = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        eval_transforms = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    elif name == "clip_linear":
        model = ClipLinear(num_classes, normalize = clip_normalise)

        train_transforms = eval_transforms = transforms.Compose([
            transforms.Resize(224, interpolation = transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ])
    else:
        raise ValueError(f"Unknown model: {name}")

    return model, train_transforms, eval_transforms


def load_classifier(checkpoint_path, map_location = "cpu"):
    """
    Rebuild a classifier saved by 01_train_classifier.py or 05_imagenet_targets.py.

    :param checkpoint_path: path to classifier.pt
    :param map_location: device to load the weights on
    :return: (model in eval mode, eval_transform, checkpoint dict)
    """

    checkpoint = torch.load(checkpoint_path, map_location = map_location, weights_only = False)
    model, _, eval_tf = build_classifier(checkpoint["model_name"], len(checkpoint["class_names"]), clip_normalise = checkpoint["clip_normalize"])

    if checkpoint["model"] is not None:
        model.load_state_dict(checkpoint["model"])
    else:
        model.fc.load_state_dict(checkpoint["fc"])

    return model.eval(), eval_tf, checkpoint


def build_projector(in_dim, out_dim):
    """
    MLP used for both the projector g_proj and the inverse projector g_inv.

    :param in_dim: input embedding size
    :param out_dim: output embedding size
    :return: nn.Sequential MLP
    """

    projector = nn.Sequential(nn.Linear(in_dim, 512),
                              nn.ReLU(),
                              nn.Linear(512, 512),
                              nn.ReLU(),
                              nn.Linear(512, 512),
                              nn.ReLU(),
                              nn.Linear(512, out_dim))
    return projector


def load_target(checkpoint_dir, device):
    """
    Load a trained target classifier split the way CounTEX uses it (Sec. 3.2):
        embed(x)      -> image embedding in the CLIP latent space, where the concept directions live
                         CLIP+linear: CLIP image encoder; ResNet: g_proj(f_bottom(x))
        f_top(z)      -> logits for an embedding from that space
                         CLIP+linear: (optional L2-normalisation) + fc; ResNet: fc(g_inv(z))
        classify(x)   -> logits of the original classifier, without any projection

    :param checkpoint_dir: e.g. results/checkpoints/resnet18_awa2 (with classifier.pt, and projector.pt for ResNets)
    :param device: torch device
    :return: (embed, f_top, classify, eval_transforms, checkpoint)
    """

    checkpoint_dir = Path(checkpoint_dir)
    model, eval_transforms, checkpoint = load_classifier(checkpoint_dir / "classifier.pt")
    model.to(device)

    if checkpoint["model_name"] == "clip_linear":
        def f_top(z):
            return model.fc(F.normalize(z, dim = -1) if model.normalize else z)

        return model.visual, f_top, model, eval_transforms, checkpoint

    projector = torch.load(checkpoint_dir / "projector.pt", map_location = device, weights_only = False)
    g_proj = build_projector(projector["bottom_dim"], projector["clip_dim"])
    g_inv = build_projector(projector["clip_dim"], projector["bottom_dim"])
    g_proj.load_state_dict(projector["g_proj"])
    g_inv.load_state_dict(projector["g_inv"])
    g_proj.to(device).eval()
    g_inv.to(device).eval()

    fc = model.fc
    model.fc = nn.Identity()   # model is now f_bottom

    def embed(images):
        return g_proj(model(images))

    def f_top(z):
        return fc(g_inv(z))

    def classify(images):
        return fc(model(images))

    return embed, f_top, classify, eval_transforms, checkpoint
