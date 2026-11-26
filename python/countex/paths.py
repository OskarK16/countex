from pathlib import Path


RESULTS_DIR = Path("results")
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"                # <model>_<dataset>/classifier.pt, split.json, history.json, projector*.pt
CONCEPTS_DIR = RESULTS_DIR / "concepts"                      # <library>.pt, <library>_prompts.txt
FEATURES_DIR = RESULTS_DIR / "features"                      # imagenet_<split>_<encoder>.pt
EXPLANATIONS_DIR = RESULTS_DIR / "explanations"              # explanations_<model>_<library>.txt
EXAMPLES_DIR = RESULTS_DIR / "examples"                      # <model>_<library>/<mode>/*.png
IMAGE_EXAMPLES_DIR = RESULTS_DIR / "image_examples"          # <model>_<library>/<image>_to_<target>_top5.png
PROMPT_ROBUSTNESS_DIR = RESULTS_DIR / "prompt_robustness"    # per-explanation correlations and Fig. 9b
ROUND_TRIP_GAP_DIR = RESULTS_DIR / "round_trip_gap"          # per-image logits
