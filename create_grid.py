from pathlib import Path
from PIL import Image

GAP = 0

path_name = "resnet18_cub_cub"
input_dir = Path(f"results/image_examples/{path_name}")
output_path = Path(f"results/image_examples/stacked_{path_name}.png")

image_files = sorted(input_dir.glob("*.png"))
images = [Image.open(img_path).convert("RGB") for img_path in image_files]

max_width = max(img.width for img in images)
total_height = sum(img.height for img in images) + GAP * (len(images) - 1)

stacked_img = Image.new("RGB", (max_width, total_height), color=(255, 255, 255))

current_y = 0
for img in images:
    stacked_img.paste(img, (0, current_y))
    current_y += img.height + GAP

stacked_img.save(output_path)