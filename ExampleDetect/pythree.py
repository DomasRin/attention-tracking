import torch
import numpy as np
import cv2
from PIL import Image
from transformers import pipeline

# Load Depth Anything V2 Small via HuggingFace
pipe = pipeline(
    task="depth-estimation",
    model="depth-anything/Depth-Anything-V2-Small-hf",
    device=0 if torch.cuda.is_available() else -1
)

def run_depth(image_path, sample_points):
    """
    image_path: path to your photo
    sample_points: dict of {object_name: (x, y)} in pixel coords
    Returns: depth map array and sampled values
    """
    img = Image.open(image_path).convert("RGB")
    result = pipe(img)
    depth = np.array(result["depth"], dtype=np.float32)

    print(f"\n--- {image_path} ---")
    print(f"Depth map shape: {depth.shape}")
    print(f"Value range: min={depth.min():.4f}, max={depth.max():.4f}")

    sampled = {}
    for name, (x, y) in sample_points.items():
        val = depth[y, x]
        sampled[name] = float(val)
        print(f"  {name} at ({x},{y}): v = {val:.6f}")

    # Save colorized depth map for visualization
    depth_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    depth_vis = (depth_norm * 255).astype(np.uint8)
    depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)
    out_name = image_path.replace(".", "_depth.")
    cv2.imwrite(out_name, depth_color)
    print(f"Saved depth map: {out_name}")

    return depth, sampled

image1_points = {
    "reference": (2848, 2288),  # doorhandle
    "object_A":  (940, 3110),   # brown box
    "object_B":  (2100, 4100),  # black rug
    "object_C":  (1050, 850),   # white ornament on wall
    "object_D":  (3735, 1400),  # closest window
}
image2_points = {
    "reference": (1030, 1900),  # closest chair
    "object_A":  (650, 1050),   # table flower leaves
    "object_B":  (2770, 1170),  # far corner tabletop
    "object_C":  (3350, 3200),  # close corner table door
}
image3_points = {
    "reference": (2340, 3240),  # cat
    "object_A":  (3700, 3700),  # brown bag
    "object_B":  (2300, 1030),  # statue
    "object_C":  (3200, 2010),  # glass door center
}
image4_points = {
    "reference": (2660, 2030),  # staircase button
    "object_A":  (1900, 1030),  # celing lamp
    "object_B":  (1010, 1200),  # wall lamp
    "object_C":  (1100, 3370), # shoe cabinet center
    "object_D":  (1975, 3380),  # rug center
}
depth1, vals1 = run_depth("depth (4).jpg", image4_points)