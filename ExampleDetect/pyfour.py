import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
import torchvision.transforms.functional as F
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
weights = Raft_Large_Weights.DEFAULT
transforms = weights.transforms()
model = raft_large(weights=weights, progress=False).to(device).eval()


def load_and_preprocess(path1, path2):
    img1 = F.pil_to_tensor(Image.open(path1).convert("RGB")).float()
    img2 = F.pil_to_tensor(Image.open(path2).convert("RGB")).float()
    # Resize so dimensions are divisible by 8
    h, w = img1.shape[-2], img1.shape[-1]
    new_h, new_w = (h // 8) * 8, (w // 8) * 8
    img1 = F.resize(img1, [new_h, new_w], antialias=False)
    img2 = F.resize(img2, [new_h, new_w], antialias=False)
    img1, img2 = transforms(img1, img2)
    return img1.unsqueeze(0), img2.unsqueeze(0)


def flow_to_rgb(flow):
    """Convert (2,H,W) flow to HSV color image."""
    u, v = flow[0].cpu().numpy(), flow[1].cpu().numpy()
    mag = np.sqrt(u**2 + v**2)
    ang = np.arctan2(v, u)
    hsv = np.zeros((flow.shape[1], flow.shape[2], 3), dtype=np.uint8)
    hsv[..., 0] = ((ang + np.pi) / (2 * np.pi) * 179).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = (np.clip(mag / (mag.max() + 1e-8), 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def run_flow(path1, path2, sample_points):
    img1, img2 = load_and_preprocess(path1, path2)
    with torch.no_grad():
        flows = model(img1.to(device), img2.to(device))
    flow = flows[-1][0]  # final iteration, (2, H, W)

    print(f"\n--- {path1} -> {path2} ---")
    print(f"Flow shape: {flow.shape}")

    preds = {}
    for name, (x, y) in sample_points.items():
        u = float(flow[0, y, x])
        v = float(flow[1, y, x])
        preds[name] = (u, v)
        print(f"  {name} at ({x},{y}): predicted (u,v) = ({u:.2f}, {v:.2f}) px")

    rgb = flow_to_rgb(flow)
    cv2.imwrite("flow_vis.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    print("Saved flow_vis.png")

    return flow, preds



# Pixel coords of points whose displacement you will also measure manually.
pair1_points = {
    "moving_object": (1450, 3250),
    "static_bg_1": (600, 3000),
    "static_bg_2": (3500, 3000),
}

flow1, pred1 = run_flow("motion (1).jpg", "motion (2).jpg", pair1_points)

# pair2_points = {...}
# flow2, pred2 = run_flow("pair2_frame1.jpg", "pair2_frame2.jpg", pair2_points)