"""PLIP image embeddings of the fresh confirmation set, with the preprocessing used for the other
lymph-node pools (bicubic resize to 224 px, CLIP normalisation, L2-normalised output). Run with
    "E:\\JOURNAL WORK MDPI\\cancer_Cross-Domain\\code\\.venv_plip\\Scripts\\python.exe" r0_fresh_plip.py
"""
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPModel

FRESH = Path(r"E:\JOURNAL WORK MDPI\second paper\data\pcam_fresh")


@torch.no_grad()
def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained("vinid/plip").to(dev).eval()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1).to(dev)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1).to(dev)
    arr = np.load(FRESH / "fresh_x.npy", mmap_mode="r")
    out = []
    for s in range(0, len(arr), 64):
        x = torch.from_numpy(np.ascontiguousarray(arr[s:s + 64])).to(dev).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False,
                                            antialias=x.shape[-1] > 224).clamp(0, 1)
        e = model.get_image_features(pixel_values=(x - mean) / std)
        out.append((e / e.norm(dim=-1, keepdim=True)).float().cpu())
        if s % 6400 == 0:
            print(s, len(arr), flush=True)
    np.save(FRESH / "fresh_plip.npy", torch.cat(out).numpy())
    print("done", flush=True)


if __name__ == "__main__":
    main()
