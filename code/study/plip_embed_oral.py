"""PLIP image embeddings of the oral images (same 256-px images used for Phikon features) and PLIP text
embeddings of the lymph-node prompt sets. Run with the PLIP environment of the first project:
    "...\cancer_Cross-Domain\code\.venv_plip\Scripts\python.exe" plip_embed_oral.py
"""
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, CLIPModel

FIRST = Path(r"E:\JOURNAL WORK MDPI\cancer_Cross-Domain")
OUT = Path(r"E:\JOURNAL WORK MDPI\second paper\data\plip")
PROMPTS = [  # candidate prompt pairs (negative, positive); the set is chosen on the target validation fold
    ("an H&E image of normal lymph node tissue", "an H&E image of lymph node metastasis"),
    ("an H&E image of benign lymphoid tissue", "an H&E image of metastatic carcinoma in a lymph node"),
    ("a histopathology image of a lymph node without tumor", "a histopathology image of a lymph node with tumor"),
    ("normal lymph node", "metastatic breast carcinoma in a lymph node"),
    ("lymphocytes", "tumor cells"),
]


@torch.no_grad()
def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(8)
    model = CLIPModel.from_pretrained("vinid/plip").to(dev).eval()
    tok = AutoTokenizer.from_pretrained("vinid/plip")
    t = []
    for neg, pos in PROMPTS:
        e = model.get_text_features(**tok([neg, pos], padding=True, return_tensors="pt").to(dev))
        t.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
    np.save(OUT / "text_pairs.npy", np.stack(t))                       # [5, 2, 512]
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1).to(dev)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1).to(dev)
    x = np.load(FIRST / "dataset" / "cache" / "dev_256.npy", mmap_mode="r")
    out = []
    for s in range(0, len(x), 64):
        b = torch.from_numpy(np.ascontiguousarray(x[s:s + 64])).to(dev).permute(0, 3, 1, 2).float() / 255
        b = torch.nn.functional.interpolate(b, size=(224, 224), mode="bicubic", align_corners=False,
                                            antialias=True).clamp(0, 1)
        e = model.get_image_features(pixel_values=(b - mean) / std)
        out.append((e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy())
        if s % 3200 == 0:
            print(s, len(x), flush=True)
    np.save(OUT / "oral_dev_embed.npy", np.concatenate(out))
    print("done")


if __name__ == "__main__":
    main()
