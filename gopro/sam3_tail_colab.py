"""
COLAB (GPU): SAM3 tail + whole-animal masks for every frame of take<N>_clip.zip.

In a Colab notebook (Runtime -> Change runtime type -> GPU), run these cells:

  # cell 1: install SAM3 (needs approved access to facebook/sam3 on Hugging Face)
  !git clone https://github.com/facebookresearch/sam3.git
  !pip install -q -e sam3
  from huggingface_hub import login; login()        # paste your HF token in the box that appears

  # cell 2: upload take7_clip.zip and this file (left sidebar -> Files -> upload), then
  !unzip -q -o take7_clip.zip
  !python sam3_tail_colab.py --clip take7_clip

  # cell 3: download the result
  from google.colab import files; files.download("take7_masks.zip")

Writes take7_masks/<camera>/<frame>_tail.png and _animal.png, scores.json, and a few overlay_*.jpg to check by eye.
Uses SAM3's image model frame by frame with a text prompt (no clicking needed).
"""
import argparse
import json
import os
import shutil

import numpy as np
from PIL import Image


def best_mask(out, min_score):
    masks, scores = out["masks"], out["scores"]
    if masks is None or len(scores) == 0:
        return None, 0.0
    scores = np.asarray(scores.detach().float().cpu() if hasattr(scores, "detach") else scores, float).ravel()
    k = int(np.argmax(scores))
    if scores[k] < min_score:
        return None, float(scores[k])
    m = masks[k]
    m = m.detach().float().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)   # bfloat16 -> float first
    return np.squeeze(m) > 0.5, float(scores[k])


def best_of(proc, state, prompts, min_score):
    """Try each comma-separated prompt; keep the most confident mask."""
    best = (None, 0.0)
    for p in [x.strip() for x in prompts.split(",") if x.strip()]:
        m, sc = best_mask(proc.set_text_prompt(state=state, prompt=p), min_score)
        if m is not None and sc > best[1]:
            best = (m, sc)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="take7_clip")
    ap.add_argument("--tail_prompt", default="tail,mouse tail,rodent tail,long thin tail",
                    help="comma-separated; each frame keeps whichever prompt SAM3 is most sure about")
    ap.add_argument("--animal_prompt", default="small animal,mouse",
                    help="comma-separated ('jerboa' is too rare a word for SAM3: it never scored)")
    ap.add_argument("--min_score", type=float, default=0.3)
    a = ap.parse_args()

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    # In Colab the cloned "sam3" folder sits next to this script, which confuses SAM3's own lookup of its
    # tokenizer file (TypeError ... NoneType). Find that file ourselves and pass it in.
    import glob
    import sam3 as _s
    roots = [os.path.dirname(os.path.abspath(f)) for f in [getattr(_s, "__file__", None)] if f]
    roots += list(getattr(_s, "__path__", [])) + ["sam3", "/content/sam3"]
    bpe = next((g for r in roots for g in glob.glob(os.path.join(r, "**", "bpe_simple_vocab_16e6.txt.gz"), recursive=True)), None)
    if bpe is None:
        raise SystemExit("Can't find SAM3's bpe_simple_vocab_16e6.txt.gz - is the sam3 repo cloned in /content?")
    proc = Sam3Processor(build_sam3_image_model(bpe_path=bpe))

    meta = json.load(open(f"{a.clip}/frames.json"))
    out = a.clip.replace("_clip", "_masks")
    shutil.rmtree(out, ignore_errors=True)
    scores = {}
    for c in meta["cams"]:
        os.makedirs(f"{out}/{c}")
        names = sorted(f for f in os.listdir(f"{a.clip}/{c}") if f.endswith(".jpg"))
        found = 0
        for n in names:
            img = Image.open(f"{a.clip}/{c}/{n}").convert("RGB")
            state = proc.set_image(img)
            tail, st = best_of(proc, state, a.tail_prompt, a.min_score)
            animal, sa = best_of(proc, state, a.animal_prompt, a.min_score)
            stem = n[:-4]
            for name, m in (("tail", tail), ("animal", animal)):
                if m is not None:
                    Image.fromarray(m.astype(np.uint8) * 255).save(f"{out}/{c}/{stem}_{name}.png")
            scores[f"{c}/{stem}"] = dict(tail=round(st, 3), animal=round(sa, 3))
            found += tail is not None
            if int(stem) % 30 == 0 and tail is not None:            # a few overlays to check by eye
                v = np.asarray(img).copy()
                v[tail] = (0.4 * v[tail] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
                Image.fromarray(v).resize((v.shape[1] // 2, v.shape[0] // 2)).save(f"{out}/overlay_{c}_{stem}.jpg")
        print(f"{c}: tail found in {found}/{len(names)} frames")
    json.dump(scores, open(f"{out}/scores.json", "w"), indent=1)
    shutil.copy(f"{a.clip}/frames.json", f"{out}/frames.json")
    shutil.make_archive(out, "zip", ".", out)
    print(f"Saved {out}.zip - download it and put it next to calibration.json on your Mac")


def run_main():
    """SAM3 mixes bfloat16 and float32 internally; running under autocast keeps the two consistent
    (otherwise: 'mat1 and mat2 must have the same dtype, but got BFloat16 and Float')."""
    import torch
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        main()


if __name__ == "__main__":
    run_main()
