"""
COLAB (GPU): tail + body masks with SAM2 (no access approval needed) - a stand-in for SAM3.
You click the tail (a few points along it) and the body once, in the first frame of each camera;
SAM2 follows them through the clip. Output is identical to sam3_tail_colab.py, so tail_3d_take.py is unchanged.

Colab cells (Runtime -> Change runtime type -> GPU):

  # cell 1: install
  !pip install -q git+https://github.com/facebookresearch/sam2.git

  # cell 2: upload take7_clip.zip and this file, then click
  !unzip -q -o take7_clip.zip
  from sam2_tail_colab import click_all
  clicks = click_all("take7_clip")
     -> for each camera: click 3-5 points ALONG the tail (green), press "Body", click the body once (blue),
        press "Done". Zoom with the slider if the tail is small.

  # cell 3: track and save
  from sam2_tail_colab import run
  run("take7_clip", clicks)
  from google.colab import files; files.download("take7_masks.zip")
"""
import base64
import json
import os
import shutil

import numpy as np
from PIL import Image

HTML = """
<div style="font:14px sans-serif">
 <b>%(cam)s</b>, first frame. Mode: <span id="mode%(u)s" style="color:#0a0">TAIL (click 3-5 points along it)</span><br>
 <button id="bt%(u)s">Tail</button> <button id="bb%(u)s">Body</button> <button id="bu%(u)s">Undo</button>
 <button id="bd%(u)s" style="font-weight:bold">Done</button>
 &nbsp; zoom <input id="z%(u)s" type="range" min="0.3" max="1.5" step="0.05" value="%(z)s"> <span id="n%(u)s"></span>
 <div style="position:relative;overflow:auto;max-height:900px;border:1px solid #888">
  <canvas id="c%(u)s"></canvas></div>
</div>
<script>
(function(){
 const img=new Image(); img.src="data:image/jpeg;base64,%(b64)s";
 const c=document.getElementById('c%(u)s'), g=c.getContext('2d'); let z=%(z)s, mode=1, pts=[];
 function draw(){ c.width=img.width*z; c.height=img.height*z; g.drawImage(img,0,0,c.width,c.height);
   for(const p of pts){ g.fillStyle=p[2]==1?'#0f0':'#39f'; g.beginPath(); g.arc(p[0]*z,p[1]*z,6,0,7); g.fill(); }
   document.getElementById('n%(u)s').textContent=pts.filter(p=>p[2]==1).length+' tail, '+pts.filter(p=>p[2]==2).length+' body'; }
 img.onload=draw;
 document.getElementById('z%(u)s').oninput=e=>{z=+e.target.value; draw();};
 c.onclick=e=>{const r=c.getBoundingClientRect(); pts.push([(e.clientX-r.left)/z,(e.clientY-r.top)/z,mode]); draw();};
 document.getElementById('bt%(u)s').onclick=()=>{mode=1; document.getElementById('mode%(u)s').textContent='TAIL'; document.getElementById('mode%(u)s').style.color='#0a0';};
 document.getElementById('bb%(u)s').onclick=()=>{mode=2; document.getElementById('mode%(u)s').textContent='BODY (click once)'; document.getElementById('mode%(u)s').style.color='#39f';};
 document.getElementById('bu%(u)s').onclick=()=>{pts.pop(); draw();};
 window._clickDone%(u)s=new Promise(res=>{document.getElementById('bd%(u)s').onclick=()=>{res(JSON.stringify(pts));
   document.getElementById('bd%(u)s').textContent='Saved'; };});
})();
</script>
"""


def click_all(clip, zoom=0.45):
    """Show each camera's first frame; return {cam: [[x, y, 1=tail/2=body], ...]} and save clicks.json."""
    from google.colab import output
    from IPython.display import HTML as H, display
    meta = json.load(open(f"{clip}/frames.json"))
    clicks = {}
    for c in meta["cams"]:
        first = sorted(f for f in os.listdir(f"{clip}/{c}") if f.endswith(".jpg"))[0]
        b64 = base64.b64encode(open(f"{clip}/{c}/{first}", "rb").read()).decode()
        u = c.replace(" ", "_")
        display(H(HTML % dict(cam=c, b64=b64, z=zoom, u=u)))
        clicks[c] = json.loads(output.eval_js(f"window._clickDone{u}"))
        print(f"{c}: {sum(p[2] == 1 for p in clicks[c])} tail points, {sum(p[2] == 2 for p in clicks[c])} body points")
    json.dump(clicks, open("clicks.json", "w"))
    return clicks


def run(clip, clicks=None, model="facebook/sam2.1-hiera-large"):
    import torch
    from sam2.sam2_video_predictor import SAM2VideoPredictor
    clicks = clicks or json.load(open("clicks.json"))
    meta = json.load(open(f"{clip}/frames.json"))
    pred = SAM2VideoPredictor.from_pretrained(model)
    out = clip.replace("_clip", "_masks")
    shutil.rmtree(out, ignore_errors=True)
    for c in meta["cams"]:
        os.makedirs(f"{out}/{c}")
        names = sorted(f for f in os.listdir(f"{clip}/{c}") if f.endswith(".jpg"))
        pts = clicks.get(c, [])
        if not any(p[2] == 1 for p in pts):
            print(f"{c}: no tail clicks - skipped"); continue
        found = 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = pred.init_state(video_path=f"{clip}/{c}", offload_video_to_cpu=True)
            for obj in (1, 2):
                P = np.array([p[:2] for p in pts if p[2] == obj], np.float32)
                if len(P):
                    pred.add_new_points_or_box(inference_state=state, frame_idx=0, obj_id=obj,
                                               points=P, labels=np.ones(len(P), np.int32))
            for fi, obj_ids, logits in pred.propagate_in_video(state):
                stem = names[fi][:-4]
                for k, obj in enumerate(obj_ids):
                    m = (logits[k] > 0).squeeze().cpu().numpy()
                    if m.any():
                        Image.fromarray(m.astype(np.uint8) * 255).save(f"{out}/{c}/{stem}_{'tail' if obj == 1 else 'animal'}.png")
                        found += obj == 1
                if fi % 30 == 0:
                    tp = f"{out}/{c}/{stem}_tail.png"
                    if os.path.exists(tp):
                        v = np.asarray(Image.open(f"{clip}/{c}/{names[fi]}").convert("RGB")).copy()
                        t = np.asarray(Image.open(tp)) > 127
                        v[t] = (0.4 * v[t] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
                        Image.fromarray(v).resize((v.shape[1] // 2, v.shape[0] // 2)).save(f"{out}/overlay_{c}_{stem}.jpg")
            pred.reset_state(state)
        print(f"{c}: tail found in {found}/{len(names)} frames")
    # body mask = the clicked body plus the tail, matching SAM3's "whole animal" mask
    for c in meta["cams"]:
        d = f"{out}/{c}"
        for f in os.listdir(d) if os.path.isdir(d) else []:
            if f.endswith("_animal.png") and os.path.exists(f"{d}/{f.replace('_animal', '_tail')}"):
                a = np.asarray(Image.open(f"{d}/{f}")) > 127
                t = np.asarray(Image.open(f"{d}/{f.replace('_animal', '_tail')}")) > 127
                Image.fromarray((a | t).astype(np.uint8) * 255).save(f"{d}/{f}")
    shutil.copy(f"{clip}/frames.json", f"{out}/frames.json")
    shutil.make_archive(out, "zip", ".", out)
    print(f"Saved {out}.zip - download it and put it next to calibration.json on your Mac")
