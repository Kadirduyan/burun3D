"""Karsilastirma paftasi: 5 foto gorunumu + en iyi video karesi (foto | render | bindirme) ve burun 4x yakin
planlari (foto | render | bindirme; yesil = foto siluet, kirmizi = model). Akis disinda calisir.
Kullanim: python tools/compare_view.py <oturum> <cikti_klasoru>"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.pipeline.camera import Camera  # noqa: E402
from backend.app.pipeline.flame import find_flame_files, load_uv_template  # noqa: E402
from backend.app.pipeline.render import render  # noqa: E402

s = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
tag = f"{s.parent.name}_{s.name}"
v = s / "validation"
m = json.loads((v / "metrics.json").read_text(encoding="utf-8"))
meta = json.loads((s / "meta.json").read_text(encoding="utf-8"))
vids = sorted([k for k in m["views"] if k.startswith("video")], key=lambda k: -m["views"][k].get("sil_iou", 0))
views = [x for x in ("front", "right45", "left45", "right90", "left90") if (v / f"{x}.jpg").exists()] + vids[:1]


def stack(imgs):
    W = max(r.shape[1] for r in imgs)
    return np.vstack([cv2.copyMakeBorder(r, 0, 0, 0, W - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
                      for r in imgs])


rows = [cv2.imread(str(v / f"{x}.jpg")) for x in views]
cv2.imwrite(str(out / f"{tag}_6gorunum.jpg"), cv2.resize(stack(rows), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))

uvt = load_uv_template(find_flame_files()["template"])
V = np.load(s / "verts_flame.npy").astype(np.float64)
tex = cv2.imdecode(np.fromfile(str(s / "texture.jpg"), np.uint8), cv2.IMREAD_COLOR)
faces = uvt.f
nz = []
Z = 4.0
for x in views:
    c = m["views"][x].get("nose_crop")
    pc = v / f"{x}_nosecrop.png"
    if c is None or not pc.exists():
        continue
    cd = meta["cameras"][x]
    cam = Camera(np.array(cd["R"]), np.array(cd["t"]), float(cd["f"]), int(cd["width"]), int(cd["height"]), x)
    ph = cv2.imread(str(pc))
    ph = cv2.resize(ph, (round(c[2] * Z), round(c[3] * Z)), interpolation=cv2.INTER_CUBIC)
    rz = render(V, faces, uvt.vt, uvt.ft, tex, cam, bg=0, shade=0.0, crop=tuple(c), zoom=Z)
    rz = cv2.resize(rz, (ph.shape[1], ph.shape[0]), interpolation=cv2.INTER_NEAREST)
    mz = rz.max(2) > 0
    oz = ph.copy()
    oz[mz] = (0.5 * ph[mz] + 0.5 * rz[mz]).astype(np.uint8)
    cz, _ = cv2.findContours(mz.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(oz, cz, -1, (40, 40, 230), 2)
    pmk = v / f"{x}_nosecrop_mask.png"
    if pmk.exists():
        pz = cv2.resize(cv2.imread(str(pmk), 0), (ph.shape[1], ph.shape[0]), interpolation=cv2.INTER_NEAREST)
        cp, _ = cv2.findContours((pz > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(oz, cp, -1, (60, 200, 60), 2)
    rb = rz.copy()
    rb[~mz] = 245
    hh = 420
    tl = [cv2.resize(t, (round(t.shape[1] * hh / t.shape[0]), hh), interpolation=cv2.INTER_AREA) for t in (ph, rb, oz)]
    row = np.hstack(tl)
    cv2.putText(row, x, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
    cv2.putText(row, x, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 1)
    nz.append(row)
if nz:
    cv2.imwrite(str(out / f"{tag}_burun4x.jpg"), cv2.resize(stack(nz), None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA))
print(json.dumps(m["summary"], ensure_ascii=False))
