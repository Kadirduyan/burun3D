"""Bir oturumun dogrulama metriklerini kisa tablo olarak basar. Kullanim: python tools/metrics_summary.py <oturum>"""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
m = json.loads((d / "validation" / "metrics.json").read_text(encoding="utf-8"))
v = m["views"]
photo = [k for k in ("front", "right45", "left45") if k in v]
lmk = ", ".join(f"{k} {v[k].get('lmk_rms_px')}" for k in photo)
cont = ", ".join(f"{k} {v[k].get('nose_contour_mm')}" for k in ("right90", "left90") if k in v)
iou_p = ", ".join(f"{k} {v[k].get('sil_iou')}" for k in ("right90", "left90") if k in v)
print(f"   {d.name}: foto lmk RMS [{lmk}] | profil kontur mm [{cont}] | profil IoU [{iou_p}] | "
      f"IoU ort {m['summary'].get('sil_iou')} | SSIM {m['summary'].get('ssim_face')}")
hi = ", ".join(f"{k} {v[k].get('head_iou')}" for k in ("front", "right90", "left90") if k in v)
print(f"      bas IoU (ten+sac) [{hi}] ort {m['summary'].get('head_iou')}")
