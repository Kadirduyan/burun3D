"""Dogrulama montaji: oturumun 5 foto gorunumu (foto | render | bindirme) tek goruntude + metrik satiri.
Kullanim: python tools/montage.py <oturum> <cikti.jpg> [olcek]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

s = Path(sys.argv[1]); out = sys.argv[2]; sc = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7
rows = []
for v in ("front", "right45", "left45", "right90", "left90"):
    p = s / "validation" / f"{v}.jpg"
    if p.exists():
        rows.append(cv2.imread(str(p)))
img = np.vstack(rows)
cv2.imwrite(out, cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA))
