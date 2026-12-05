"""Nazofrontal / nazolabial acilarini profil FOTOGRAFINDA ve MODELDE ayni kuralla olcer (dogrulama, +-5 derece).

Kullanim:
  python tools/profile_angles.py <oturum_klasoru> <profil_foto> <gorunum: left90|right90>

Yontem: fotografin segmentasyon maskesinin kenar pikselleri, kayitli kamera (meta.json) ile modelin orta cizgi
(sagital) duzlemine geri izdusurulur -> mm cinsinden profil egrisi. Model icin (a) ayni kameradan render edilen
siluet ayni yolla, (b) arayuzun kullandigi 3D olcum koseleri. Noktalar backend/app/nose/profile.py ile bulunur.
Cikti: acilar tablosu + <oturum>/validation/profile_angles_<gorunum>.jpg (yesil=foto, kirmizi=model noktalari).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.nose.profile import angle2, angles_from_curve, front_curve  # noqa: E402
from backend.app.pipeline import quality, seg  # noqa: E402
from backend.app.pipeline.camera import Camera  # noqa: E402
from backend.app.pipeline.raster import rasterize  # noqa: E402

NAMES = ("glabella", "nasion", "pronasale", "columella_tan", "subnasale", "labrale_sup")


def edge_to_plane(mask: np.ndarray, cam: Camera, x0: float) -> tuple[np.ndarray, np.ndarray]:
    m = (mask > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 2:
        m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.concatenate([c[:, 0, :] for c in cs]).astype(np.float64)
    cx, cy = cam.center
    d = np.stack([(pts[:, 0] - cx) / cam.f, (pts[:, 1] - cy) / cam.f, np.ones(len(pts))], 1) @ cam.R  # R^T d
    C = -cam.R.T @ cam.t
    s = (x0 - C[0]) / d[:, 0]
    X = C[None] + s[:, None] * d
    return X[:, 1] * 1000.0, X[:, 2] * 1000.0      # up, fwd (mm)


def main() -> int:
    sess, photo, view = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    meta = json.loads((sess / "meta.json").read_text(encoding="utf-8"))
    V = np.load(sess / "verts_flame.npy")
    import pickle

    from backend.app.pipeline.flame import find_flame_files
    faces = None
    try:
        import trimesh  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    fl = pickle.load(open(find_flame_files()["model"], "rb"), encoding="latin1")
    faces = np.asarray(fl["f"], np.int64)
    c = meta["cameras"][view]
    cam = Camera(np.array(c["R"]), np.array(c["t"]), c["f"], c["width"], c["height"], view)
    # olcum koseleri GUNCEL kodla yeniden (meta eski surumden olabilir)
    from backend.app.nose.regions import measure_vertices
    fm = pickle.load(open(find_flame_files()["masks"], "rb"), encoding="latin1")
    mv = measure_vertices(V, {k: np.array(v) for k, v in meta["landmarks"].items()}, np.asarray(fm["face"]))
    x0 = float(V[mv["pronasale"], 0])
    tip_up = float(V[mv["pronasale"], 1]) * 1000.0

    img = quality.load_image_path(photo)
    assert img.shape[1] == cam.width and img.shape[0] == cam.height, (img.shape, cam.width, cam.height)
    cat = seg.Segmenter().categories(img)
    masks = {"foto (kisi maskesi)": seg.person_mask(cat),
             "foto (ten maskesi)": np.isin(cat, [seg.FACE_SKIN, seg.BODY_SKIN]).astype(np.uint8)}
    p2, z = cam.project(V)
    fid, _, _ = rasterize(p2, z, faces, cam.height, cam.width)
    masks["model siluet (ayni kamera)"] = (fid >= 0).astype(np.uint8)

    rows, pts_draw = [], {}
    for name, m in masks.items():
        up, fw = edge_to_plane(m, cam, x0)
        ok = (up > tip_up - 60) & (up < tip_up + 110)
        u, f = front_curve(up[ok], fw[ok], 1.0)
        try:
            ang, P = angles_from_curve(u, f, tip_up, 0.0)
        except Exception as e:  # noqa: BLE001
            rows.append((name, None, None, str(e)))
            continue
        rows.append((name, ang["nasofrontal"], ang["nasolabial"], ""))
        pts_draw[name] = P
    # arayuzun 3D olcum koseleri
    P3 = {k: V[mv[k]] for k in NAMES if k in mv}
    nf3 = angle2(P3["glabella"], P3["nasion"], P3["pronasale"])
    nl3 = angle2(P3["columella_tan"], P3["subnasale"], P3["labrale_sup"])
    rows.append(("model 3D (arayuz olcumu)", nf3, nl3, ""))

    print(f"Profil acilari — {sess.parent.name}/{sess.name}, {view}  (normal: NF 115-135, NL 90-110)")
    print(f"  {'kaynak':32s} {'nazofrontal':>12s} {'nazolabial':>11s}")
    for n, a, b, e in rows:
        print(f"  {n:32s} {a if a is None else round(a, 1)!s:>12s} {b if b is None else round(b, 1)!s:>11s} {e}")
    ref = dict((n, (a, b)) for n, a, b, _ in rows)
    ph = ref.get("foto (kisi maskesi)")
    res = {"view": view, "rows": {n: {"nasofrontal": a, "nasolabial": b} for n, a, b, _ in rows}}
    if ph and ph[0] is not None:
        dnf, dnl = abs(nf3 - ph[0]), abs(nl3 - ph[1])
        ok = dnf <= 5 and dnl <= 5
        print(f"  model 3D - foto: NF {dnf:.1f} derece, NL {dnl:.1f} derece -> {'TAMAM (+-5)' if ok else 'FARK > 5'}")
        res.update({"diff_nf": dnf, "diff_nl": dnl, "ok": ok})

    # gorsel: noktalar fotograf uzerinde (duzlemden geri izdusum)
    vis = img.copy()
    C = -cam.R.T @ cam.t  # noqa: F841
    def to_px(pu, pf):
        X = np.array([[x0, pu / 1000.0, pf / 1000.0]])
        return tuple(np.round(cam.project(X)[0][0]).astype(int))
    cols = {"foto (kisi maskesi)": (60, 200, 60), "model siluet (ayni kamera)": (40, 40, 230)}
    for name, col in cols.items():
        if name not in pts_draw:
            continue
        P = pts_draw[name]
        q = {k: to_px(v[1], v[0]) for k, v in P.items()}
        for a, b in (("glabella", "nasion"), ("nasion", "pronasale"), ("columella_tan", "subnasale"),
                     ("subnasale", "labrale_sup")):
            cv2.line(vis, q[a], q[b], col, 3)
        for k, p in q.items():
            cv2.circle(vis, p, 7, col, -1)
    for k in NAMES:
        p = tuple(np.round(cam.project(P3[k][None])[0][0]).astype(int))
        cv2.drawMarker(vis, p, (230, 120, 0), cv2.MARKER_CROSS, 18, 3)
    out = sess / "validation" / f"profile_angles_{view}.jpg"
    yy = [p[1] for P in pts_draw.values() for p in [to_px(v[1], v[0]) for v in P.values()]]
    xx = [p[0] for P in pts_draw.values() for p in [to_px(v[1], v[0]) for v in P.values()]]
    if yy:
        y0, y1 = max(0, min(yy) - 150), min(vis.shape[0], max(yy) + 150)
        x0p, x1p = max(0, min(xx) - 250), min(vis.shape[1], max(xx) + 250)
        vis = vis[y0:y1, x0p:x1p]
    cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(out))
    (sess / "validation" / f"profile_angles_{view}.json").write_text(json.dumps(res, indent=2, default=float),
                                                                     encoding="utf-8")
    print(f"  gorsel: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
