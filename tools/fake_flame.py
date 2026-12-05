"""TEST ICIN sahte FLAME dosyalari (gercek FLAME degil!). Akisi FLAME dosyalari gelmeden dogrulamak icin.

Elipsoid kafa + burun cikintisi + iki goz kuresi; FLAME ile ayni dosya bicimleri:
  fake_FLAME_2023.pkl, FLAME_masks.pkl, mediapipe_landmark_embedding.npz, head_template.obj
Kullanim: python tools/fake_flame.py <hedef_klasor>
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import trimesh

MM = 0.001


def nose_bump(V: np.ndarray, scale: float = 1.0) -> np.ndarray:
    c = np.array([0.0, -0.012, 0.0])
    dy = (V[:, 1] - c[1]) / 0.022
    dx = V[:, 0] / 0.011
    front = np.clip(V[:, 2] / 0.09, 0, 1) ** 6
    return front * np.exp(-dx ** 2 - dy ** 2) * 0.022 * scale


def make(dst: Path, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    dst.mkdir(parents=True, exist_ok=True)
    head = trimesh.creation.icosphere(subdivisions=5)          # 10242 kose
    V = head.vertices * [0.075, 0.105, 0.095]
    V[:, 2] += nose_bump(V)
    eyes = []
    for x in (-0.031, 0.031):
        e = trimesh.creation.icosphere(subdivisions=2)
        eyes.append(e.vertices * 0.012 + [x, 0.03, 0.062])
    F = [head.faces]
    off = len(V)
    allV = [V]
    eye_idx = []
    for e in eyes:
        allV.append(e)
        F.append(trimesh.creation.icosphere(subdivisions=2).faces + off)
        eye_idx.append(np.arange(off, off + len(e)))
        off += len(e)
    V = np.concatenate(allV)
    F = np.concatenate(F)
    nV = len(V)

    # sekil tabanlari: yumusak polinom alanlar (300 sekil + 100 ifade)
    X = V / [0.075, 0.105, 0.095]
    feats = np.stack([X[:, 0], X[:, 1], X[:, 2], X[:, 0] ** 2, X[:, 1] ** 2, X[:, 2] ** 2,
                      X[:, 0] * X[:, 1], X[:, 1] * X[:, 2], X[:, 0] * X[:, 2], np.ones(nV)], 1)
    sd = np.zeros((nV, 3, 400))
    for k in range(400):
        A = rng.normal(size=(10, 3)) * (0.004 if k < 300 else 0.001) / (1 + k / 20)
        sd[:, :, k] = feats @ A
    sd[:len(head.vertices), 2, 0] += nose_bump(V[:len(head.vertices)]) * 0.15   # 0. sekil burun boyu

    jaw = (V[:, 1] < -0.04) & (V[:, 2] > 0)
    W = np.zeros((nV, 5))
    W[:, 0] = 1
    W[jaw, 0], W[jaw, 2] = 0.3, 0.7
    Jr = np.zeros((5, nV))
    for j, sel in enumerate([np.ones(nV, bool), V[:, 1] < -0.06, jaw, np.isin(np.arange(nV), eye_idx[1]),
                             np.isin(np.arange(nV), eye_idx[0])]):
        Jr[j, sel] = 1 / max(sel.sum(), 1)
    model = {"v_template": V, "shapedirs": sd, "posedirs": np.zeros((nV, 3, 36)), "J_regressor": Jr,
             "weights": W, "kintree_table": np.array([[4294967295, 0, 1, 1, 1], [0, 1, 2, 3, 4]]), "f": F}
    with open(dst / "fake_FLAME_2023.pkl", "wb") as f:
        pickle.dump(model, f)

    hv = np.arange(len(head.vertices))
    Vh = V[hv]
    nose = hv[(np.abs(Vh[:, 0]) < 0.022) & (Vh[:, 1] > -0.04) & (Vh[:, 1] < 0.02) & (Vh[:, 2] > 0.08)]
    face = hv[(Vh[:, 2] > 0.03) & (Vh[:, 1] > -0.1) & (Vh[:, 1] < 0.07)]
    masks = {"nose": nose, "face": face, "right_eyeball": eye_idx[0], "left_eyeball": eye_idx[1],
             "scalp": hv[Vh[:, 1] > 0.07], "forehead": hv[(Vh[:, 1] > 0.04) & (Vh[:, 2] > 0.05)]}
    with open(dst / "FLAME_masks.pkl", "wb") as f:
        pickle.dump(masks, f)

    # gomme: on yuzdeki 105 ucgen; MediaPipe indeksleri (burun indeksleri dahil)
    from backend.app.pipeline.fit import NOSE_MP

    fc = V[F[:len(head.faces)]].mean(1)
    front_f = np.nonzero((fc[:, 2] > 0.04) & (np.abs(fc[:, 1]) < 0.07))[0]
    nose_f = np.nonzero((fc[:, 2] > 0.085) & (np.abs(fc[:, 0]) < 0.015) & (fc[:, 1] > -0.035) & (fc[:, 1] < 0.015))[0]
    pick = np.concatenate([rng.choice(nose_f, 25, replace=False),
                           rng.choice(np.setdiff1d(front_f, nose_f), 80, replace=False)])
    nose_mp = sorted(NOSE_MP)[:25]
    other = [i for i in range(478) if i not in NOSE_MP][:80]
    b = rng.dirichlet([3, 3, 3], 105)
    np.savez(dst / "mediapipe_landmark_embedding.npz", lmk_face_idx=pick, lmk_b_coords=b,
             landmark_indices=np.array(nose_mp + other))

    # UV: kuresel acilim (dikis arkada); goz kureleri kucuk bir koseye
    u = np.arctan2(V[:, 0], V[:, 2]) / (2 * np.pi) + 0.5
    v = np.clip(V[:, 1] / 0.21 + 0.5, 0, 1)
    vt = np.stack([u, v], 1)
    for k, e in enumerate(eye_idx):
        vt[e] = 0.02 + 0.03 * k + 0.01 * (V[e][:, :2] - V[e][:, :2].mean(0)) / 0.012
    ft = F.copy()
    # arkadaki dikisi gecen ucgenler: u'yu dikisin ayni tarafina tasi (ayri vt)
    extra = []
    for i, tri in enumerate(F):
        us = vt[tri, 0]
        if us.max() - us.min() > 0.5:
            new = []
            for vi in tri:
                if vt[vi, 0] < 0.5:
                    extra.append([vt[vi, 0] + 1.0, vt[vi, 1]])
                    new.append(nV + len(extra) - 1)
                else:
                    new.append(vi)
            ft[i] = new
    vt_all = np.concatenate([vt, np.array(extra).reshape(-1, 2)])
    vt_all[:, 0] = np.where(vt_all[:, 0] > 1, vt_all[:, 0] - 0.0, vt_all[:, 0])
    vt_all[:, 0] /= vt_all[:, 0].max()
    with open(dst / "head_template.obj", "w") as f:
        for p in V:
            f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for p in vt_all:
            f.write(f"vt {p[0]:.6f} {p[1]:.6f}\n")
        for a, b_ in zip(F, ft):
            f.write("f " + " ".join(f"{x + 1}/{y + 1}" for x, y in zip(a, b_)) + "\n")
    return {"n_verts": nV, "n_faces": len(F), "nose": len(nose)}


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    print(make(Path(sys.argv[1])))
