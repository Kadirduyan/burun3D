"""FLAME 2023 Open katmani (PyTorch, fp32) + yardimci dosya yukleyiciler.

FLAME metre birimindedir: 1 birim = 1000 mm.
Global poz kullanilmaz (kamera tasir); boyun/goz pozu sifir, yalniz cene (jaw) pozu optimize edilir.
FLAME albedo/doku uzayi KULLANILMAZ (NC lisans).
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..config import FLAME_DIR


# ------------------------------------------------------------------ chumpy'siz pickle
class _ChStub:
    """chumpy.Ch yerine: pickle durumundan 'x' dizisini alir."""

    def __init__(self, *a, **k):
        self.x = None

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.x = state.get("x", state.get("_x"))
        else:
            self.x = state

    def __array__(self, dtype=None):
        a = np.asarray(self.x)
        return a.astype(dtype) if dtype is not None else a


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _ChStub
        return super().find_class(module, name)


def load_pickle(path: Path) -> dict:
    with open(path, "rb") as f:
        return _Unpickler(f, encoding="latin1").load()


def _np(x, dtype=np.float32) -> np.ndarray:
    if hasattr(x, "toarray"):  # scipy sparse (J_regressor)
        x = x.toarray()
    return np.asarray(np.asarray(x), dtype=dtype)


# ------------------------------------------------------------------ dosya bulma
def find_flame_files(d: Path = FLAME_DIR, require_template: bool = True) -> dict[str, Path]:
    """assets/flame altinda (alt klasorler dahil) FLAME dosyalarini bulur. macOS artiklari (__MACOSX, ._*) atlanir.
    UV sablonu: once bizim acilimimiz flame_uv.npz (tools/make_uv.py), yoksa head_template*.obj."""
    files: dict[str, Path] = {}
    if d.exists():
        for p in sorted(d.rglob("*")):
            if p.is_file() and "__MACOSX" not in p.parts and not p.name.startswith("._") and "cache" not in p.parts:
                files.setdefault(p.name, p)
    low = {n.lower(): p for n, p in files.items()}
    model = next((p for n, p in sorted(low.items()) if n.endswith(".pkl") and "2023" in n), None)
    if model is None and os.environ.get("BURUN3D_FLAME_DIR"):
        # YALNIZ otomatik testlerde (tools/test_step3.py sahte FLAME'i ayri klasore yazar ve bu degiskeni ayarlar).
        # Gercek akista FLAME 2023 Open yoksa model URETILMEZ; yer tutucu/elipsoid kafa asla kullanilmaz.
        model = next((p for n, p in sorted(low.items())
                      if n.endswith(".pkl") and n.startswith(("flame", "fake")) and "mask" not in n), None)
    out = {
        "model": model,
        "masks": low.get("flame_masks.pkl"),
        "embedding": low.get("mediapipe_landmark_embedding.npz"),
        "template": low.get("flame_uv.npz") or next(
            (p for n, p in sorted(low.items()) if n.startswith("head_template") and n.endswith(".obj")), None),
    }
    missing = [k for k, v in out.items() if v is None and (require_template or k != "template")]
    if missing:
        raise FileNotFoundError(f"assets/flame icinde eksik: {missing}"
                                + (" (UV icin: python tools/make_uv.py)" if "template" in missing else ""))
    return out


# ------------------------------------------------------------------ OBJ (UV sablon)
@dataclass
class UVTemplate:
    vt: np.ndarray   # (T, 2) 0..1, v yukari
    ft: np.ndarray   # (F, 3) uv indeksleri (f ile ayni sira)
    f: np.ndarray    # (F, 3) koseler


def load_uv_template(path: Path) -> UVTemplate:
    if Path(path).suffix == ".npz":   # bizim xatlas acilimimiz (tools/make_uv.py)
        d = np.load(path)
        return UVTemplate(d["vt"].astype(np.float32), d["ft"].astype(np.int64), d["f"].astype(np.int64))
    vt, f, ft = [], [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("vt "):
                vt.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("f "):
                parts = line.split()[1:]
                if len(parts) != 3:
                    raise ValueError("UV sablonu ucgen olmali")
                f.append([int(p.split("/")[0]) - 1 for p in parts])
                ft.append([int(p.split("/")[1]) - 1 for p in parts])
    return UVTemplate(np.array(vt, np.float32), np.array(ft, np.int64), np.array(f, np.int64))


def load_masks(path: Path) -> dict[str, np.ndarray]:
    m = load_pickle(path)
    return {k: _np(v, np.int64).ravel() for k, v in m.items()}


@dataclass
class LandmarkEmbedding:
    face_idx: np.ndarray    # (L,) FLAME ucgen indeksi
    bary: np.ndarray        # (L, 3)
    mp_idx: np.ndarray      # (L,) MediaPipe 478 indeksleri


def load_embedding(path: Path) -> LandmarkEmbedding:
    d = np.load(path, allow_pickle=True)
    return LandmarkEmbedding(d["lmk_face_idx"].astype(np.int64), d["lmk_b_coords"].astype(np.float32),
                             d["landmark_indices"].astype(np.int64))


# ------------------------------------------------------------------ LBS
def _rodrigues(r: torch.Tensor) -> torch.Tensor:
    """(N,3) eksen-aci -> (N,3,3)."""
    angle = torch.linalg.norm(r + 1e-8, dim=1, keepdim=True)
    k = r / angle
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    zero = torch.zeros_like(kx)
    K = torch.stack([zero, -kz, ky, kz, zero, -kx, -ky, kx, zero], 1).view(-1, 3, 3)
    s, c = torch.sin(angle)[:, :, None], torch.cos(angle)[:, :, None]
    eye = torch.eye(3, device=r.device, dtype=r.dtype)[None]
    return eye + s * K + (1 - c) * (K @ K)


class FLAME(torch.nn.Module):
    def __init__(self, model_path: Path, n_shape: int = 100, n_exp: int = 50, device: str = "cpu"):
        super().__init__()
        m = load_pickle(model_path)
        f32 = torch.float32
        self.register_buffer("v_template", torch.tensor(_np(m["v_template"]), dtype=f32))
        sd = _np(m["shapedirs"])                                  # (V,3,S+E)
        total = sd.shape[2]
        n_shape_total = 300 if total > 300 else total // 2
        n_shape = min(n_shape, n_shape_total)
        n_exp = min(n_exp, total - n_shape_total)
        self.n_shape, self.n_exp = n_shape, n_exp
        self.register_buffer("shapedirs", torch.tensor(sd[:, :, :n_shape], dtype=f32))
        self.register_buffer("expdirs", torch.tensor(sd[:, :, n_shape_total:n_shape_total + n_exp], dtype=f32))
        pd = _np(m["posedirs"])                                   # (V,3,36)
        self.register_buffer("posedirs", torch.tensor(pd.reshape(-1, pd.shape[-1]).T, dtype=f32))  # (36, V*3)
        self.register_buffer("J_regressor", torch.tensor(_np(m["J_regressor"]), dtype=f32))
        self.register_buffer("weights", torch.tensor(_np(m["weights"]), dtype=f32))
        kt = _np(m["kintree_table"], np.int64)
        self.parents = kt[0].copy()
        self.parents[0] = -1
        self.faces = _np(m["f"], np.int64)
        self.register_buffer("faces_t", torch.tensor(self.faces))
        self.to(device)

    @property
    def device(self):
        return self.v_template.device

    def forward(self, shape: Optional[torch.Tensor] = None, exp: Optional[torch.Tensor] = None,
                jaw: Optional[torch.Tensor] = None, neck: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Tek kafa -> (V,3) metre. Girisler (S,), (E,), (3,)."""
        dev = self.device
        v = self.v_template.clone()
        if shape is not None:
            v = v + torch.einsum("vcs,s->vc", self.shapedirs, shape)
        if exp is not None:
            v = v + torch.einsum("vce,e->vc", self.expdirs, exp)
        if jaw is None and neck is None:
            return v
        n_j = self.J_regressor.shape[0]  # 5: global, boyun, cene, sol goz, sag goz
        z = torch.zeros(3, device=dev)
        rows = [z, neck if neck is not None else z, jaw if jaw is not None else z] + [z] * (n_j - 3)
        pose = torch.stack(rows)                                   # (J,3)
        J = self.J_regressor @ v                                   # (J,3)
        R = _rodrigues(pose)                                       # (J,3,3)
        eye = torch.eye(3, device=dev)
        pose_feat = (R[1:] - eye).reshape(-1)                      # (36,)
        v = v + (pose_feat @ self.posedirs).view(-1, 3)
        # kinematik zincir
        bottom = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=dev)
        T = []
        for j in range(n_j):
            p = int(self.parents[j])
            rel = J[j] - J[p] if p >= 0 else J[j]
            Tj = torch.cat([torch.cat([R[j], rel[:, None]], 1), bottom], 0)
            T.append(Tj if p < 0 else T[p] @ Tj)
        T = torch.stack(T)                                         # (J,4,4)
        Jh = torch.cat([J, torch.zeros(n_j, 1, device=dev)], 1)
        T = T - torch.cat([torch.zeros(n_j, 4, 3, device=dev), (T @ Jh[:, :, None])], 2)
        W = self.weights @ T.view(n_j, 16)                         # (V,16)
        W = W.view(-1, 4, 4)
        vh = torch.cat([v, torch.ones(v.shape[0], 1, device=dev)], 1)
        return (W @ vh[:, :, None])[:, :3, 0]


def landmarks_3d(verts: torch.Tensor, faces: torch.Tensor, emb_face: torch.Tensor, emb_bary: torch.Tensor) -> torch.Tensor:
    """Gomme ucgenleri + barisentrik -> (L,3)."""
    tri = verts[faces[emb_face]]                                  # (L,3,3)
    return (tri * emb_bary[:, :, None]).sum(1)


def vertex_normals(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    tri = verts[faces]
    fn = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
    vn = torch.zeros_like(verts).index_add_(0, faces.reshape(-1), fn.repeat_interleave(3, 0))
    return torch.nn.functional.normalize(vn, dim=1)
