"""GLB dogrulama (teslim oncesi). Kullanim: python tools/check_glb.py <oturum_klasoru|model.glb> [...]
Kontroller: glTF 2.0 yapisi, tek mesh + dokulu malzeme (baseColorTexture, JPEG), POSITION/NORMAL/TEXCOORD_0
sayilari esit, indeksler aralikta, NaN yok, UV 0..1, olcek metre (kafa yuksekligi 0,15-0,40 m), trimesh yukler,
dejenere ucgen orani, doku boyutu (kucultulmemis)."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pygltflib
import trimesh
from PIL import Image


def check(path: Path) -> bool:
    ok_all = True

    def rep(name, ok, info=""):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"  [{'OK' if ok else 'X '}] {name}  {info}")

    print(path)
    g = pygltflib.GLTF2().load(str(path))
    rep("glTF 2.0", g.asset.version == "2.0", g.asset.generator or "")
    rep("tek mesh / tek primitive", len(g.meshes) == 1 and len(g.meshes[0].primitives) == 1)
    pr = g.meshes[0].primitives[0]
    at = pr.attributes
    rep("POSITION, NORMAL, TEXCOORD_0", at.POSITION is not None and at.NORMAL is not None and at.TEXCOORD_0 is not None)
    mat = g.materials[pr.material] if pr.material is not None else None
    tex_ok = mat is not None and mat.pbrMetallicRoughness and mat.pbrMetallicRoughness.baseColorTexture is not None
    rep("dokulu malzeme (baseColorTexture)", tex_ok)
    blob = g.binary_blob()

    def acc(i):
        a = g.accessors[i]
        bv = g.bufferViews[a.bufferView]
        n = {pygltflib.SCALAR: 1, pygltflib.VEC2: 2, pygltflib.VEC3: 3}[a.type]
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a.componentType]
        off = (bv.byteOffset or 0) + (a.byteOffset or 0)
        return np.frombuffer(blob, dt, a.count * n, off).reshape(a.count, n) if n > 1 else \
            np.frombuffer(blob, dt, a.count, off)
    P, N, UV = acc(at.POSITION), acc(at.NORMAL), acc(at.TEXCOORD_0)
    I = acc(pr.indices).reshape(-1, 3)
    rep("kose sayilari esit", len(P) == len(N) == len(UV), f"{len(P)} kose, {len(I)} ucgen")
    rep("indeksler aralikta", int(I.max()) < len(P))
    rep("NaN/Inf yok", np.isfinite(P).all() and np.isfinite(N).all() and np.isfinite(UV).all())
    rep("UV 0..1", UV.min() >= -1e-4 and UV.max() <= 1 + 1e-4, f"[{UV.min():.3f}, {UV.max():.3f}]")
    h = P[:, 1].max() - P[:, 1].min()
    rep("olcek metre (kafa+boyun yuksekligi 0,15-0,40 m)", 0.15 < h < 0.40, f"{h * 1000:.0f} mm")
    a = np.linalg.norm(np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]), axis=1) / 2
    deg = float((a < 1e-12).mean())
    rep("dejenere ucgen < %0,1", deg < 0.001, f"%{deg * 100:.3f}")
    if tex_ok:
        im = g.images[g.textures[mat.pbrMetallicRoughness.baseColorTexture.index].source]
        bv = g.bufferViews[im.bufferView]
        data = blob[(bv.byteOffset or 0):(bv.byteOffset or 0) + bv.byteLength]
        img = Image.open(io.BytesIO(data))
        rep("doku JPEG, kucultulmemis (>= 2048)", img.format == "JPEG" and min(img.size) >= 2048,
            f"{img.size[0]}x{img.size[1]} {len(data) / 1e6:.1f} MB")
    m = trimesh.load(str(path), force="mesh")
    rep("trimesh yukler", len(m.vertices) > 0 and len(m.faces) > 0, f"{len(m.faces)} yuz")
    print(f"  SONUC: {'TAMAM' if ok_all else 'SORUN'}")
    return ok_all


if __name__ == "__main__":
    res = []
    for a in sys.argv[1:]:
        p = Path(a)
        res.append(check(p / "model.glb" if p.is_dir() else p))
    sys.exit(0 if all(res) else 1)
