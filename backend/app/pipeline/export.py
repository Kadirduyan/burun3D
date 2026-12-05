"""GLB (dokulu) + meta.json disa aktarma.

UV dikisleri icin kose (v, vt) ciftlerine bolunur; her GLB kosesinin FLAME kose indeksi meta.json'da
("glb_to_flame") -> on yuz burun araclari FLAME indeksli tabanlari GLB'ye esler.
Normaller orijinal topolojide hesaplanir (dikiste isik kirilmasi olmaz). Birim: metre (glTF standardi).
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def split_by_uv(f: np.ndarray, ft: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Donus: glb_to_flame (M,), glb_to_uv (M,), yeni yuzler (F,3)."""
    pairs = np.stack([f.reshape(-1), ft.reshape(-1)], 1)
    uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
    return uniq[:, 0], uniq[:, 1], inv.reshape(-1, 3)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    t = V[F]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def write_glb(path: Path, verts: np.ndarray, faces: np.ndarray, vt: np.ndarray, ft: np.ndarray,
              texture_bgr: np.ndarray, jpeg_quality: int = 95) -> dict:
    """pygltflib ile dogrudan GLB yazar (trimesh'in kose birlestirmesine takilmadan)."""
    import pygltflib as g

    g2f, g2uv, F = split_by_uv(faces, ft)
    V = verts[g2f].astype(np.float32)
    N = vertex_normals(verts, faces)[g2f].astype(np.float32)
    UV = vt[g2uv].astype(np.float32).copy()
    UV[:, 1] = 1.0 - UV[:, 1]                     # glTF: v asagi
    Fi = F.astype(np.uint32)

    buf = io.BytesIO()
    img = Image.fromarray(texture_bgr[..., ::-1])
    img.save(buf, format="JPEG", quality=jpeg_quality, subsampling=0)   # 4:4:4: renk ayrintisi (dudak, burun deligi) yarim cozunurluge dusmesin
    img_bytes = buf.getvalue()

    blobs, views, accessors = [], [], []
    offset = 0

    def add(data: bytes, target=None):
        nonlocal offset
        pad = (-len(data)) % 4
        blobs.append(data + b"\x00" * pad)
        views.append(g.BufferView(buffer=0, byteOffset=offset, byteLength=len(data), target=target))
        offset += len(data) + pad
        return len(views) - 1

    def acc(arr: np.ndarray, ctype, atype, target, minmax=False):
        bv = add(arr.tobytes(), target)
        a = g.Accessor(bufferView=bv, componentType=ctype, count=arr.shape[0], type=atype)
        if minmax:
            a.min, a.max = arr.min(0).tolist(), arr.max(0).tolist()
        accessors.append(a)
        return len(accessors) - 1

    a_pos = acc(V, g.FLOAT, g.VEC3, g.ARRAY_BUFFER, True)
    a_nrm = acc(N, g.FLOAT, g.VEC3, g.ARRAY_BUFFER)
    a_uv = acc(UV, g.FLOAT, g.VEC2, g.ARRAY_BUFFER)
    a_idx = acc(Fi.reshape(-1), g.UNSIGNED_INT, g.SCALAR, g.ELEMENT_ARRAY_BUFFER)
    bv_img = add(img_bytes)

    gltf = g.GLTF2(
        asset=g.Asset(generator="Burun3D", version="2.0"),
        scene=0, scenes=[g.Scene(nodes=[0])], nodes=[g.Node(mesh=0, name="head")],
        meshes=[g.Mesh(name="head", primitives=[g.Primitive(
            attributes=g.Attributes(POSITION=a_pos, NORMAL=a_nrm, TEXCOORD_0=a_uv), indices=a_idx, material=0)])],
        materials=[g.Material(name="skin", pbrMetallicRoughness=g.PbrMetallicRoughness(
            baseColorTexture=g.TextureInfo(index=0), metallicFactor=0.0, roughnessFactor=0.8), doubleSided=False)],
        textures=[g.Texture(source=0, sampler=0)],
        samplers=[g.Sampler(magFilter=g.LINEAR, minFilter=g.LINEAR_MIPMAP_LINEAR, wrapS=g.CLAMP_TO_EDGE, wrapT=g.CLAMP_TO_EDGE)],
        images=[g.Image(bufferView=bv_img, mimeType="image/jpeg")],
        accessors=accessors, bufferViews=views, buffers=[g.Buffer(byteLength=offset)],
    )
    gltf.set_binary_blob(b"".join(blobs))
    path.parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(str(path))
    return {"glb_vertices": int(V.shape[0]), "faces": int(F.shape[0]), "glb_to_flame": g2f.astype(int).tolist(),
            "bytes": path.stat().st_size}


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
