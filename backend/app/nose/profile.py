"""Profil egrisinden anatomik noktalar (glabella, nasion, pronasale, columella tegeti, subnasale, labrale superius).

Ayni kural hem 3D modelde (orta cizgi koseleri, sagital duzlem) hem profil fotografinin siluetinde calisir; boylece
arayuzdeki acilar fotografla birebir ayni tanimla karsilastirilabilir (tools/profile_angles.py).

Girdi: profil egrisi = her yukseklikte (up, mm) en ondeki nokta (fwd, mm). Yukari +, ileri +.
  pronasale  : burun ucu ipucunun +-10 mm'sinde en ondeki nokta
  nasion     : glabella (ilk tahmin) - pronasale dogrusunun EN GERISINDE kalan nokta (gozler arasi en derin nokta)
  glabella   : nasionun 6-16 mm ustunde en ondeki nokta (kaslar arasi)
  subnasale  : pronasale - (ucun 30 mm alti) dogrusunun en gerisinde kalan nokta
  labrale sup: subnasalenin 8-18 mm altinda en ondeki nokta
  columella  : subnasaleden one-yukari cizilen alt teget dogrusunun degdigi nokta (columella tegeti)
Klinik normal araliklar: nazofrontal 115-135 derece, nazolabial 90-110 derece.
"""
from __future__ import annotations

import numpy as np


def front_curve(up: np.ndarray, fwd: np.ndarray, step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Nokta bulutu -> her `step` mm yukseklik kutusunda en ondeki nokta."""
    lo, hi = np.floor(up.min()), np.ceil(up.max())
    b = np.floor((up - lo) / step).astype(int)
    n = int(b.max()) + 1
    best = np.full(n, -np.inf)
    np.maximum.at(best, b, fwd)
    ok = np.isfinite(best)
    return (lo + (np.arange(n) + 0.5) * step)[ok], best[ok]


def _argmax_in(u, f, lo, hi):
    s = np.nonzero((u >= lo) & (u <= hi))[0]
    return int(s[np.argmax(f[s])]) if len(s) else None


def _deepest(u, f, i, j):
    """i, j arasindaki (yukseklikce) noktalardan i-j dogrusunun en gerisinde kalan."""
    lo, hi = sorted((u[i], u[j]))
    s = np.nonzero((u > lo) & (u < hi))[0]
    if not len(s):
        return None
    a = np.array([f[i], u[i]]); b = np.array([f[j], u[j]])
    d = b - a
    n = np.array([d[1], -d[0]]) / (np.linalg.norm(d) + 1e-12)     # dogru normali
    if n[0] > 0:            # "geri" yonu: fwd azalan
        n = -n
    depth = (np.stack([f[s], u[s]], 1) - a) @ n
    return int(s[np.argmax(depth)])


def profile_points(u: np.ndarray, f: np.ndarray, tip_hint: float, eye_up: float) -> dict[str, int]:
    """u, f: profil egrisi (mm). Donus: nokta adi -> egri indeksi."""
    o = np.argsort(u)
    u, f = u[o], f[o]
    prn = _argmax_in(u, f, tip_hint - 10, tip_hint + 10)
    g0 = _argmax_in(u, f, eye_up + 5, eye_up + 35)
    if prn is None or g0 is None:
        raise ValueError("profil egrisi yetersiz")
    # uc duzlugu (plato): en ondekine 0,3 mm yakin kutularin ortasi
    pl = np.nonzero((np.abs(u - u[prn]) <= 6) & (f >= f[prn] - 0.3))[0]
    prn = int(pl[len(pl) // 2])
    n = _deepest(u, f, g0, prn)
    # nasion goz hizasinin cok altina inmesin (burun sirti kemeri derin gorunebilir)
    if n is None or u[n] < eye_up - 12:
        n = _argmax_in(u, -f, eye_up - 12, eye_up + 15)
    g = _argmax_in(u, f, u[n] + 6, u[n] + 16)     # kaslar arasi (klinik: nasionun ~1 cm ustu)
    # subnasale: uc ile ust dudak ortasi (ucun ~30 mm alti) dogrusunun en gerisindeki nokta
    lip = int(np.argmin(np.abs(u - (u[prn] - 30))))
    sn = _deepest(u, f, prn, lip)
    if sn is None:
        sn = _argmax_in(u, -f, u[prn] - 20, u[prn] - 5)
    ls = _argmax_in(u, f, u[sn] - 18, u[sn] - 8)   # ust dudagin en ondeki noktasi
    if ls is None:
        ls = lip
    c = np.nonzero((u > u[sn]) & (u <= u[prn]) & (f > f[sn] + 1.0))[0]
    cm = int(c[np.argmin((u[c] - u[sn]) / (f[c] - f[sn]))]) if len(c) else prn
    idx = {"glabella": g, "nasion": n, "pronasale": prn, "columella_tan": cm, "subnasale": sn, "labrale_sup": ls}
    return {k: int(o[v]) for k, v in idx.items()}


def angle2(a, o, b) -> float:
    u, v = np.asarray(a, float) - o, np.asarray(b, float) - o
    return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12), -1, 1))))


def angles_from_curve(u, f, tip_hint, eye_up) -> tuple[dict, dict]:
    p = profile_points(u, f, tip_hint, eye_up)
    P = {k: np.array([f[i], u[i]]) for k, i in p.items()}
    return {"nasofrontal": angle2(P["glabella"], P["nasion"], P["pronasale"]),
            "nasolabial": angle2(P["columella_tan"], P["subnasale"], P["labrale_sup"])}, P
