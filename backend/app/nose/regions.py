"""Burun landmarklari + 12 burun aracinin yer degistirme tabanlari (hizalanmis FLAME uzayinda).

Kanonik eksenler (align.py sonrasi): x = kisinin soluna, y = yukari, z = ileri; metre.
Her arac kaydirici DEGERI BASINA bir alan tanimlar:
  linear : p' = p + deger * d(p)                (d metre / birim)
  rotate : p' = pivot + Rot(eksen, deger*w(p)) (p - pivot)   (derece)
Tum agirliklar burun maskesi sinirinda 0'a iner (yirtilma/basamak olmaz). Referans noktada w = 1,
boylece kaydiricidaki mm/derece modelde birebir uygulanir (test: tools/test_step3.py).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

MM = 0.001


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def radial(P: np.ndarray, c: np.ndarray, r: float) -> np.ndarray:
    d = np.linalg.norm(P - c, axis=1)
    return smoothstep(1 - d / r)


# ------------------------------------------------------------------ landmarklar
def nose_landmarks(V: np.ndarray, nose_idx: np.ndarray, face_idx: np.ndarray) -> dict[str, np.ndarray]:
    N = V[nose_idx]
    Fv = V[face_idx]
    mid_n = nose_idx[np.abs(N[:, 0]) < 3 * MM]
    tip = V[mid_n[np.argmax(V[mid_n, 2])]]

    mid_f = face_idx[np.abs(Fv[:, 0]) < 3 * MM]
    Mf = V[mid_f]
    # nasion: goz hizasi civari (y ~ 0, orijin goz ortasi), orta cizgide en geride
    sel = mid_f[(Mf[:, 1] > -12 * MM) & (Mf[:, 1] < 15 * MM) & (Mf[:, 2] > tip[2] - 45 * MM)]
    nasion = V[sel[np.argmin(V[sel, 2])]] if sel.size else tip + np.array([0, 35 * MM, -20 * MM])
    # subnasale: ucun altinda, ust dudaga kadar orta cizgide en geride
    # pencere uctan 5-18 mm asagi: 25 mm'de Kisi 2'de dudak (uctan 23 mm asagi) seciliyordu
    sel = mid_f[(Mf[:, 1] < tip[1] - 5 * MM) & (Mf[:, 1] > tip[1] - 18 * MM) & (Mf[:, 2] > tip[2] - 30 * MM)]
    subnasale = V[sel[np.argmin(V[sel, 2])]] if sel.size else tip + np.array([0, -15 * MM, -15 * MM])

    low = nose_idx[N[:, 1] < tip[1] + 3 * MM]
    alar_l = V[low[np.argmax(V[low, 0])]]
    alar_r = V[low[np.argmin(V[low, 0])]]
    near_tip = nose_idx[np.linalg.norm(N - tip, axis=1) < 9 * MM]
    tip_l = V[near_tip[np.argmax(V[near_tip, 0])]]
    tip_r = V[near_tip[np.argmin(V[near_tip, 0])]]

    # sirt: nasion -> uc dogrusu ustunde en one cikan orta cizgi noktasi (kemer)
    axis = tip - nasion
    L = np.linalg.norm(axis)
    ax = axis / L
    Mn = V[mid_n]
    s = (Mn - nasion) @ ax / L
    perp = np.cross(ax, [1.0, 0, 0])                          # sirt normali (yukari-ileri)
    if perp[2] < 0:
        perp = -perp
    h = (Mn - nasion) @ perp
    ok = (s > 0.15) & (s < 0.8)
    hump = Mn[ok][np.argmax(h[ok])] if ok.any() else nasion + 0.5 * axis
    # uc ustu: uctan ~7 mm yukari, sirtta
    supr = Mn[(s > 0.7) & (s < 0.95)]
    supratip = supr[np.argmin(np.abs(np.linalg.norm(supr - tip, axis=1) - 7 * MM))] if len(supr) else tip - 0.12 * axis
    columella = (tip + subnasale) / 2
    return {"pronasale": tip, "nasion": nasion, "subnasale": subnasale, "alar_l": alar_l, "alar_r": alar_r,
            "tip_l": tip_l, "tip_r": tip_r, "hump": hump, "supratip": supratip, "columella": columella}


def measure_vertices(V: np.ndarray, lm: dict, face_idx: np.ndarray) -> dict[str, int]:
    """Olcum cizgileri icin FLAME kose indeksleri (araclarla birlikte hareket ederler)."""
    def near(p):
        return int(np.argmin(np.linalg.norm(V - p, axis=1)))

    Fv = V[face_idx]
    mid = face_idx[np.abs(Fv[:, 0] - lm["nasion"][0]) < 3 * MM]
    M = V[mid]
    # glabella: nasionun ~12-18 mm ustunde orta cizgide en onde
    g = mid[(M[:, 1] > lm["nasion"][1] + 10 * MM) & (M[:, 1] < lm["nasion"][1] + 20 * MM)]
    glabella = int(g[np.argmax(V[g, 2])]) if g.size else near(lm["nasion"] + [0, 15 * MM, 4 * MM])
    # ust dudak (labrale superius): subnasalenin 6-16 mm altinda orta cizgide en onde
    u = mid[(M[:, 1] < lm["subnasale"][1] - 4 * MM) & (M[:, 1] > lm["subnasale"][1] - 16 * MM)]
    labrale = int(u[np.argmax(V[u, 2])]) if u.size else near(lm["subnasale"] + [0, -10 * MM, 3 * MM])
    out = {k: near(lm[k]) for k in ("nasion", "pronasale", "subnasale", "alar_l", "alar_r", "tip_l", "tip_r",
                                    "columella", "hump", "supratip")}
    out.update({"glabella": glabella, "labrale_sup": labrale})
    # anatomik profil noktalari (nose/profile.py): fotograf siluetiyle AYNI kural. Eski tanim nazofrontal ~151,
    # nazolabial ~145 veriyordu (nasion yeterince derin degil, nazolabialde columella yerine uc kullaniliyordu).
    try:
        from .profile import profile_points

        midv = np.unique(np.concatenate([mid, np.asarray(lm.get("_nose_mid", []), int)]))
        up, fw = V[midv, 1] * 1000.0, V[midv, 2] * 1000.0
        b = np.floor(up - up.min()).astype(int)
        order = np.lexsort((fw, b))                  # her kutuda en ondeki (son eleman)
        last = np.r_[b[order][1:] != b[order][:-1], True]
        cv = midv[order[last]]
        pp = profile_points(V[cv, 1] * 1000.0, V[cv, 2] * 1000.0, float(lm["pronasale"][1]) * 1000.0, 0.0)
        out.update({k: int(cv[i]) for k, i in pp.items()})
    except Exception:  # noqa: BLE001  (eski tanimlar kalir)
        out["columella_tan"] = out["columella"]
    return out


def mask_falloff(V: np.ndarray, nose_idx: np.ndarray, width: float = 5 * MM) -> np.ndarray:
    """Burun maskesi icinde 1, sinira dogru 0. Maske disi 0. (V,)"""
    inside = np.zeros(len(V), bool)
    inside[nose_idx] = True
    tree = cKDTree(V[~inside])
    d, _ = tree.query(V[nose_idx])
    w = np.zeros(len(V))
    w[nose_idx] = smoothstep(d / width)
    return w


def mirror_map(V: np.ndarray, idx: np.ndarray, xc: float = 0.0) -> np.ndarray:
    """idx kumesindeki her kose icin x = xc duzlemine gore aynasina en yakin kose (ayni kume icinden)."""
    P = V[idx]
    tree = cKDTree(P)
    Q = P.copy()
    Q[:, 0] = 2 * xc - Q[:, 0]
    _, j = tree.query(Q)
    return idx[j]


# FLAME sablonu (simetrik topoloji): ayna esleri buradan alinir. Oturum yuzeyinde en yakin kose aramasi kisinin
# asimetrisiyle +-1 mm gurultu katiyor, egrilik araci asimetriyi BUYUTUYORDU (0,49 -> 1,08 mm).
TEMPLATE_V: np.ndarray | None = None
SMOOTH_ITERS = 6     # arac alanlarinin mesh uzerinde Laplacian yumusatmasi (ince yapilarda katlanma olmasin)


def set_template(v_template: np.ndarray) -> None:
    global TEMPLATE_V
    TEMPLATE_V = np.asarray(v_template, np.float64)


def template_mirror(idx: np.ndarray) -> np.ndarray:
    """Sablon uzerinde x=0'a gore ayna esi (ayni kume icinden)."""
    T = TEMPLATE_V[idx]
    _, j = cKDTree(T).query(T * [-1.0, 1.0, 1.0])
    return idx[j]


def _smoother(act: np.ndarray, faces: np.ndarray | None, n: int):
    """Aktif bolge disi 0 kabul edilerek komsu ortalamasi (siniri 0'a baglar). faces yoksa birim."""
    if faces is None or n <= 0:
        return lambda w: w
    from scipy.sparse import coo_matrix

    loc = -np.ones(int(faces.max()) + 1, np.int64)
    loc[act] = np.arange(len(act))
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    a, b = loc[e[:, 0]], loc[e[:, 1]]
    deg = np.bincount(np.r_[e[:, 0], e[:, 1]], minlength=len(loc))[act].astype(np.float64)
    ok = (a >= 0) & (b >= 0)
    A = coo_matrix((np.ones(2 * ok.sum()), (np.r_[a[ok], b[ok]], np.r_[b[ok], a[ok]])), shape=(len(act),) * 2).tocsr()

    def f(w):
        w = np.asarray(w, np.float64)
        for _ in range(n):
            w = 0.5 * w + 0.5 * (A @ w) / np.maximum(deg, 1)
        return w
    return f


# ------------------------------------------------------------------ araclar
TOOLS_SPEC = [
    # id, Turkce ad, birim, min, max, referans gorunum, temel mi
    ("hump", "Burun sırtı kemeri", "mm", -4, 2, "right90", True),
    ("tip_projection", "Burun ucu çıkıklığı", "mm", -4, 4, "right90", True),
    ("tip_rotation", "Burun ucu kalkıklığı", "°", -15, 15, "right90", True),
    ("tip_width", "Burun ucu genişliği", "mm", -3, 1, "bottom", True),
    ("alar_base", "Kanat tabanı genişliği", "mm", -4, 2, "bottom", True),
    ("dorsum_width", "Burun sırtı genişliği", "mm", -2, 2, "front", True),
    ("radix", "Burun kökü", "mm", -3, 3, "right90", False),
    ("length", "Burun uzunluğu", "mm", -5, 5, "right90", False),
    ("columella", "Delikler arası köprü", "mm", -3, 3, "right90", False),
    ("alar_flare", "Kanat açıklığı", "mm", -2, 2, "bottom", False),
    ("deviation", "Eğrilik düzeltme", "%", 0, 100, "front", False),
    ("supratip", "Uç üstü çukurluğu", "mm", -2, 2, "right45", False),
]


def _lateral(P, xw, xc=0.0):
    """x'e gore isaretli 0..1 rampa: burun orta cizgisinde (xc) 0, |x-xc|>=xw'de +-1 (simetrik genislik)."""
    return np.clip((P[:, 0] - xc) / max(xw, 1e-4), -1, 1)


def build_tools(V: np.ndarray, nose_idx: np.ndarray, face_idx: np.ndarray,
                faces: np.ndarray | None = None) -> tuple[dict, dict]:
    """Donus: (araclar, landmarklar). Tabanlar FLAME kose indeksli, seyrek."""
    lm = nose_landmarks(V, nose_idx, face_idx)
    mw = mask_falloff(V, nose_idx)
    act = np.nonzero(mw > 0)[0]
    P = V[act]
    m = mw[act]
    tip, nasion, sub = lm["pronasale"], lm["nasion"], lm["subnasale"]
    axis = tip - nasion
    Lax = np.linalg.norm(axis)
    ax = axis / Lax
    s = np.clip((P - nasion) @ ax / Lax, 0, 1)                 # kok 0 -> uc 1

    xc = float((lm["alar_l"][0] + lm["alar_r"][0]) / 2)   # burnun kendi orta cizgisi
    use_t = TEMPLATE_V is not None and len(TEMPLATE_V) == len(V)
    mir_g = template_mirror(act) if use_t else mirror_map(V, act, xc)
    smooth = _smoother(act, faces, SMOOTH_ITERS)
    loc = {int(g): i for i, g in enumerate(act)}
    mir_l = np.array([loc[int(g)] for g in mir_g])

    def sym(w):
        """Agirlik alanini ayna esiyle ortala -> sag/sol esit etki (egrilik haric)."""
        return 0.5 * (w + w[mir_l])

    def nearest(pt):
        return int(np.argmin(np.linalg.norm(P - pt, axis=1)))

    def lin(d: np.ndarray, ref: list[int], tol=1e-7):
        """d: (N,3) metre/birim. ref: olcum koseleri (yerel indeks) -> meta'ya global indeks."""
        keep = np.linalg.norm(d, axis=1) > tol
        return {"type": "linear", "idx": act[keep].tolist(), "d": np.round(d[keep] / MM, 6).tolist(),
                "scale": MM, "ref": [int(act[r]) for r in ref]}

    smooth_more = _smoother(act, faces, 4 * SMOOTH_ITERS)

    def peak(w, direction, extra=False):
        """Birim = bolgedeki EN BUYUK yer degistirme (ref = o kose)."""
        w = sym(smooth_more(w) if extra else smooth(w))
        j = int(np.argmax(w))
        return lin((w / max(w[j], 1e-9) * MM)[:, None] * direction, [j])

    def width(dx, l, r):
        """Birim = iki referans kose (sol l, sag r = l'nin aynasi) arasindaki x mesafesinin degisimi.
        Alan ayna esleriyle anti-simetriklestirilir: sag ve sol yan ESIT ve zit hareket eder."""
        dx = smooth(dx)
        dx = 0.5 * (dx - dx[mir_l])
        if dx[l] < 0:
            l = r
        r = int(mir_l[l])
        span = dx[l] - dx[r]
        if span < 1e-9:  # referanslar uygun degilse en dis iki kose
            l, r = int(np.argmax(dx)), int(np.argmin(dx))
            span = max(dx[l] - dx[r], 1e-9)
        return lin((dx / span * MM)[:, None] * [1.0, 0, 0], [l, r])

    tools = {}
    zf = np.array([0, 0, 1.0])
    # 1 kemer: sirt boyunca tepe, yanlara yumusak
    w = np.sin(np.pi * np.clip((s - 0.05) / 0.85, 0, 1)) ** 2 * np.exp(-(P[:, 0] / (7 * MM)) ** 2)
    tools["hump"] = peak(sym(w * (P[:, 1] > sub[1]) * m), zf)
    # 2 uc cikikligi
    tools["tip_projection"] = peak(sym(radial(P, tip, 13 * MM) * m), zf)
    # 3 uc kalkikligi: subnasale etrafinda x ekseninde donus (+ = yukari); uc noktasinda w = 1
    w = sym(radial(P, tip, 15 * MM) * m)
    j = int(np.argmax(w))
    w = w / max(w[j], 1e-9)
    keep = w > 1e-4
    tools["tip_rotation"] = {"type": "rotate", "idx": act[keep].tolist(), "w": np.round(w[keep], 5).tolist(),
                             "pivot": sub.tolist(), "axis": [-1.0, 0.0, 0.0], "ref": [int(act[j])]}
    # 4 uc genisligi
    xw = max(abs(lm["tip_l"][0] - lm["tip_r"][0]) / 2, 2 * MM)
    tools["tip_width"] = width(sym(radial(P, tip, 11 * MM) * m) * _lateral(P, xw, xc), nearest(lm["tip_l"]), nearest(lm["tip_r"]))
    # 5 kanat tabani
    xa = max(abs(lm["alar_l"][0] - lm["alar_r"][0]) / 2, 6 * MM)
    base_c = (lm["alar_l"] + lm["alar_r"]) / 2
    w = np.maximum(radial(P, lm["alar_l"], 11 * MM), radial(P, lm["alar_r"], 11 * MM))
    w = np.maximum(w, radial(P, base_c, xa) * 0.6) * m
    tools["alar_base"] = width(sym(w) * _lateral(P, xa * 0.8, xc), nearest(lm["alar_l"]), nearest(lm["alar_r"]))
    # 6 sirt genisligi
    w = np.sin(np.pi * np.clip((s - 0.1) / 0.75, 0, 1)) * (P[:, 1] > tip[1] + 3 * MM) * m
    dx = sym(w) * _lateral(P, 4 * MM, xc)
    tools["dorsum_width"] = width(dx, int(np.argmax(dx)), int(np.argmin(dx)))
    # 7 kok: nasion burun maskesinin disinda olabilir -> maskesiz yumusak radyal alan (sinirda 0, yirtilmaz)
    wr = radial(V, nasion, 10 * MM)
    kr = wr > 1e-4
    jr = int(np.argmax(wr))
    tools["radix"] = {"type": "linear", "idx": np.nonzero(kr)[0].tolist(),
                      "d": np.round(wr[kr, None] / wr[jr] * zf, 6).tolist(), "scale": MM, "ref": [jr]}
    # 8 uzunluk: uc burun ekseni boyunca, koke dogru azalir
    w = smoothstep(s) * np.maximum(radial(P, tip, 18 * MM), smoothstep(s)) * m
    # taban (subnasale / kanat tabani) sabit kalir: eksen one-asagi baktigindan +5 mm'de alt burun dudaga itilip
    # 35 ucgen katlaniyordu (tools/test_tools.py)
    w = w * np.maximum(smoothstep(np.clip((P[:, 1] - sub[1] - 4 * MM) / (14 * MM), 0, 1)),
                       smoothstep(np.clip((P[:, 2] - sub[2] - 2 * MM) / (8 * MM), 0, 1)))
    ax_s = np.array([0.0, ax[1], ax[2]]) / np.hypot(ax[1], ax[2])   # x bileseni yok: simetrik
    tools["length"] = peak(sym(w), ax_s)
    # 9 kolumella: + = asagi (yandan daha gorunur)
    tools["columella"] = peak(sym(radial(P, lm["columella"], 8 * MM) * (P[:, 1] < tip[1]) * m), np.array([0, -1.0, 0]))
    # 10 kanat acikligi: kanat lobulu (tabanin biraz ustu ve yani)
    w = np.maximum(radial(P, lm["alar_l"] + [0, 4 * MM, 2 * MM], 9 * MM),
                   radial(P, lm["alar_r"] + [0, 4 * MM, 2 * MM], 9 * MM)) * m
    dx = sym(w) * _lateral(P, xa * 0.7, xc)
    tools["alar_flare"] = width(dx, int(np.argmax(dx)), int(np.argmin(dx)))
    # 11 egrilik duzeltme: %100'de her kose ayna esinin ortalamasina gider (birim %)
    if use_t:   # hedef: sablon kadar simetrik (sablonun kendi kucuk asimetrisi cikarilir)
        mj = template_mirror(act)
        Pm = V[mj] * [-1, 1, 1] - (TEMPLATE_V[mj] * [-1, 1, 1] - TEMPLATE_V[act])
    else:
        Pm = V[mirror_map(V, act)] * [-1, 1, 1]   # egrilik: YUZ orta cizgisine (x=0) gore
    d = ((Pm - P) / 2) * m[:, None] / 100.0
    tools["deviation"] = {"type": "linear", "idx": act.tolist(), "d": np.round(d / MM, 6).tolist(), "scale": MM,
                          "ref": [int(act[nearest(tip)])]}
    # 12 uc ustu cukurlugu: + = daha cukur (geri)
    tools["supratip"] = peak(sym(radial(P, lm["supratip"], 6 * MM) * m), -zf)

    out = {}
    for tid, name, unit, lo, hi, view, basic in TOOLS_SPEC:
        t = tools[tid]
        if faces is not None and t["type"] == "linear":
            t = _unflip(V, faces, t, lo, hi)
        out[tid] = {"id": tid, "name": name, "unit": unit, "min": lo, "max": hi, "view": view,
                    "basic": basic, **t}
    return out, {k: v.tolist() for k, v in lm.items()}


def _unflip(V: np.ndarray, faces: np.ndarray, t: dict, lo: float, hi: float, iters: int = 30) -> dict:
    """Guvenlik agi: dogrusal arac uc degerlerinde (min/max) ucgen ters ceviriyorsa yalniz o ucgenlerin
    cevresinde (1 halka + ayna esleri) yer degistirmeyi yerel duzgunlestir. Olcum koseleri (ref) sabit:
    mm dogrulugu bozulmaz. (Kisi 1: 'uzunluk +5' kanat olugundaki 0,08 mm2 igne ucgeni ceviriyordu.)"""
    from scipy.sparse import coo_matrix

    idx = np.asarray(t["idx"], np.int64)
    if not len(idx):
        return t
    D = np.zeros_like(V)
    D[idx] = np.asarray(t["d"]) * t["scale"]
    refs = set(int(r) for r in t["ref"])
    F = np.asarray(faces, np.int64)
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    n = len(V)
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)

    def normals(X):
        return np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    n0 = normals(V)
    ok0 = np.linalg.norm(n0, axis=1) > 1e-14
    done = 0
    for it in range(iters):
        bad = np.zeros(len(F), bool)
        for v in (lo, hi):
            if v:
                bad |= ((n0 * normals(V + v * D)).sum(1) < 0) & ok0
        if not bad.any():
            break
        vs = np.zeros(n, bool)
        vs[F[bad].ravel()] = True
        vs |= (A @ vs.astype(np.float64)) > 0                 # 1 halka
        if TEMPLATE_V is not None and len(TEMPLATE_V) == n:
            vi = np.nonzero(vs)[0]
            vs[template_mirror(vi)] = True                     # simetri korunur
        for r in refs:
            vs[r] = False
        nb = (A @ D) / deg[:, None]
        D[vs] = 0.5 * D[vs] + 0.5 * nb[vs]
        done = it + 1
    keep = np.linalg.norm(D, axis=1) > 1e-7 * t["scale"]
    keep[list(refs)] = True
    t = dict(t)
    t["idx"] = np.nonzero(keep)[0].tolist()
    t["d"] = np.round(D[keep] / t["scale"], 6).tolist()
    if done:
        t["unflip_iters"] = done
    return t


def apply_tools(V: np.ndarray, tools: dict, values: dict[str, float]) -> np.ndarray:
    """Python referans uygulamasi (testler + pafta icin). Frontend ile ayni sira: linear'lar, sonra rotate."""
    out = V.copy()
    for tid, val in values.items():
        t = tools[tid]
        if t["type"] == "linear" and val and len(t["idx"]):
            out[np.array(t["idx"], dtype=np.int64)] += val * np.array(t["d"]) * t["scale"]
    for tid, val in values.items():
        t = tools[tid]
        if t["type"] == "rotate" and val and len(t["idx"]):
            idx = np.array(t["idx"], dtype=np.int64)
            w = np.array(t["w"])
            piv = np.array(t["pivot"])
            ax = np.array(t["axis"]) / np.linalg.norm(t["axis"])
            ang = np.radians(val) * w
            p = out[idx] - piv
            c, s_ = np.cos(ang)[:, None], np.sin(ang)[:, None]
            out[idx] = piv + p * c + np.cross(ax, p) * s_ + ax * (p @ ax)[:, None] * (1 - c)
    return out
