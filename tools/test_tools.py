"""12 burun aracinin otomatik dogrulamasi (F6/F14) — gercek bir oturumun yuzeyinde.

Kullanim: python tools/test_tools.py [oturum_klasoru]   (verilmezse sessions/kisi1 altindaki en son oturum)
Her aracin min ve max degerinde:
  dogruluk : kaydirici degeri = referans koselerde olculen degisim (tek kose: yer degistirme mm,
             iki kose: aralarindaki mesafe degisimi mm, donus: pivot etrafinda aci derece)
  yirtilma : ters donen ucgen sayisi 0 (normal yonu tersine donmez)
  simetri  : sablon ayna esleri arasinda yer degistirme farki < 0,25 mm (egrilik haric)
  sinir    : burun bolgesi (maske + 4 mm) disinda hareket yok (kok araci haric: tasarim geregi maske disinda)
  makul    : en buyuk yer degistirme <= 1,6 x |deger| mm (donus: uc 15 derecede < 12 mm)
Egrilik: %100'de burun asimetrisi azalmali.
Gecerse: "ARACLAR: TAMAM".
"""
from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json
import pickle

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.nose import regions  # noqa: E402
from backend.app.pipeline.flame import find_flame_files  # noqa: E402

MM = 0.001


def flips(V0, V1, F):
    def n(V):
        return np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a, b = n(V0), n(V1)
    ok = np.linalg.norm(a, axis=1) > 1e-14
    return int(((a * b).sum(1)[ok] < 0).sum())


def main() -> int:
    sess = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((ROOT / "sessions" / "kisi1").glob("2*"))[-1]
    files = find_flame_files()
    fl = pickle.load(open(files["model"], "rb"), encoding="latin1")
    masks = pickle.load(open(files["masks"], "rb"), encoding="latin1")
    F = np.asarray(fl["f"], np.int64)
    regions.set_template(np.asarray(fl["v_template"]))
    V = np.load(sess / "verts_flame.npy").astype(np.float64)
    nose = np.asarray(masks["nose"])
    tools, lm = regions.build_tools(V, nose, np.asarray(masks["face"]), F)
    mw = regions.mask_falloff(V, nose)
    region = mw > 0
    from scipy.spatial import cKDTree
    d, _ = cKDTree(V[region]).query(V)
    region = d < 4 * MM
    act = np.nonzero(mw > 0)[0]
    mir = regions.template_mirror(act)
    mir_l = np.searchsorted(act, mir)

    print(f"Oturum: {sess.parent.name}/{sess.name}")
    print(f"  {'arac':16s} {'deger':>7s} {'olculen':>8s} {'hata':>7s} {'ters':>5s} {'simetri':>8s} {'disari':>7s} {'en_buyuk':>9s}  sonuc")
    allok = True
    for tid, t in tools.items():
        for v in (t["min"], t["max"]):
            if not v:
                continue
            P = regions.apply_tools(V, tools, {tid: v})
            disp = np.linalg.norm(P - V, axis=1)
            if t["type"] == "rotate":
                r = t["ref"][0]
                ax = np.array(t["axis"]) / np.linalg.norm(t["axis"])
                a, b = V[r] - t["pivot"], P[r] - t["pivot"]
                a, b = a - (a @ ax) * ax, b - (b @ ax) * ax
                meas = np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))) * np.sign(v)
            elif t["unit"] == "%":
                meas = None
            elif len(t["ref"]) == 2:
                i, j = t["ref"]
                meas = (np.linalg.norm(P[i] - P[j]) - np.linalg.norm(V[i] - V[j])) / MM
            else:
                meas = disp[t["ref"][0]] / MM * np.sign(v)
            err = None if meas is None else abs(meas - v)
            fl_n = flips(V, P, F)
            dv = P[act] - V[act]
            sym = np.abs(dv[:, 0] + dv[mir_l][:, 0]).max() + np.abs(dv[:, 1:] - dv[mir_l][:, 1:]).max()
            sym_mm = None if tid == "deviation" else sym / MM
            outside = 0.0 if tid == "radix" else disp[~region].max() / MM
            biggest = disp.max() / MM
            limit = 12.0 if t["type"] == "rotate" else (99 if t["unit"] == "%" else 1.6 * abs(v))
            ok = ((err is None or err < 0.05) and fl_n == 0 and (sym_mm is None or sym_mm < 0.25)
                  and outside < 0.01 and biggest <= limit)
            allok &= ok
            print(f"  {tid:16s} {v:>7g} {'-' if meas is None else f'{meas:.3f}':>8s} "
                  f"{'-' if err is None else f'{err:.3f}':>7s} {fl_n:>5d} {'-' if sym_mm is None else f'{sym_mm:.3f}':>8s} "
                  f"{outside:>7.3f} {biggest:>9.2f}  {'TAMAM' if ok else 'SORUN'}")
    # egrilik: asimetri azalmali
    def asym(P):
        dv = P[act] * [-1, 1, 1] - P[mir]
        tdv = regions.TEMPLATE_V[act] * [-1, 1, 1] - regions.TEMPLATE_V[mir]
        return float(np.linalg.norm(dv - tdv, axis=1).mean() / MM)
    a0, a1 = asym(V), asym(regions.apply_tools(V, tools, {"deviation": 100}))
    dev_ok = a1 < 0.5 * a0
    allok &= dev_ok
    print(f"  egrilik: burun asimetrisi {a0:.3f} mm -> %100'de {a1:.3f} mm  {'TAMAM' if dev_ok else 'SORUN'}")
    out = sess / "validation" / "tools_test.json"
    out.write_text(json.dumps({"ok": bool(allok), "asym_before_mm": a0, "asym_after_mm": a1}), encoding="utf-8")
    print(f"ARACLAR: {'TAMAM' if allok else 'SORUN'}")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
