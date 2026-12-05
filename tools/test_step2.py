"""Faz 1 / Adim 2 dogrulamasi: kalite kontrol + video kare secici + FastAPI iskeleti.

Kullanim:
    python tools/test_step2.py                       # sentetik testler (yuz gerekmez)
    python tools/test_step2.py --photos <klasor>     # + gercek fotograflar
    python tools/test_step2.py --video <dosya.mp4>   # + gercek video

--photos klasorunde dosya adi gorunumu belirtir: front / right45 / left45 / right90 / left90
(orn. front.jpg, right45.heic). Adinda gorunum olmayan resimler yalniz poz olcumu icin yazdirilir.
Her satir [OK] ya da [X]; sonda ozet.
"""
from __future__ import annotations

import argparse
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.pipeline import quality, video  # noqa: E402

results: list[bool] = []


def check(name, fn):
    try:
        msg = fn()
        results.append(True)
        print(f"[OK] {name}" + (f"  -> {msg}" if msg else ""))
    except Exception as e:  # noqa: BLE001
        results.append(False)
        print(f"[X]  {name}  -> {type(e).__name__}: {e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos")
    ap.add_argument("--video")
    args = ap.parse_args()

    t = time.perf_counter()
    analyzer = quality.FaceAnalyzer()
    print(f"Face Landmarker yuklendi ({time.perf_counter() - t:.2f} s)\n")

    # ---------------------------------------------------------- sentetik
    rng = np.random.default_rng(0)

    def t_pose_math():
        def ry(deg):
            a = np.radians(deg)
            m = np.eye(4)
            m[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
            return m
        for d in (0, 30, -45, 80):
            yaw, pitch, roll = quality.pose_from_matrix(ry(d) * 1.7)  # olcek atilmali
            assert abs(yaw - d) < 1e-6 and abs(pitch) < 1e-6 and abs(roll) < 1e-6, (d, yaw)
        return "Ry(+45) -> yaw +45 (burun goruntunun sagina)"

    def t_sharpness():
        sharp = (np.indices((512, 512)).sum(0) // 8 % 2 * 255).astype(np.uint8)
        blur = cv2.GaussianBlur(sharp, (0, 0), 6)
        s1, s2 = quality.sharpness(sharp), quality.sharpness(blur)
        assert s1 > 10 * s2, (s1, s2)
        return f"net {s1:.0f} > bulanik {s2:.1f}"

    def t_no_face():
        img = (rng.random((720, 960, 3)) * 255).astype(np.uint8)
        c = quality.check_photo(img, "front", analyzer)
        codes = [w["code"] for w in c.warnings]
        assert not c.ok and "no_face" in codes, codes
        p = quality.check_photo(img, "right90", analyzer)
        assert p.ok and "no_face_profile" in [w["code"] for w in p.warnings]
        return f"on: {codes} | profil yalniz uyari"

    def t_dark():
        img = np.full((720, 960, 3), 15, np.uint8)
        c = quality.check_photo(img, "front", analyzer)
        codes = [w["code"] for w in c.warnings]
        assert "dark" in codes, codes
        return codes

    def t_missing():
        res = quality.check_set({"front": np.zeros((600, 600, 3), np.uint8)}, analyzer)
        assert res["missing"] == ["right45", "left45"] and not res["ok"] and not res["can_force"]
        return " | ".join(res["messages"][:2])

    def t_decode():
        ok, buf = cv2.imencode(".png", np.zeros((10, 20, 3), np.uint8))
        assert quality.load_image_bytes(buf.tobytes()).shape == (10, 20, 3)
        try:
            quality.load_image_bytes(b"bu bir resim degil")
        except quality.ImageDecodeError as e:
            return f"bozuk dosya -> '{e}'"
        raise AssertionError("bozuk dosya hata vermedi")

    def t_video_noface():
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "noise.mp4"
            vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
            for _ in range(90):
                vw.write((rng.random((480, 640, 3)) * 255).astype(np.uint8))
            vw.release()
            sel = video.select_frames(p, analyzer)
            d_ = sel.to_dict()
            assert not d_["video_used"] and d_["video_frames_used"] == 0 and d_["sampled"] == 30, d_
            return f"{d_['message']} ({d_['sampled']} kare incelendi, {d_['elapsed_s']} s)"

    def t_video_bins():
        assert video._bin_of(88) == 0 and video._bin_of(-62) == 1 and video._bin_of(20) == 2
        assert video._bin_of(2) == 6 and video._bin_of(-44) == 5 and video._bin_of(50) == 4
        return "aci kovalari dogru"

    def t_api():
        from fastapi.testclient import TestClient
        from backend.app.main import app

        with TestClient(app) as cl:
            h = cl.get("/api/health").json()
            assert h["warmup"].get("mediapipe_s") is not None, h
            ok, buf = cv2.imencode(".jpg", (rng.random((480, 640, 3)) * 255).astype(np.uint8))
            jpg = buf.tobytes()
            r = cl.post("/api/check", files={"front": ("f.jpg", jpg, "image/jpeg")})
            assert r.status_code == 200 and r.json()["missing"] == ["right45", "left45"], r.text
            files = {v: (f"{v}.jpg", jpg, "image/jpeg") for v in quality.REQUIRED_VIEWS}
            r = cl.post("/api/jobs", data={"person": "test"}, files=files)
            assert r.status_code == 422 and r.json()["check"]["can_force"], r.text
            r = cl.post("/api/jobs", data={"person": "test", "force": "true"}, files=files)
            assert r.status_code == 200, r.text
            jid = r.json()["job"]["id"]
            for _ in range(1200):
                j = cl.get(f"/api/jobs/{jid}").json()
                if j["status"] in ("done", "failed"):
                    break
                time.sleep(0.05)
            assert j["result"]["video_used"] is False, j
            if "pipeline" in h["errors"]:  # FLAME dosyalari yoksa model asamasi anlasilir hatayla durur
                assert j["status"] == "failed" and "3D akış hazır değil" in j["error"], j
            else:
                # sentetik test gorsellerinde yuz yok: gercek FLAME akisi modeli kuramaz, anlasilir Turkce hata verir
                assert j["status"] == "done" or (j["status"] == "failed" and "yüz bulunamadı" in j["error"]
                                                 and not j["error"].startswith("ValueError")), j
            assert cl.get(f"/api/jobs/{jid}/files/quality.json").status_code == 200
            assert cl.get(f"/api/jobs/{jid}/files/../../../CLAUDE.md").status_code == 404
            r = cl.post("/api/check", files={"front": ("x.txt", b"abc", "text/plain")})
            assert r.status_code == 400
            gpu = h.get("gpu", {}).get("name", "GPU yok")
            return f"health/check/jobs/files OK, oturum sessions/{j['session']} ({gpu})"

    check("Poz matematigi (yaw isareti)", t_pose_math)
    check("Bulaniklik olcumu", t_sharpness)
    check("Yuzsuz fotograf uyarisi", t_no_face)
    check("Karanlik fotograf uyarisi", t_dark)
    check("Eksik fotograf uyarisi", t_missing)
    check("Resim cozumleme / bozuk dosya", t_decode)
    check("Video: yuzsuz video -> fotograflarla devam", t_video_noface)
    check("Video: aci kovalari", t_video_bins)
    check("FastAPI uctan uca", t_api)

    # ---------------------------------------------------------- gercek veri
    if args.photos:
        print("\nGercek fotograflar:")
        for p in sorted(Path(args.photos).iterdir()):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}:
                continue
            view = next((v for v in quality.ALL_VIEWS if v in p.stem.lower()), None)
            img = quality.load_image_path(p)
            t = time.perf_counter()
            c = quality.check_photo(img, view or "front", analyzer)
            dt = (time.perf_counter() - t) * 1000
            yaw = "yuz yok" if c.yaw is None else f"yaw {c.yaw:+6.1f} pitch {c.pitch:+5.1f} ({c.pose_source})"
            durum = ("OK " if c.ok else "HATA") if view else "--"
            print(f"  [{durum}] {p.name:28s} {view or '?':8s} {yaw}  keskinlik {c.sharpness:6.1f}  "
                  f"parlaklik {c.brightness:5.1f}  yuz {c.face_frac:.2f}  {dt:.0f} ms")
            for w in c.warnings:
                print(f"         {w['level']:5s} {w['message']}")
    if args.video:
        print("\nGercek video:")
        sel = video.select_frames(args.video, analyzer)
        d = sel.to_dict()
        print(f"  {d['message']}  ({d['sampled']} kare incelendi, {d['with_face']} yuzlu, {d['elapsed_s']} s)")
        for f in d["frames"]:
            print(f"    kare {f['frame_idx']:5d}  t={f['time_s']:5.2f}s  yaw {f['yaw']:+6.1f}  keskinlik {f['sharpness']:.0f}")
        out = ROOT / "sessions" / "_test_video"
        video.save_selection(sel, out)
        print(f"  Kareler: {out}")

    ok = sum(results)
    print(f"\nSONUC: {ok}/{len(results)} gecti.")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
