"""Faz 1 / Adim 2 - Videodan net kare secici.

Her N. kare (varsayilan 3) incelenir: yuz + yaw (MediaPipe) ve yuz bolgesinin keskinligi.
Aci kovalari oncelik sirasiyla doldurulur: once ±90 profil, sonra fotograflarin kapsamadigi
ara acilar (±67.5, ±22.5), en son ±45 ve 0. Her kovaya o aci araligindaki en net kare girer.
Sonuc 4-6 kare; yeterli net kare yoksa video_used=False ve akis fotograflarla devam eder.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .quality import FaceAnalyzer, _expand, estimate_pose, sharpness

DETECT_SIDE = 640          # tespit icin kucultulmus kare
MAX_SAMPLES = 150          # en fazla bu kadar kare incelenir (adim buna gore buyur)
MIN_FRAMES, MAX_FRAMES = 4, 6
SHARP_ABS_MIN = 20.0       # bunun altindaki kareler hic kullanilmaz
SHARP_REL_MIN = 0.5        # medyan keskinligin bu oranindan dusukler elenir
MIN_FACE_FRAC = 0.15

# (merkez aci, yari genislik) - oncelik sirasina gore
BINS = [
    # MediaPipe gercek profilde yaw'i ~60-65 olcer -> profil kovasi |yaw| >= 56
    (90.0, 34.0), (-90.0, 34.0),
    (22.5, 11.25), (-22.5, 11.25),     # fotograflarin kapsamadigi ara acilar
    (45.0, 11.25), (-45.0, 11.25),
    (0.0, 11.25),
]


@dataclass
class Candidate:
    frame_idx: int
    time_s: float
    yaw: float
    pitch: float
    sharpness: float
    face_frac: float
    image: np.ndarray = field(repr=False)
    landmarks: np.ndarray = field(repr=False)

    def info(self) -> dict:
        return {"frame_idx": self.frame_idx, "time_s": round(self.time_s, 2), "yaw": round(self.yaw, 1),
                "pitch": round(self.pitch, 1), "sharpness": round(self.sharpness, 1),
                "face_frac": round(self.face_frac, 3)}


@dataclass
class VideoSelection:
    video_used: bool
    frames: list[Candidate]
    total_frames: int
    fps: float
    duration_s: float
    sampled: int
    with_face: int
    step: int
    elapsed_s: float
    reason: str = ""

    @property
    def message(self) -> str:
        if self.video_used:
            return f"Videodan {len(self.frames)} net kare seçildi"
        return f"Video kullanılmadı: {self.reason}"

    def to_dict(self) -> dict:
        return {
            "video_used": self.video_used,
            "video_frames_used": len(self.frames) if self.video_used else 0,
            "message": self.message,
            "reason": self.reason,
            "frames": [c.info() for c in self.frames],
            "total_frames": self.total_frames,
            "fps": round(self.fps, 2),
            "duration_s": round(self.duration_s, 2),
            "sampled": self.sampled,
            "with_face": self.with_face,
            "step": self.step,
            "elapsed_s": round(self.elapsed_s, 2),
        }


def _bin_of(yaw: float) -> Optional[int]:
    for i, (c, hw) in enumerate(BINS):
        if abs(c) == 90.0:
            if np.sign(yaw) == np.sign(c) and abs(yaw) >= abs(c) - hw:
                return i
        elif abs(yaw - c) <= hw:
            return i
    return None


def _empty(reason, total, fps, sampled=0, with_face=0, step=3, t0=None) -> VideoSelection:
    return VideoSelection(False, [], total, fps, total / fps if fps else 0.0, sampled, with_face, step,
                          time.perf_counter() - t0 if t0 else 0.0, reason)


def select_frames(video_path: str | Path, analyzer: FaceAnalyzer, step: int = 3,
                  min_frames: int = MIN_FRAMES, max_frames: int = MAX_FRAMES) -> VideoSelection:
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return _empty("video dosyası açılamadı (desteklenen: mp4, mov, webm)", 0, 0.0, t0=t0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if total > 0:
        step = max(step, math.ceil(total / MAX_SAMPLES))

    best: dict[int, Candidate] = {}        # kova -> en net kare
    spare: list[tuple[float, int, Candidate]] = []  # kova disi en net 8 kare (min-heap)
    sharp_all: list[float] = []
    sampled = with_face = idx = 0
    try:
        while True:
            if idx % step:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            fi, idx = idx, idx + 1
            sampled += 1
            if sampled > MAX_SAMPLES * 2:  # kare sayisi bilinmeyen akislar icin emniyet
                break
            faces = analyzer.detect(frame, max_side=DETECT_SIDE)
            if not faces:
                continue
            f = faces[0]
            h, w = frame.shape[:2]
            face_frac = (f.bbox[3] - f.bbox[1]) / h
            if face_frac < MIN_FACE_FRAC:
                continue
            with_face += 1
            yaw, pitch, _, _ = estimate_pose(f)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sh = sharpness(gray, _expand(f.bbox, w, h))
            sharp_all.append(sh)
            if sh < SHARP_ABS_MIN:
                continue
            cand = Candidate(fi, fi / fps if fps else 0.0, yaw, pitch, sh, face_frac, frame, f.landmarks)
            b = _bin_of(yaw)
            if b is not None:
                if b not in best or sh > best[b].sharpness:
                    if b in best:  # eski en iyiyi yedeklere at
                        _push_spare(spare, best[b])
                    best[b] = cand
                else:
                    _push_spare(spare, cand)
            else:
                _push_spare(spare, cand)
    finally:
        cap.release()

    if total <= 0:
        total = idx
    if with_face == 0:
        return _empty("videoda yüz bulunamadı", total, fps, sampled, 0, step, t0)

    sharp_floor = max(SHARP_ABS_MIN, SHARP_REL_MIN * float(np.median(sharp_all)))
    chosen: list[Candidate] = []
    for b in range(len(BINS)):  # oncelik sirasi
        c = best.get(b)
        if c is not None and c.sharpness >= sharp_floor and len(chosen) < max_frames:
            chosen.append(c)
    if len(chosen) < min_frames:  # yedeklerden, acisi secilenlerden farkli olanlarla doldur
        pool = sorted([c for _, _, c in spare] + [c for b, c in best.items() if c not in chosen],
                      key=lambda c: -c.sharpness)
        for c in pool:
            if len(chosen) >= min_frames:
                break
            if c.sharpness >= sharp_floor and all(abs(c.yaw - o.yaw) >= 8.0 for o in chosen):
                chosen.append(c)

    if len(chosen) < min_frames:
        return VideoSelection(False, chosen, total, fps, total / fps if fps else 0.0, sampled, with_face, step,
                              time.perf_counter() - t0,
                              f"yeterince net ve farklı açıda kare yok ({len(chosen)}/{min_frames})")
    chosen.sort(key=lambda c: c.yaw)
    return VideoSelection(True, chosen, total, fps, total / fps if fps else 0.0, sampled, with_face, step,
                          time.perf_counter() - t0)


def _push_spare(heap: list, c: Candidate, keep: int = 8) -> None:
    item = (c.sharpness, c.frame_idx, c)
    if len(heap) < keep:
        heapq.heappush(heap, item)
    elif c.sharpness > heap[0][0]:
        heapq.heapreplace(heap, item)


def save_selection(sel: VideoSelection, out_dir: str | Path) -> list[Path]:
    """Secilen kareleri JPG olarak kaydeder (kayipsiza yakin kalite)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for c in sel.frames:
        p = out_dir / f"frame_{c.frame_idx:05d}_yaw{c.yaw:+04.0f}.jpg"
        ok, buf = cv2.imencode(".jpg", c.image, [cv2.IMWRITE_JPEG_QUALITY, 95])  # Unicode yol guvenli
        if ok:
            p.write_bytes(buf.tobytes())
        paths.append(p)
    return paths
