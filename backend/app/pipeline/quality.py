"""Faz 1 / Adim 2 - Fotograf kalite ve poz kontrolu.

MediaPipe Face Landmarker (478 nokta + yuz donusum matrisi) ile yuz bulunur, yaw/pitch/roll
hesaplanir; Laplacian varyansi ile bulaniklik, yuz bolgesi parlakligi ile isik kontrol edilir.
Uyarilar teknik olmayan Turkce metinlerdir. "error" seviyesi akisi durdurur (kullanici
"yine de devam et" diyebilir), "warn" seviyesi yalniz bilgilendirir.

Yaw isaret kurali (yarisma raporu 6.1 cizimi): +45 / +90 = burun goruntunun SAGINA bakiyor.
"""
from __future__ import annotations

import io
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..config import MP_FACE_LANDMARKER

try:  # iPhone HEIC fotograflari
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover
    pass

# ---------------------------------------------------------------- gorunumler
VIEW_YAW = {"front": 0.0, "right45": 45.0, "left45": -45.0, "right90": 90.0, "left90": -90.0}
VIEW_LABEL_TR = {
    "front": "Ön fotoğraf",
    "right45": "Sağ çapraz (+45°)",
    "left45": "Sol çapraz (−45°)",
    "right90": "Sağ profil (+90°)",
    "left90": "Sol profil (−90°)",
}
REQUIRED_VIEWS = ("front", "right45", "left45")
OPTIONAL_VIEWS = ("right90", "left90")
ALL_VIEWS = REQUIRED_VIEWS + OPTIONAL_VIEWS

# ---------------------------------------------------------------- esikler
# (gelistirme setiyle ayarlanacak; degisiklikleri docs/notlar.md'ye yaz)
DETECT_MAX_SIDE = 1280      # tespit bu boyuta kucultulmus kopyada yapilir
MIN_SIDE = 480              # bundan kucuk fotograf -> uyari
SHARP_CROP_H = 256          # keskinlik, yuz kirpimi bu yukseklige olceklenip olculur
SHARP_ERROR = 25.0          # Laplacian varyansi < bu -> bulanik (hata)
SHARP_WARN = 60.0           # < bu -> biraz bulanik (uyari)
DARK_ERROR, DARK_WARN = 45.0, 75.0
BRIGHT_WARN = 205.0
UNEVEN_WARN = 45.0          # yuzun sol/sag yarisi parlaklik farki (yalniz on foto)
FACE_FRAC_WARN = 0.25       # yuz yuksekligi / foto yuksekligi
PITCH_WARN, ROLL_WARN = 20.0, 15.0
PROFILE_MIN = 52.0          # |yaw| >= bu -> profil sayilir (gercek veride 90 derece profil ~61-64 olculdu)
FRONT_MAX = 20.0            # |yaw| < bu -> on
STEEP_PITCH = 30.0          # |pitch| > bu -> alttan/ustten cekim: on/capraz yuvasina konmaz (on yerine gecmesin)


# ---------------------------------------------------------------- yardimcilar
class ImageDecodeError(ValueError):
    pass


def load_image_bytes(data: bytes) -> np.ndarray:
    """Byte -> BGR uint8. EXIF yonunu uygular (telefon fotograflari), HEIC destekler."""
    try:
        im = Image.open(io.BytesIO(data))
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise ImageDecodeError(f"Dosya resim olarak açılamadı ({type(e).__name__})") from e
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def read_focal35(data: bytes) -> Optional[float]:
    """EXIF'ten 35 mm esdeger odak (mm). Yoksa FocalLength * olcek tahmini yapilmaz -> None.
    WhatsApp gibi uygulamalar EXIF'i siler; o zaman fit 26 mm varsayimiyla baslar ve odagi kestirir."""
    try:
        ex = Image.open(io.BytesIO(data)).getexif()
        sub = ex.get_ifd(0x8769) if ex else {}
        f35 = sub.get(41989)
        if f35 and 10 <= float(f35) <= 200:
            return float(f35)
    except Exception:  # noqa: BLE001
        pass
    return None


def load_image_path(path: str | Path) -> np.ndarray:
    return load_image_bytes(Path(path).read_bytes())


def sharpness(gray: np.ndarray, bbox: Optional[tuple[int, int, int, int]] = None) -> float:
    """Laplacian varyansi. bbox verilirse yuz kirpimi sabit yukseklige olceklenir (olcekten bagimsiz)."""
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        gray = gray[y0:y1, x0:x1]
    if gray.size == 0:
        return 0.0
    h, w = gray.shape[:2]
    s = SHARP_CROP_H / max(h, 1)
    gray = cv2.resize(gray, (max(1, round(w * s)), SHARP_CROP_H),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pose_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    """MediaPipe yuz donusum matrisi -> (yaw, pitch, roll) derece.

    Kamera uzayi OpenGL: x saga, y yukari, z izleyiciye. Kanonik yuzde burun +z'ye bakar.
    yaw > 0: burun goruntunun sagina; pitch > 0: burun yukari.
    """
    r = np.asarray(m, dtype=np.float64)[:3, :3]
    r = r / np.linalg.norm(r, axis=0, keepdims=True)  # olcegi at
    fwd, up = r[:, 2], r[:, 1]
    yaw = math.degrees(math.atan2(fwd[0], fwd[2]))
    pitch = math.degrees(math.atan2(fwd[1], math.hypot(fwd[0], fwd[2])))
    roll = math.degrees(math.atan2(-up[0], up[1]))
    return yaw, pitch, roll


def yaw_sign_2d(lm_px: np.ndarray) -> float:
    """Burun ucunun yuz genisligine gore yatay kaymasi (-1..1). Matris isaretini dogrulamak icin."""
    nose_x = lm_px[1, 0]
    xs = lm_px[:, 0]
    x0, x1 = float(xs.min()), float(xs.max())
    half = max((x1 - x0) / 2, 1e-6)
    return float(np.clip((nose_x - (x0 + x1) / 2) / half, -1, 1))


# ---------------------------------------------------------------- MediaPipe
@dataclass
class FaceDet:
    landmarks: np.ndarray            # (478, 3) piksel (x, y), z ~ piksel olcegi
    matrix: np.ndarray               # (4, 4)
    blendshapes: dict[str, float]
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 (orijinal goruntu pikseli)


class FaceAnalyzer:
    """Face Landmarker IMAGE modu. Is parcacigi guvenli degil -> kilitle kullanilir."""

    def __init__(self, model_path: str | Path = MP_FACE_LANDMARKER, num_faces: int = 2):
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} yok -> python tools/download_models.py")
        opts = vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=num_faces,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self._lock = threading.Lock()

    def close(self) -> None:
        self._lm.close()

    def detect(self, bgr: np.ndarray, max_side: int = DETECT_MAX_SIDE) -> list[FaceDet]:
        """Yuzleri buyukten kucuge sirali dondurur. Koordinatlar orijinal goruntu pikselidir."""
        import mediapipe as mp

        h, w = bgr.shape[:2]
        s = min(1.0, max_side / max(h, w))
        small = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr
        rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            res = self._lm.detect(img)

        faces = []
        for i, lms in enumerate(res.face_landmarks):
            pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], dtype=np.float32)
            x0, y0 = pts[:, 0].min(), pts[:, 1].min()
            x1, y1 = pts[:, 0].max(), pts[:, 1].max()
            bbox = (int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1)))
            mat = (np.array(res.facial_transformation_matrixes[i], dtype=np.float64)
                   if res.facial_transformation_matrixes else np.eye(4))
            bs = ({c.category_name: float(c.score) for c in res.face_blendshapes[i]}
                  if res.face_blendshapes else {})
            faces.append(FaceDet(pts, mat, bs, bbox))
        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        return faces


def estimate_pose(face: FaceDet) -> tuple[float, float, float, str]:
    """Matristen poz; isaret 2D burun kaymasiyla celisirse 2D'ye guvenilir."""
    yaw, pitch, roll = pose_from_matrix(face.matrix)
    r = yaw_sign_2d(face.landmarks)
    if abs(yaw) > 15 and abs(r) > 0.15 and np.sign(r) != np.sign(yaw):
        return -yaw, pitch, roll, "2d_override"
    return yaw, pitch, roll, "matrix"


# ---------------------------------------------------------------- kontrol
@dataclass
class PhotoCheck:
    view: str
    image_size: tuple[int, int]
    face_found: bool = False
    num_faces: int = 0
    yaw: Optional[float] = None
    pitch: Optional[float] = None
    roll: Optional[float] = None
    pose_source: str = ""
    sharpness: float = 0.0
    brightness: float = 0.0
    face_frac: float = 0.0
    warnings: list[dict] = field(default_factory=list)
    suggested_view: Optional[str] = None
    face: Optional[FaceDet] = None

    @property
    def ok(self) -> bool:
        return not any(w["level"] == "error" for w in self.warnings)

    def add(self, code: str, level: str, message: str) -> None:
        self.warnings.append({"code": code, "level": level, "message": message})

    def to_dict(self, include_landmarks: bool = False) -> dict:
        d = {
            "view": self.view,
            "label": VIEW_LABEL_TR.get(self.view, self.view),
            "ok": self.ok,
            "image_size": list(self.image_size),
            "face_found": self.face_found,
            "num_faces": self.num_faces,
            "yaw": None if self.yaw is None else round(self.yaw, 1),
            "pitch": None if self.pitch is None else round(self.pitch, 1),
            "roll": None if self.roll is None else round(self.roll, 1),
            "pose_source": self.pose_source,
            "sharpness": round(self.sharpness, 1),
            "brightness": round(self.brightness, 1),
            "face_frac": round(self.face_frac, 3),
            "warnings": self.warnings,
            "suggested_view": self.suggested_view,
        }
        if include_landmarks and self.face is not None:
            d["landmarks"] = self.face.landmarks.round(2).tolist()
            d["matrix"] = self.face.matrix.tolist()
            d["bbox"] = list(self.face.bbox)
        return d


def _expand(bbox, w, h, k=0.1):
    x0, y0, x1, y1 = bbox
    dx, dy = (x1 - x0) * k, (y1 - y0) * k
    return (int(max(0, x0 - dx)), int(max(0, y0 - dy)), int(min(w, x1 + dx)), int(min(h, y1 + dy)))


def _check_pose(c: PhotoCheck, view: str) -> None:
    yaw, exp = c.yaw, VIEW_YAW[view]
    label = VIEW_LABEL_TR[view]
    turn_hint = {
        "front": "Doğrudan kameraya bakın.",
        "right45": "Başınızı yaklaşık 45° çevirin; burun fotoğrafın sağ tarafına baksın.",
        "left45": "Başınızı yaklaşık 45° çevirin; burun fotoğrafın sol tarafına baksın.",
        "right90": "Tam yandan çekin; burun fotoğrafın sağ tarafına baksın.",
        "left90": "Tam yandan çekin; burun fotoğrafın sol tarafına baksın.",
    }[view]
    wrong = f"Bu fotoğrafta baş yaklaşık {yaw:+.0f}° dönük, {label} için yaklaşık {exp:+.0f}° bekleniyordu. {turn_hint}"

    if view == "front":
        if abs(yaw) > 25:
            c.add("pose_wrong", "error", wrong)
        elif abs(yaw) > 15:
            c.add("pose_off", "warn", f"Baş hafifçe yana dönük ({yaw:+.0f}°). {turn_hint}")
        return

    a = abs(yaw)
    same_side = np.sign(yaw) == np.sign(exp)
    if not same_side and a >= 20:
        other = {"right45": "left45", "left45": "right45", "right90": "left90", "left90": "right90"}[view]
        if abs(exp) == 45 and a > 65:
            other = "left90" if yaw < 0 else "right90"
        c.suggested_view = other
        c.add("pose_swapped", "error",
              f"Bu fotoğraf {VIEW_LABEL_TR[other]} gibi görünüyor. Sağ ve sol fotoğraflar yer değiştirmiş olabilir.")
        return
    if abs(exp) == 45:
        if 30 <= a < PROFILE_MIN and same_side:
            return
        if (20 <= a < 30 or PROFILE_MIN <= a <= 60) and same_side:
            c.add("pose_off", "warn", f"Açı ideal değil ({yaw:+.0f}°, hedef {exp:+.0f}°). {turn_hint}")
            return
        c.add("pose_wrong", "error", wrong)
    else:  # ±90  (MediaPipe gercek profilde yaw'i ~60-65 olcer -> esik 52)
        if a >= PROFILE_MIN and same_side:
            return
        if a >= 40 and same_side:
            c.add("pose_off", "warn", f"Profil tam yandan değil ({yaw:+.0f}°). {turn_hint}")
            return
        c.add("pose_wrong", "error", wrong)


def check_photo(bgr: np.ndarray, view: str, analyzer: FaceAnalyzer) -> PhotoCheck:
    if view not in VIEW_YAW:
        raise ValueError(f"bilinmeyen gorunum: {view}")
    h, w = bgr.shape[:2]
    c = PhotoCheck(view=view, image_size=(w, h))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    profile = view in OPTIONAL_VIEWS

    if min(h, w) < MIN_SIDE:
        c.add("low_res", "warn", f"Fotoğrafın çözünürlüğü düşük ({w}×{h}). Telefonun ana kamerasıyla çekin.")

    faces = analyzer.detect(bgr)
    c.num_faces = len(faces)
    if not faces:
        c.sharpness = sharpness(gray)
        c.brightness = float(gray.mean())
        if profile:
            c.add("no_face_profile", "warn",
                  "Profil fotoğrafında yüz noktaları bulunamadı (bu açıda olabilir). Fotoğraf yine de kullanılacak.")
        else:
            c.add("no_face", "error",
                  "Fotoğrafta yüz bulunamadı. Yüzünüz açık, iyi ışıkta ve kadrajın ortasında olacak şekilde tekrar çekin.")
        _check_light(c, gray, None, view)
        return c

    face = faces[0]
    c.face, c.face_found = face, True
    if len(faces) > 1:
        c.add("multi_face", "warn", "Fotoğrafta birden fazla yüz var; en büyük yüz kullanılacak.")

    c.yaw, c.pitch, c.roll, c.pose_source = estimate_pose(face)
    bbox = _expand(face.bbox, w, h)
    c.sharpness = sharpness(gray, bbox)
    fh = face.bbox[3] - face.bbox[1]
    c.face_frac = fh / h

    # keskinlik
    if c.sharpness < SHARP_ERROR:
        c.add("blur", "error", "Fotoğraf bulanık. Telefonu sabit tutun, yüze dokunup odaklayarak yeniden çekin.")
    elif c.sharpness < SHARP_WARN:
        c.add("blur_mild", "warn", "Fotoğraf biraz bulanık; daha net bir fotoğraf sonucu iyileştirir.")

    # yuz boyutu / kadraj
    if c.face_frac < FACE_FRAC_WARN:
        c.add("face_small", "warn", "Yüz kadrajda küçük kalmış. Biraz yaklaşın; yüz kadrajın büyük bölümünü kaplasın.")
    m = 2
    x0, y0, x1, y1 = face.bbox
    if x0 <= m or y0 <= m or x1 >= w - m or y1 >= h - m:
        c.add("face_cut", "warn", "Yüzün bir kısmı kadrajın dışında kalmış. Başın tamamı görünsün.")

    _check_light(c, gray, bbox, view)
    _check_pose(c, view)

    if abs(c.pitch) > PITCH_WARN:
        yon = "yukarı" if c.pitch > 0 else "aşağı"
        c.add("tilt_pitch", "warn", f"Baş {yon} eğik. Çene düz, kameraya karşıdan bakın.")
    if abs(c.roll) > ROLL_WARN:
        c.add("tilt_roll", "warn", "Baş yana yatık. Başınızı dik tutun.")

    bs = face.blendshapes
    if bs:
        if bs.get("jawOpen", 0) > 0.35:
            c.add("mouth_open", "warn", "Ağız açık görünüyor. Dudaklar kapalı, nötr ifade önerilir.")
        if (bs.get("mouthSmileLeft", 0) + bs.get("mouthSmileRight", 0)) / 2 > 0.5:
            c.add("smile", "warn", "Gülümsüyorsunuz. Nötr ifade burnu daha doğru verir.")
        if not profile and min(bs.get("eyeBlinkLeft", 0), bs.get("eyeBlinkRight", 0)) > 0.6:
            c.add("eyes_closed", "warn", "Gözler kapalı görünüyor.")
    return c


def _check_light(c: PhotoCheck, gray: np.ndarray, bbox, view: str) -> None:
    region = gray if bbox is None else gray[bbox[1]:bbox[3], bbox[0]:bbox[2]]
    c.brightness = float(region.mean()) if region.size else float(gray.mean())
    if c.brightness < DARK_ERROR:
        c.add("dark", "error", "Fotoğraf çok karanlık. Aydınlık bir yerde, yüzünüz ışığa dönük çekin.")
    elif c.brightness < DARK_WARN:
        c.add("dim", "warn", "Fotoğraf biraz karanlık; daha fazla ışık sonucu iyileştirir.")
    elif c.brightness > BRIGHT_WARN:
        c.add("bright", "warn", "Fotoğraf çok parlak/patlamış. Doğrudan güçlü ışıktan kaçının.")
    if bbox is not None and view == "front" and region.size:
        half = region.shape[1] // 2
        diff = abs(float(region[:, :half].mean()) - float(region[:, half:].mean()))
        if diff > UNEVEN_WARN:
            c.add("uneven_light", "warn", "Yüzün bir tarafı diğerinden çok daha karanlık. Işık önden ve eşit gelsin.")


def check_set(images: dict[str, Optional[np.ndarray]], analyzer: FaceAnalyzer) -> dict:
    """Tum fotograflari kontrol eder. images: gorunum -> BGR (yoksa None)."""
    views, missing = {}, []
    for v in REQUIRED_VIEWS:
        if images.get(v) is None:
            missing.append(v)
    for v in ALL_VIEWS:
        img = images.get(v)
        if img is not None:
            views[v] = check_photo(img, v, analyzer)
    errors = [(v, w) for v, c in views.items() for w in c.warnings if w["level"] == "error"]
    warns = [(v, w) for v, c in views.items() for w in c.warnings if w["level"] == "warn"]
    messages = [f"{VIEW_LABEL_TR[v]} eksik." for v in missing]
    messages += [f"{VIEW_LABEL_TR[v]}: {w['message']}" for v, w in errors + warns]
    return {
        "ok": not missing and not errors,
        "can_force": not missing,  # "yine de devam et" yalniz zorunlu fotolar varsa
        "missing": missing,
        "n_errors": len(errors) + len(missing),
        "n_warnings": len(warns),
        "messages": messages,
        "views": views,  # PhotoCheck nesneleri (JSON icin to_dict)
    }


def check_set_to_json(res: dict, include_landmarks: bool = False) -> dict:
    out = {k: v for k, v in res.items() if k != "views"}
    out["views"] = {v: c.to_dict(include_landmarks) for v, c in res["views"].items()}
    return out


# ---------------------------------------------------------------- otomatik gorunum atama
def profile_side_from_seg(cat: np.ndarray) -> Optional[float]:
    """Yuz bulunamayan profil: yuz derisi saca gore hangi taraftaysa burun o tarafa bakar. +1 sag, -1 sol."""
    from .seg import FACE_SKIN, HAIR

    ys_f, xs_f = np.nonzero(cat == FACE_SKIN)
    ys_h, xs_h = np.nonzero(cat == HAIR)
    if len(xs_f) < 500 or len(xs_h) < 500:
        return None
    return 1.0 if xs_f.mean() > xs_h.mean() else -1.0


def classify_view(c: PhotoCheck, side: Optional[float] = None) -> Optional[str]:
    """Olculen yaw'dan gorunum adi. Yuz yoksa ve side verildiyse profil kabul edilir."""
    if c.yaw is None:
        if side is None:
            return None
        return "right90" if side > 0 else "left90"
    a = abs(c.yaw)
    if a < FRONT_MAX:
        return "front"
    if a < PROFILE_MIN:
        return "right45" if c.yaw > 0 else "left45"
    return "right90" if c.yaw > 0 else "left90"


def auto_assign(images: list[tuple[str, np.ndarray]], analyzer: FaceAnalyzer, segmenter=None) -> dict:
    """Adsiz fotograflari gorunumlere dagitir. Ayni gorunume iki foto duserse beklenen aciya yakini kalir.

    Donus: {"views": {gorunum: (ad, bgr)}, "report": [{name, yaw, view, note}]}
    """
    cands, report = {}, []
    for name, img in images:
        c = check_photo(img, "front", analyzer)
        side = None
        if c.yaw is None and segmenter is not None:
            side = profile_side_from_seg(segmenter.categories(img))
        v = classify_view(c, side)
        steep = c.pitch is not None and abs(c.pitch) > STEEP_PITCH
        if steep:
            v = None   # alt/ust cekim (pitch ~40 derece) yaw'i ~0 oldugu icin on fotografi yerinden ediyordu
        pitch_pen = abs(c.pitch) if c.pitch is not None else 0.0
        score = 999.0 if v is None else (abs((c.yaw if c.yaw is not None else VIEW_YAW[v]) - VIEW_YAW[v])
                                         + 0.5 * pitch_pen)
        note = ("alttan/üstten çekim, kullanılmadı" if steep
                else "yüz noktası yok, siluetten profil" if (c.yaw is None and v) else "")
        report.append({"name": name, "yaw": None if c.yaw is None else round(c.yaw, 1), "view": v,
                       "pitch": None if c.pitch is None else round(c.pitch, 1), "note": note})
        if v is not None and (v not in cands or score < cands[v][0]):
            cands[v] = (score, name, img)
    return {"views": {v: (n, im) for v, (_, n, im) in cands.items()}, "report": report}
