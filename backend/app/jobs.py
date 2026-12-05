"""Is kuyrugu: Kisi 1 -> 2 -> 3, GPU'da tek is parcacigi ile SIRAYLA.

Her is bir oturum klasorune yazar: sessions/<kisi>/<zaman>/
  inputs/      yuklenen fotograflar + video
  quality.json fotograf kontrol sonucu
  video/       videodan secilen kareler (varsa)
  job.json     durum, asama sureleri, sonuc
Asamalar STAGES listesinde; sonraki adimlar (fit, doku, GLB) buraya eklenir.
"""
from __future__ import annotations

import csv
import json
import queue
import re
import threading
import time
import traceback
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from .config import BENCH_DIR, SESSIONS


def safe_person(name: str) -> str:
    """'Kişi 1' -> 'kisi1'. Dosya yolunda yalniz [a-z0-9_-]."""
    tr = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    s = unicodedata.normalize("NFKD", (name or "kisi").translate(tr)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9_-]+", "", s.lower())
    return s[:32] or "kisi"


@dataclass
class Job:
    id: str
    person: str
    session_dir: Path
    created: float = field(default_factory=time.time)
    status: str = "queued"      # queued | running | done | failed
    stage: str = ""
    stage_index: int = 0
    sub_progress: float = 0.0   # asama ici ilerleme 0..1
    n_stages: int = 0
    started: Optional[float] = None
    finished: Optional[float] = None
    timings: dict[str, float] = field(default_factory=dict)
    result: dict = field(default_factory=dict)
    error: Optional[str] = None
    ctx: dict = field(default_factory=dict, repr=False)  # asamalar arasi bellek ici veri

    @property
    def elapsed(self) -> float:
        """Yuklemeden (created) bu yana gecen sure - ekrandaki sayac bununla ayni."""
        end = self.finished or time.time()
        return end - self.created

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "person": self.person,
            "session": str(self.session_dir.relative_to(SESSIONS)).replace("\\", "/"),
            "status": self.status,
            "stage": self.stage,
            "progress": round(min(1.0, (self.stage_index + self.sub_progress) / self.n_stages), 3) if self.n_stages else 0.0,
            "elapsed_s": round(self.elapsed, 2),
            "timings": {k: round(v, 3) for k, v in self.timings.items()},
            "result": self.result,
            "error": self.error,
        }

    def save(self) -> None:
        (self.session_dir / "job.json").write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


Stage = tuple[str, str, Callable[[Job], None]]  # (anahtar, Turkce ad, fonksiyon)


class JobManager:
    def __init__(self, stages: list[Stage], on_stage_end: Optional[Callable[[], None]] = None):
        self.stages = stages
        self.on_stage_end = on_stage_end  # orn. torch.cuda.empty_cache
        self.jobs: dict[str, Job] = {}
        self.q: "queue.Queue[str]" = queue.Queue()
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._run, name="gpu-worker", daemon=True)
        self._worker.start()

    def new_session(self, person: str) -> Job:
        person = safe_person(person)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        d = SESSIONS / person / stamp
        (d / "inputs").mkdir(parents=True, exist_ok=True)
        job = Job(id=uuid.uuid4().hex[:12], person=person, session_dir=d, n_stages=len(self.stages))
        with self._lock:
            self.jobs[job.id] = job
        return job

    def submit(self, job: Job) -> None:
        job.save()
        self.q.put(job.id)

    def get(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def queue_position(self, job_id: str) -> int:
        waiting = [j for j in self.jobs.values() if j.status == "queued"]
        waiting.sort(key=lambda j: j.created)
        ids = [j.id for j in waiting]
        return ids.index(job_id) + 1 if job_id in ids else 0

    def _run(self) -> None:
        while True:
            job = self.jobs[self.q.get()]
            job.status, job.started = "running", time.time()
            try:
                for i, (key, name_tr, fn) in enumerate(self.stages):
                    job.stage, job.stage_index, job.sub_progress = name_tr, i, 0.0
                    job.save()
                    t = time.perf_counter()
                    fn(job)
                    job.timings[key] = time.perf_counter() - t
                    if self.on_stage_end:
                        self.on_stage_end()
                job.stage_index = len(self.stages)
                job.status, job.stage = "done", "Tamamlandı"
            except Exception as e:  # noqa: BLE001
                # kullaniciya donuk hatalar (NoFaceError gibi) teknik onek olmadan
                job.status = "failed"
                job.error = str(e) if type(e).__name__ == "NoFaceError" else f"{type(e).__name__}: {e}"
                (job.session_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            finally:
                job.finished = time.time()
                job.timings["total"] = job.finished - job.created
                job.ctx.clear()
                job.save()
                _bench_log(job)
                self.q.task_done()


def _bench_log(job: Job) -> None:
    """tools/bench/timings.csv: her isin asama sureleri (sunum + jüri sorusu 7 icin)."""
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    p = BENCH_DIR / "timings.csv"
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["zaman", "kisi", "oturum", "durum", "asama_sureleri_json"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), job.person, job.session_dir.name,
                    job.status, json.dumps({k: round(v, 3) for k, v in job.timings.items()})])
