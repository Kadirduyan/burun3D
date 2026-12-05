#!/usr/bin/env bash
# Iki gelistirme kisisini sirayla, 5 dk sinirla ve log'a yazarak calistirir; ozet metrikleri basar.
# Kullanim: bash tools/dev_both.sh <etiket>
cd "$(dirname "$0")/.." || exit 1
TAG=${1:-run}
for k in 1 2; do
  s=$(date +%s)
  timeout 300 .venv/Scripts/python.exe tools/run_folder.py data/dev/kisi$k --person kisi$k > logs/${TAG}_kisi$k.log 2>&1
  rc=$?
  echo "kisi$k exit $rc $(( $(date +%s)-s ))s  (log: logs/${TAG}_kisi$k.log)"
  grep "Asama sureleri\|TOPLAM\|GPU tepe\|Asama tepe\|VGGT:\|Traceback" logs/${TAG}_kisi$k.log
  S=$(ls -d sessions/kisi$k/*/ | tail -1)
  .venv/Scripts/python.exe -I tools/metrics_summary.py "$S"
done
