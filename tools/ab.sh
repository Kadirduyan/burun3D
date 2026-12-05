#!/bin/bash
# Kisi 1 ve 2'yi calistirir, sure + metrik + karsilastirma gorselleri. Kullanim: bash tools/ab.sh <etiket>
cd "$(dirname "$0")/.."
TAG=${1:-run}; OUT=logs/ab/$TAG; mkdir -p $OUT
for k in kisi1 kisi2; do
  timeout 300 .venv/Scripts/python.exe tools/run_folder.py data/dev/$k --person $k > $OUT/$k.log 2>&1
  S=$(ls -td sessions/$k/*/ | head -1)
  echo "== $k $S"
  .venv/Scripts/python.exe - "$S" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]+'meta.json',encoding='utf-8'))
i=m['info']; st=i.get('stages',{})
v=i.get('validation',{})
print("vram:", i.get('vram_peak_gb'), "vggt:", i.get('vggt',{}).get('used'))
print({k:v.get(k) for k in ('head_iou','sil_iou','nose_contour_mm','lmk_nose_rms_px','ssim_face','sharp_eyes','sharp_nose','sharp_ears')})
PY
  grep -hE "Asama sureleri|TOPLAM" $OUT/$k.log
  .venv/Scripts/python.exe tools/compare_view.py "$S" $OUT > /dev/null
done
