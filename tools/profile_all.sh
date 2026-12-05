#!/usr/bin/env bash
# Son Kisi 1/2 oturumlarinda profil acilarini foto ile karsilastirir (tools/profile_angles.py).
cd "$(dirname "$0")/.." || exit 1
S1=$(ls -d sessions/kisi1/*/ | tail -1); S2=$(ls -d sessions/kisi2/*/ | tail -1)
for a in "$S1|data/dev/kisi1/WhatsApp Image 2026-12-05 at 16.25.54.jpeg|left90" "$S1|data/dev/kisi1/WhatsApp Image 2026-12-05 at 16.25.54 (1).jpeg|right90" "$S2|data/dev/kisi2/WhatsApp Image 2026-12-05 at 16.27.15 (3).jpeg|left90" "$S2|data/dev/kisi2/WhatsApp Image 2026-12-05 at 16.27.15 (1).jpeg|right90"; do
  IFS='|' read -r s p v <<< "$a"
  timeout 120 .venv/Scripts/python.exe tools/profile_angles.py "$s" "$p" "$v" 2>/dev/null | grep -v "gorsel"
done
