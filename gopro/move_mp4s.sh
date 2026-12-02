#!/bin/bash
# Move the 10 full GoPro videos (calibration take 8 + jerboa take 7) into jerb/<camera>/.
# Looks anywhere under ~/Downloads (except inside jerb/), accepts GX or GH names, any letter case.
# Usage:  cd ~/Downloads && bash move_mp4s.sh

cd ~/Downloads || exit 1
mkdir -p jerb

# camera  file-number(s)        take 8 = calibration, take 7 = jerboa trial 1
want="GoPro1:010517 GoPro1:010516
Goropro2:010038 Goropro2:010037
G3:010755 G3:010754
G4:010042 G4:010041
G5:012544 G5:012543"

missing=0
for pair in $want; do
  cam=${pair%%:*}; num=${pair##*:}
  mkdir -p "jerb/$cam"
  # already in place?
  if ls "jerb/$cam"/G[XHxh]"$num".[Mm][Pp]4 >/dev/null 2>&1; then
    echo "ok       $cam  G?$num.MP4 (already there)"; continue
  fi
  f=$(find . -path ./jerb -prune -o -type f \( -iname "GX$num.MP4" -o -iname "GH$num.MP4" \) -print | head -1)
  if [ -n "$f" ]; then
    mv "$f" "jerb/$cam/" && echo "moved    $cam  $(basename "$f")"
  else
    echo "MISSING  $cam  GX$num.MP4 (or GH$num.MP4) - not found under ~/Downloads"; missing=$((missing+1))
  fi
done

echo
if [ $missing -eq 0 ]; then echo "All 10 videos are in jerb/."; else echo "$missing video(s) missing - download them, then run this again."; fi
ls -lh jerb/*/*.[Mm][Pp]4 2>/dev/null
