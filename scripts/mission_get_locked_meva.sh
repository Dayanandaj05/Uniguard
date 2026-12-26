#!/bin/sh
# Download the locked MEVA normal files (docs/build/locked_meva_normal.txt) and keep them at webcam quality (720p).
# Nothing is watched or scored here; Sprint 8 does that once, after PREREG_FINAL.md is committed.
out=cache/locked/meva_normal
mkdir -p "$out"
grep -v '^#' docs/build/locked_meva_normal.txt | while read -r path rest; do
  name=$(basename "$path" .avi)
  [ -s "$out/$name.mp4" ] && continue
  curl -sSfL --retry 10 --retry-all-errors -o "$out/.raw.avi" "https://mevadata-public-01.s3.amazonaws.com/$path" || { echo "FAILED $name"; continue; }
  ffmpeg -nostdin -y -loglevel error -i "$out/.raw.avi" -vf "scale=-2:720" -an -c:v libx264 -crf 26 -preset veryfast \
    -pix_fmt yuv420p "$out/.part.mp4" && mv "$out/.part.mp4" "$out/$name.mp4" || echo "FAILED $name"
  rm -f "$out/.raw.avi"
  echo "done $name"
done
echo ALL
