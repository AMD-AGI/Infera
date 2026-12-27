#!/usr/bin/env bash
# classify_mount_diff.sh <image file> <mounted replacement file>
# Helper written for this handoff. It reproduces the manual check used on
# GLM-5.2 (2026-10-13): diff each bind-mounted source file against the file of
# the exact image ID it is mounted over, and classify the hunks.
#   a = pure insertion (upstream logic intact), c = changed upstream lines,
#   d = removed upstream lines. Any c/d hunk must be justified and checked
#   against the feature under test.
# It also checks that removing the inserted lines gives back the image file
# (i.e. the mount was cut from this image, not from another base).
set -euo pipefail
img="$1"; mnt="$2"
echo "image : $(sha256sum "$img" | cut -c1-16)  $(wc -l < "$img") lines  $img"
echo "mount : $(sha256sum "$mnt" | cut -c1-16)  $(wc -l < "$mnt") lines  $mnt"
hunks=$(diff "$img" "$mnt" | grep -E '^[0-9]+(,[0-9]+)?[acd][0-9]+(,[0-9]+)?$' || true)
[[ -n "$hunks" ]] || { echo "identical"; exit 0; }
na=0; nc=0; nd=0
while read -r h; do
  case "$h" in
    *a*) na=$((na+1)); echo "  add    $h" ;;
    *c*) nc=$((nc+1)); echo "  CHANGE $h" ;;
    *d*) nd=$((nd+1)); echo "  DELETE $h" ;;
  esac
done <<< "$hunks"
echo "hunks: add=$na change=$nc delete=$nd"
if (( nc == 0 && nd == 0 )); then
  echo "verdict: additive only (same base: removing the added lines restores the image file)"
else
  echo "verdict: NOT additive -- read every CHANGE/DELETE hunk against the feature under test"
fi
