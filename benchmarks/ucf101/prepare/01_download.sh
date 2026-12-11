#!/usr/bin/env bash
# ucf101 step 1/3 — download the two official archives linked on https://www.crcv.ucf.edu/data/UCF101.php (no
# account, no agreement) into the media root, and check every pinned size and sha256:
#
#   UCF101TrainTestSplits-RecognitionTask.zip        113 943 B   ucfTrainTestlist/: classInd.txt, train/testlist0{1,2,3}.txt
#   UCF101.rar                               6 932 971 618 B   UCF-101/<Class>/v_<Class>_g<GG>_c<CC>.avi, 13 320 clips
#
#   yavih bench prepare ucf101 01                         # into $(yavih config get ucf101.media_root)
#   ROOT=/path/to/datasets/ucf101 yavih bench prepare ucf101 01
#   CONNECTIONS=4 yavih bench prepare ucf101 01           # the RAR as 4 parallel byte ranges
#
# Needs curl and sha256sum. By default the RAR comes over one connection, resumed (`curl -C -`) after a drop and on
# the next run. The server serves HTTP ranges: CONNECTIONS=N fetches the RAR as N byte ranges in parallel, each
# resumed until complete, then concatenated. A file already present with the pinned size and sha256 is not
# downloaded again. Hashing the RAR reads 6.9 GB.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get ucf101.media_root)}"
CONNECTIONS="${CONNECTIONS:-1}"
BASE=https://www.crcv.ucf.edu/data/UCF101
mkdir -p "$ROOT"
cd "$ROOT"

# name  bytes  sha256
FILES="
UCF101TrainTestSplits-RecognitionTask.zip 113943 5c0d1a53b8ed364a2ac830a73f405e51bece7d98ce1254fd19ed4a36b224bd27
UCF101.rar 6932971618 ca8dfadb4c891cb11316f94d52b6b0ac2a11994e67a0cae227180cd160bd8e55
"

ok() { [ -f "$1" ] && [ "$(stat -c %s "$1")" = "$2" ] && echo "$3  $1" | sha256sum -c --quiet - >/dev/null 2>&1; }

ranged() {  # name url bytes: CONNECTIONS parallel byte ranges, each resumed until complete, then concatenated
  local name=$1 url=$2 bytes=$3 n=$CONNECTIONS chunk i
  chunk=$(( (bytes + n - 1) / n ))
  for i in $(seq 0 $((n - 1))); do
    (
      a=$((i * chunk)); b=$(( (i + 1) * chunk - 1 )); [ "$b" -ge "$bytes" ] && b=$((bytes - 1)); want=$((b - a + 1))
      for _ in $(seq 1 100); do
        have=$(stat -c %s "$name.part$i" 2>/dev/null || echo 0)
        [ "$have" -ge "$want" ] && exit 0
        curl -sSL --retry 5 -r $((a + have))-"$b" "$url" >> "$name.part$i" || sleep 5
      done
      exit 1
    ) &
  done
  wait
  local got=0
  for i in $(seq 0 $((n - 1))); do got=$((got + $(stat -c %s "$name.part$i" 2>/dev/null || echo 0))); done
  # an incomplete range is kept and resumed on the next run
  [ "$got" -eq "$bytes" ] || { echo "FAIL: $name: $got of $bytes B after retries; rerun the step to resume" >&2; exit 1; }
  for i in $(seq 0 $((n - 1))); do cat "$name.part$i"; done > "$name.tmp"
  rm -f "$name".part*
  mv "$name.tmp" "$name"
}

echo "$FILES" | while read -r name bytes sha; do
  [ -n "$name" ] || continue
  if ok "$name" "$bytes" "$sha"; then echo "=== $name present: size and sha256 ok"; continue; fi
  url="$BASE/$name"
  echo "=== $(date -Is) downloading $name ($bytes B)"
  if [ "$bytes" -gt 100000000 ] && [ "$CONNECTIONS" -gt 1 ]; then
    rm -f "$name"
    ranged "$name" "$url" "$bytes"
  else
    for _ in $(seq 1 50); do
      [ -f "$name" ] && [ "$(stat -c %s "$name")" -ge "$bytes" ] && break
      curl -sSL --retry 5 -C - -o "$name" "$url" || sleep 5
    done
  fi
  ok "$name" "$bytes" "$sha" || { echo "FAIL: $name: size $(stat -c %s "$name" 2>/dev/null || echo 0) B or its sha256 differs from the pinned $bytes B / $sha; delete it and rerun" >&2; exit 1; }
  echo "=== $name ok"
done
echo "=== $(date -Is) OK: the split archive and the RAR match their pinned sha256 in $ROOT"
