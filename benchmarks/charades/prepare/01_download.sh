#!/usr/bin/env bash
# charades step 1/3 — download the official Charades v1 files from AI2's public bucket (linked on
# https://prior.allenai.org/projects/charades; no account, no form) into the media root, and check every pinned size
# and sha256:
#
#   Charades.zip                   3 519 822 B   annotations: Charades_v1_{train,test}.csv, Charades_v1_classes.txt,
#                                                Charades_v1_classify.m (the official scorer), README.txt, license.txt
#   Charades_v1_480.zip       16 339 546 533 B   Charades_v1_480/<id>.mp4, the 9 848 videos scaled to 480p
#
#   yavih bench prepare charades 01                         # into $(yavih config get charades.media_root)
#   ROOT=/path/to/datasets/charades yavih bench prepare charades 01
#   CONNECTIONS=4 yavih bench prepare charades 01           # the video archive as 4 parallel byte ranges
#
# Needs curl and sha256sum. By default the archive comes over one connection, resumed (`curl -C -`) after a drop
# and on the next run. The bucket serves HTTP ranges: CONNECTIONS=N fetches the archive as N byte ranges in
# parallel, each resumed until complete, then concatenated. A file already present with the pinned size and sha256
# is not downloaded again. Hashing the archive reads 16 GB. The licence (license.txt in Charades.zip) is AI2's
# non-commercial research licence: the data may not be redistributed.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get charades.media_root)}"
CONNECTIONS="${CONNECTIONS:-1}"
BASE=https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades
mkdir -p "$ROOT"
cd "$ROOT"

# name  bytes  sha256
FILES="
Charades.zip 3519822 c616913ef79c2ddde06d9c562eae57bb8901d459d7568a0d27bf09cbf33ae866
Charades_v1_480.zip 16339546533 6e8325ffe5d9247dc89cdb507f552927836b24c8565b691dee22e3828a8a73c7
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
echo "=== $(date -Is) OK: Charades.zip and Charades_v1_480.zip match their pinned sha256 in $ROOT; next: yavih bench prepare charades 02"
