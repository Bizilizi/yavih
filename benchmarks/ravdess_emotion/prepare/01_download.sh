#!/usr/bin/env bash
# ravdess_emotion step 1/3 — download the owner's release of the RAVDESS speech recordings from Zenodo (record
# 1188976, v1.0.0, CC BY-NC-SA 4.0): the 24 Video_Speech_Actor_<AA>.zip (each the 60 audio-video 01-01-*.mp4 and the
# 60 video-only 02-01-*.mp4 of one actor), 24 files, 13 357 344 723 B. Each file is checked against Zenodo's size and
# md5 and against the sha256 pinned below.
#
#   yavih bench prepare ravdess_emotion 01     # into $(yavih config get ravdess_emotion.media_root)/zips; ROOT=/path overrides
#
# Resumable: a file already present with the right size is checked, not fetched again. Zenodo answers HTTP 403 or
# 429 to an address that sends many requests in a short time: wait (an hour is usually enough) and rerun the step.
# The Video_Song_*, Audio_Song_* and Audio_Speech_* files of the record are not read by this benchmark and are not
# fetched.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get ravdess_emotion.media_root)}"
URL=https://zenodo.org/records/1188976/files
mkdir -p "$ROOT/zips"
n=0
while read -r name size md5 sha; do
  f="$ROOT/zips/$name"
  if [ ! -f "$f" ] || [ "$(stat -c %s "$f")" != "$size" ]; then
    echo "fetching $name ($size B)"
    curl -fL --retry 5 --retry-delay 30 -o "$f.part" "$URL/$name?download=1"
    mv "$f.part" "$f"
  fi
  [ "$(stat -c %s "$f")" = "$size" ] || { echo "FAIL: $name has $(stat -c %s "$f") B, Zenodo lists $size" >&2; exit 1; }
  echo "$md5  $f" | md5sum -c --quiet - || { echo "FAIL: $name md5 differs from Zenodo's $md5" >&2; exit 1; }
  echo "$sha  $f" | sha256sum -c --quiet - || { echo "FAIL: $name sha256 differs from the pinned $sha" >&2; exit 1; }
  n=$((n + 1))
done <<'TABLE'
Video_Speech_Actor_01.zip 552968353 3c8ececaf392b4a9b11b32271f4f6d01 72352ae8afd4d36dd1efc22327167c79afb4a8c7d5dc30072b2500afe1f5729b
Video_Speech_Actor_02.zip 570673024 a6f40d413b2e6ef25b3a595099e59abb 149b862a0081af6bc800ed17cdf1cd7d2a93e2b51a0712000325c5f6407568a7
Video_Speech_Actor_03.zip 567824665 68fa240ddd8a3cc410c64efe5fb2b0e4 4f71c4ae5e0cd652f3dcf7f3df7b2565624f6eccffb36a51b652d879e4abc15e
Video_Speech_Actor_04.zip 546560009 013eed832af1f7e97082aae398a00dbe 8c8cb60406e6c48281d08ee8ce9f2607422860c1f42b664844db75c28fb924d5
Video_Speech_Actor_05.zip 562966425 b00e17d61374ef6ba86fef35d50a20fb 7d1bda3841b4cc05bb2dad7d430bfe3d5d27c45ede3e14d045a51229f4800eae
Video_Speech_Actor_06.zip 568517859 3c42877921cc08cfb5c841a0f2cb94a7 2dc6e79db84fae061449f80af5d39654d997f4641d40ca47c85d7efebb54bc2a
Video_Speech_Actor_07.zip 565652404 bdd29bfe082f80361ec6b589845c283d b2103e2444638473f12e82d9e01dc8643cdeb18f9dfbc747827dcbab563e0e08
Video_Speech_Actor_08.zip 562573079 bed5f43d9c18e177e34d4bc1ed9b6d77 722000c6bde802339157a7f335b6f8b2e619c88c5fc428e1a02a60b30bab0621
Video_Speech_Actor_09.zip 523489249 775da349c50bf915a1bbcb37379bd092 03499a4ca77a31f112ceb311b0bf4102161f3fa04ea3acbec860235e4d4a90f5
Video_Speech_Actor_10.zip 565580163 70199d1c6902f76e17df308d5c41fa01 031dfb79ad3edbecf83f79c5aa604cf3ca2c55603291ad3ee1ac9a87408fd6ea
Video_Speech_Actor_11.zip 518634370 824504aa41a8fd575e5459d5701dd378 430295a66e947a0778d4f9f2c8b47619f8807f9926bf194f06e874506e56cb25
Video_Speech_Actor_12.zip 557928718 2a1f0ddc0ca207beedee6ce2ea863ad7 098ae75446ac9f84851e0b2a6f0bc008917a7d99f4bb79c20b239368c6a35eda
Video_Speech_Actor_13.zip 501877549 c5f2fd4fd77941636947620368c612b5 c19561779b1defd732499d47916def659a59fa119ef48a62a8d7a1bfec20924b
Video_Speech_Actor_14.zip 552484059 466d31f4cce92a14b1f4ee884bbdf7d7 92139adc3bb60213b3a998f999244b16b44950aaab02778e726167d3bf91066f
Video_Speech_Actor_15.zip 525205576 4b3b9bc8473e86f884630f2506684887 0ba147f1d9912452894cd816947ae27cca6742df0be5faa2f93effa3cf504574
Video_Speech_Actor_16.zip 562416513 a63c54570ebbe6bd616d0dced5630f7e 81eb9b2d2152d246cc8c26e3b76cfcd6ba9d6767dfec91f49497502de0c0e9ae
Video_Speech_Actor_17.zip 551688845 8b7ae3e5a85d2874ac8e1195e722e047 14a2ff4a3ba73b840f9624bce89a8e7296cd5b13feb27f2d266f77a8380a513b
Video_Speech_Actor_18.zip 565655520 fef2131ac361da182c0cb85f3d8e8a6c ab51f97fd0b279c3292d7224ebc577c270421feb69f58893274855bd6728aeac
Video_Speech_Actor_19.zip 581121687 abb97d97d8c4e88c866cee1cea9d06d6 ee9e1c4ba4f25e8a8997dee610aa659a7cfb4b0c673a617d6073323d6a928b3d
Video_Speech_Actor_20.zip 561349264 5ddfb22770093bafebdefe8faa449f48 54573480667cf41fc10296a4f9d9a4bd4eefd872e31f78ea1ce88a615e039292
Video_Speech_Actor_21.zip 590292896 d810cf2ff6863ef91306fc7a16d74fbb 3f4499c282d704e0e6ba055557126f27512941e5ee7b6375419db19838527274
Video_Speech_Actor_22.zip 560907466 fee55f72c9871401f23d4b167de3217d 4ec3bee8ae2875b0f5170c8e902c8651de708c491c7365993acaa7e41429c47e
Video_Speech_Actor_23.zip 545177865 b31e8c8904e66102e7a951694db752d6 55e68278ff74fb82d52a6c88d768fd34fb9962b43f7e9f502d3b7ad23c8a52a7
Video_Speech_Actor_24.zip 595799165 eef90e806c9179bc5b4b098d03647ae3 dd582021cda20dce2225363c8ead648deb7c2891d59173e0ee3c8e32ec9b9438
TABLE
[ "$n" -eq 24 ] || { echo "FAIL: checked $n files, expected 24" >&2; exit 1; }
echo "=== OK: 24 zips (13 357 344 723 B) in $ROOT/zips, sizes, md5 and sha256 match ==="
