#!/usr/bin/env bash
# intphys2019, step 4: yavih's own presence and read check; --census writes the site media-info table from which
# RawStream.info is served. Expected: status verified; dev 360/360 (setup.md "Prepare & verify").
set -euo pipefail
YAVIH="${YAVIH:-yavih}"
"$YAVIH" bench verify intphys2019 --census
