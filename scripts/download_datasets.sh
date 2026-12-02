#!/usr/bin/env bash
# Public 2D pose-graph benchmarks, as redistributed in the SE-Sync repository
# (https://github.com/david-m-rosen/SE-Sync). Intel Research Lab dataset: D. Hähnel;
# Manhattan M3500: E. Olson. Files are not committed to this repository.
set -euo pipefail
mkdir -p "$(dirname "$0")/../data"
cd "$(dirname "$0")/../data"
for f in intel.g2o manhattan.g2o; do
  [ -f "$f" ] || curl -sSfL -o "$f" "https://raw.githubusercontent.com/david-m-rosen/SE-Sync/master/data/$f"
done
ls -l intel.g2o manhattan.g2o
