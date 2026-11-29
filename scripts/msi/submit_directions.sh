#!/bin/bash
# Submit `aneug directions` (directional features: wall normal, inlet direction,
# inlet normal, local diameter) for every processed case with geometry
# features, as a Slurm array job followed by an index job. Same arguments as
# submit_preprocess.sh, which does the work with STAGE=directions:
#   scripts/msi/submit_directions.sh                    # every processed case
#   scripts/msi/submit_directions.sh my_cases.txt       # a subset
#   scripts/msi/submit_directions.sh "" --overwrite     # recompute existing ones
# Reads only the processed files, so it works after the raw data is purged.
set -euo pipefail
STAGE=directions exec "$(dirname "${BASH_SOURCE[0]}")/submit_preprocess.sh" "$@"
