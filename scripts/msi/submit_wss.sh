#!/bin/bash
# Submit `aneug wss` (copy the solver's wall shear stress from the raw
# wall_data.pt into wall/wss.npy, and check the blood viscosity law) for every
# processed case with geometry features, as a Slurm array job followed by an
# index job. Same arguments as submit_preprocess.sh, which does the work with
# STAGE=wss:
#   scripts/msi/submit_wss.sh                    # every processed case
#   scripts/msi/submit_wss.sh my_cases.txt       # a subset
#   scripts/msi/submit_wss.sh "" --overwrite     # redo existing ones
# NEEDS THE RAW FILES (transient_data/<case>/wall_data.pt), which the 30-day
# scratch purge deletes: run it before then. About 34 MB per case (21 GB for
# 634 cases).
set -euo pipefail
STAGE=wss exec "$(dirname "${BASH_SOURCE[0]}")/submit_preprocess.sh" "$@"
