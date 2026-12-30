"""Generate the label rules of the B300 pack: the B200 pack's, with cuBLAS's B300 kernels.

Usage:
  uv run python presets/alignment/ergo_mxfp4_b300_tp8_ep8/label_rules/make_rules.py \
      > presets/alignment/ergo_mxfp4_b300_tp8_ep8/label_rules/rules.json

Both packs run one engine commit and one program. In the B300 capture
(logs/20261202_2_ergo_b300_vllm_diverse100/profile_nsys) one name these rules match differs:
cuBLAS's nvjet_sm103_*, nvjet_sm100_* on the B200.
"""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

B200 = (
    Path(__file__).resolve().parents[2]
    / "ergo_mxfp4_b200_tp8_ep8"
    / "label_rules"
    / "make_rules.py"
)
SRC = "20261202_2_ergo_b300_vllm_diverse100/profile_nsys"


def main() -> None:
    rules = json.loads(
        json.dumps(runpy.run_path(str(B200))["build_rules"]()).replace(
            "nvjet_sm100_", "nvjet_sm103_"
        )
    )
    for rule in rules:
        rule["source_experiment"] = SRC
    json.dump(
        {"schema_version": 2, "note": (__doc__ or "").strip(), "rules": rules}, sys.stdout, indent=1
    )
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
