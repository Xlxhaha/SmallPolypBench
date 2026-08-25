"""Check local official repositories and backbone weights before training."""

from __future__ import annotations

import os
from pathlib import Path

CHECKS = {
    "PraNet official source": ("PRANET_ROOT", "lib/PraNet_Res2Net.py"),
    "PraNet Res2Net-50 weights": ("RES2NET50_WEIGHTS", None),
    "CaraNet official source": ("CARANET_ROOT", "CaraNet.py"),
    "Polyp-PVT official source": ("POLYP_PVT_ROOT", "lib/pvt.py"),
    "Polyp-PVT PVT-v2-B2 weights": (
        "POLYP_PVT_ROOT",
        "pretrained_pth/pvt_v2_b2.pth",
    ),
}


def main() -> None:
    failed = False
    for label, (variable, relative_path) in CHECKS.items():
        raw_value = os.environ.get(variable, "")
        if not raw_value:
            print(f"[MISSING] {label}: environment variable {variable} is not set")
            failed = True
            continue
        root = Path(os.path.expandvars(os.path.expanduser(raw_value)))
        candidate = root / relative_path if relative_path else root
        exists = candidate.is_file()
        if exists:
            print(f"[OK]      {label}: {candidate.resolve()}")
        else:
            print(f"[MISSING] {label}: {candidate}")
            failed = True
    if failed:
        raise SystemExit(1)
    print("Baseline setup is complete.")


if __name__ == "__main__":
    main()
