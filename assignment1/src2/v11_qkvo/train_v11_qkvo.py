"""Run the v11 LoRA recipe with q/k/v/o attention projections."""

from __future__ import annotations

import os
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
V11_SOURCE = HERE.parent / "v11"

os.environ["V11_EXPERIMENT_VERSION"] = "v11_qkvo"
os.environ["V11_LORA_TARGET_MODULES"] = "q_proj,k_proj,v_proj,o_proj"
sys.path.insert(0, str(V11_SOURCE))

from train_v11 import main  # noqa: E402


if __name__ == "__main__":
    main()
