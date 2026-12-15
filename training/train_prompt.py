"""Entry point for The proposed method (VPT-Deep, VPT-Shallow): same as training.train, but refuses other methods.

    python -m training.train_prompt --config configs/<file>.yaml [--set key=value ...]
"""

from __future__ import annotations

from training import train

ALLOWED_METHODS = {"vpt_deep", "vpt_shallow"}


def main(argv: list[str] | None = None) -> dict:
    return train.main(argv, allowed_methods=ALLOWED_METHODS)


if __name__ == "__main__":
    main()
