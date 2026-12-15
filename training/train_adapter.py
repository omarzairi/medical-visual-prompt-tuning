"""Entry point for Baseline 3 (AdaptFormer adapters): same as training.train, but refuses other methods.

    python -m training.train_adapter --config configs/<file>.yaml [--set key=value ...]
"""

from __future__ import annotations

from training import train

ALLOWED_METHODS = {"adapter"}


def main(argv: list[str] | None = None) -> dict:
    return train.main(argv, allowed_methods=ALLOWED_METHODS)


if __name__ == "__main__":
    main()
