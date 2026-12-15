"""Entry point for Baselines 1 and 2 (full fine-tuning, linear probing): same as training.train, but refuses other methods.

    python -m training.train_baseline --config configs/<file>.yaml [--set key=value ...]
"""

from __future__ import annotations

from training import train

ALLOWED_METHODS = {"full_finetune", "linear_probe"}


def main(argv: list[str] | None = None) -> dict:
    return train.main(argv, allowed_methods=ALLOWED_METHODS)


if __name__ == "__main__":
    main()
