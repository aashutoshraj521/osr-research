"""Entry point for the standard ViT experiments."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from standard_vit.cli import main


if __name__ == "__main__":
    main()
