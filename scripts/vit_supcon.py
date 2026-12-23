"""Entry point for the isolated ViT-B/16 two-stage SupCon study."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vit_supcon.cli import main


if __name__ == "__main__":
    main()
