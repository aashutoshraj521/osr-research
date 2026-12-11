"""Run the guarded Hiera-Base supervised study."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from standard_vit.cli import main
from standard_vit.config import HIERA_MODEL


if __name__ == "__main__":
    main(model_id=HIERA_MODEL)
