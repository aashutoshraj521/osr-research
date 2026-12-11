"""Native Windows entry point for the pinned SigLIP 2 study."""

import multiprocessing
from pathlib import Path
import sys


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from siglip2.cli import main as run

    run()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
