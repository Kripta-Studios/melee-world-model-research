"""Entry point that installs the reversible Faynt present override, then runs farm.run."""
import sys
from pathlib import Path

# The predictor lives in ``pilot/`` at the repository root while this runner is
# in ``ops/wsl``.  Keep the checkout importable without installing anything.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from faynt_present_override import install

install()

from farm.run import main  # noqa: E402

main()
