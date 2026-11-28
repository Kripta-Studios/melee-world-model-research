"""Install the reversible Faynt tactical selector, then run the normal farm."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from faynt_tactical_override import install

install()

from farm.run import main  # noqa: E402

main()
