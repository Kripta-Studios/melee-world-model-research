"""Install the private greedy ablation selector and run the normal farm."""
from faynt_selector_ablation import install

install()

from farm.run import main  # noqa: E402

main()
