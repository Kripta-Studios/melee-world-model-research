"""Install the Mac CPU neutral2 selector, then run the normal farm."""
from faynt_neutral2_override import install

install()

from farm.run import main  # noqa: E402

main()

