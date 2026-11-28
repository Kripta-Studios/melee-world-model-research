"""Separate entry point for the frozen recovery-v2 selector."""
from faynt_recovery_override import install
install()
from farm.run import main
if __name__ == "__main__": main()
