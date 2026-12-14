"""R3 T-F0-07. Inspect five agent handshakes, never schedule a game."""
import argparse
from pathlib import Path

from dwm.registry.rivals import build


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rivals", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    build(args.rivals.split(","), args.out)


if __name__ == "__main__":
    main()
