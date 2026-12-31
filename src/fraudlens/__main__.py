"""Lets the tool run as ``python -m fraudlens``."""

from fraudlens.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
