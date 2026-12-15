"""Allow ``python -m adaptive_crossing ...``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
