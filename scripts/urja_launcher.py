"""PyInstaller top-level entry point for URJA.exe."""
from __future__ import annotations

import sys

from urja.app import main

if __name__ == "__main__":
    sys.exit(main())
