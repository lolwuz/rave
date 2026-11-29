"""Double-click to start RAVE (no console window)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wled_audio.ui import main  # noqa: E402

if __name__ == "__main__":
    main()
