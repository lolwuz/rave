"""Double-click to start RAVE (no console window). Also the entry point of the
packaged RAVE.exe (installer/RAVE.spec)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    if "--fullsong-child" in sys.argv:      # packaged app: the whole-song pre-learn worker process
        from wled_audio.fullsong import _child
        _child()
    elif "--surge-child" in sys.argv:       # packaged app: the Surge XT worker process (the pad game's sounds)
        from wled_audio.surge import _child
        _child()
    else:
        from wled_audio.app import main
        main()
