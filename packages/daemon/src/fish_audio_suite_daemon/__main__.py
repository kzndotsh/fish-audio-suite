"""``python -m fish_audio_suite_daemon``: what ``fish-voice-daemon start`` runs in the background."""

import sys

from fish_audio_suite_daemon.cli import main

if __name__ == "__main__":
    sys.exit(main())
