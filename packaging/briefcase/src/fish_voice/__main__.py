"""Briefcase starts the app as this module. It runs the ``fish-voice`` command."""

import sys

from fish_audio_suite_voice.cli.main import main

sys.exit(main())
