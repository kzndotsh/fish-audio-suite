#!/bin/sh
# Start the daemon when a session starts, for the SessionStart hook, so /fish and the hands-free
# mod work before Claude calls a voice tool. A daemon already running is left as it is.
#
# Hooks see the plugin's settings as CLAUDE_PLUGIN_OPTION_* variables. Like fish-voice-mcp.sh,
# a key or voice left blank does not hide FISH_API_KEY or FISH_VOICE_ID already set, and the
# listening mode is passed only when it is one the daemon knows.
if [ -n "${CLAUDE_PLUGIN_OPTION_FISH_API_KEY:-}" ]; then
    FISH_API_KEY=$CLAUDE_PLUGIN_OPTION_FISH_API_KEY
    export FISH_API_KEY
fi
if [ -n "${CLAUDE_PLUGIN_OPTION_VOICE_ID:-}" ]; then
    FISH_VOICE_ID=$CLAUDE_PLUGIN_OPTION_VOICE_ID
    export FISH_VOICE_ID
fi
case "${CLAUDE_PLUGIN_OPTION_LISTEN_MODE:-}" in
    toggle | always-on) set -- --listen-mode "$CLAUDE_PLUGIN_OPTION_LISTEN_MODE" ;;
    *) set -- ;;
esac
case "$0" in
    */*) here=${0%/*} ;;
    *) here=. ;;
esac
exec sh "$here/fish-voice-daemon.sh" start "$@"
