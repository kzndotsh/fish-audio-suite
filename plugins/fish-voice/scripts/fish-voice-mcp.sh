#!/bin/sh
# Start the plugin's MCP server, fish-voice-mcp, for .mcp.json.
#
# The plugin's key and voice settings arrive under FISH_VOICE_PLUGIN_* names, so a setting left
# blank does not hide a FISH_API_KEY or FISH_VOICE_ID already in the environment: each one
# replaces the real variable only when it is set.
#
# It runs through fish-voice-daemon.sh, so the server comes from the same pinned release as the
# hooks, or from the checkout that FISH_VOICE_SOURCE names.
if [ -n "${FISH_VOICE_PLUGIN_API_KEY:-}" ]; then
    FISH_API_KEY=$FISH_VOICE_PLUGIN_API_KEY
    export FISH_API_KEY
fi
if [ -n "${FISH_VOICE_PLUGIN_VOICE_ID:-}" ]; then
    FISH_VOICE_ID=$FISH_VOICE_PLUGIN_VOICE_ID
    export FISH_VOICE_ID
fi
unset FISH_VOICE_PLUGIN_API_KEY FISH_VOICE_PLUGIN_VOICE_ID
_FISH_VOICE_ENTRY=fish-voice-mcp
export _FISH_VOICE_ENTRY
case "$0" in
    */*) here=${0%/*} ;;
    *) here=. ;;
esac
exec sh "$here/fish-voice-daemon.sh" "$@"
