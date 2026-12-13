#!/bin/sh
# Run `fish-voice-daemon ARGS...` for the plugin's hooks and its setup skill, and, through
# fish-voice-mcp.sh, the plugin's MCP server.
#
# Both run the one pinned release below, through uvx, so the daemon a hook talks to is the
# version the MCP server started. The release bump (scripts/release_prep.py) moves the ref, and
# a repo test checks it against plugin.json.
#
# FISH_VOICE_SOURCE=/path/to/fish-audio-suite runs the checkout instead, for plugin development.
# UV_OFFLINE=1 keeps a hook off the network: it then needs the MCP server to have run once.
REF=v0.2.0
REPO="git+https://github.com/kzndotsh/fish-audio-suite@${REF}"

# fish-voice-mcp.sh sets this to start the MCP server; anything else runs the daemon CLI.
case "${_FISH_VOICE_ENTRY:-}" in
    fish-voice-mcp) ENTRY=fish-voice-mcp ;;
    *) ENTRY=fish-voice-daemon ;;
esac
unset _FISH_VOICE_ENTRY

if [ -n "${FISH_VOICE_SOURCE:-}" ]; then
    exec uv run --quiet --project "$FISH_VOICE_SOURCE" --package fish-audio-suite-daemon \
        --extra mcp "$ENTRY" "$@"
fi
exec uvx --quiet \
    --from "fish-audio-suite-daemon[mcp] @ ${REPO}#subdirectory=packages/daemon" \
    --with "fish-audio-suite-kit @ ${REPO}#subdirectory=packages/kit" \
    --with "fish-audio-suite-voice[speakers,vad,aec] @ ${REPO}#subdirectory=packages/voice" \
    "$ENTRY" "$@"
