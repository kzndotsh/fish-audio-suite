# Install

How to install each part of fish-audio-suite, run the proxy as a service, and keep it updated. Once installed, see [INTEGRATIONS.md](INTEGRATIONS.md) for connecting it to apps, and [TROUBLESHOOTING.md](TROUBLESHOOTING.md) if something fails.

## What you need

- [ ] **A Fish Audio API key** (`FISH_API_KEY`) and a **voice id** (`FISH_VOICE_ID`), the id of a voice model on fish.audio.
- [ ] **Python 3.12 or newer** and **[uv](https://docs.astral.sh/uv/)**, unless you use a [downloaded build](#prebuilt-binaries-and-installers), Docker or Nix.
- [ ] **For `fish-voice`, the voice app:**
  - [ ] a microphone and speakers
  - [ ] the PortAudio C library (see [PortAudio](#portaudio))
  - [ ] an LLM: an OpenRouter key, another OpenAI-compatible server, or Ollama

## Which part to install

| You want | Install | Section |
| --- | --- | --- |
| To talk to an AI by voice | `fish-voice` | [The voice app](#the-voice-app) |
| Fish voices in an app that speaks OpenAI's audio API | The proxy | [The proxy](#the-proxy) |
| Fish's live speech in your own Python code | The voice library | [As a library](#as-a-library) |
| The text helpers in your own pipeline | The kit | [As a library](#as-a-library) |

> [!IMPORTANT]
> Nothing is on PyPI yet, so the Python packages install from the repository. Each release, 0.x pre-releases included, also has [prebuilt binaries and installers](#prebuilt-binaries-and-installers).

## The voice app

### From a clone (recommended)

```bash
git clone https://github.com/kzndotsh/fish-audio-suite
cd fish-audio-suite
uv sync --all-packages --extra cli
./packages/voice/dev.sh             # the first run writes .env and stops
$EDITOR .env                        # set FISH_API_KEY, FISH_VOICE_ID and an LLM
./packages/voice/dev.sh --smoke     # check Fish: writes one line to a WAV file
./packages/voice/dev.sh             # talk
```

`dev.sh` always reads `.env` from the repository root (set `FISH_VOICE_ENV_FILE` to use another file). On NixOS it also puts PortAudio on the library path. Useful flags:
- `--debug` or `--trace`: logs.
- `--prompt-file`: a character.
- `--playback`: an output other than the speakers.

### As a command

Install `fish-voice` on your PATH with uv. The voice package needs the kit, so add it with `--with`:

```bash
uv tool install \
  "fish-audio-suite-voice[cli] @ git+https://github.com/kzndotsh/fish-audio-suite#subdirectory=packages/voice" \
  --with "fish-audio-suite-kit @ git+https://github.com/kzndotsh/fish-audio-suite#subdirectory=packages/kit"

fish-voice --env-file ~/.config/fish-voice.env --smoke
fish-voice --env-file ~/.config/fish-voice.env
```

Without `--env-file`, `fish-voice` reads `.env` in the current directory if there is one. A variable already set in the environment wins over the file. Copy [`.env.example`](../.env.example) as a starting point: it lists every setting.

### With Nix

```bash
nix run github:kzndotsh/fish-audio-suite#fish-audio-suite-voice -- --env-file ./.env
```

The Nix build bundles PortAudio (and PulseAudio on Linux), so nothing else is needed.

To keep it installed, add it to your profile:

```bash
nix profile install github:kzndotsh/fish-audio-suite#fish-audio-suite-voice
```

Or add it to a NixOS configuration, after adding the flake as an input (see [NixOS](#nixos)):

```nix
environment.systemPackages = [ fish-audio-suite.packages.${pkgs.stdenv.hostPlatform.system}.fish-audio-suite-voice ];
```

With `nixpkgs.overlays = [ fish-audio-suite.overlays.default ];` it is `pkgs.fish-audio-suite-voice`, and the proxy is `pkgs.fish-audio-suite-proxy`.

### Prebuilt binaries and installers

Each release attaches builds for every platform to its [GitHub release](https://github.com/kzndotsh/fish-audio-suite/releases), with a `SHA256SUMS` file and build attestations. Python, PortAudio and every audio library the app loads are inside. On Linux the one exception is ALSA (`libasound.so.2`, the `libasound2` or `alsa-lib` package), which every desktop has and which stays the system's own so PipeWire and PulseAudio keep working; a minimal server or container may need it installed. The installers differ: the `.deb` (Ubuntu 24.04, x86_64) runs on the system's own Python 3.12 and pulls in PortAudio and ALSA as package dependencies, while the `.pkg` (Apple silicon) and `.msi` carry their own Python like the archives.

| File | Platform | Start it |
|---|---|---|
| `fish-voice-linux-x86_64.tar.gz`, `fish-voice-linux-arm64.tar.gz` | Linux with glibc 2.28 or newer (Ubuntu 20.04, Debian 10, RHEL 8 and later) | `tar -xzf` it, then `./fish-voice/fish-voice` |
| `fish-voice-x86_64.AppImage`, `fish-voice-aarch64.AppImage` | The same Linux, as one file | `chmod +x` it, then run it |
| `fish-voice-macos-arm64.zip`, `fish-voice-macos-x86_64.zip` | macOS on Apple silicon or Intel (Intel has no Silero VAD: `pysilero-vad` publishes no Intel build) | Unzip it, then `./fish-voice/fish-voice` |
| `fish-voice-windows-x86_64.zip` | Windows (ARM PCs run it under emulation) | Unzip it, then `fish-voice\fish-voice.exe` |
| `fish-voice_<version>_amd64.deb`, `fish-voice-macos-arm64.pkg`, `fish-voice-windows-x86_64.msi` | Ubuntu 24.04 x86_64, Apple silicon macOS and Windows x86_64 installers (0.1.0 named them `Fish_Voice-0.1.0.pkg` and so on), built with [Briefcase](https://briefcase.beeware.org) | Install it, then run `fish-voice` |

The builds are not signed yet. macOS blocks a downloaded binary until you clear its quarantine flag (`xattr -dr com.apple.quarantine fish-voice`), and Windows asks before it starts an app from an unknown publisher. NixOS has no `/usr/lib` for them to use, so use the Nix build there.

Every download carries `LICENSE` and `THIRD_PARTY_NOTICES.txt`, the licenses of the
Python runtime, PortAudio and each library inside it; the installers install the notices
with the app. CI writes the notices from the environment it packages, and fails the build
if a GPL-family license appears.

Check a download against the release's checksums and its build attestation (the second
needs the GitHub CLI):

```bash
sha256sum --check --ignore-missing SHA256SUMS
gh attestation verify fish-voice-linux-x86_64.tar.gz --repo kzndotsh/fish-audio-suite
```

The Linux archives and AppImages are also reproducible: the same tag builds the same
bytes. CI rebuilds the x86_64 archive and AppImage on every run and compares them; the
arm64 builds are made the same way but are not compared. To rebuild one yourself and compare it with the
release, check out the tag and run the build in the same base image:

```bash
git checkout v0.1.0
docker run --rm -v "$PWD":/src -w /src almalinux:8 bash -c '
  dnf install -y epel-release && dnf install -y portaudio alsa-lib binutils file git
  git config --global --add safe.directory /src
  curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH="$HOME/.local/bin:$PATH"
  packaging/build-binary.sh linux-x86_64'
sha256sum build/binary/release/*   # compare with SHA256SUMS on the release
```

The macOS and Windows zips are built the same way but are not byte-for-byte reproducible.

#### First run with a downloaded build

`fish-voice` is a terminal program: start it from a terminal, not by double-clicking it,
or the window closes before you can read its first message. It reads its settings from
`.env` in the folder you start it from, or from the file `--env-file` names.

1. Save [`.env.example`](https://github.com/kzndotsh/fish-audio-suite/blob/main/.env.example)
   as `.env`, for example in your home folder.
2. Set `FISH_API_KEY`, `FISH_VOICE_ID`, and an LLM: `FISH_LLM_API_KEY` and
   `FISH_LLM_MODEL` (an OpenRouter model such as `author/model`), or the base URL of
   another OpenAI-compatible server. On Windows, write paths with forward slashes or in
   single quotes (`'C:\Users\you\chats'`): inside double quotes `\t` and `\n` become a
   tab and a new line.
3. Check Fish on its own. This writes one spoken line to a WAV file and needs no mic:
   - Linux or macOS, from the unpacked folder:
     `./fish-voice/fish-voice --env-file ~/.env --smoke`
     (or the AppImage: `./fish-voice-x86_64.AppImage --env-file ~/.env --smoke`)
   - Windows PowerShell: `.\fish-voice\fish-voice.exe --env-file "$env:USERPROFILE\.env" --smoke`
     (Command Prompt: `fish-voice\fish-voice.exe --env-file "%USERPROFILE%\.env" --smoke`)
   - An installer puts `fish-voice` on the PATH, so plain `fish-voice` works there.
4. Talk: run the same without `--smoke`, or add `--tui` for the full-screen app.

`fish-voice --version` names the build, which helps in a bug report.

Build one yourself from the repo root. On Linux, PortAudio must be installed first:

```bash
packaging/build-binary.sh linux-x86_64
```

On an Intel Mac, leave out Silero, which has no Intel build:

```bash
EXTRAS="cli tui" packaging/build-binary.sh macos-x86_64
```

The files land in `build/binary/release`. For the installers:

```bash
rm -rf packaging/briefcase/wheels
uv build --all --out-dir packaging/briefcase/wheels
cp CHANGELOG.md LICENSE packaging/briefcase/
uv run --isolated --frozen --no-dev --package fish-audio-suite-voice --extra cli --extra tui \
  python packaging/third_party_notices.py packaging/briefcase/src/fish_voice/THIRD_PARTY_NOTICES.txt
uv export --frozen --package fish-audio-suite-voice --extra cli --extra tui \
  --no-emit-workspace --no-dev --no-hashes --output-file packaging/briefcase/constraints.txt
# Kit is a workspace member, so the export leaves it out: pin it to the wheel just built.
echo "fish-audio-suite-kit==$(ls packaging/briefcase/wheels/fish_audio_suite_kit-*.whl | cut -d- -f2)" \
  >> packaging/briefcase/constraints.txt
# A clean build: Briefcase would otherwise reuse the app, and the wheels, of an earlier one.
cd packaging/briefcase && rm -rf build dist && uvx briefcase==0.4.7 package --adhoc-sign
```

On Linux the `.deb` must be built with the system's Python, which it runs on: use
`uvx --python /usr/bin/python3 briefcase==0.4.7 package linux system --adhoc-sign`.

### PortAudio

The microphone and speakers need the PortAudio C library, which `uv` and `pip` do not install:

```bash
sudo apt install libportaudio2   # Debian, Ubuntu
sudo dnf install portaudio       # Fedora
brew install portaudio           # macOS
```

On NixOS, use `dev.sh` or `nix run` as above. Both bring PortAudio with them.

### Optional parts

The `cli` extra pulls in what `fish-voice` needs to talk and listen. The full-screen app, streaming speech recognition and the Silero voice detector are separate extras (`--extra tui`, `--extra fish-realtime`, `--extra silero`); the recogniser extra adds nothing new, since `websockets` is a base dependency. The Nix package includes all three. To install only some of it:

| Extra | Adds | Without it |
| --- | --- | --- |
| `speakers` | `sounddevice` (PortAudio playback and mic) | No mic, and output only to a file, stdout or mpv |
| `vad` | `webrtcvad-wheels`, the default detector (`FISH_VOICE_VAD_ENGINE=webrtc`) | The start-up check stops with a message naming the extra |
| `aec` | `pywebrtc-audio`, WebRTC's audio processor: gain control, noise suppression and AEC3 echo cancellation on every mic frame | The mic is used raw, and barge-in waits out the speaker bleed |
| `cli` | All three, plus the `openrouter` SDK | |
| `silero` | `pysilero-vad`, for `FISH_VOICE_VAD_ENGINE=silero` | The start-up check stops with a message naming the extra |
| `tui` | `textual`, for `fish-voice --tui` | `--tui` says how to install it and exits 2 |
| `fish-realtime` | Names `websockets`, for `FISH_VOICE_STT=fish-realtime` (streaming speech recognition on the Fish key). The base package already installs it | Nothing, unless `websockets` was removed: then the start-up check stops with a message naming the extra |

## The proxy

### Run it directly

From a clone:

```bash
uv sync --package fish-audio-suite-proxy
FISH_API_KEY=... uv run --package fish-audio-suite-proxy fish-audio-suite-proxy
curl -s http://127.0.0.1:8849/health
```

Or as a command:

```bash
uv tool install \
  "fish-audio-suite-proxy @ git+https://github.com/kzndotsh/fish-audio-suite#subdirectory=packages/proxy" \
  --with "fish-audio-suite-kit @ git+https://github.com/kzndotsh/fish-audio-suite#subdirectory=packages/kit"
FISH_API_KEY=... fish-audio-suite-proxy
```

Or with Nix:

```bash
FISH_API_KEY=... nix run github:kzndotsh/fish-audio-suite#fish-audio-suite-proxy
```

A bare `nix run github:kzndotsh/fish-audio-suite` starts the proxy too.

It listens on `127.0.0.1:8849`.

> [!CAUTION]
> Without `FISH_PROXY_API_KEYS` the proxy accepts any client and spends your Fish credits for it. That is why it stays on loopback by default. Set the keys before you let other machines reach it.

All settings are in the [proxy README](../packages/proxy/README.md#settings).

### Docker

Build from the repository root:

```bash
docker build -t fish-audio-suite-proxy:latest .
docker run -d --name fish-proxy -p 127.0.0.1:8849:8849 \
  --env-file /path/to/fish.env --stop-timeout 130 fish-audio-suite-proxy:latest
```

- **User and health:** the image runs as a non-root user and has a health check on `/health`.
- **Network:** inside the container it listens on every interface, so publish the port on `127.0.0.1` unless `FISH_PROXY_API_KEYS` is set.
- **Stop timeout:** `--stop-timeout 130` gives in-flight replies their 120 s to finish. Docker's own default of 10 s cuts them off.

### Docker Compose

```yaml
services:
  fish-proxy:
    build: .                      # the repository root
    ports:
      - "127.0.0.1:8849:8849"
    env_file: fish.env            # FISH_API_KEY, optionally FISH_PROXY_API_KEYS
    stop_grace_period: 130s       # lets in-flight speech finish
    restart: unless-stopped
```

To reach the proxy from another container on the same Compose network, use `http://fish-proxy:8849/v1`.

### NixOS

Add the flake and enable the module:

```nix
{
  inputs.fish-audio-suite.url = "github:kzndotsh/fish-audio-suite";

  outputs = { nixpkgs, fish-audio-suite, ... }: {
    nixosConfigurations.myhost = nixpkgs.lib.nixosSystem {
      modules = [
        fish-audio-suite.nixosModules.proxy
        {
          services.fish-audio-suite-proxy = {
            enable = true;
            environmentFiles = [ "/run/secrets/fish.env" ];   # FISH_API_KEY lives here
          };
        }
      ];
    };
  };
}
```

This runs the proxy as a hardened systemd service on `127.0.0.1:8849`. `nixosModules.default` is the same module. The voice app is not a service: install it as a package, as in [With Nix](#with-nix).

> [!WARNING]
> Keep the key in `environmentFiles` (a sops-nix or agenix secret, or a root-only file), never in `environment`, because that ends up in the world-readable Nix store.

| Option | Default | Meaning |
| --- | --- | --- |
| `enable` | `false` | Turn the service on |
| `backend` | `"native"` | `"native"` (systemd) or `"oci"` (a container) |
| `package` | this flake's proxy | The proxy package for `native` |
| `image` | none | The container image for `oci` (required there) |
| `host` | `"127.0.0.1"` | Listen address for `native`, or the host address the container port is published on for `oci` |
| `port` | `8849` | Listen port |
| `openFirewall` | `false` | Open `port` in the firewall |
| `autoStart` | `true` | Start at boot |
| `gracefulShutdownSeconds` | `120` | How long in-flight replies get to finish on stop |
| `environment` | `{}` | Extra non-secret settings, such as `FISH_LATENCY` |
| `environmentFiles` | `[]` | Files with secrets and other settings |

Check it with `systemctl status fish-audio-suite-proxy` and `journalctl -u fish-audio-suite-proxy -f`. Every option has its own description in [`nix/module.nix`](../nix/module.nix).

### Behind a reverse proxy

For TLS, or to reach the proxy from other machines:

- **Client keys:** set `FISH_PROXY_API_KEYS`, so only your clients spend your Fish credits.
- **Keep-alive:** set `FISH_PROXY_KEEP_ALIVE` above the reverse proxy's idle timeout, for example `65` for a 60-second balancer. Otherwise you'll see occasional 502 errors.
- **Streaming:** turn off response buffering for `/v1/audio/speech` (nginx: `proxy_buffering off;`), so audio streams as it arrives.
- **Long recordings:** raise `FISH_PROXY_MAX_BODY_BYTES`, and the reverse proxy's own body limit, if you transcribe them.
- **Browser apps:** add CORS headers only if a browser app calls the proxy directly (see [INTEGRATIONS.md](INTEGRATIONS.md#apps-that-run-in-the-browser)).

A minimal Caddy site:

```caddy
fish.example.com {
    reverse_proxy 127.0.0.1:8849 {
        flush_interval -1
    }
}
```

## As a library

Add the packages to your project from the repository. The voice package needs the kit, so add both:

```bash
# Fish's live speech (FishSpeaker), with local playback
uv add "fish-audio-suite-kit @ git+https://github.com/kzndotsh/fish-audio-suite#subdirectory=packages/kit" \
       "fish-audio-suite-voice[speakers] @ git+https://github.com/kzndotsh/fish-audio-suite#subdirectory=packages/voice"

# Only the text helpers (no dependencies)
uv add "fish-audio-suite-kit @ git+https://github.com/kzndotsh/fish-audio-suite#subdirectory=packages/kit"
```

Leave out `[speakers]` if you only write audio to files or your own sink. With pip, use the same `name @ git+...` lines. Examples are in [INTEGRATIONS.md](INTEGRATIONS.md#python-the-voice-library).

## Self-hosted Fish

To use your own [fish-speech](https://github.com/fishaudio/fish-speech) server instead of Fish's cloud, set:

```bash
FISH_BASE=http://127.0.0.1:8080
```

This works for both the proxy and `fish-voice`. A self-hosted server allows `chunk_length` up to 1000; the cloud allows 300.

## Updating

| Installed with | Update with |
| --- | --- |
| A clone | `git pull && uv sync --all-packages --extra cli` |
| `uv tool install` | Run the same `uv tool install ...` command again with `--reinstall` |
| `uv add` (library) | `uv lock --upgrade-package fish-audio-suite-voice --upgrade-package fish-audio-suite-kit && uv sync` |
| Docker | `git pull`, rebuild the image, recreate the container |
| NixOS | `nix flake update fish-audio-suite`, then rebuild |

> [!WARNING]
> Until 1.0.0, any update may rename settings or Python names, without the old names kept working. Check the commit log before updating something you depend on.

## Uninstalling

- **`uv tool`:** `uv tool uninstall fish-audio-suite-voice` (or `fish-audio-suite-proxy`).
- **Docker:** `docker rm -f fish-proxy && docker rmi fish-audio-suite-proxy:latest`.
- **NixOS:** set `enable = false`, or remove the module, and rebuild.
- **A clone:** delete the directory. Nothing is written outside it except your `.env` and the saved chats.
- **Saved chats:** `fish-voice` keeps them in `~/.local/share/fish-audio-suite/chats` (or `FISH_VOICE_CHAT_DIR`). Delete that folder to remove them.
