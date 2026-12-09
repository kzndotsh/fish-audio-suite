{
  description = "Unofficial Fish Audio toolkit (kit, OpenAI-compat proxy, live voice)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      pyproject-nix,
      uv2nix,
      pyproject-build-systems,
      ...
    }:
    let
      inherit (nixpkgs) lib;
      forAllSystems = lib.genAttrs [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];

      workspace = uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ./.; };

      overlay = workspace.mkPyprojectOverlay {
        sourcePreference = "wheel";
      };

      pythonSets = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          python = pkgs.python312;
        in
        (pkgs.callPackage pyproject-nix.build.packages {
          inherit python;
        }).overrideScope
          (
            lib.composeManyExtensions [
              pyproject-build-systems.overlays.default
              overlay
            ]
          )
      );

      # One version for the wrapper, read from the voice package metadata.
      voiceVersion =
        (builtins.fromTOML (builtins.readFile ./packages/voice/pyproject.toml)).project.version;

      # sounddevice dlopens PortAudio. Linux also needs PulseAudio for it.
      wrapVoice =
        system: env:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          libs = [ pkgs.portaudio ] ++ lib.optional pkgs.stdenv.hostPlatform.isLinux pkgs.libpulseaudio;
          libVar =
            if pkgs.stdenv.hostPlatform.isLinux then "LD_LIBRARY_PATH" else "DYLD_FALLBACK_LIBRARY_PATH";
          wrap =
            bin:
            "makeWrapper ${env}/bin/${bin} $out/bin/${bin} --prefix ${libVar} : ${lib.makeLibraryPath libs}";
        in
        pkgs.stdenv.mkDerivation {
          pname = "fish-audio-suite-voice";
          version = voiceVersion;
          dontUnpack = true;
          nativeBuildInputs = [ pkgs.makeWrapper ];
          installPhase = ''
            mkdir -p $out/bin
            ${wrap "fish-audio-suite-voice"}
            ${wrap "fish-voice"}
          '';
        };
    in
    {
      packages = forAllSystems (
        system:
        let
          pythonSet = pythonSets.${system};
          kitEnv = pythonSet.mkVirtualEnv "fish-audio-suite-kit" {
            fish-audio-suite-kit = [ ];
          };
          proxyEnv = pythonSet.mkVirtualEnv "fish-audio-suite-proxy" {
            fish-audio-suite-proxy = [ ];
          };
          voiceEnv = pythonSet.mkVirtualEnv "fish-audio-suite-voice" {
            fish-audio-suite-voice = [
              "cli"
              "tui"
              "fish-realtime"
              "silero"
            ];
          };
        in
        {
          default = proxyEnv;
          fish-audio-suite-kit = kitEnv;
          fish-audio-suite-proxy = proxyEnv;
          fish-audio-suite-voice = wrapVoice system voiceEnv;
        }
      );

      # A bare `nix run` starts the proxy, the one piece meant to run unattended.
      apps = forAllSystems (
        system:
        let
          proxy = {
            type = "app";
            program = "${self.packages.${system}.fish-audio-suite-proxy}/bin/fish-audio-suite-proxy";
            meta.description = "OpenAI-compatible proxy for Fish Audio speech";
          };
        in
        {
          default = proxy;
          fish-audio-suite-proxy = proxy;
          fish-audio-suite-voice = {
            type = "app";
            program = "${self.packages.${system}.fish-audio-suite-voice}/bin/fish-voice";
            meta.description = "Talk to an LLM out loud with fish-voice";
          };
        }
      );

      # `pkgs.fish-audio-suite-proxy` and `pkgs.fish-audio-suite-voice` in a user's own
      # nixpkgs. They are this flake's builds, pinned by its own lock.
      overlays.default = final: _prev: {
        inherit (self.packages.${final.stdenv.hostPlatform.system})
          fish-audio-suite-proxy
          fish-audio-suite-voice
          ;
      };

      # `nix develop`: the tools to work on the repo. uv still manages the virtualenv from
      # uv.lock, on the Nix Python, so `just sync` and `just check` work as anywhere else.
      # That virtualenv is .venv-nix, not .venv: its Python finds the libraries below only
      # inside this shell, so sharing .venv would break it for every tool outside.
      devShells = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          python = pkgs.python312;
          linux = pkgs.stdenv.hostPlatform.isLinux;
          # PyPI wheels expect the libraries of a usual Linux (libstdc++, zlib, ...), and
          # sounddevice loads PortAudio, so the shell puts them on the loader path.
          libs = [
            pkgs.portaudio
          ]
          ++ lib.optionals linux (pkgs.pythonManylinuxPackages.manylinux1 ++ [ pkgs.libpulseaudio ]);
        in
        {
          default = pkgs.mkShell {
            packages = [
              python
              pkgs.uv
              pkgs.just
            ];
            env = {
              UV_PYTHON = python.interpreter;
              UV_PYTHON_DOWNLOADS = "never";
              UV_PROJECT_ENVIRONMENT = ".venv-nix";
              ${if linux then "LD_LIBRARY_PATH" else "DYLD_FALLBACK_LIBRARY_PATH"} = lib.makeLibraryPath libs;
            };
            # Install the git hooks once, as `just hooks` would. A failure (no network for
            # the first sync, say) leaves the shell usable.
            shellHook = ''
              unset PYTHONPATH
              if [ -f lefthook.yml ] && [ ! -e "$(git rev-parse --git-path hooks/pre-push 2>/dev/null)" ]; then
                uv run --quiet lefthook install >/dev/null 2>&1 || echo "Run 'just hooks' to install the git hooks."
              fi
            '';
          };
        }
      );

      nixosModules = {
        proxy = import ./nix/module.nix self;
        default = self.nixosModules.proxy;
      };

      checks = forAllSystems (system: {
        inherit (self.packages.${system})
          fish-audio-suite-kit
          fish-audio-suite-proxy
          fish-audio-suite-voice
          ;
      });
    };
}
