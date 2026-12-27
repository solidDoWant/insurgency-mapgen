{
  description = "insurgency-mapgen development environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};

        # Evaluated as a path flake (`path:...`, or builtins.getFlake on a
        # bare path), Nix copies the whole directory into the store,
        # gitignored output, .venv and caches included, on every evaluation
        # of a changed tree. Git sources carry rev (clean) or dirtyRev
        # (dirty); path sources carry neither, so the dev shell refuses them.
        requireGitSource = value:
          if self ? rev || self ? dirtyRev then
            value
          else
            throw ''
              insurgency-mapgen: this flake was evaluated as a path flake, so Nix copied the whole directory to ${self.outPath}.
              Run `nix develop` inside the checkout or worktree instead, or use builtins.getFlake "git+file://''${toString ./.}".
              Reclaim the space with: nix store delete ${self.outPath}
            '';

        # The one interpreter: uv builds .venv from it and never downloads
        # one (UV_PYTHON_DOWNLOADS). pyproject.toml's requires-python must
        # admit it.
        python = pkgs.python312;

        # The time-skipping test server the build-workflow tests start. The
        # Python SDK would download an unpinned "latest" build at test time;
        # this pins the release and its hash so tests need no network. The
        # release is a native binary linked against /lib64, which neither the
        # CI image nor NixOS has, so autoPatchelfHook rewrites its loader.
        temporalTestServerRelease = {
          x86_64-linux = {
            arch = "amd64";
            hash = "sha256-9Xf/qoDndahUpo70d2j5czfs30o/Ft/Y1RyzqnO9kFY=";
          };
          aarch64-linux = {
            arch = "arm64";
            hash = "sha256-i5gTppQFhplTx/Ln2d8BP0RgoHO09rDv6yuLZDzXHHw=";
          };
        };
        temporalTestServerVersion = "1.41.1";
        temporalTestServer =
          let release = temporalTestServerRelease.${system} or null;
          in
          if release == null then null else
          pkgs.stdenv.mkDerivation {
            pname = "temporal-test-server";
            version = temporalTestServerVersion;
            src = pkgs.fetchurl {
              url = "https://github.com/temporalio/sdk-java/releases/download/v${temporalTestServerVersion}/temporal-test-server_${temporalTestServerVersion}_linux_${release.arch}.tar.gz";
              inherit (release) hash;
            };
            nativeBuildInputs = [ pkgs.autoPatchelfHook ];
            buildInputs = [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];
            installPhase = ''
              install -Dm755 temporal-test-server "$out/bin/temporal-test-server"
            '';
          };
      in
      {
        # The headless browser for scripts/screenshot-dashboard.sh. A package, not
        # a dev shell tool: the CI image is built from the dev shell and has no
        # use for a browser.
        # A machine without /etc/fonts (the test machine) has no font at all, and Chromium exits on some pages.
        packages.dashboard-browser = pkgs.writeShellScriptBin "chromium" ''
          [ -e /etc/fonts/fonts.conf ] || export FONTCONFIG_FILE="''${FONTCONFIG_FILE:-${pkgs.makeFontsConf { fontDirectories = [ pkgs.dejavu_fonts ]; }}}"
          exec ${pkgs.chromium}/bin/chromium "$@"
        '';

        devShells.default = requireGitSource (pkgs.mkShell {
          packages = [
            python
            # Python dependencies (runtime and dev: pytest, hypothesis, ty)
            # come from uv into .venv, pinned by uv.lock, never from Nix.
            # `make` runs every tool through `uv run`.
            pkgs.uv
            # ruff is a native binary: PyPI's manylinux build needs a glibc
            # loader at /lib64, which neither the CI image nor NixOS has.
            # flake.lock pins it instead of uv.lock. (ty has the same build but
            # stays in uv.lock: scripts/ty.py starts it with Python's loader.)
            pkgs.ruff
            pkgs.gnumake
            # git pinned by flake.lock, so local runs and CI use one version.
            pkgs.git
            # gh is deliberately NOT provided here: the agents' VM reaches
            # GitHub through its own gh, and a dev-shell gh would shadow it
            # on PATH.
            pkgs.jq
            # flock(1) for scripts/agents/pytest-remote*.sh. The CI image has only
            # the tools of this list.
            pkgs.flock
            pkgs.shellcheck
            # Link and anchor check for the Markdown docs (make docs-check).
            pkgs.lychee
            # Chart checks (the chart stage): lint and render the chart, then
            # validate the output against Kubernetes and KEDA schemas.
            pkgs.kubernetes-helm
            pkgs.kubeconform
          ] ++ pkgs.lib.optional (temporalTestServer != null) temporalTestServer;

          UV_PYTHON = "${python}/bin/python3.12";
          UV_PYTHON_DOWNLOADS = "never";
          UV_NO_MANAGED_PYTHON = "1";
          # UV_LINK_MODE stays unset: uv then hard-links packages from its cache,
          # so a worktree's .venv costs almost no disk. That needs the cache on
          # the worktrees' file system; on the agents' VM, UV_CACHE_DIR puts it
          # there. On two file systems uv warns and copies.
          # Wheels from PyPI (numpy, srctools) are built for manylinux and
          # load the C++ runtime and zlib by name; Nix has no /usr/lib.
          # Binary the build-workflow tests use; the tests fail when it is unset.
          MAPGEN_TEMPORAL_TEST_SERVER =
            if temporalTestServer == null then "" else "${temporalTestServer}/bin/temporal-test-server";
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];
        });
      });
}
