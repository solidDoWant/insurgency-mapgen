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
      in
      {
        devShells.default = requireGitSource (pkgs.mkShell {
          packages = [
            python
            # Python dependencies (runtime and dev: pytest, hypothesis, mypy)
            # come from uv into .venv, pinned by uv.lock, never from Nix.
            # `make` runs every tool through `uv run`.
            pkgs.uv
            # ruff is a native binary: PyPI's manylinux build needs a glibc
            # loader at /lib64, which neither the CI image nor NixOS has.
            # flake.lock pins it instead of uv.lock.
            pkgs.ruff
            pkgs.gnumake
            # git pinned by flake.lock, so local runs and CI use one version.
            pkgs.git
            # gh is deliberately NOT provided here: the agents' VM reaches
            # GitHub through its own gh, and a dev-shell gh would shadow it
            # on PATH.
            pkgs.jq
            pkgs.shellcheck
            # Link and anchor check for the Markdown docs (make docs-check).
            pkgs.lychee
          ];

          UV_PYTHON = "${python}/bin/python3.12";
          UV_PYTHON_DOWNLOADS = "never";
          UV_NO_MANAGED_PYTHON = "1";
          # uv's cache and the worktrees sit on different file systems in the
          # agents' VM, so hard links fail; copy without the warning.
          UV_LINK_MODE = "copy";
          # Wheels from PyPI (numpy, srctools) are built for manylinux and
          # load the C++ runtime and zlib by name; Nix has no /usr/lib.
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];
        });
      });
}
