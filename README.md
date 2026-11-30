# insurgency-mapgen

A system that designs, builds, compiles and tests co-op Checkpoint maps for Insurgency (2014) with no human
working in Hammer. An LLM makes the design decisions. Deterministic code builds the geometry, and a set of
analyzers, bot playtests and human ratings judge the results.

The design, goals and roadmap are in the project's design doc (shared separately).

## Status

Phase 0: short experiments that settle the architecture before anything is built.

| # | Question | Result |
| --- | --- | --- |
| 1 | Can headless Claude Code run on the subscription, read images, and survive usage limits? | Yes (pod token deferred), see `spikes/01-headless-claude` |
| 2 | Can bots play the attacking (security) side in Checkpoint? | Yes; measuring captures needs a SourceMod plugin, see `spikes/02-bot-vs-bot` |
| 3 | Can a nav mesh be generated on a dedicated server with nobody connected? | Yes, with `nav_max_view_distance 1500`; the raw mesh needs fixing (7x more stuck bots than stock), see `spikes/03-nav` |
| 4 | Do Insurgency's compile tools run under Wine in a container? | Yes; compiled, loaded and bot-played the SDK checkpoint map, see `spikes/04-wine-compile` |
| 5 | Can the Linux game client run unattended on a cluster GPU? | Yes: runs our compiled map on a shared Arc Pro via VirtualGL (needs the Steam client, user namespaces, a one-time login), see `spikes/05-client` |

## Layout

- `SPEC.md`: what is being built now and the rules for it. `CLAUDE.md`: the operating manual for the agents that build it.
- `src/mapgen/`: the Python package and its command line tool, `mapgen`. Today it has `mapgen --version`, `mapgen corpus import`, which builds the official map corpus from a game install, and `mapgen corpus verify`, which checks the corpus against its manifest.
- `tests/`: unit tests. `tests/corpus/` has the tests that need the official corpus (`make corpus-check`), and `tests/fixtures/` will hold the small maps this project writes.
- `docs/`: one set of pages per reader. [`docs/README.md`](docs/README.md) lists them. `docs/acceptance/` holds the owner's checklist for each phase.
- `flake.nix`, `pyproject.toml`, `uv.lock`, `Makefile`: the dev shell, the Python dependencies and the commands. Run `nix develop`, then `make help`.
- `ci.yaml` and `.tekton/`: CI on the cluster's Tekton. `ci.yaml` names the stages, and `.tekton/pull-request.yaml` and `.tekton/push.yaml` run them.
- `scripts/agents/`: the scheduler that runs the agents, and its helpers. `scripts/`: the checks that `make` runs.
- `.claude/`: the agents' definitions and commands, and the vendored `simple-english` skill.
- `images/`: the project's container images, built by Tekton CI (`.tekton/images/`) and pushed to the private Harbor project `insurgency-mapgen` from `master`. They hold Valve software (or only work with it), so they never go to a public registry.
  - `compile/`: Ubuntu's Wine plus `compile-map`, which runs Insurgency's vbsp, vvis and vrad from a mounted Windows client.
  - `client/`: the Linux game client's runtime: Valve's Steam client, 32-bit Mesa, VirtualGL, Xvfb and noVNC, one role per container (`client-entrypoint xvfb|vnc|novnc|steam`), plus `client-launch`, `client-cmd` and `client-shot` for driving the game.
  - Bump `IMAGE_REVISION` in an image's Makefile with every change to it; the tag is how the cluster picks up a new build.
- `spikes/`: Phase 0 experiments, their results and the manifests for the throwaway `mapgen-spike` namespace.
  - `spikes/k8s/`: stock dedicated server, golden volume, Steam login and downloads, Wine and client pods.
  - `spikes/bin/`: helper scripts for driving experiment servers.

Delete the `mapgen-spike` namespace to remove everything the experiments created (this also deletes both saved Steam logins).
