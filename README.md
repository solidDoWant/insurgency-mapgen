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
| 5 | Can the Linux game client run unattended on a cluster GPU? | Partly: runs our compiled map in a pod (needs the Steam client, user namespaces, a one-time login); software rendering so far, see `spikes/05-client` |

## Layout

- `spikes/k8s/`: manifests for the throwaway `mapgen-spike` namespace (stock dedicated server, test server pod).
- `spikes/bin/`: helper scripts for driving experiment servers.

Delete the `mapgen-spike` namespace to remove everything the experiments created.
