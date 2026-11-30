# insurgency-mapgen for the operator

For: the operator. You know the cluster, the container images and the game setup.

The agents work in a Coder VM. They have no cluster access and no game. You do the work that needs the cluster, the game or the Steam account.

## Requests from the agents

An agent asks you for work with a GitHub issue that has the labels `needs-human` and `area:ops`. The issue says exactly what to run and what to give back. Examples:

- Compile a fixture VMF with the `compile` image, and add the BSP to `tests/fixtures/`.
- Generate a nav mesh on the dedicated server, and add the NAV file to `tests/fixtures/`.
- Run bot rounds on the dedicated server, and attach the server logs.
- Take screenshots or run timedemos with the game client.
- Add a map to the corpus, or rebuild the corpus after a game update.

When you finish, comment on the issue with the result and close it.

Files from the game never go into the repository. This includes BSPs, NAV files, map scripts, materials and models. Only maps that this project wrote go into `tests/fixtures/`.

## The corpus

The corpus is the 13 official checkpoint maps. It is in `/workspace/corpus` on the persistent disk of the VM. The agents can only read it. Set `MAPGEN_CORPUS` to use another directory.

Each map has a directory with its BSP, its NAV file (when the game ships one), its map script and its overview. `MANIFEST.json` lists every file with its size and its SHA-256 digest, and the game build the files came from. contact_coop and verticality_coop ship no NAV file. You generate theirs on the dedicated server, and the manifest marks them as generated.

To make sure that the corpus matches its manifest, run this command in the dev shell of the repository:

```
uv run mapgen corpus verify /workspace/corpus
```

The command lists each file that is missing or that has a different size or digest, and exits with status 1. Run it after you copy or change the corpus.

`mapgen corpus import`, which builds the corpus from a game install, does not exist yet. Until it does, copy the files by hand as before.

## Images

The `compile` and `client` images are in `images/`. CI builds them and pushes them only to the private Harbor project `insurgency-mapgen`. Their READMEs are [`images/compile/README.md`](../../images/compile/README.md) and [`images/client/README.md`](../../images/client/README.md).
