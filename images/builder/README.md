# builder

The build service: the Temporal worker and the HTTP gateway. One image runs both. It holds Wine, Xvfb, the `compile-map` script and `mapgen`, installed from `uv.lock`.

It holds no game files and no Steam login. The cluster mounts the Windows client and the dedicated server as volumes.

Build it from the repository root, not from this directory:

```
make -C images/builder image
```

The tag is `sha-` and the first 12 hex digits of the commit, for example `builder:sha-0123456789ab`. CI rebuilds and pushes it when `src/**`, `pyproject.toml`, `uv.lock` or this directory change.

The image runs `python -m mapgen.build.worker`. Its argument selects the process: `worker` (the default) or `gateway`. The chart passes the argument.

It also holds the 32-bit runtime for the Linux dedicated server (`srcds_linux`). The worker uses that server for the bot rounds. It uses the x64 server under Wine only to generate the nav.

Private registry only (Harbor), like every image in this repository.

Ubuntu packages come from the main Ubuntu archive (`archive.ubuntu.com`), so a base-stage rebuild picks up the current noble packages, including security fixes. The dated snapshot host was too slow to rebuild from.

The image also holds MetaMod:Source, SourceMod and the `mapgen_telemetry` plugin in `/opt/sourcemod`, for the round server. The worker copies them into the server clone. Versions, checksums and the log line format are in `sourcemod/`.
