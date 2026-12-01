# builder

The build service: the Temporal worker and the HTTP gateway. One image runs both. It holds Wine, Xvfb, the `compile-map` script and `mapgen`, installed from `uv.lock`.

It holds no game files and no Steam login. The cluster mounts the Windows client and the dedicated server as volumes.

Build it from the repository root, not from this directory:

```
make -C images/builder image
```

The tag is `sha-` and the first 12 hex digits of the commit, for example `builder:sha-0123456789ab`. CI rebuilds and pushes it when `src/**`, `pyproject.toml`, `uv.lock` or this directory change.

The worker is the default command (`python -m mapgen.build.worker`). The gateway pod runs `python -m mapgen.build.gateway`.

Private registry only (Harbor), like every image in this repository.
