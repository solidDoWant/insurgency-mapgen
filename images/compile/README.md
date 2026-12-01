# compile

Runs Insurgency's own map compilers (vbsp, vvis, vrad, from the Windows client's `bin/`) under Ubuntu's Wine 9.0.

The tools and game content aren't in the image. Mount the Windows client (app 222880, downloaded with `+@sSteamCmdForcePlatformType windows`) at `/srv/client`, then:

```
compile-map /work/maps/mymap.vmf [OUT_DIR]
```

It writes `mymap.bsp` and the tools' log `mymap.log`, and exits non-zero if the map leaks or a step produces nothing. `VVIS_ARGS` and `VRAD_ARGS` pass extra arguments (for example `VRAD_ARGS=-final`). The Wine prefix is created on first use.

Private registry only (Harbor), like every image in this repository.

Ubuntu packages come from `snapshot.ubuntu.com` at the date in the `UBUNTU_SNAPSHOT` build argument of the Dockerfile (format `yyyymmddThhmmssZ`). To move to newer packages, change that value and bump `IMAGE_REVISION`.
