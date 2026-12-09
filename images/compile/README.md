# compile

Runs Insurgency's own map compilers (vbsp, vvis, vrad, from the Windows client's `bin/`) under Ubuntu's Wine 9.0.

The tools and game content aren't in the image. Mount the Windows client (app 222880, downloaded with `+@sSteamCmdForcePlatformType windows`) at `/srv/client`, then:

```
compile-map /work/maps/mymap.vmf [OUT_DIR]
```

It writes `mymap.bsp` and the tools' log `mymap.log`, and exits non-zero if the map leaks or a step produces nothing. `VVIS_ARGS` and `VRAD_ARGS` pass extra arguments (for example `VRAD_ARGS=-final`). The Wine prefix is created on first use.

Private registry only (Harbor), like every image in this repository.

Ubuntu packages come from the main archive (`archive.ubuntu.com`), so a rebuild picks up the current security fixes. The build also upgrades the base image's own packages, because Harbor refuses images with High CVEs. To rebuild with newer packages, bump `IMAGE_REVISION`.
