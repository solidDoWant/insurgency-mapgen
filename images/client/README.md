# client

The Linux Insurgency client's runtime. The game won't start without a logged-in Steam client, so the image carries Valve's Steam client (as user `player`, since Steam refuses root), 32-bit Mesa, VirtualGL for rendering on a GPU while showing on a virtual display, and noVNC for the one-time Steam login.

The game isn't in the image. Mount a clone of the Linux client (app 222880) at `/srv/client`, from an ext4 volume: the 32-bit binaries break on 64-bit inode numbers. Mount Steam's home, which holds its install and saved login, at `/home/player`.

One role per container, sharing `/tmp/.X11-unix` through a volume:

| Container args | Runs |
| --- | --- |
| `xvfb` | the virtual display `:99` |
| `vnc` | x11vnc on localhost:5900 |
| `novnc` | noVNC on localhost:6080, for `kubectl port-forward` during the Steam login |
| `steam` | prepares the game volume, then the Steam client |

In the `steam` container:

- `client-launch gpu|sw MAP [args]` starts the game (on the GPU through `vglrun -d egl0`, or in software), gets past the locale dialog and waits until the console answers.
- `client-cmd 'cmd' ...` types console commands.
- `client-shot X Y Z PITCH YAW` takes a clean screenshot from a fixed camera into `insurgency/screenshots/`.

The pod needs `hostUsers: false`, seccomp `Unconfined` (Steam needs nested user namespaces) and runc, not Kata (32-bit). See `spikes/05-client/RESULTS.md`.

Private registry only (Harbor): the image contains Valve's Steam client.

Ubuntu packages come from the main archive (`archive.ubuntu.com`), so a rebuild picks up the current security fixes. The build also upgrades the base image's own packages, because Harbor refuses images with High CVEs. To rebuild with newer packages, bump `IMAGE_REVISION`.
