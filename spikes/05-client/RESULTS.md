# Experiment 5: the Linux game client in the cluster

**Question:** can the Linux game client run unattended on a cluster GPU?

**Answer so far:** the client runs in a pod with nobody at a real screen. It loaded a map from our pipeline (`sdk_coop_checkpoint`: Wine compile, our map script, server-generated nav) in checkpoint mode, spawned with bots, and rendered in-world frames. Rendering is still software (Mesa llvmpipe), not the Arc GPU. Control is mouse clicks on the virtual display.

## What it takes

- **A logged-in Steam client.** Without one the game exits: `FATAL ERROR: This game requires Steam!`. steamcmd can't stand in, because it never creates `steam.pid`, `sdk32/steamclient.so` or `registry.vdf`. So the pod runs Valve's Steam client (`steam_latest.deb` plus `steam-libs-amd64`/`steam-libs-i386` and the desktop-portal packages, so its dependency check never prompts).
- **User namespaces.** Steam now refuses to start without them (it uses bubblewrap), and the RuntimeDefault seccomp profile blocks them, even in a `hostUsers: false` pod. So the client pod runs with `hostUsers: false` plus `seccompProfile: Unconfined`. The namespace's Pod Security is set to `privileged` to allow that.
- **A non-root user.** Steam refuses to run as root. On first start it shows an interactive dependency prompt in an xterm if any packages are missing.
- **A one-time interactive login** through noVNC (`kubectl port-forward pod/client 6080`). It's saved on the `steam-client-home` volume. The account shows "Online" to friends while Steam runs.
- **The game itself:**
  - Move the client's bundled `bin/libgcc_s.so.1` aside, because it's older than Ubuntu 24.04's libstdc++ needs.
  - Launch with `LD_LIBRARY_PATH=bin:.`.
  - Set `LC_ALL=en_US.UTF-8`. Otherwise a mixed locale (`LC_CTYPE=C`) pops a warning dialog that blocks startup until someone clicks OK.

  Launch command:
  ```
  ./insurgency_linux -game insurgency -windowed -noborder -w 1280 -h 720 -novid -condebug \
    +sv_lan 1 +map "sdk_coop_checkpoint checkpoint"
  ```
- 32-bit, so runc only. Kata (Cloud Hypervisor) can't run 32-bit ELF binaries.

## Still open

1. **GPU rendering.** Xvfb has no DRI3, so Mesa falls back to llvmpipe even though `/dev/dri/renderD128` (shared Arc Pro claim) is in the pod. Candidates: VirtualGL's EGL back end on the render node, a headless gamescope or Weston with Xwayland, or Xorg on the card.
2. **Scripted control** instead of clicks: console input (`-netconport`, or `exec` of a watched cfg), then `spectate`, `setpos`/`setang`, `cl_drawhud 0` and `jpeg` for repeatable screenshots.
3. Set the account to invisible so friends don't see it online.
