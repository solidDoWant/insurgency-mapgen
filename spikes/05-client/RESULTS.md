# Experiment 5: the Linux game client in the cluster

**Question:** can the Linux game client run unattended on a cluster GPU?

**Answer:** yes. The client runs in a pod with nobody at a real screen, on a shared Arc Pro GPU. It loaded a map from our pipeline (`sdk_coop_checkpoint`: Wine compile, our map script, server-generated nav) in checkpoint mode, spawned with bots, and rendered in-world frames on the GPU. Control is still mouse clicks on the virtual display; scripted console control is next.

## What it takes

- **A logged-in Steam client.** Without one the game exits: `FATAL ERROR: This game requires Steam!`. steamcmd can't stand in, because it never creates `steam.pid`, `sdk32/steamclient.so` or `registry.vdf`. So the pod runs Valve's Steam client (`steam_latest.deb` plus `steam-libs-amd64`/`steam-libs-i386` and the desktop-portal packages, so its dependency check never prompts).
- **User namespaces.** Steam now refuses to start without them (it uses bubblewrap), and the RuntimeDefault seccomp profile blocks them, even in a `hostUsers: false` pod. So the client pod runs with `hostUsers: false` plus `seccompProfile: Unconfined`. The namespace's Pod Security is set to `privileged` to allow that.
- **A non-root user.** Steam refuses to run as root. On first start it shows an interactive dependency prompt in an xterm if any packages are missing.
- **A one-time interactive login** through noVNC (`kubectl port-forward pod/client 6080`). It's saved on the `steam-client-home` volume. The account shows "Online" to friends while Steam runs.
- **Locale:** the base image has no `locale-archive`. Install `locales` and run `locale-gen en_US.UTF-8`.
- **The game itself:**
  - Move the client's bundled `bin/libgcc_s.so.1` aside, because it's older than Ubuntu 24.04's libstdc++ needs.
  - Launch with `LD_LIBRARY_PATH=bin:.`.
  - A `SetLocale('en_US.UTF-8') failed` warning dialog blocks startup until OK is clicked. It still appears after generating the locale, even though a 32-bit test program can set it, so the launcher clicks it away (`xdotool`, OK is 101 px below the dialog's top edge).

  Launch command:
  ```
  ./insurgency_linux -game insurgency -windowed -noborder -w 1280 -h 720 -novid -condebug \
    +sv_lan 1 +map "sdk_coop_checkpoint checkpoint"
  ```
- 32-bit, so runc only. Kata (Cloud Hypervisor) can't run 32-bit ELF binaries.

## GPU rendering

On plain Xvfb, Mesa falls back to llvmpipe (Xvfb has no DRI3), even with the shared Arc Pro's `/dev/dri/renderD128` in the pod. Two routes worked:

- **VirtualGL (chosen).** Run `vglrun -d egl0 ./insurgency_linux ...` on Xvfb, using `virtualgl` and `virtualgl32` 3.1.5. VirtualGL renders the game's OpenGL on the Arc through EGL and copies finished frames to Xvfb: `[VGL] Opening EGL device egl0`, `Using pixel buffer objects for readback`. Use the device ID (`egl0`), not a path: VirtualGL matches devices by their card node (`/dev/dri/card1`), which the pod can't open, while Mesa itself renders through the render node. Xvfb keeps working with `xdotool` input and the noVNC view.
- **Weston headless + Xwayland.** `weston --backend=headless --renderer=gl --xwayland` renders on the Arc, and X clients on its display get `iris` directly. But Xwayland ignores `xdotool` input, so the startup dialog can't be dismissed, and noVNC (which shows Xvfb) can't show it. Dropped.

`gpu-frame.png` is a GPU-rendered frame. `first-frame.png` is the earlier software one.

## Still open

1. **Frame rate** under VirtualGL, compared with software.
2. **Scripted control** instead of clicks: console input (`-netconport`, or `exec` of a watched cfg), then `spectate`, `setpos`/`setang`, `cl_drawhud 0` and `jpeg` for repeatable screenshots.
3. Set the account to invisible so friends don't see it online.
