# Experiment 5: the Linux game client in the cluster

**Question:** can the Linux game client run unattended on a cluster GPU?

**Answer:** yes. The client runs in a pod with nobody at a real screen, on a shared Arc Pro GPU. It loaded a map from our pipeline (`sdk_coop_checkpoint`: Wine compile, our map script, server-generated nav) in checkpoint mode, spawned with bots, and rendered in-world frames on the GPU. Console commands are scripted, and fixed-camera screenshots are repeatable.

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

## Frame rate

The same recorded demo (30.7 s of bots fighting, 1859 frames) played back with `fps_max 0; timedemo bench`, 1280x720:

| Renderer | Result |
| --- | --- |
| Arc Pro via VirtualGL | 185.6 fps (5.4 ms/frame) |
| Software (llvmpipe, 4 CPUs) | 21.3 fps (46.9 ms/frame) |

The GPU is about 8.7x faster. `Unexpected NULL texture in CShaderAPIDx8::CopyRenderTargetToTextureEx()` floods the console in both modes, so it's the game on this map, not VirtualGL.

## Scripted control

Helpers, now in `images/client/bin/` (baked into the client image; during the spike they were copied into the pod's `/usr/local/bin`):

- `client-launch gpu|sw MAP [args]` (re)starts the game, clicks past the locale dialog, waits for the local client to join, and checks the console responds.
- `client-cmd 'cmd' ...` opens the console with the backtick key, types the commands as one line, and ends with `hideconsole`.
- `client-shot X Y Z PITCH YAW` turns on cheats, god mode, notarget and noclip, hides the HUD, weapon and notify text, flies to the position, and presses F11 (bound to `jpeg` during the session), so the console isn't in the picture. Output goes to `insurgency/screenshots/<map>NNNN.jpg`.

What didn't work:
- `-netconport` opens a TCP console that streams output but ignores input, with or without `-netconpassword`/`PASS`.
- Key binds made at startup (`+exec` of a cfg) are gone by the time the client has joined. Bind keys from the console after joining instead.
- The game window needs explicit keyboard focus (`xdotool windowfocus`), because Xvfb has no window manager. Mouse clicks work without it.

Example shots: `shot-overview.jpg` (above the play area, looking along the objectives) and `shot-cp-a.jpg` (player height, spawn side, looking at CP A).

## Still open

1. A small black square in the top-left corner of every frame, in both renderers. Find out what draws it, or crop it.
2. Spawning still needs two clicks on the squad and loadout menus. Find console commands for that, or use spectator mode for screenshots.
3. Bake VirtualGL, the locale and the helper scripts into a CI-built image instead of installing them at pod start.
