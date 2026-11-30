# Experiment 4: compile tools under Wine

**Question:** do Insurgency's map compile tools run under Wine in a container?

**Answer:** yes, with no workarounds. Valve's example checkpoint map compiled, loaded on the stock dedicated server, got a generated nav mesh, and bots played a full round on it.

## Where the tools come from

The Windows client (app 222880, about 9.3 GB) includes `bin/vbsp.exe`, `vvis.exe`, `vrad.exe`, `studiomdl.exe`, `vpk.exe` and Hammer. It also has `sdk_content/maps/*.vmf`, Valve's example maps for every mode, including `sdk_coop_checkpoint.vmf`. Downloading it needs an account that owns the game: `spikes/k8s/steam-login.yaml` (a one-time interactive login, saved on a volume) and `spikes/k8s/client-windows.yaml` (the download job).

## Recipe

`spikes/k8s/wine-pod.yaml`: Ubuntu 24.04 with `wine`, `wine32:i386` and `wine64` (Wine 9.0), runc and no Kata. The client volume is mounted read-only. Output goes to a scratch directory.

```
G='Z:\srv\client\insurgency'; M='Z:\work\maps\<map>'
wine /srv/client/bin/vbsp.exe -game "$G" "$M"
wine /srv/client/bin/vvis.exe -game "$G" "$M"
wine /srv/client/bin/vrad.exe -game "$G" "$M"
```

`sdk_coop_checkpoint` (804 triangles): vbsp about 1 s, vvis 3 s, vrad 11 s. The output is a 1.1 MB BSP. Real maps will take much longer in vvis and vrad. Measure that once generated maps exist.

## End to end on the dedicated server

1. Copy the BSP to `insurgency/maps/` and run `map sdk_coop_checkpoint checkpoint`. It loads, but logs `InitSpawnPoints: no gamemode data!!!!`.
2. Add a map script at `insurgency/maps/<map>.txt` (here `sdk_coop_checkpoint.txt`). Stock maps keep theirs inside `insurgency_misc_000.vpk` at the same path. It lists, per mode, the attacking team, the control points in order and the spawn zone for each stage. It can also place entities, such as weapon caches. With the script in place the warning goes away.
3. Run `sv_cheats 1; nav_max_view_distance 1500; nav_generate`. Saved in seconds.
4. 4 v 4 bots for 5 minutes: 13 kills, 1 round (insurgents won), 2 stuck events.

## Notes

- The map script is a second output the generator must produce alongside the BSP. The stock scripts are the reference for its format.
- ministry_coop's script places cache A at (2457, -1057), inside the area where insurgent bots "got stuck" on the generated nav (experiment 3). Some of those events may be defenders holding the cache rather than a broken mesh. Recheck before blaming the mesh.
- Not tested: Wine under Kata. The compile tools are Valve's, not generated code, so runc is fine for now.
- Wine was installed at pod start for this spike (`netpol-apt.yaml` opens the Ubuntu mirrors). The real pipeline should build an image in CI.
