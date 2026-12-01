# SourceMod on the round server

The builder image installs MetaMod:Source and SourceMod (both GPL, neither is game content) for the 32-bit Linux round server, and the project plugin `mapgen_telemetry`. The versions are the `MMSOURCE_BUILD` and `SOURCEMOD_BUILD` arguments of `../Dockerfile`. `SHA256SUMS` holds the checksum of each download; the image build stops if one does not match. To move to a newer version, change the argument and the sum together.

The image build compiles `mapgen_telemetry.sp` with the 64-bit `spcomp64` that ships in the SourceMod archive. The worker copies the addons into the server clone before it starts a round (`mapgen.build.playtest.install_sourcemod`).

## Log lines

The plugin writes to the game log with `LogToGame`. Each line is `mapgen_telemetry <event> key=value ...`:

| Line | When |
| --- | --- |
| `tick_interval s=S` | A game round starts. `S` is the server's tick interval in seconds (`GetTickInterval()`, 6 decimals). The server's own console prints no tick interval, so the plugin does. |
| `stage_start i=N` | Stage `N` (from 0) begins. Stage 0 starts with the round. |
| `stage_end i=N reason=R` | Stage `N` ends. `R` is `captured`, `destroyed` or `round_end`. |
| `captured i=N team=T t=S` | The objective of stage `N` was captured by team `T`. |
| `destroyed i=N team=T t=S` | The cache of stage `N` was destroyed. |
| `teleported i=N x=X y=Y z=Z` | The server command `mapgen_teleport N X Y Z` moved client `N`. |
| `teleport_failed i=N reason=R` | `mapgen_teleport` was given bad arguments or a client that is not alive in the game. Nothing moved. |
| `pos uid=U team=T x=X y=Y z=Z t=S` | A live bot's position. One line per bot per sample. |

`t` is `GetGameTime()` minus the round start, in game seconds with 2 decimals. The sample timer runs every 5.0 game seconds from the round start. The plugin logs no nav areas; the reader finds them from the map's nav file.
