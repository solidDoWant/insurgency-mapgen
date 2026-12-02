# SourceMod on the round server

The builder image installs MetaMod:Source and SourceMod (both GPL, neither is game content) for the 32-bit Linux round server, and the project plugin `mapgen_telemetry`. The versions are the `MMSOURCE_BUILD` and `SOURCEMOD_BUILD` arguments of `../Dockerfile`. `SHA256SUMS` holds the checksum of each download; the image build stops if one does not match. To move to a newer version, change the argument and the sum together.

The image build compiles `mapgen_telemetry.sp` and `mapgen_director.sp` with the 64-bit `spcomp64` that ships in the SourceMod archive. The worker copies the addons into the server clone before it starts a round (`mapgen.build.playtest.install_sourcemod`).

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

## The director

`mapgen_director` is a test plugin. It checks if Security bots go to the objective when no humans play. The image puts it in `plugins/disabled`, which SourceMod does not load. The worker copies it into `plugins` only for a round with `director: true`. Its gamedata file is `mapgen_director.games.txt`.

The reason the bots stay back, and the lever the plugin uses, are in the comment at the top of `mapgen_director.sp`. In short: the game sends every Security bot to follow a human teammate, and with no humans the bots wait. The plugin adds one puppet player, `mapgen_leader`, to Security. The game takes the puppet for a human. The puppet takes no damage, blocks nothing and is not drawn, and bots do not see it. At the round start and after each objective, the plugin moves the puppet to the floor under the active objective. The plugin never moves a measured bot. Security bots walk to the puppet themselves.

The puppet is not a measured bot. The telemetry plugin writes no `pos` lines for it. The build leaves it out of the bot counts, the kills, the stuck events and the telemetry file.

The plugin writes these lines to the game log with `LogToGame`:

| Line | When |
| --- | --- |
| `mapgen_director lever=escort_leader` | The plugin loaded and can spawn the puppet. Logged once, at the first map start. |
| `mapgen_director unsupported reason=R` | A hook could not be set up, or the puppet could not be made. `R` is the hook name, `no_gamedata`, `leader_create`, `leader_spawn` or `no_active_objective`. The plugin also writes the error to the SourceMod error log. |
| `mapgen_director constructed action=A team=T i=N uid=U t=S` | The game built the objective action `A` for a bot (`CINSBotCaptureCP`, `CINSBotGuardCP`, `CINSBotGuardDefensive` or `CINSBotEscort`). `T` and `U` are the bot's team and user ID. They are 0 when the bot is not known, which is always the case for `CINSBotEscort`. |
| `mapgen_director leader uid=U x=X y=Y z=Z stage=N t=S` | The plugin moved the puppet, user ID `U`, to the objective of stage `N`. |
| `mapgen_director escort target=L bot=U t=S` | The bot with user ID `U` took the puppet, user ID `L`, as its leader. Logged once per bot and stage. |

`i` and `t` mean the same as in the telemetry lines.
