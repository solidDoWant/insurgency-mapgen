# SourceMod on the round server

The builder image installs MetaMod:Source and SourceMod (both GPL, neither is game content) for the 32-bit Linux round server, and the project plugin `mapgen_telemetry`. The versions are the `MMSOURCE_BUILD` and `SOURCEMOD_BUILD` arguments of `../Dockerfile`. `SHA256SUMS` holds the checksum of each download; the image build stops if one does not match. To move to a newer version, change the argument and the sum together.

The image build compiles `mapgen_telemetry.sp` and `mapgen_director.sp`, which both include `mapgen_cache.inc`, with the 64-bit `spcomp64` that ships in the SourceMod archive. The worker copies the addons into the server clone before it starts a round (`mapgen.build.playtest.install_sourcemod`).

## Log lines

The plugin writes to the game log with `LogToGame`. Each line is `mapgen_telemetry <event> key=value ...`:

| Line | When |
| --- | --- |
| `tick_interval s=S` | A game round starts. `S` is the server's tick interval in seconds (`GetTickInterval()`, 6 decimals). The server's own console prints no tick interval, so the plugin does. |
| `stage_start i=N` | Stage `N` (from 0) begins. Stage 0 starts with the round. |
| `stage_end i=N reason=R` | Stage `N` ends. `R` is `captured`, `destroyed` or `round_end`. |
| `captured i=N team=T t=S` | The objective of stage `N` was captured by team `T`. |
| `destroyed i=N team=T t=S` | The cache of stage `N` was destroyed. |
| `teleported uid=U team=T x=X y=Y z=Z` | The server command `mapgen_teleport X Y Z [R]` moved the live Security bot with user id `U`; it picks the bots itself, never the director's puppet, and spreads them on a ring about 48 units apart around the point (the ring's radius is at most 56, or `R` when given and smaller). It logs one line per bot. |
| `teleport_failed reason=R` | `mapgen_teleport` was given bad arguments. Nothing moved. |
| `damage_cache stage=S phase=before ins_cache_health=C damage=D m_iHealth=I m_flHealth=F m_iMaxHealth=M takedamage=T point=P attacker=A` | The server command `mapgen_damage_cache S` found the cache `cache_S` and is about to damage it. `C` is the cvar `ins_cache_health`, the cache's real health. `D` is the blast damage of `mapgen_cache.inc`: 2 × `C`, at least 10000. `I`, `F` and `M` are the cache's health fields, `na` when the entity has none. `P` is `found` or `none` (its control point). `A` is the attacker's client index, 0 for the world. |
| `damage_cache stage=S phase=after m_iHealth=I m_flHealth=F m_iMaxHealth=M` | The damage was applied. `removed=1` replaces `health` when the cache no longer exists. |
| `damage_cache_failed stage=S reason=R` | The command had bad arguments (`bad_arguments`) or no cache (`no_cache`). |
| `cleared uid=U team=3 x=X y=Y z=Z` | `mapgen_teleport` first kills each live Insurgent bot that stands inside the `trigger_capture_zone` holding the target point: an enemy in the zone holds the capture. |
| `objective_state ...` | The server command `mapgen_objective_state` (the objective check sends it when a capture does not complete). Lines: `active=A num=N` (the objective resource's active push point and point count), `cp=I type=T owner=O pos=X Y Z` per control point (type -1 is a capture point), `point=NAME pos=X Y Z` per `point_controlpoint`, and `zone=NAME controlpoint=NAME disabled=D security_inside=S insurgents_inside=I` per `trigger_capture_zone` (`controlpoint` is empty when the plugin cannot read the key; `disabled` is -1 when the entity has no such field). `resource=none` when the game has no objective resource. |
| `pos uid=U team=T x=X y=Y z=Z t=S` | A live bot's position. One line per bot per sample. |

`t` is `GetGameTime()` minus the round start, in game seconds with 2 decimals. The sample timer runs every 5.0 game seconds from the round start. The plugin logs no nav areas; the reader finds them from the map's nav file.

## The director

`mapgen_director` is a test plugin. It checks if Security bots go to the objective when no humans play. The image puts it in `plugins/disabled`, which SourceMod does not load. The worker copies it into `plugins` only for a round with `director: true`. Its gamedata file is `mapgen_director.games.txt`.

The reason the bots stay back, and the lever the plugin uses, are in the comment at the top of `mapgen_director.sp`. In short: the game sends every Security bot to follow a human teammate, and with no humans the bots wait. The plugin adds one puppet player, `mapgen_leader`, to Security. The game takes the puppet for a human. The puppet takes no damage, blocks nothing and is not drawn, and bots do not see it. At the round start and after each objective, the plugin moves the puppet to the active objective. For a capture point, the puppet goes to the centre of the smallest capture zone around the point. For a cache, it goes beside the cache, not into it, so the bots can reach the places around it. When the build worker found a nav area for the stage (next paragraph), the puppet goes to the centre of that area instead, and the cache and capture placement in this paragraph is not used. Otherwise the plugin searches rings around the cache, from 64 units out. It takes the nearest point where a standing player fits on the floor, clear of the cache, at most 18 units higher or lower than the cache and with sight of it. SourceMod cannot read the game's nav mesh, so the plugin tests the point with traces. If no point fits, the puppet goes to the cache itself. The puppet collides with nothing, so it can stand there. If the plugin finds neither, it uses the point's position in `ins_objective_resource`. The puppet then goes down onto the floor. The plugin never moves a measured bot. Security bots walk to the puppet themselves.

In co-op, dead Security bots do not come back when no humans play. The plugin respawns them in waves. A wave comes every `mapgen_director_wave_seconds` game seconds (30 by default), or at once when all Security bots are dead. The game puts each respawned bot at a Security spawn of the active stage. The plugin never counts or respawns the puppet. The build worker writes the ConVar to `cfg/sourcemod/mapgen_director.cfg` from the build option `director_wave_seconds`.

### The leader's nav area

The escort formation puts a slot for each bot around the leader. If the leader stands where the Security bots cannot walk to, the slots are unreachable and the bots stay short of the leader and get stuck. SourceMod cannot read the nav mesh, so the build worker picks the spot. It was chosen over calling the game's nav functions through gamedata because it needs no new offsets that the project cannot check, and it can be tested with nav data built in code.

For a director round, the worker reads the map's BSP, map script and nav file (`mapgen.build.leader_spots`). For each stage it takes the Security spawn zone's nav areas and the objective position. It searches outward from the objective by straight-line distance. The first area that a walk from the spawn reaches on the nav graph (networkx shortest path) is the leader's area. Equal distances go to the lower area id. The worker writes one line per stage, `stage area x y z length`, to `addons/sourcemod/data/mapgen_leader_spots.txt` in the server clone. `length` is the walking distance from the spawn in units. The plugin reads the file at each map start. If the worker cannot make the file (a missing or unreadable input), it writes an empty one and the plugin keeps its own placement. The worker logs a warning with the reason (the input that failed, or the stage that had no objective, no Security spawn or no area the spawn reaches), and the plugin logs a `leader_fallback` line for each stage that has no area.

The plugin writes `mapgen_director leader_area stage=N area=A length=L t=S` right after each `leader` line that used the file. The line gives the area id and the walking length. The summary keeps them in each round's `leader_areas`. The `leader` line has `source=nav_area` for such a stage.

The escort formation stays as it is. The reason is in "Known bias" below: the plugin would need a detour on `INSBotEscortFormation::UpdatePositions`, which the project's disassembly does not include and which breaks the crash rules at the top of `mapgen_director.sp`. The game exposes no setting for a tighter formation that the project has seen.

### Planted charge on a cache stage

Only the Insurgent bots build the game's action to destroy a cache (`CINSBotDestroyCache`). Security bots that escort the puppet reach the cache and stop there. The plugin therefore models a player's planted explosive. This is a modelling choice, not game behaviour. A living Security bot plants a charge when it stays within `mapgen_director_cache_range` units of the active cache (300 by default), with sight of it, for `mapgen_director_cache_seconds` game seconds (10 by default). The puppet never plants a charge. The charge applies the same blast as `mapgen_damage_cache` (the code is in `mapgen_cache.inc`), with that bot as the attacker. The plugin logs a `cache_charge` line just before the blast. The build worker writes both ConVars to `cfg/sourcemod/mapgen_director.cfg` from the build options `director_cache_range` and `director_cache_seconds`. The summary tells, for each destroyed cache, if a charge or other damage destroyed it.

### Lines of the director

The puppet is not a measured bot. The telemetry plugin writes no `pos` lines for it. The build leaves it out of the bot counts, the kills, the stuck events and the telemetry file.

The plugin writes these lines to the game log with `LogToGame`:

| Line | When |
| --- | --- |
| `mapgen_director lever=escort_leader` | The plugin loaded and can spawn the puppet. Logged at every round start, because the game log is not open earlier. |
| `mapgen_director unsupported reason=R` | A hook could not be set up, or the puppet could not be made. `R` is the hook name, `no_gamedata`, `leader_create`, `leader_spawn` or `no_active_objective`. The plugin also writes the error to the SourceMod error log. |
| `mapgen_director constructed action=A team=T i=N uid=U t=S` | The game built the objective action `A` for a bot (`CINSBotCaptureCP`, `CINSBotGuardCP`, `CINSBotGuardDefensive` or `CINSBotEscort`). `T` and `U` are the bot's team and user ID. They are 0 when the bot is not known. The game does not say the bot of a `CINSBotEscort` when it builds it, so the plugin writes that line later, when it finds the bot (within one second, or when the escort ends). `t` is still the time the game built the action. |
| `mapgen_director leader uid=U x=X y=Y z=Z stage=N point=P source=C alive=A team=T fake=F bot=B flags=G t=S` | The plugin moved the puppet, user ID `U`, to the objective of stage `N`. `P` is the objective's index in `ins_objective_resource` (`m_nActivePushPointIndex`). `C` tells how the plugin chose the position: `capture_zone` (the centre of the smallest `trigger_capture_zone` around the point), `cache_side` (the point beside the `obj_weapon_cache` within 160 units of the point, see above), `nav_area` (the centre of the nav area that the worker chose), `cache` (at that cache, when no point beside it fits) or `cp_position` (the point's `m_vCPPositions` entry). The position is moved down onto the floor. `X`, `Y` and `Z` are the chosen point. `A` is 1 when the puppet is alive. `T` is its team. `F` is 1 when the engine calls it a fake client (`IsFakeClient`). `B` is 1 when the game calls it a bot (`FL_FAKECLIENT` in `m_fFlags`, the test that the escort uses). `G` is `m_fFlags`. |
| `mapgen_director escort target=L bot=U t=S` | The escort of the bot with user ID `U` follows the player with user ID `L`. `L` is `none` when the escort has no leader. The plugin reads this once a second and writes a line when the value changes. It also writes the first value in each stage. |
| `mapgen_director escort_end bot=U team=T target=L next=A built=B t=S` | The escort of the bot with user ID `U` and team `T` ended. `L` is the leader it still had, or `none`. When the escort finds no leader, the game ends it, so `none` gives the reason. `A` is the action that follows: one of the four actions above, `none`, or `other` (for example the action that the escort returns to). `B` is the time the game built the escort, or -1.00 when the plugin did not see it built. |
| `mapgen_director escort_rearm bot=U after=D t=S` | The game built a new escort for the bot with user ID `U` after its last escort ended into another action, for example combat. `D` is the game seconds between the end and the new escort. `t` is the time the game built the new escort. |
| `mapgen_director leader_area stage=N area=A length=L t=S` | Written right after a `leader` line with `source=nav_area`. `A` is the nav area id and `L` the walking distance in units from the Security spawn. |
| `mapgen_director leader_fallback stage=N reason=R t=S` | Written right after a `leader` line that did not use a nav area, so the placement is the plugin's own. `R` is `no_file` (the plugin cannot open `data/mapgen_leader_spots.txt`), `empty_file` (the file has no valid line) or `no_stage_entry` (the file has lines, none for stage `N`). The build worker's log says why it wrote an empty file. |
| `mapgen_director leader_cache stage=N dist=D sees=S t=T` | Written right after a `leader` line on a cache stage. `D` is the distance from the puppet's eyes, at the chosen point, to the cache. `S` is 1 when the world does not block the sight line from there to the cache. It shows if the chosen point is in `mapgen_director_cache_range` and in sight. |
| `mapgen_director closest_to_cache stage=N dist=D sees=S t=T` | Written with each `wave` line on a cache stage. `D` is the smallest distance from the eyes of a living Security bot (not the puppet) to the cache. `S` is 1 when that bot sees the cache. Nothing is written when no such bot lives. |
| `mapgen_director bot_timeline bot=U action=A dist=D has_target=H t=S` | Written every 5 game seconds for each living Security bot (not the puppet). `A` is the newest action of the bot among `CINSBotEscort`, `CINSBotCombat` and `CINSBotInvestigate`, or `other` when the plugin knows none. The plugin only knows actions it saw built and not yet ended. `D` is the distance from the bot to the puppet, or -1.0 when there is no puppet. `H` is 1 when the bot's escort still has a leader, and 0 when it has none or has no escort. The path status of the bot is not logged, because the plugin cannot read it cheaply. |
| `mapgen_director cache_charge stage=N bot=U t=S` | The Security bot with user ID `U` planted a charge at the cache of stage `N`. The blast follows at once. |
| `mapgen_director wave n=N respawned=R stage=I t=S` | Reinforcement wave `N` of the game round (from 1) respawned `R` dead Security bots in stage `I`. The build adds the waves of each stage to the round's `waves` in `summary.json`. |

`i` and `t` mean the same as in the telemetry lines.

### Known limits

The director is frozen as it is. Escort-formation slots can be unreachable. It takes objectives on embassy, but rarely on ministry or siege.

### Known bias: the squad moves bunched

The plugin does not change how the Security bots stand around the puppet. The game puts every bot that escorts the same leader in one formation. The game computes the position of each bot in the formation again on every update (`INSBotEscortFormation::UpdatePositions`). A value that the plugin writes is therefore lost at the next update. To spread the bots, the plugin needs a detour on that function that writes into the game's list of formation members. The project's disassembly of the server does not include that function, so nobody can make sure that the layout is correct. The offsets would also not be tested against the nav mesh, so bots could walk into walls. Such a detour also breaks the crash rules at the top of `mapgen_director.sp`.

As a result, the Security bots of a director round often move close together. One burst of fire can kill most of the squad (in one round, 5 of 6 bots died in 2 seconds to one SMG). Read the deaths, the waves and the objectives of a director round with this bias in mind.

## The puppets

`mapgen_puppet` adds puppet players to Security. A puppet is a fake client that an external brain controls over local HTTP. The image puts the plugin in `plugins/disabled`, as it does for the director. The plugin needs the sm-ripext extension, which the image installs from its GitHub release. The image checks the archive against the sum in `../Dockerfile`, as tug2's image does. The protocol is in [`docs/dev/puppet-protocol.md`](../../../docs/dev/puppet-protocol.md).

The plugin creates the puppets before the first round starts. A co-op round stays in pregame while Security has no players, so a round with puppets as the only Security players needs them on Security early. After each map start, when SourceMod has run `mapgen_puppet.cfg`, a timer runs every game second until the first round starts. It creates the puppets that are missing, up to `mapgen_puppet_count` (0 by default, 32 at most). It puts each puppet that is in the game but not on Security on Security, and spawns it with `CINSPlayer::ForceRespawn` from `mapgen_director.games.txt`. The plugin first calls `ChangeClientTeam`. If the puppet is still not on Security after that call, the puppet sends `jointeam 2`, the command that a human client sends. At each round start, the plugin keeps the same puppets. It creates only the ones that are missing, puts them on Security and spawns the dead ones. A new map removes all fake clients, so the plugin then creates a new set. A puppet that dies stays dead until the next round. The puppets keep `FL_FAKECLIENT`, so the telemetry plugin writes `pos` lines for them as for any bot.

The plugin writes these lines to the game log. The game log is not open yet when the plugin creates the first puppets, so the plugin also prints the lines before `answer_failed` in the table to the server console.

| Line | When |
| --- | --- |
| `mapgen_puppet start count=N` | A round starts with `N` puppets asked for. |
| `mapgen_puppet created uid=U` | The plugin created the puppet with user id `U`. |
| `mapgen_puppet joined uid=U from=F team=T via=V squad=S slot=L alive=A` | The plugin moved a puppet that was on team `F` (0 is no team). `T` is its team after the move (2 is Security). `V` is `change_team`, or `jointeam` when `ChangeClientTeam` did not move it. `S` and `L` are its squad and squad slot from the player resource, -1 when it has none. `A` is 1 when it is alive after the spawn. If `T` is not 2, the game refused the move, and the plugin tries again one game second later. |
| `mapgen_puppet puppet uid=U team=T alive=A t=S` | At each round start, for each puppet. `T` is its team. `A` is 1 when it is alive. |
| `mapgen_puppet unsupported reason=R` | `R` is `puppet_create` (the server made no fake client) or `no_gamedata` (no `ForceRespawn`, so a dead puppet cannot spawn). |
| `mapgen_puppet answer_failed reason=R status=S t=T` | The first bad answer from the brain after a good one. The protocol page lists the reasons. |
