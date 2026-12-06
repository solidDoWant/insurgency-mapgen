# Puppet protocol

For: developers of the puppet brain and the `mapgen_puppet` plugin.

A puppet is a fake client on Security or on the Insurgents. The SourceMod plugin `mapgen_puppet` (`images/builder/sourcemod/mapgen_puppet.sp`) controls the puppets in the round server. The brain is a Python HTTP server that decides what the puppets do. It runs on `127.0.0.1` in the pod of the round server. `mapgen.build.puppet_protocol` is the Python side of the protocol. It reads and writes both documents, and it has a stand-in brain for tests.

## When the puppets exist

A co-op round stays in pregame while Security has no players. The plugin therefore creates the puppets before the first round starts. After each map start, when SourceMod has run `mapgen_puppet.cfg`, a timer runs every game second until the first round starts. It waits until the server runs frames and an Insurgent player is in the game. Then it creates the missing puppets, up to `mapgen_puppet_count` on Security and `mapgen_puppet_insurgent_count` on the Insurgents (0 by default). It puts each puppet that is not on its team on its team. A Security puppet moves with `ChangeClientTeam` or `jointeam`. In co-op the game refuses these for the Insurgents, so an Insurgent puppet moves with `CINSPlayer::ForceChangeTeam`. The plugin calls it only for its own Insurgent puppets. The Insurgent puppets are not the Insurgent players that the timer waits for. For each puppet on its team that is not ready, the plugin chooses a free squad slot that no other puppet or player of that team holds, and the puppet joins it with `joinsquad`. The plugin reads the slot back from the game's `player_pick_squad` event and from the player resource. Only when both show the chosen slot does the puppet confirm the kit with `inventory_confirm` and does the plugin spawn it. A puppet is ready when its slot is confirmed, the game spawned it on its team, and it is alive. A Security player counts for the round only when it has a squad slot and a kit and is alive. If a puppet is not in the game 5 game seconds after it was created, the plugin kicks it and creates it again. The [builder plugin page](../../images/builder/sourcemod/README.md#the-puppets) lists the log lines of these steps. At each round start, including the restart by `mp_restartround`, the plugin keeps the same puppets. It creates only the missing ones and does the squad, kit and spawn steps for the dead ones. A puppet that dies in a round stays dead until the next round. A new map removes all fake clients, so the plugin creates a new set after a map change. The plugin sends no request before the first round start.

## Exchange

The plugin needs the sm-ripext extension, which gives SourceMod an HTTP client and JSON. Every 0.1 game seconds, the plugin sends one `POST` to the URL in the ConVar `mapgen_puppet_url` (default `http://127.0.0.1:27080/step`). The body is a request with the observations of all living puppets. The brain answers with status 200 and one command per puppet.

The plugin sends only one request at a time. If a request is still open at the next step, the plugin skips that step. The request times out after 2 seconds.

## Late or missing answers

If an answer is late, a puppet keeps its last command. If the plugin gets no good answer for 1.0 game second, each puppet stops and stops firing. Each puppet keeps its stance and its aim. A good answer is status 200 with a valid document. A command for a player that is not a puppet does not make an answer bad. The plugin skips that command, so a brain can answer for more players than there are puppets.

For each bad answer, the plugin writes `mapgen_puppet answer_failed reason=R status=S detail=D failures=F t=T` to the game log. It writes this line at most once per game second:

- `R` is `status`, `schema_version`, `no_commands` or `bad_command`.
- `D` gives more about the failure. For `status`, it is the error text of the HTTP client, with `_` in place of spaces, or `none`. For `bad_command`, it is `command_I.FIELD`: the index of the first bad command in `commands` and the field that the plugin could not read (`move`, `stance`, `aim` or `intent`). It is `none` for the other reasons.
- `F` is the number of bad answers since the line before, this one included. The lines therefore count every bad answer, also when the plugin does not write a line for each one.

## Diagnostic line

Once per game second, during a round, the plugin writes one line for each living puppet:

`mapgen_puppet input uid=U move=M stance=S aim=A fire=F muzzle_err=ME steer_err=SE fire_cone=FC usercmds=C runcmds=N buttons=B vel=X,Y,Z angles=P,Y read_vel=VX,VY,VZ read_angles=RP,RY weapon=W clip=K shots=H sprint=R t=T`

- `move`, `stance` and `fire` are the command that the puppet holds. `move` is `point` for a move to a point. `aim` is `none`, `agent` or `point`. For a command with an intent, `aim` is the aim of the intent. `fire` is the fire that the brain asked for. The plugin presses the fire button (bit 0 of `buttons`) only when the aim target is a living enemy that the puppet sees, the barrel is inside the fire cone (see [Barrel aim](#barrel-aim)), and no teammate is in the line of fire (see [Line of fire](#line-of-fire)).
- `muzzle_err`, `steer_err` and `fire_cone` are the values of the last user command, in degrees (see [Barrel aim](#barrel-aim)). `muzzle_err` is the angle between the barrel and the line from the muzzle to the live aim point. `steer_err` is the angle between the barrel and the point that the plugin steers it to: the lagged target plus the aim error. `fire_cone` is the largest `steer_err` that lets the puppet fire. Each value is -1.0 when the puppet has no living target. `steer_err` is also -1.0 when the puppet did not turn toward its target in that user command, for example during the reaction time.
- When the puppet aims at a living player, `aim` is `agent:ID team=TEAM target_live=X,Y,Z target_brain=BX,BY,BZ brain_shift=D range=R aim_angles=P,Y blocked=B los=L aim_err=E`. `ID` is the user id of the target and `TEAM` its team (2 is Security, 3 is Insurgents). `target_live` is the live aim point (see [Live target](#live-target)). `target_brain` is the position of the feet of the target in the request that the brain answered last, or `none` when that request did not show the target to the puppet. `brain_shift` is the distance from that position to the feet of the target now, or -1.0 for `none`. `range` is the distance from the eye of the puppet to the live aim point. `aim_angles` are the view angles (pitch, yaw) from the eye of the puppet to the target, without the aim error. `blocked` is the user id of the teammate that stopped the last shot, or 0. `los` is 1 when the shot trace of the last user command reached the target, else 0 (see [Line of fire](#line-of-fire)). `aim_err` is the angle in degrees between the view that the puppet holds and the line from its eye to the live aim point.
- `usercmds` is the number of user commands that the plugin gave the game for the puppet in the last second. A user command is the input of one player for one tick. No network client sends user commands for a puppet. So, in each game frame, the plugin gives the game one user command for each living puppet with `CBasePlayer::ProcessUsercmds`. The game bots get their user commands in the same way. If `usercmds` is 0 in a round, the plugin has no `ProcessUsercmds` (see `unsupported reason=no_usercmd_gamedata`).
- `runcmds` is the number of times that `OnPlayerRunCmd` ran for the puppet in the last second. The engine calls `OnPlayerRunCmd` once for each user command that it runs for a player. If `runcmds` is 0, the engine ran no user command for the puppet, and the plugin cannot move it.
- `buttons`, `vel` and `angles` are the last values that `OnPlayerRunCmd` set: the button bits, the move input (forward, side, up) and the view angles (pitch, yaw). They are 0 until `OnPlayerRunCmd` runs for the first time.
- `read_vel` and `read_angles` are the velocity of the puppet (x, y, z, in units per second) and its view angles (pitch, yaw). The plugin reads them from the game after the last user command ran. They show if the game moved and turned the puppet. They are 0 until a user command runs.

- `weapon` is the classname of the active weapon (for example `weapon_m14`), or `none`. `clip` is the number of rounds in its magazine (`m_iClip1`) after the last user command, or -1 when the weapon has no magazine. `shots` is the number of shots in the last second (see [Shot line](#shot-line)). `sprint` is 1 when the last user command ran with the sprint button (`INS_SPRINT`), else 0. The plugin never presses the sprint button, so `sprint` is always 0 unless another plugin presses it.

The plugin also writes the view angles to the player, not only to the user command. A puppet is a fake client, and the game copies the old view of a fake client over the angles of its user command. Without this, the puppet keeps the view that it had at spawn. So `read_angles` must follow `angles`.

The move input is in the frame of the view: `vel` is forward and side (positive to the right) along the yaw of `angles`. When the puppet has no aim target, it turns toward the direction that it wants to walk.

## Live target

The brain names the target by its user id, not by a position. In each tick, the plugin reads the live eye position of the target from the game. It adds the velocity of the target times one tick (`GetTickInterval`), because the target moves while the user command runs. This point is the live aim point. The shot traces and the line-of-fire check use it. The chest point of the shot trace gets the same lead.

The view does not use the live aim point. It aims at the lagged aim point: the eyes of the target where they were `mapgen_puppet_tracking_lag` game seconds ago (see [Aim knobs](#aim-knobs)). In each game frame, the plugin records the eye position of every living player and keeps the last 64. The lagged aim point is the newest record at or before the lag, or the oldest record when none is that old. `mapgen.build.puppet_level0.TargetHistory` is the Python form. So the view trails a moving target, and the barrel reaches the fire cone of the live target later or not at all.

## Aim knobs

Four knobs set how human the aim of a puppet is. They have the names and the units of the level-0 knobs of the simulator. `mapgen.build.puppet_level0.AimKnobs` holds them. The build worker writes the plugin settings into `mapgen_puppet.cfg` and gives the aim spread to the brain. The build summary records the values in `puppet_aim` (see the [build summary](../user/build-summary.md)).

| Knob | Unit | Default | Plugin setting | What it does |
| --- | --- | --- | --- | --- |
| `reaction_time` | s | 0.3 | `mapgen_puppet_reaction_time` | The view holds still for this time after the target changes, or after an agent target comes into sight again. The plugin checks sight in each tick, with the sight rule of the request (world geometry only). |
| `aim_spread` | degrees | 1.5 | none (the brain) | The standard deviation of the aim error on each axis, for a target 500 units away or nearer. The brain draws one error for each new target of a puppet. For a farther target, the angle is smaller: the same offset at the target, but never less than 0.25 degrees (`mapgen.sim.limits.aim_spread_at`, the same rule as the simulator). |
| `tracking_lag` | s | 0.1 | `mapgen_puppet_tracking_lag` | The view aims at where the target was this long ago (see [Live target](#live-target)). |
| `turn_rate` | degrees per s | 360 | `mapgen_puppet_turn_rate` | The largest turn of the view on each axis. |

The defaults are interim values, with no measured source. No human traces exist yet. The reaction time, the aim spread and the turn rate are the values of the simulator (`mapgen.sim.limits`), so that calibration runs the simulator and the puppets with the same values. The reaction time is in the 150 to 600 ms range that training samples (decision 73 of the playtest-model design). The tracking lag is the planner's interim value. No published human-factors value is cited for any knob. Human traces replace the values when they exist.

The same knobs apply to a command with an intent and to one without. The puppet fires only after the reaction time, because it fires only when the barrel is inside the fire cone of the point it steers to.

## Barrel aim

The bullets of a puppet leave from its eye, along the aim direction of its user command (see [Fire direction](#fire-direction)). The plugin calls this direction the barrel. In each user command, it reads the barrel from the command. It keeps an estimate of the offset from the view to the barrel, in yaw and in pitch. Then it turns the view toward the target plus the aim error, less this offset. The turn is at most the turn rate of the puppet on each axis. The view never goes past 89 degrees of pitch (`PITCH_LIMIT`) either way. `mapgen.build.puppet_level0.TickAim` is the Python form of these rules, with the same constants and the same order of steps.

The offset estimate changes slowly. In each user command, it moves a quarter of the way (`OFFSET_GAIN`) toward the offset that the plugin reads. It is never more than 10 degrees (`MAX_BARREL_OFFSET`) on each axis. It goes back to 0 when the target changes, and when the barrel is more than 30 degrees (`BARREL_TRUST`) from the target plus the aim error, for example during a long turn. The plugin does not add the error to the view in each user command. The barrel follows the view one or two ticks late, and such a sum makes the view turn too far and keep turning. Every difference of two angles is wrapped to more than -180 and at most 180 degrees, so a target across the line where the yaw goes from 180 to -180 is not a full turn away.

## Fire direction

Insurgency's user command (`CUserCmd`) has a field `aimdirection` after the view angles. It is the unit vector that the bullets of the command leave along. A network client fills it. The plugin queues the commands of a fake client (a player that the server makes, with no network client) itself, and an empty field fires every bullet along +x (yaw 0, pitch 0), whatever the view. The field starts at byte 24 (`USERCMD_AIM_DIRECTION`): after the vtable pointer, `command_number`, `tick_count` and the three view angles. The layout comes from the `insurgency` branch of alliedmodders/hl2sdk (`game/shared/usercmd.h`).

The command also has `muzzleangles` at byte 112 (`USERCMD_MUZZLE_ANGLES`), after the free-aim angles. `CINSWeapon::FindMuzzle` without eye data gave the eye and +x for a puppet, which fits a zero `muzzleangles` and a zero `muzzleposition` offset from the eye. In each game frame, before it queues a command, the plugin writes the forward vector of the view that the puppet holds into `aimdirection`, and the view itself into `muzzleangles`. The game copies the command before `OnPlayerRunCmd` runs, so the field has the view that the last command set, not the turn of this command. The fire gate and the steering use this same direction (`BulletPath`).

The plugin also writes the view to the places that `mapgen_puppet_fire_angles` names. These writes do not set the fire direction:

- 1: the eye angle netprops of the player, `m_angEyeAngles[0]` and `m_angEyeAngles[1]`.
- 2: the view model, at the eye position.
- 3: both. This is the default.
- 0: neither.

The puppet fires only when the barrel that the plugin reads in the same user command is inside the fire cone. The plugin measures this angle (`steer_err`) before it turns the view. It does not use the angle that the barrel will have after the turn, because the barrel moves less than the view. The fire cone is the angle that half of a body covers at the range of the target: 16 units (`TARGET_HALF_WIDTH`) seen from that range. The cone is at most 5 degrees (`FIRE_CONE`, the cone of the simulator) and at least 1.5 degrees (`MIN_FIRE_CONE`). Sway alone moves the barrel by about that much, so a smaller cone could stop all shots. So a target at 48 units has a cone of 5 degrees, a target at 300 units about 3 degrees, and a target farther than about 610 units 1.5 degrees. The Python form is `mapgen.build.puppet_level0.fire_cone`.

For 0.5 game seconds (`STEER_LOG_SECONDS`) after the puppet starts to aim at a new player, the plugin writes one line in each user command:

```
mapgen_puppet steer uid=U target=A muzzle_err=ME steer_err=SE fire_cone=FC range=D since=S t=T
```

`A` is the user id of the target. `ME`, `SE` and `FC` are as in the [Diagnostic line](#diagnostic-line). `D` is the distance from the eye to the live aim point. `S` is the game seconds since the puppet started to aim at this target. These lines show how fast the barrel error gets smaller from tick to tick.

## Line of fire

Before the plugin presses the fire button, it makes sure that a bullet can reach the target. It runs two engine traces with `MASK_SHOT` from the eye of the puppet, and the traces skip only the puppet. One trace goes to the eyes of the target and one to its chest. The chest is 0.7 (`CHEST_HEIGHT_SHARE`) of the way from the feet of the target up to its eyes. Each trace goes on 16 units (`SHOT_TRACE_OVERSHOOT`) past its point, into the hitbox of the target. The puppet fires only when one of the traces hits the target first. A wall, a prop, a window or a teammate in the way stops the shot. The sight check of the observation (`Sees`) counts only the world, so a puppet can see an enemy that it cannot hit.

The plugin runs one more `MASK_SHOT` trace, from the eye along the aim direction of the command, as far as the target plus 16 units. This is the path of the bullet. The `muzzle_hit` field of the shot line is the result of this trace. Then the plugin takes the aim error that the brain drew out of the aim direction, and runs the trace again along that direction. When the error is 0, the plugin uses the first trace. The puppet fires only when this trace hits the target first. So a wall or a prop in front of the target holds the shot. The aim error does not hold the shot. The error makes the bullets miss, as the bullets of a person miss. A trace along the aim direction itself goes as wide of the target as the error. With that trace, a puppet never fired at a target farther than a few hundred units. The Python form is `mapgen.build.puppet_level0.aimed_barrel`. The plugin still logs the results of `CINSWeapon::FindMuzzle` on the shot line, but the steering and the gate do not use them. For a puppet, the call gave a direction that the bullets did not follow.

Then the plugin looks for a teammate in the line of fire. The plugin checks two lines. Both start at the eye of the puppet. The first line ends at the eye of its target. The second line goes along the view that the puppet holds, for the same length. The aim error and the free-aim offset of the barrel turn the view off the target. A teammate blocks the shot in two cases:

- The engine trace (`TR_TraceRayFilterEx` with `MASK_SHOT`, from the eye to the target) hits a teammate first. The trace skips only the shooter.
- The same two checks run a second time along the path of the bullet: the trace from the eye along the aim direction of the command, and the line from the eye along that direction.
- The body of a living teammate is closer to one of the two lines than the radius. The body is three points: the feet, the eyes, and the point between them. So a crouched teammate counts, and so does a low shot through the chest. The ends of the lines count too. A teammate that stands against the shooter, even a step behind its eyes, blocks the shot, because the bullets leave the gun there.

The radius is 32 units (`LINE_OF_FIRE_RADIUS`). For a shotgun (`ksg`, `m590`, `spas12`, `toz`), it is 64 units (`SHOTGUN_LINE_OF_FIRE_RADIUS`), because the pellets spread. When a teammate blocks the shot, the puppet does not fire. It walks sideways at full speed, away from the side of the teammate, and tries again in the next tick.

After a teammate blocks the shot, the puppet holds fire for longer. The radius grows by 32 units (`LINE_OF_FIRE_RELEASE_MARGIN`) until no teammate comes within it. A rifle then fires again only when every teammate is at least 64 units from the shot, and a shotgun when every teammate is at least 96 units from it. Without this margin, a teammate at the edge of the radius let the puppet fire in every second tick. The Python form is `mapgen.build.puppet_level0.LineOfFireHold`.

Each time a new teammate starts to block the shot of a puppet, the plugin writes one line:

```
mapgen_puppet line_of_fire uid=U blocker=B team=T target=A miss=D trace=E t=S
```

`U` is the user id of the puppet and `B` the user id of the teammate that blocks. `T` is the team of that teammate. `A` is the user id of the target. `D` is the distance in units from the body of the teammate to the nearest line (0 when the trace hit it). `E` is the entity index that the trace hit, or -1 when it hit nothing. Count these lines to see how often the check holds the fire. The `blocked=` field of the `input` line is a user id, not a flag. It shows only the tick in which the plugin wrote the line.

The brain applies the same radius check (along the line to the target, without the view) to the observation before it answers (`mapgen.build.puppet_level0.fire_decision`). The brain does not know the weapon, so it uses the 32-unit radius. A blocked command or intent gets `fire` false. A blocked command moves in the compass direction across the line. A blocked intent walks to a point 64 units (`SIDESTEP_DISTANCE`) across the line.

The brain also spaces out puppets that walk in single file (`spaced_move_point`). A teammate counts when it is ahead of the puppet, at most 256 units (`SPACING_AHEAD`) along the walk, and less than 64 units (`LATERAL_SPACING`) to the side of the walk. The brain then moves the point of the walk to the other side, so that the walk passes that teammate 64 units to the side. This applies to a walk to a point, not to a primitive.

## Trigger and reload

A held fire button fires a semi-automatic or pump weapon only once. So the plugin taps the button. In a user command, it presses the fire button only when all of these are true:

- The puppet must fire in this tick (see [Line of fire](#line-of-fire)).
- The fire button was up in the previous user command.
- The weapon can fire again: its `m_flNextPrimaryAttack` is not later than the game time.

Every weapon then fires at its own cycle rate. An automatic weapon fires in the same way.

Some weapons start in burst mode, for example the M16A4. One press then fires more rounds in the next ticks, also after the shot trace failed. So the plugin counts the rounds since the last press. If more than one round leaves the gun after one press, the weapon fires on its own. When that weapon can fire again and does not reload, the plugin taps the fire-mode button (`INS_FIREMODE`) once, in place of the trigger. It does this again each time the weapon fires more than one round for a press. So every round leaves the gun in a tick in which the trace reached the target. For each tap, the plugin writes:

```
mapgen_puppet fire_mode uid=U weapon=W t=S
```

When the magazine of the active weapon is empty (`m_iClip1` is 0), the plugin presses the reload button for one user command. It does not press it again in the next command or while the weapon reloads (`m_bInReload`). The plugin clears the sprint button in every user command, because a sprinting player cannot fire.

## Shot line

Before each user command, the plugin reads the active weapon and its magazine. After the command, it reads them again. When the weapon is the same and the magazine has fewer rounds, the puppet fired. The plugin then writes one line:

```
mapgen_puppet shot uid=U weapon=W clip_before=A clip_after=B sprint=R target=G los=L muzzle_hit=M muzzle_offset=O muzzle_err=E range=D find_muzzle_false=F0 find_muzzle_true=F1 t=S
```

`U` is the user id of the puppet and `W` the classname of its weapon. `A` and `B` are the rounds in the magazine before and after the command. `R` is 1 when the command ran with the sprint button. `G`, `L` and `D` come from the line-of-fire check of the same command: the user id of the target (0 for none), the result of the shot trace (1 when it reached the target), and the distance to the live aim point (-1.0 with no target). `M`, `O` and `E` describe the trace from the muzzle (see [Line of fire](#line-of-fire)). `M` is the user id of the player that the trace hit first, or 0 when it hit no player. `O` is the distance in units from the eye to the muzzle. `E` is the angle in degrees between the muzzle direction and the line from the muzzle to the live aim point. `O` and `E` are -1.0 with no target. A shot line with `los=0` is a round that the gate did not stop. A shot line is a round that left the gun. A `weapon_fire` line of the telemetry plugin does not prove this.

`F0` and `F1` are the two results of `CINSWeapon::FindMuzzle` for the active weapon, read after the command fired. The plugin calls it with `false` as the last argument for `F0`, and with `true` for `F1`. Each value is `X,Y,Z/DX,DY,DZ`: the start point that the call gave, then the direction. The value is `none` when the plugin has no gamedata for the call or no weapon. The gate does not use `F1`. The line shows it so that a reader can compare both results with the real path of the bullet (see [Bullet lines](#bullet-lines)).

## Bullet lines

The game picks the start, the direction and the spread of each bullet in `CINSWeaponBallistic::FireBullet`. The plugin does not hook that function. No gamedata names its symbol and arguments: tug2 names only `CINSWeapon::FindMuzzle`, and the agents do not have the server binary. A wrong hook stops the round server. The plugin logs the damage that a bullet does instead, in two lines. Each line also gives the eye position (`eye=X,Y,Z`) and the view (`view=PITCH,YAW`) of the puppet in the same tick, so a reader compares the real path with the eye ray.

The plugin does not use the `Impact` effect of the engine (the `EffectDispatch` temporary entity). In a round with only bots, the round server never sent this effect. The damage hooks of SDKHooks work in these rounds.

```
mapgen_puppet bullet_hit uid=U weapon=W victim=V victim_team=T damage=D pos=X,Y,Z eye=X,Y,Z view=P,Y t=S
```

For each hit with bullet damage that a puppet lands on a player, SDKHooks gives the damage position (`OnTakeDamagePost`). `pos` is that position. `V` is the user id of the player that the puppet hit and `T` is its team. `D` is the damage.

```
mapgen_puppet wall_hit uid=U weapon=W pos=X,Y,Z eye=X,Y,Z view=P,Y t=S
```

The aim wall of `fixture_measure` is a `func_breakable` with the name `measure_aim_wall`. Its health is too high for the bullets of a run to break it. When the wall test starts, the plugin hooks the bullet damage of this wall. For each bullet of a puppet that strikes the wall, `pos` is the damage position that SDKHooks gives (`OnTakeDamagePost`). The values have 2 decimals.

## Aim range line

With `mapgen_puppet_measure_aim_range 1`, the plugin does only the aim-distance test. It reads the offsets from `addons/sourcemod/data/mapgen_aim_range.txt`, one `distance yaw pitch` line for each shot, and writes `mapgen_puppet measure_aim_range walls=N shots=S file=read` (`file=none` without the file). It does one try for each wall, with the first weapon of `mapgen_puppet_measure_weapons`, and fires one shot for each offset of that wall. The plugin writes one line for each bullet that strikes the wall of the running try (see the [wall line](#bullet-lines)):

```
mapgen_puppet aim_range uid=U weapon=W distance=D drawn=YAW,PITCH pos=X,Y,Z eye=X,Y,Z view=P,Y t=S
```

`U`, `W`, `pos`, `eye` and `t` are as in the wall line. `D` is the distance of the wall in units, from its name `measure_aim_range_D`. `drawn` is the aim offset in degrees, yaw then pitch, that the engine check asked for. `view` is the view from the eye to the centre of the wall, before the plugin turned it by the offset. So the measured angle is the offset plus the spread of the weapon. `mapgen.build.aim_range` reads these lines. For each weapon and distance, it gives the standard deviation of the measured angle on each axis (the bullet direction less the view), the standard deviation of the measured angle less the drawn offset, and the shot count. The JSON has `schema_version` 1.

## Hit logging

The plugin sets `mp_logdetail 3` when the server has run its configuration files, and again at each round start. So every round with puppets logs the `attacked` lines of the game, one line for each hit. A server, map or mode configuration can set a lower value later. The plugin hooks the ConVar and puts it back to 3 after each change. Each time it sets the value, the plugin writes one line:

```
mapgen_puppet logdetail value=V before=B t=S
```

`V` is the value after the set and `B` the value before it. If the game has no `mp_logdetail`, the line is `mapgen_puppet logdetail value=missing t=S`.

## Hit line

For each hit that a puppet lands on another player, the plugin writes one line from the `player_hurt` event:

```
mapgen_puppet hit uid=U victim=V victim_team=T damage=D hitgroup=G weapon=W t=S
```

`U` is the user id of the puppet and `V` the user id of the player that it hit. `T` is the team of that player. `D` is the health that the hit took away (`dmg_health`). `G` is the hit group (1 is the head). `W` is the classname of the active weapon of the puppet. To get the hits per shot of a weapon, divide the number of `hit` lines with `victim_team=3` and that weapon by the number of `shot` lines with that weapon. A shotgun shot can give more than one hit.

## Rack line

The first draw of a weapon that the game gave or resupplied racks the weapon (see Racking in [the mechanics inventory](../design/game-mechanics.md)). A press of fire does not start the rack and does not make it shorter. So the puppet racks by drawing, not by firing. The ConVar `mapgen_puppet_rack` (the build option `puppet_rack`) turns the rack on or off. It is on by default. With the rack on, the plugin starts a rack for a puppet at two times:

- When the game spawns the puppet on its team (`player_spawn`).
- When the puppet sends `inventory_resupply`. The brain has no resupply command now, so in a puppet round only the spawn starts a rack.

The rack starts at the next user command of the puppet. The plugin lists the firearms of the puppet: the weapons with a magazine, the active one first. It switches to each firearm in turn and waits until that firearm can fire (`m_flNextPrimaryAttack`). Then it switches back to the first firearm. During the rack the puppet stands still and does not fire, whatever the brain commands. A firearm that cannot fire 6 game seconds after its draw is skipped and gets no line. If the puppet has no firearm 2 game seconds after the start, the rack ends. A death ends the rack. The measurement puppet never racks this way, because it runs its own draws. For each firearm it racks, the plugin writes one line:

```
mapgen_puppet rack uid=U weapon=W t=S
```

`U` is the user id of the puppet. `W` is the classname of the weapon. `S` is the round time in seconds when the weapon can fire. `mapgen.build.puppet_rack` reads these lines, and the round summary counts them in `puppet_racks`. The reader does not count a line with a classname over 64 characters or with a time that is not a number of 0 or more.

## Stuck line

A puppet is stuck when it wants to walk, but its horizontal speed stays below 20 units per second for 1 second. The game read the speed after the last user command. The puppet then jumps once and walks half to one side for 0.5 seconds. Each time it is stuck again, it goes to the other side. At the start of each recovery, the plugin writes:

`mapgen_puppet stuck uid=U side=S x=X y=Y z=Z t=T`

- `side` is 1 for right and -1 for left.
- `x`, `y` and `z` are the position of the puppet.
- `t` is the round time in seconds.

`mapgen.build.puppet_level0.stuck_from_input` runs the same rule on the `input` lines of a log. These lines come only once per second, so the result is approximate.

## Timing line

The plugin measures its own cost. It times the work of `OnPlayerRunCmd` for each user command of a living puppet in a live round, and the work of `OnGameFrame` in each game frame. Every 10 game seconds, during a round, it writes one line for each of the two callbacks:

`mapgen_puppet timing callback=C calls=N mean_us=M p99_us=P max_us=X t=T`

- `callback` is `run_cmd` (`OnPlayerRunCmd`) or `game_frame` (`OnGameFrame`).
- `calls` is the number of timed calls in the last 10 game seconds.
- `mean_us` and `max_us` are the mean and the largest time of one call, in microseconds.
- `p99_us` is the 99th percentile of the time of one call, in microseconds. The plugin counts the calls in a histogram of 2000 bins of 1 microsecond each, so `p99_us` is the upper edge of a bin. If the 99th percentile call took more than 2000 microseconds, `p99_us` is the same as `max_us`. The histogram has a fixed size, so a long round does not use more memory.
- `t` is the round time in seconds.

After each line, the plugin starts a new 10-second window. All values are 0 when a callback had no timed call. The plugin uses the SourceMod `Profiler`, which reads a high-resolution clock. `GetEngineTime()` is not precise enough: it is a 32-bit float of the seconds since the server started, so its step is more than 60 microseconds after 1000 seconds.

## Request

The plugin sends this document. `schema_version` is the version of the wire format (now 1). It is not the version of `mapgen.sim.policy`.

```text
{"schema_version": 1, "team": 2, "time": 12.3,
 "observations": [{"player": 12, "team": 2, "time": 12.3, "position": [x, y, z], "view": [yaw, pitch],
   "health": 100, "enemies": [{"id": 4, "position": [x, y, z]}], "allies": [],
   "objective": {"index": 0, "position": [x, y, z], "captured_fraction": 0.0, "contested": false},
   "events": [{"kind": "damaged", "time": 12.25, "position": [x, y, z]}]}]}
```

Each observation has the fields of a policy `Observation`, without `nav_area` and `schema_version`. These are the differences:

- Player ids are the user ids of the game (`GetClientUserId`). The ids in `enemies`, `allies` and an aim command are user ids too.
- SourceMod cannot read the nav mesh, so the plugin sends no `nav_area`. `read_request` gets the area from the brain's `locate_area(position)` function.
- `enemies` and `allies` hold the living players whose eyes the observer can see. The plugin tests this with a trace that only the world can block.
- The brain drops each enemy that is more than 4096 units (`MAX_RANGE`) from the observer before the policy reads the observation (`within_sight_range`). The visibility matrix of the simulator links no areas farther apart than that, so a simulated agent never sees such an enemy. Allies stay.
- `objective` is the active point of `ins_objective_resource`. The plugin reads no capture progress, so `captured_fraction` is always 0 and `contested` is always false.
- `events` holds the events of the last game second. The kind `damaged` gives the position of the attacker. The kind `kill` gives the position of the victim. The plugin sends no other kinds.

- An observation can have a `team` field (2 is Security, 3 is Insurgents). An observation without it takes the `team` of the request. Any other value is refused with status 400. So one request can carry puppets of both teams. The plugin writes the `team` of the puppet in each observation, and the request's `team` is always 2. `allies` are the players of the team of the puppet, and `enemies` are the players of the other team.

The request has a `charge` field when a charge is planted at the active cache and did not go off yet. Otherwise the field is `null` or not there. It holds the `position` of the cache and the `radius` of the blast in units, for example `"charge": {"position": [x, y, z], "radius": 600.0}`. In charge-only mode, the director plugin plants the charge with a fuse (see `images/builder/sourcemod/README.md`). It tells `mapgen_puppet` through the global forward `MapgenDirector_OnChargePlanted`. The plugin sends `charge` until the cache is destroyed, the round restarts, or 2 game seconds after the fuse ends. A `charge` that is not an object, or that has no 3 numbers for `position` or no positive `radius`, is refused with status 400.

The request has a `doors` list with the state of each door and window the plugin reports. Each item has `state` and a name for the entity: `hammerid` (the entity's `hammerid` key) or, for an entity that has none, `lump` (its index in the BSP entity lump; the plugin knows it from the `door_map` below). `state` is `closed`, `opening`, `open`, `closing` or `broken`. A window is `closed` until it is `broken`. The list is not there when nothing is reported. The brain keeps the last state of each entity for the round, and a window that was `broken` stays broken. An entity that the brain does not know is ignored. An item with no name, or with another state, is refused with status 400. The brain decides from these states when to press use and when to wait. The plugin only reports them and carries out the press.

Times are game seconds since the start of the round.

## Answer

The brain sends this document:

```text
{"schema_version": 1,
 "commands": [{"player": 12, "move": {"point": [x, y, z]}, "stance": "stand",
   "aim": {"agent": 4}, "fire": true}]}
```

- `move` is one of `stop`, `n`, `ne`, `e`, `se`, `s`, `sw`, `w` or `nw`, or `{"point": [x, y, z]}`. A direction is a compass direction on the map plane. `+x` is east and `+y` is north. The puppet walks toward a point. It stops when it is less than 16 units away in x and y.
- `stance` is `stand`, `crouch` or `prone`.
- `aim` is `null`, `{"agent": userid}` or `{"point": [x, y, z]}`. After the reaction time, the view turns so that the barrel points at the lagged eyes of the agent, or at the point, plus `aim_error` (see [Aim knobs](#aim-knobs) and [Barrel aim](#barrel-aim)). It turns at most `mapgen_puppet_turn_rate` degrees per game second, so it does not jump.
- `aim_error` is in a command with an `aim` and no `intent`. It has the form and the meaning of the `aim_error` of an intent (see [Intents](#intents)). It is optional for the plugin, and 0 when it is not there.
- `fire` is `true` or `false`.

- `intent` is optional. When a command has it, the plugin runs the intent every tick (see [Intents](#intents)). The other fields of the command must still be valid.

`read_response` applies the rules that the plugin applies. The plugin drops a command for a player that is not a puppet, and a command it cannot read.

A command can have `use`: `true`, which asks the plugin to press the use key in this tick. The field is not there when it is `false`. The first answer of each round can have a `door_map` list: one item for each door or window of the map's inventory that has no `hammerid`, with its `lump` index and its `origin` (the middle of its box). The plugin uses it once to find the edict of each entity.


## Intents

An intent is the level-0 order of one bot (`mapgen.sim.intent.Intent`): where to walk, how fast, the stance, where to aim, whether to fire, and a primitive. A primitive is a short move: `pie_corner`, `peek` or `strafe_shoot`. The brain sends intents only with the build option `puppet_intents`. Then it plays the attackers with the layered skills (`mapgen.sim.layered`), and each command carries the intent of its puppet:

```text
"intent": {"schema_version": 1, "move_to": null, "move_point": [x, y, z], "speed": 150.0,
  "crouch": false, "aim_at": 4, "aim_point": null, "fire": true,
  "primitive": {"kind": "peek", "point": [x, y, z], "side": 1}, "aim_error": [1.2, -0.4]}
```

- The fields are those of `Intent.to_dict`, with two differences. `move_to` is always `null`, because the plugin cannot read the nav mesh. The brain puts the next waypoint toward the area in `move_point`, as `to_wire` does for a command.
- `aim_error` is the error of the aim model, in degrees of yaw and of pitch (up is positive). The brain draws it once for each new aim target of a puppet, with a seeded generator, so a recording replays the same errors.
- The command fields hold the same orders (`mapgen.sim.motor.command`). A plugin that does not read intents still moves the puppets.

The plugin keeps the last intent of each puppet. In each tick, in `OnPlayerRunCmd`, it runs level 0 as the simulator does (`mapgen.sim.kinematics`). The brain decides 10 times per game second, and the server runs 64 ticks per game second, so the plugin fills the ticks between two answers:

- Move. The puppet walks toward `move_point` at `speed`. The speed is cut to the speed of the game for the stance. A primitive replaces the walk. The plugin computes the point where the primitive puts the puppet in this tick, with the constants of the simulator, and steers to it.
- Aim. The aim target is `aim_at`, then `aim_point`, then the point of a `peek` or a `strafe_shoot`. When the target changes, or an agent target comes back into sight, the view does not turn for `mapgen_puppet_reaction_time` game seconds. Then it turns so that the barrel points at the lagged target plus `aim_error` (see [Barrel aim](#barrel-aim)), at most `mapgen_puppet_turn_rate` degrees per game second. The view never jumps. The puppet fires only when the barrel points inside the fire cone (see [Barrel aim](#barrel-aim)).
- Fire. The puppet fires only when `fire` is true, the target is an `aim_at` player of the other team that is alive and in sight, and the view is within 5 degrees of the target.

When no good answer comes for 1.0 game second, the plugin stops the walk, the primitive and the fire of the intent. The aim stays. `mapgen.build.puppet_level0` is the Python form of the aim in each tick. Its tests show that the view turns no faster than the aim model allows. A test also makes sure that the constants in the plugin source are the constants of the simulator.

## From policy commands to the wire

A policy command (`mapgen.sim.policy.Command`) can move along a path to a nav area (`PathToArea`). The plugin cannot find a path on the nav mesh. So the brain turns the path into a point with `to_wire`: `next_waypoint(graph, area, target)` gives the center of the next area on the shortest walk on the nav graph of the simulator map. The walk uses networkx with the edge `distance` as the weight. Directions, stances and aim targets go to the wire unchanged. The brain keeps `fire` only when the aim target is an enemy in the observation, that is an enemy that the puppet sees (`mapgen.build.puppet_level0.fire_allowed`), and no teammate is in the line of fire (see [Line of fire](#line-of-fire)). It drops all other fire, for commands and for intents.

The nav mesh does not show every obstacle: a prop can stand in a doorway. The brain watches each puppet that it sends toward the same area. After 6 seconds, it compares the position of the puppet with its position 6 seconds before, on the floor plan (x and y only). If the distance is less than 24 units, the brain avoids the edge that the puppet tries for the rest of the round and takes another way. If no other way exists, it uses the edge again. The stuck recovery of the plugin makes a puppet jump, step aside and come back. A step can take the puppet into the next nav area. The brain ignores these moves, because only the two positions 6 seconds apart count.

Comparisons of the engine and the simulator use the policy commands, not the wire documents. The same recorded observations must give the same policy commands in both.

## Stand-in brain

`StandInBrain(answers, locate_area, port=0)` serves the protocol on `127.0.0.1`. Port 0 takes a free port. It reads each request with `read_request` and keeps the result in `requests`. It answers with the fixed answers in order and repeats the last one. A request that it cannot read gets status 400. The tests in `tests/build/test_puppet_protocol.py` use it with the hand-written messages in `tests/fixtures/puppet/`.

## The brain in the build worker

`mapgen.build.brain` is the brain. With `puppets: N` in the build options, the worker does this for each round server:

- It builds the simulator map of the played map once, from the BSP, the nav and the map script in the server's `maps` folder.
- It starts a `BrainServer` on `127.0.0.1`, on port 27080 for round 1, 27081 for round 2, and so on. It writes `mapgen_puppet.cfg` for that round server, with `mapgen_puppet_count`, `mapgen_puppet_url` and the plugin settings of the [aim knobs](#aim-knobs).
- It loads the plugin `mapgen_puppet` into the round server and adds no Security bots.
- When the round ends, it writes `puppets-round-N.json` into the build folder.

The brain runs the JAX scripted attacker policy (`mapgen.sim.jaxscripted`). With `puppet_intents`, it runs the JAX layered attacker policy (`mapgen.sim.jaxlayered`) and sends its intents (see [Intents](#intents)). These are the functions that the simulator calls. The brain calls them for a batch of one round on the CPU. It compiles the function once, when it starts. The seed of a round comes from the build id, the round number and the team. The brain groups the observations of a request by team. Each team has its own policy, its own seed, its own policy state and its own slots. The answer has one command per puppet, in the order of the observations. A request with a time lower than the one before starts a new round, with a new seed and a new policy state. The policy functions number the players from 0, so the brain gives each user id a slot for the round. The puppets get slots 0 to 31 in the order they first appear. Every other player gets a slot from 32 to 63. A request with more puppets or more other players than that is refused with status 400. For 25 puppets, one answer takes a few milliseconds on a CI machine. The brain finds the nav area of each puppet from its position, and gives the policy the observations. The aim rules (nearest visible enemy, reaction delay) are in the policy, so they are the code the simulator runs.

While a request has a `charge`, the brain moves the Security puppets out of the blast. A Security puppet leaves when it stands within the `radius` of the cache, or when its walk point is within the radius. The brain then finds the nav area outside the radius that is nearest to the puppet by walking distance. If two areas have the same distance, the brain takes the lower area id. The brain sends the centre of the next area on the walk to that area, as the `move` point and as the intent's `move_point`. The aim, the stance and the fire of the command do not change. A puppet that is already outside the radius stays in its area. When no area outside the radius can be reached, the command does not change. The fuse still ends, so the cache is destroyed. Insurgent puppets and a brain in hold mode do not use the `charge`.

A puppet whose next step on the route crosses a closed door waits at it. Each door has its opening mode from the inventory. For a door that opens on touch, the brain does not change the walk, so the puppet walks into the door. For a door that opens on use, the puppet walks on until it is within 64 units (`USE_REACH`) of the door's box on the floor plan. Then the brain sends `stop`, aims at the door, and sets `use` while the door is `closed` or `closing`. It sets no `use` while the door is `opening`, because a press would close it. When the request reports the door `open`, the walk goes on. The route avoids each connection that crosses an intact window, and each connection that crosses a closed door that no player opens (locked, or opened by a trigger or a script). It does so in the same way as the stuck edges: if no other route exists, the route uses the edge.

The recording holds `schema_version`, the brain's `seed` and a list of `rounds`. Each round has `steps`, and each step has the `request` (the text that the plugin sent) and the `response` (the answer of the brain). `replay_recording` feeds the requests to a new brain and must give the same answers, byte for byte.

## Measurement lines

In a measurement run (the map `fixture_measure`, built by `tests/fixtures/src/build_fixtures.py`), the plugin writes one game-log line for each try. `mapgen.build.measure` reads them. These lines are the contract: the plugin must write them as shown. Every field is `key=value`, and a line has exactly these fields:

- `mapgen_puppet measure jump_apex map=M uid=U apex=H`: a plain jump on flat ground at the station `measure_jump`. `H` is the highest rise of the puppet above its standing position, in units.
- `mapgen_puppet measure mantle map=M uid=U variant=V height=H start_x=X0 start_y=Y0 start_z=Z0 end_x=X1 end_y=Y1 end_z=Z1 on_ground=G`: one try at the ledge `H` units high, from the station `measure_mantle_H`. `V` names the input that the plugin used (for example `hold` for jump held while moving forward, `double` for a jump and a second jump held after the apex, `crouch` for a jump and crouch held from the apex). `X0 Y0 Z0` is the position where the puppet stood before the try. `X1 Y1 Z1` is its position at the end. `G` is 1 when it stood on the floor at the end. The try cleared the ledge when all of these are true: `G` is 1, `Z1` is at least `Z0 + H - 2`, and `X1` is at least `X0 + 48`. The face of each ledge is 64 units east (+x) of its station, and a player hull is 32 units wide.
- `mapgen_puppet measure reload map=M uid=U weapon=W kind=K seconds=S clip_after=C full=P first=F last=L end=E ended=D`: the reload time of the weapon `W` (a classname), at the station `measure_reload`. `K` is `tactical` (the puppet reloaded with rounds left in the magazine) or `empty` (the puppet fired the weapon until the magazine was empty, then reloaded). `C` is the ammo in the magazine (`m_iClip1`) at the end of the reload. `P` is 1 when `C` is at least the magazine size of the weapon. `P` is 0 when the game loaded a magazine that was not full, because the plugin could not fill the magazine inventory. All tries of one weapon and one kind with `P` 1 must give the same `C`. `S` is the same span for every weapon and kind: the game seconds from `+reload` to the end of the reload. The reload ends in the first tick in which the weapon is not in a reload, its magazine is not empty, and its magazine increased after the press. The plugin reads `C` only when the weapon can also fire again. When a round-by-round reload did not end in 15 game seconds, `S` is the game seconds to the end of the try. `F`, `L` and `E` are the game seconds from `+reload` to the first loaded round, to the last loaded round and to the end of the reload (`E` is the same value as `S`). `F` is at most `L`, and `L` is at most `E`. `D` is 1 when the reload ended: the weapon is not in a reload and its magazine is not empty. `D` is 0 when a round-by-round reload did not end in 15 game seconds.
- `mapgen_puppet measure interrupt map=M uid=U weapon=W loaded=N stopped=P seconds=S`: one interrupt try of a weapon that loads one round at a time. The puppet fired the weapon until the magazine was empty and pressed reload. After the second loaded round, it pressed fire and held it. `N` is the ammo in the magazine just before the shot. `P` is 1 when the reload stopped: `N` is less than the magazine of the `fire` line. `S` is the game seconds from the press of fire to the shot. The shot is the first `weapon_fire` event of the puppet after the press, or the first user command that sees the drop of `m_iClip1`. A pump-action weapon drops `m_iClip1` only when the trigger is released, so the event shows its shot.
- `mapgen_puppet measure fire map=M uid=U weapon=W magazine=N cycle=S mode=O shots=H`: the shots of the weapon `W` before its reload. The puppet presses fire for one tick, then holds fire when the weapon can fire again. `N` is the magazine size in the data of the weapon (`CBaseCombatWeapon::GetMaxClip1`). `O` is `auto` when the weapon kept firing with the trigger held, and `semi` when the held trigger fired no second shot. `H` is the number of shots that the plugin saw, the first shot included. For `auto`, `S` is the mean interval between the held shots, over at most 10 intervals. For `semi`, `S` is the next fire time of the weapon (`m_flNextPrimaryAttack`) after the first shot, less the game time of the first press. Both are in game seconds. All tries of one weapon must give the same `N` and the same `O`.
- `mapgen_puppet measure fire_control map=M uid=U teammate=B commands=N shots_in_line=A teammate_hits=H clear_shots=C in_line=I`: one fire-control test. `U` is the shooter and `B` its teammate, as user ids. The target is not a player. It is the point `measure_fire_target` on the face of a wall. The shooter held fire at that point for `N` user commands in each phase. `A` is the shots that it fired while the teammate stood in the line of fire, and `H` the bullet hits that it landed on the teammate then. `C` is the shots that it fired after the teammate stepped aside. `I` is the number of commands of the blocked phase in which the teammate stood in the line: its distance from the line was less than the radius of the gate. If `I` is 0, the test tested nothing, and its `step` line has the status `failed` and the reason `teammate_never_in_line`.
- `mapgen_puppet measure step map=M uid=U name=N weapon=W status=S reason=R tries=T failed=F`: the end of one step. A step is a group of tries that measure one thing (see below). `N` is `jump`, `mantle`, `reload_tactical`, `reload_empty`, `reload_interrupt`, `wall`, `fire_control`, `slide`, `rack`, `rack_kit`, `grenade`, `grenade_cancel`, `grenade_death`, `door`, `door_shot` or `breakable`. `W` is the weapon of the step, or `none` for `jump`, `mantle`, `fire_control`, `rack_kit` and `door`. For a grenade step, `W` is the throwable, and the weapon class table does not have to list it. For a `breakable` step of the cause `explosive`, `W` is `blast`, and the weapon class table does not list it. `S` is `ok`, `failed` (at least one try failed) or `skipped` (the step does not apply to the weapon). `R` is the reason of the first failed try or of the skip, or `none`. `T` is the number of tries that the step did, and `F` the number of tries that failed.
- `mapgen_puppet measure reload_round map=M uid=U weapon=W seconds=S`: for a weapon that loads one round at a time (a tube-fed shotgun, the Mosin), the game seconds from one loaded round to the next. A weapon that loads a full magazine at once gives no such line.
- `mapgen_puppet measure magazines map=M uid=U weapon=W clip_before=C clip_after=D start=S end=E before=B after=A`: the magazine inventory around one tactical reload of `W`. `C` and `D` are `m_iClip1` at the press of reload and at the end of the reload. `S` is the game seconds from the press to the first tick in which the weapon is in a reload (`m_bInReload` is 1), or -1 when that never happened. `E` is the game seconds from the press to the end of the reload. `B` and `A` are the rounds in each magazine of the inventory, in the order of the inventory, separated by `_` (for example `29_30_28`), or `none` for no magazine. The plugin reads `B` just before the press and `A` at the end of the reload. A list has 8 magazines at most.
- `mapgen_puppet measure slide map=M uid=U weapon=W variant=V ground=G sprint=T gap=P slid=S start_speed=V0 end_speed=V1 speeds=L seconds=D distance=X eye=E crouch_eye=C stance_end=N shots=F aim=A state=P2`: one slide try with the weapon `W`. The puppet sprints (`IN_SPEED` held and moving forward) for `T` game seconds, then presses crouch (`IN_DUCK`). `V` names the input: `hold` (crouch held after the press), `tap` (crouch pressed for one tick) or `fire` (crouch held, fire held, and the view turned while the player slides). `G` is the ground under the try: `flat`, `up` (the puppet slides up the slope of the fixture) or `down`. `P` is the game seconds from the end of the previous slide to this press of crouch, or -1 when no slide came before it in the step. `S` is 1 when the player slid. `V0` is the horizontal speed at the press, in units per second. `L` is the horizontal speed every 0.1 game seconds from the press, as whole numbers separated by `_`, 15 samples at most. `D` is the game seconds from the press to the end of the slide, `X` is the horizontal distance in units over that time, and `V1` is the speed at the end. `E` is the lowest eye height above the origin (`m_vecViewOffset[2]`) during the slide. `C` is the eye height after the player stood still crouched. `N` is `m_iCurrentStance` at the end of the slide (0 standing, 1 crouched, 2 prone). `F` is the shots that the player fired while it slid, and `A` is 1 when its view followed the turn. Both are -1 when the input did not test them. `P2` is `m_iPlayerFlags_0x40` when bit `0x40` of `m_iPlayerFlags` (the slide state) was set while the player slid, or `none` when it was not.
- `mapgen_puppet measure rack map=M uid=U weapon=W source=S variant=V ready=R press=P shot=F`: one rack try with the weapon `W`. `S` tells how the puppet got the weapon: `give` (the plugin removed the weapons and gave this one, as the fire and reload tries do), `pickup` (the puppet fired the weapon once, dropped it and picked it up from the floor), `resupply` (the puppet bought the weapon into its kit, fired it once and sent `inventory_resupply` in a Security spawn zone) or `spawn`. `V` names the input: `wait` (draw the weapon, wait until it can fire, then press fire), `fire` (press fire at the draw and hold it until the shot) or `redraw` (draw again a weapon that already fired, wait until it can fire, then press fire). A plugin can log other inputs, for example an explicit rack action. The reader keeps them as their own rows. `R` is the game seconds from the draw until the weapon can fire (`m_flNextPrimaryAttack` at or before the game time, and no reload). `P` is the game seconds from the draw to the press of fire. `F` is the game seconds from the press to the shot (the drop of `m_iClip1`). Each is -1 when the try has no such time. A line with `F` must have `P`.
- `mapgen_puppet measure rack_kit map=M uid=U kit=K source=S weapons=N seconds=T`: one try that racks every weapon of a kit by drawing the weapons one after the other. `K` names the kit: `class` is a kit that the puppet bought for its class, with a firearm in each firearm slot that the class has room for. The plugin sells the kit of the class and gives the puppet 120 supply points. Then it buys the listed weapons (primary weapons), each pistol of the theater, and the firearms of the class kit again. The game keeps one weapon for each slot and refuses a weapon that the class does not allow. A spawn or a resupply gives the kit. `S` is as on the `rack` line. `N` is the count of firearms that the kit holds and that the try racked, 1 to 16. It is 1 only when the class can fill one firearm slot. `T` is the game seconds from the respawn (`spawn`) or the resupply (`resupply`) until the last firearm can fire.
- `mapgen_puppet measure grenade map=M uid=U weapon=W mode=T cook=C release=R detonate=D distance=X`: one throw of the throwable `W`. The pin pull is the press of the attack input that arms the grenade. `T` names the throw: `overhand` (primary attack) or `underhand` (secondary attack). A plugin can log other throw modes, and the reader keeps them as their own rows. `C` is the planned cook: the game seconds that the puppet holds the armed grenade before it lets go (0 for an uncooked throw). `R` is the game seconds from the pin pull to the release. `D` is the game seconds from the pin pull to the detonation. `X` is the distance in units on flat ground from the thrower at the release to the point of the detonation. `R` is -1 when the grenade did not leave the hand. `D` and `X` are -1 when the grenade did not detonate in the time that the puppet watched it. `X` is also -1 when the game did not give the point of the detonation. The flashbang's `grenade_detonate` event gives the map's origin (0, 0, 0), so the plugin then reads the point from the grenade, and if the grenade is already gone, the point is unknown. A line with `X` must have `D`.
- `mapgen_puppet measure grenade_cancel map=M uid=U weapon=W input=I held=H detonated=E kept=K seconds=S`: one try to put an armed grenade away. `I` names the input: `switch` (a switch to another weapon) or another input that the plugin names. `H` is the game seconds from the pin pull to the input. `E` is 1 when the grenade detonated in the time that the puppet watched it, else 0. `K` is 1 when the puppet still had the grenade after the input (its count did not go down), else 0. `S` is the game seconds from the input until the next weapon can fire, or -1 when no weapon could fire in the watch time.
- `mapgen_puppet measure grenade_death map=M uid=U weapon=W held=H dropped=P offset=O detonate=D fire=F damage=G`: one try in which the puppet arms the throwable, holds it and is killed. `H` is the game seconds from the pin pull to the death. `P` is 1 when a live grenade fell, else 0. `O` is the distance in units from the origin of the body to the point of the detonation. `D` is the game seconds from the death to the detonation. `O` and `D` are -1 when nothing detonated, and `O` is also -1 when the point of the detonation is unknown (see `X` above). `F` is about fire where the grenade landed. The game's incendiary burns as its own grenade entity, which stays after the detonation and makes no entity whose name contains fire. So `F` is 1 when a grenade entity is still within 320 units of the detonation at the end of the watch, or when the number of fire entities went up. `F` is 0 when no fire started, and -1 for a grenade that makes no fire. `G` is the damage that a teammate next to the body took, 0 to 10000, or -1 when no teammate stood there.
- `mapgen_puppet measure door map=M uid=U door=D class=C input=I opened=P open=S pass=T closed=K close=E`: one try at the closed door `D` (its targetname). `C` is its class: `prop_door_rotating`, `func_door` or `func_door_rotating`. `I` names the input: `near` (the puppet stands still in front of the door), `bump` (the puppet walks into the door) or `use` (the puppet looks at the door and presses use). A plugin can log other inputs, and the reader keeps them as their own rows. `P` is 1 when the door opened in the watch time, else 0. `S` is the game seconds from the start of the input until the door stood fully open. `T` is the game seconds from the start of the input until the puppet stood past the door. `K` is 1 when the door closed again by itself in the watch time, else 0. `E` is the game seconds from fully open to closed. `S`, `T` and `E` are -1 when the try has no such time. A line with `S` must have `P` 1, and a line with `E` must have `K` 1.
- `mapgen_puppet measure door_shot map=M uid=U door=D class=C weapon=W shots=N through=H`: one try in which the puppet shoots the weapon `W` at a target behind the closed door `D`. `N` is the shots that it fired, 1 or more. `H` is the shots that hit the target, so they went through the door. `H` is never more than `N`.
- `mapgen_puppet measure breakable map=M uid=U target=B class=C cause=X weapon=W health=L damage=G broke=P`: one try that breaks the breakable `B` (its targetname). `C` is its class: `func_breakable` or `func_breakable_surf` (glass). `X` is `bullet` (the puppet shoots it with the firearm `W`) or `explosive` (the plugin deals it blast damage, the damage type of a grenade's explosion, in steps of 1 until it breaks; `W` is `blast`). `L` is the health of the entity at the start of the try, or -1 when the entity has no health value. `G` is the damage that the puppet dealt to the entity in the try, 0 to 10000: until it broke, or until the end of the try. The plugin reads it before the game applies it. The game can take less health than this damage. `P` is 1 when the entity broke, else 0.
- `mapgen_puppet measure_failed uid=U kind=K weapon=W active=A reason=R source=S variant=V`: a rack try (`K` 5) or a rack_kit try (`K` 6) that gave no measurement line. `S` and `V` are as on the `rack` line. A rack_kit try has no `V`, and its `W` can be empty. `R` is the reason, any name: for example `no_resupply_zone` (the puppet found no spawn zone to resupply in), `buy_refused` (the game refused the buy of the weapon), `no_refill` (the puppet sent the resupply in a spawn zone, but it did not refill the weapon), `not_in_kit` (no class can carry the weapon, and the puppet did not buy it) or `class_change` (the puppet could not take the class of a squad slot that can carry the weapon). Before it buys a weapon, the puppet takes the class of a Security squad slot that can carry it, from the theater. The reader keeps the reason in `rack_extra` and `rack_kit`. It takes the failure of a rack_kit try as one of the `class` kit. It ignores a `measure_failed` line of another kind or without `S`.

The wall test writes two more lines, which the reader ignores:

- `mapgen_puppet wall_shot uid=U weapon=W stance=P shot=N clip=C eye=X,Y,Z view=PITCH,YAW find_muzzle_false=F0 find_muzzle_true=F1 fire_angles=A t=T`: one shot of the wall test. `P` is `stand`, `crouch` or `prone`. `N` is the number of shots in the try so far, from 1. `C` is the magazine after the shot. `F0` and `F1` are as on the [shot line](#shot-line). `A` is the value of `mapgen_puppet_fire_angles` (see [Fire direction](#fire-direction)). `T` is the game seconds since the puppet started to fire. The `wall_hit` lines of the same shot come just before this line.
- `mapgen_puppet wall_done uid=U weapon=W stance=P shots=N`: the try fired all its rounds (`mapgen_puppet_measure_wall_rounds`, 30 by default).

The plugin writes these lines only when `mapgen_puppet_measure` is 1. The plugin README (`images/builder/sourcemod/README.md`, "Measurement mode") tells how the puppet does each try. In each round, the puppet does 5 jumps, one try of each variant (`hold`, `double` and `crouch`) at each ledge, 3 tactical, 3 empty and 3 interrupt tries, the slide tries and 9 rack tries (each source `give`, `pickup` and `resupply` with each input `wait`, `fire` and `redraw`) for each weapon in `mapgen_puppet_measure_weapons`, and 2 kit tries (`spawn`, then `resupply`). For each throwable in `mapgen_puppet_measure_grenades`, it does 9 `grenade` tries, 2 `grenade_cancel` tries and 2 `grenade_death` tries.

The tries are grouped in steps, and the tries of one step come one after the other: `rack_kit`, `jump`, `mantle`, then for each weapon `reload_tactical`, `reload_empty`, `reload_interrupt`, `slide` and `rack` (`wall` in the wall test). `rack_kit` comes first. Its tries buy their own kit, so they do not use the kit of the round spawn. No step uses a result of another step. Each weapon try starts from the same state: the plugin removes the weapons of the puppet and gives it a new weapon, and fills the reserve and the magazines at the reload press. A try that fails does not stop its step or the next step. If the first interrupt try finds that the weapon loads its magazine at once, the plugin skips the other tries of that step only. `mapgen_puppet_measure_steps` chooses the steps of a run, so that the build service can split them over round servers.

Each weapon try fires one shot with a tap of the trigger, then fires with the trigger held (no more shots for a semi-automatic, bolt-action or pump-action weapon, 11 for an automatic one) and then reloads. An empty try fires the rest of the magazine before it reloads.

The reader returns, for the jump, the highest apex. For each mantle variant, it returns the highest height of a try that cleared its ledge. For each weapon and each kind of reload, it returns the median reload time and the ammo in the magazine after the reload (`reload`). A reload line can also have the field `full=P`. `P` is 1 when the magazine after the reload is full, and 0 when the game loaded a magazine that was not full. A line without the field counts as `P` 1. The reload time uses all tries. The ammo after the reload uses only the tries with `P` 1, and it is null without such a try. For each weapon, it returns the median fire cycle, the magazine size and the fire mode (`fire`), and the median time for each round of a round-by-round reload (`reload_round`). For each weapon with `reload_round` lines, `round_by_round` gives four values. `first_round_seconds` is the median `F` of the tactical tries. `round_seconds` is the median time for each round. `chamber_seconds` is the extra time of an empty reload. For each try, the reader takes `F + E - L`: the time that the reload does not use to load rounds. `chamber_seconds` is the median of this time over the empty tries, less the median over the tactical tries. The reader uses only tries with `D` 1. The value is never negative. If it is null, `chamber_reason` gives the reason: `missing` when there are not tries of both kinds, or `negative` when the empty tries use less time than the tactical tries. In that case the game has no separate step to chamber a round. If `chamber_seconds` has a value, `chamber_reason` is null. `interrupt` gives the number of interrupt tries, the number of tries that stopped the reload, and the median `S`. Without interrupt lines, it is null. `fire_control` gives the result of the fire-control test, or null without its line: `tries`, the sum of `shots_in_line`, the sum of `teammate_hits`, `fired_when_clear` (`yes` when every try fired with the line clear, else `no`), and `in_line_commands`, the sum of `in_line`. `steps` gives one entry for each `step` line, sorted by step name and weapon: `name`, `weapon` (null for `none`), `status`, `reason` (null for `none`), `tries` and `failed`. So the document shows every step that ran, and a failed step with its reason. `magazines` gives one entry for each weapon with `magazines` lines, sorted by weapon class and weapon. It has `tries`, `lowest_clip_before` (the lowest `C`), the median `S` of the tries that entered a reload (`start_seconds`, null without one), the median `E` (`end_seconds`), and the lists `before` and `after` of each try, in log order. A tactical reload takes one magazine from the inventory and puts the magazine from the gun, with `C` rounds, back. `loaded` gives, for each try, the rounds in the magazine that the reload took: the entry of `B` that, when the reader removes it and adds `C`, gives the same round counts as `A`. It is null when no entry gives `A`. `chambered_round` is `yes` when `D` is more than the loaded rounds in every try with a known magazine, `no` when it is not more in any of them, `mixed` otherwise, and null without such a try. A `yes` shows a round that stayed in the chamber. `next_magazine` tells which magazine a tactical reload takes. `rule` is `first` (the first magazine of the list), `last` (the last one) or `fullest` (one with the most rounds), when exactly one of these rules explains every try of every weapon. Otherwise `rule` is null and `reason` is `missing` (no `magazines` line), `mixed` (no rule explains every try) or `ambiguous` (more than one rule does, for example because all magazines are full). `tries` is the number of `magazines` lines. `slide` gives one entry for each input, ground and weapon, sorted by input, ground, weapon class and weapon. It has `tries`, `slid` (the tries with `S` 1), and these values over the tries that slid: the median `distance`, `seconds`, `start_speed`, `end_speed`, `eye` and `crouch_eye`, and `speeds`, the median of each sample over the tries that have it. `stance_end` and `state` are the value of every try that slid, or `mixed` when they differ. `state` is null when no try saw the slide state. `fires` is `yes` when every try that slid and tested fire (`F` not -1) fired, `no` when none did, and `mixed` otherwise. `aims` is the same for `A`. All of these values are null when no try slid. `slide_thresholds` tells how long a sprint and how long a pause between slides a slide needs. `sprint` gives the shortest `T` of a try that slid and the longest `T` of a try that did not, from the tries with `P` -1 only. `gap` gives the same for `P`, from the tries with `P` not -1. `rack` gives one entry for each weapon, source and input, sorted by weapon class, weapon, source and input. It has `tries` and the median `ready` (`R`), `press` (`P`), `shot` (`F`) and `first_shot` (`P` plus `F`, the seconds from the draw to the shot). Each median uses only the tries that have the value, and it is null without one. `rack_extra` gives one entry for each weapon and source that has a `redraw` row or a failed try. `draw_seconds` is the `ready` of the `wait` row less the `ready` of the `redraw` row. A value above 0 shows that the first draw racks the weapon. `fire_seconds` is the `first_shot` of the `fire` row less the `ready` and the `shot` of the `redraw` row. A value above 0 shows that the first press of fire racks the weapon. `fire_seconds` is never below 0: a value below 0 is 0. The `fire` try holds fire, and the weapon shoots in the tick in which it can fire. The `redraw` try presses fire in that tick, and the shot comes one tick later. So a weapon that does not rack can shoot one tick earlier in the `fire` try. Each is null when a value that it uses is null. `reason` is the reason of the first failed try of the weapon and source, or null when no try failed. `rack_kit` gives one entry for each kit and source with a try or a failed try, sorted by kit and source: `weapons` (every try must give the same count, null without a try), `tries`, the median `seconds` (null without a try) and `reason`, as in `rack_extra`. `grenade` gives one entry for each throwable, throw mode and cook, sorted by throwable, mode and cook. It has `tries`, `detonated` (the tries with `D` not -1), and the medians `release` (`R`), `from_pin` (`D`), `from_release` (`D` less `R`) and `distance` (`X`). Each median uses only the tries that have the value, and it is null without one. `grenade_fuse` gives one entry for each throwable and mode. `fuse_seconds` is the `from_pin` of the entry with cook 0. `fuse_start` tells when the fuse starts. It is `pin` when `from_pin` is the same for every cook and `from_release` is not. It is `release` in the opposite case. It is `mixed` when both or neither are the same, and null without two cooks that have both values. Two values are the same when they differ by two server ticks (2/64 s) or less. `grenade_cancel` gives one entry for each throwable and input: `tries`, `detonated` and `kept` (`yes` when all tries have the value 1, `no` when none have it, `mixed` otherwise), and the median `seconds` of the tries with `S` not -1. `grenade_death` gives one entry for each throwable: `tries`, `dropped` (`yes`, `no` or `mixed`), the median `offset`, `detonate` and `from_pin` (`H` plus `D`, the time from the pin pull to the detonation), `fire` (`yes`, `no` or `mixed` over the tries with `F` not -1, null without one) and the median `teammate_damage`. If `from_pin` is near the fuse of an uncooked throw, the fuse kept the time that the puppet held the grenade before the death. `door` gives one entry for each door and input, sorted by door and input: the door's `class`, `tries`, `opened` (`yes`, `no` or `mixed`), the median `open_seconds` (`S`) and `pass_seconds` (`T`), `closes` (`yes`, `no` or `mixed` over the tries that opened the door, null without one) and the median `close_seconds` (`E`). Each median uses only the tries that have the value, and it is null without one. One door must have one class in all lines. `door_shot` gives one entry for each door: `class`, `tries`, the sums of `shots` (`N`) and `through` (`H`), and `bullets_pass` (`yes` when at least one shot went through in every try, `no` when none did in any try, `mixed` otherwise). `breakable` gives one entry for each breakable and cause, sorted by breakable and cause: `class`, `tries`, `broke` (`yes`, `no` or `mixed`), `health` (the `L` of the tries with `L` not -1, `mixed` when they differ, null without one) and `damage`, the median `G` of the tries in which the entity broke (null without one). So `damage` is the damage that the entity takes before it breaks. The document has schema version 16. The weapon class (`rifle`, `smg`, `shotgun`, `sniper` or `lmg`) of each classname comes from a JSON table that the operator returns with the values. A malformed line, a weapon that is not in the table, or lines from two maps stop the read with an error.

```text
python -m mapgen.build.measure GAME.log classes.json --out measure.json
```

### Aim test

The aim test tells if each bullet flies where the puppet looks. Run a wall test (`mapgen_puppet_measure_wall 1`) with these ConVars:

- `mapgen_puppet_measure_wall_angles`: `0 0,0 90,0 180,0 270,-20 0,-20 90,-20 180,-20 270`
- `mapgen_puppet_measure_wall_rounds`: `5`
- `mapgen_puppet_measure_wall_stances`: `stand`

Each weapon then fires 5 rounds at each of the 8 views, standing. The aim wall of `fixture_measure` is 128 units from the station `measure_reload` on all four sides. So every view meets the aim wall. Then give the game log to `mapgen.build.aim`:

```text
python -m mapgen.build.aim GAME.log --out aim.json
```

The reader uses only the [`wall_hit` lines](#bullet-lines). The direction of a bullet is the direction from `eye` to `pos`. The reader groups the lines by weapon and by view. For each group, it takes the angle from the view to the direction of each bullet, in yaw and in pitch. The angles follow the engine: yaw turns from +x to +y, and a positive pitch looks down. A yaw of -90 and a yaw of 270 are the same view. The document gives one entry in `views` for each group: `weapon`, `view_pitch`, `view_yaw` (0 to 360), `impacts`, and the median errors `yaw_error` and `pitch_error` in degrees, rounded to 0.001. The median stops one stray pellet from failing a group. An entry passes when both errors are at most 2 degrees (`tolerance_degrees`). The engine check also gives the reader the groups that it planned: each weapon at each of the 8 views. `missing` lists each planned group that has no `wall_hit` line, with `weapon`, `view_pitch` and `view_yaw`. The command line reader plans no group, so its `missing` is empty. The document passes when it has at least one entry, `missing` is empty, and every entry passes. A malformed `wall_hit` line, or one with `pos` less than 1 unit from `eye`, stops the read with an error. The document has schema version 3.
