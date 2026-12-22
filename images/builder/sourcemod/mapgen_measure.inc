// Measurement mode of mapgen_puppet: engine numbers taken by a puppet in the map fixture_measure.
//
// With mapgen_puppet_measure 1 the plugin sends no requests to the brain. The first puppet that is
// ready in a round runs a fixed list of tries, one after another, each at an info_target station of
// the map: the plugin teleports it to the station, facing +x, waits until it stands still on the
// floor, then gives the input of the try and logs one "mapgen_puppet measure" line. The line formats
// are the contract with mapgen.build.measure (docs/dev/puppet-protocol.md, "Measurement lines"):
//
// - jump_apex: at measure_jump, one plain jump; the highest rise of the origin above its standing
//   height until it lands again. The try starts only with the puppet on the floor, not ducking, and
//   with jump released for the whole settle, so the press is a rising edge. Jump is held for a short
//   tap of MEASURE_JUMP_PRESS_SECONDS, as a person taps the key, then released. The height is read
//   after each command ran (MeasureRunCmdPost), so the tick of the jump and every tick after it count.
//   For the first MEASURE_TICK_LOG_SECONDS of a jump each tick logs a measure_tick line: the rise,
//   m_vecVelocity[2], FL_ONGROUND, FL_DUCKING, the buttons sent and the stamina when the player has
//   an m_flStamina netprop (-1 when it has none).
// - mantle: at each measure_mantle_H, one try for each input variant. The station stands
//   MEASURE_LEDGE_AHEAD units west of the ledge's face. A jump from standing still moves the puppet
//   only a few units forward, as the game lets a player gain little speed in the air, so it never
//   reaches the face: the puppet first walks forward MEASURE_MANTLE_RUNUP units, then jumps while
//   still moving forward. "hold" presses jump there and holds it; "double" taps jump there, and
//   after the apex presses jump again and holds it; "crouch" taps jump there, and from the apex
//   holds duck to the end of the try, the crouch-jump that pulls a Source player's legs up. The try clears the ledge when the puppet stands
//   on the floor, at least H - MEASURE_LEDGE_SLACK units above its standing height and with its
//   origin past the face less half the player's width (the hull then rests on the ledge's top). The
//   mantle line carries the standing and the end position, so the reader decides the same rule from
//   the log; a measure_mantle_try line adds the velocities for the operator.
// - reload: at measure_reload, for each weapon classname in mapgen_puppet_measure_weapons (the
//   operator takes them from the round server's theater, so none is written here), the plugin
//   removes the puppet's weapons, gives the weapon, switches to it, waits until the weapon is idle
//   (it can fire and does not reload) and taps attack: a bolt or pump weapon works its action only
//   when the trigger is released, and its clip drops only then. The drop of m_iClip1 is the shot;
//   m_flNextPrimaryAttack then, less the game time of the press, is the cycle of one shot. Once the
//   weapon can fire again the puppet presses attack and holds it, and each drop is a shot. An
//   automatic weapon goes on firing: after MEASURE_AUTO_INTERVALS intervals (or an empty clip) the
//   fire line gives mode=auto and the mean interval between the held shots as the cycle. A weapon
//   whose held trigger fires no second shot gives mode=semi and the cycle of the tapped shot. The
//   line's shots counts the tap and the held shots. The magazine on the fire line is the size
//   in the weapon's data (CBaseCombatWeapon::GetMaxClip1), not a clip read. Each
//   weapon has two kinds of reload try. A tactical try reloads with the rounds the shot left in the
//   magazine. An empty try first fires the weapon dry: it taps attack, pressing only when the
//   previous command did not and the weapon can fire, so a semi-automatic weapon fires each round
//   too, until m_iClip1 is 0. The plugin never writes the clip, so the game sees a gun it emptied
//   itself; a clip that is not 0 when the reload is due (the game reloaded on its own) fails the try.
//   Once the weapon can fire again and does not reload, the try fills the reserve of the weapon's
//   ammo type (m_iAmmo of the player at m_iPrimaryAmmoType, as tug2's gg2_bot_smoke_suppress.sp tops
//   up its bots' reserve), fills the player's magazine inventory and presses reload for one tick. A
//   magazine reload takes its new magazine from that inventory, not from m_iAmmo (m_iAmmo of a
//   magazine weapon follows the count of magazines in it), and the inventory keeps a magazine a
//   reload put back across the weapons a run gives: the fill is CINSWeaponMagazines::AddMags
//   (MEASURE_ADD_MAGAZINES magazines), or CINSPlayer::Resupply, the game's own refill, when the
//   gamedata has no AddMags, or a checked write of full magazines into the inventory when neither
//   resolves (MeasureWriteMagazines). measure_calls logs which of these calls the plugin could
//   prepare. The try then watches the reload until
//   m_bInReload is 0 again and m_iClip1 rose and is above 0: Insurgency drops the clip to 0 when a
//   magazine reload starts and fills it only at the end, so a change of the clip alone is not the
//   end. Each rise of m_iClip1 above its lowest value since the last rise is counted. The reload line
//   names the kind of the try and gives m_iClip1 at its end, read once the weapon is idle: a
//   closed-bolt weapon keeps the round in its chamber through a tactical reload, an open-bolt one does
//   not. For every weapon and kind the reload line gives the seconds from the press to the end of the
//   reload, the first command with m_bInReload 0 and a loaded clip. A weapon whose clip rose once
//   loads its magazine at once. A weapon whose clip rose more than once loads round by round: each
//   later rise logs a reload_round line with the seconds since the last round. A reload that ends
//   with no rise loaded an empty magazine and fails the try. One whose clip ends below the weapon's
//   magazine size loaded a magazine that was not full (the fill failed and an earlier reload put a
//   part-used one back): its line is still written, as its time is the reload's time, with full=0,
//   and the reader takes no clip_after from it. The reload line also gives the seconds from the press to the first round
//   (first), to the last round (last) and to the end of the reload (end, the same as seconds), and whether the reload ended
//   (ended: m_bInReload went back to 0 with a loaded clip; 0 when a round-by-round reload ran out of
//   time): the reader takes the time an empty reload spends chambering from them. After a weapon's
//   tactical and empty tries come its interrupt tries; a weapon whose interrupt reload ends before a
//   second round loads at once, logs a measure_skip line and skips its other interrupt tries. An interrupt try fires the weapon dry as an empty
//   try does and reloads; after the second loaded round it presses fire and holds it until the
//   shot: the puppet's weapon_fire event, or m_iClip1 dropping (a pump or bolt weapon drops its clip
//   only when the trigger is released). The interrupt line gives the rounds loaded at the shot,
//   whether the reload stopped (the shot came before the magazine was full again) and the game
//   seconds from the press of fire to the shot. From the press to the end of the try, a measure_clip line every
//   MEASURE_CLIP_LOG_SECONDS logs the clip, the reserve and m_bInReload, so a log shows what the game
//   did. With each measure_clip line a measure_magazines line probes the player's magazine
//   inventory: the player's map of CINSWeaponMagazines objects by ammo type (MeasureMagazines), read
//   without any game call that could add an entry, gives the object, whose RoundCount() and decoded
//   round counts the line logs. The object holds a CUtlVector of round counts, one per magazine, from
//   byte 8 (MeasureReadMagazines). A tactical
//   try writes its magazines with different round counts (MEASURE_TACTICAL_SHORT), so the magazine
//   the reload takes shows which one the game picks, and its magazines line gives the decoded list
//   before the press and at the end, the clip at the press and the seconds to the first tick in a
//   reload and to the end. A weapon given after the kit
//   was removed comes with no reserve, so without
//   the fill the game has nothing to load and the magazine stays empty. Each reload try that got
//   as far as the act logs a measure_ammo line before its result: the magazine and the reserve
//   read at the press and at the end, and whether m_bInReload was ever set. The kit of the
//   puppet's class fills the slot a given weapon needs, and the game does not equip a weapon into a
//   full slot; removing the held weapons first is how tug2's gg2_bomber.sp and bm2_respawn.sp make
//   room before they give or switch a weapon (RemovePlayerItem, then the "Kill" input). When the
//   puppet does not own the given weapon, the plugin equips it with EquipPlayerWeapon. The switch
//   is a call of CBasePlayer::Weapon_Switch, at the virtual offset SourceMod's own sdkhooks.games
//   gamedata keeps for Insurgency (the hook behind SDKHook_WeaponSwitch). A "use <classname>"
//   command, which tug2's plugins send to the game's bots, never made the puppet's weapon active:
//   the game owned the given weapon to the puppet and the active weapon stayed none. The plugin
//   calls the switch again every MEASURE_SWITCH_SECONDS until the weapon is active. A
//   measure_equip line names the active weapon before the reload is timed. Each step logs what it
//   returned on a measure_equip_step line (the entity index or -1, the owner, the active weapon
//   after it), so a run where the game refuses a weapon shows which step failed. After every reload
//   try the plugin removes the given weapon and gives back the weapon the puppet started with when
//   it no longer owns one of that class (measure_restore), so a failed try never leaves it unarmed.
// - slide: for each weapon, at measure_slide (flat), measure_slide_up and measure_slide_down (the ramp
//   of fixture_measure), the puppet sprints (forward and INS_SPRINT held) for the try's sprint, then lets
//   go of sprint and presses duck (MeasureSlideAct). The slide line gives the speed at the press, a
//   speed sample every MEASURE_SLIDE_SAMPLE seconds, the seconds and the horizontal distance to the end
//   of the slide (the speed down to MEASURE_SLIDE_END_SPEED), the lowest eye height while sliding and
//   the eye height crouched still afterwards, m_iCurrentStance at the end, the shots and the aim of the
//   fire input, and whether the slide bit of m_iPlayerFlags was set while sliding (MeasureSliding).
//   The tries with a short sprint and the gap tries, which slide twice, bound the sprint and the
//   pause a slide needs.
// - rack: for each weapon, one try for each source and input (MeasureRackAct). The try removes the
//   puppet's weapons and settles with no weapon, then gets the weapon by its source: give
//   (GivePlayerItem, then the switch, as the fire and reload tries get theirs, at measure_reload),
//   pickup (given and drawn at measure_reload, fired once, dropped to the floor with
//   SDKHooks_DropWeapon, then picked up with EquipPlayerWeapon and the switch: a used weapon) or
//   resupply (in the Security spawn zone: the puppet sells its kit with inventory_sell_all, buys the
//   weapon into its kit with inventory_buy_weapon and gets it with inventory_resupply, the commands of
//   tug2's LoadoutSaverSlots.sp; it draws and fires it once, then sends inventory_resupply again). A
//   resupply try gets supply to buy with after the sale (MeasureSellKit). It fails with not_in_kit when
//   the puppet's class did not take the weapon, with buy_refused when the game refused the buy (no
//   supply spent and no firearm in hand), with no_refill when a resupply did not refill (no weapon after
//   the first, the same weapon with a magazine still short after the second), and with
//   no_resupply_zone when the map has no Security spawn zone. The draw is the switch, or the second
//   resupply for that source. wait waits until the weapon can fire (m_flNextPrimaryAttack at or before
//   the game time, no reload) and taps fire; fire presses fire from the draw, every other command, as a
//   player who keeps pressing; redraw fires the weapon once (for resupply, the resupply comes first),
//   takes it out of the inventory and gives the same weapon back with the switch (a weapon that
//   already fired, the racked baseline), then waits and taps as wait does. The shot is the weapon_fire
//   event or a drop of m_iClip1. The rack line gives the seconds from the draw until the weapon could
//   fire, from the draw to the first press and from the press to the shot. A failed rack try names
//   its source and input on its measure_failed line.
// - rack_kit: the first tries of a run, before the jump, in the Security spawn zone. Each buys a kit:
//   it sells the kit of the class and buys each weapon of mapgen_puppet_measure_kit (or
//   mapgen_puppet_measure_weapons) in turn; the game keeps a weapon for each slot the class has room
//   for. Source spawn forces a respawn (ForceRespawn) and times from it; source resupply removes the
//   weapons and sends inventory_resupply and times from it. Then the puppet switches to each firearm
//   (a weapon with a magazine) in turn and waits until it can fire. The rack_kit line gives the
//   firearms and the seconds from the respawn or the resupply until the last one could fire.
//
// The puppet that measures is the first one that is ready (MeasureReady): the normal join, squad,
// kit and spawn path of mapgen_puppet.sp put it in a confirmed squad slot and the game spawned it
// alive; the round is running past its freeze (m_iGameState 4, the value tug2's gg2_stats2.sp and
// gg2_hostname_rounds.sp read off a live server; round_start fires in preround, state 3, while
// players are still frozen); it is not frozen (FL_FROZEN, MOVETYPE_NONE); and it holds an active
// weapon. Until then it logs a measure_wait line each MEASURE_WAIT_LOG_SECONDS with the first reason
// it is not ready. A puppet that lacks its slot or spawn runs SpawnPuppet again, the same step as at
// the round start; a puppet that is alive without a weapon confirms its kit and is spawned again
// with ForceRespawn, as the game gives the kit at a spawn. Both run at most once each
// MEASURE_KIT_SECONDS. measure_start logs what the gate read.
//
// Every measuring command writes its view to the player too: the engine copies a fake client's old
// view over the command's angles otherwise (OnPlayerRunCmd in mapgen_puppet.sp has the reason).
//
// A try that cannot run (no weapon given, no switch, no ammo change in time) logs a measure_failed
// line instead, which the reader ignores, and the plugin goes on with the next try.
//
// The tries are grouped in steps (MEASURE_STEP_NAMES): jump, mantle, and for each weapon one step per
// reload kind (or the wall step). The tries of a step run one after another, and the last one logs a
// "mapgen_puppet measure step" line with the step's status. No step reads what another step saw, so
// a failed try never skips or changes another step. mapgen_puppet_measure_steps chooses the steps of
// a run, so the build service can split a run over several round servers.

#define MEASURE_JUMP 0
#define MEASURE_MANTLE 1
#define MEASURE_RELOAD 2
#define MEASURE_WALL 3
#define MEASURE_SLIDE 4
#define MEASURE_RACK 5
#define MEASURE_RACK_KIT 6
#define MEASURE_GRENADE 7
#define MEASURE_GRENADE_CANCEL 8
#define MEASURE_GRENADE_DEATH 9
#define MEASURE_DOOR 10
#define MEASURE_DOOR_SHOT 11
#define MEASURE_BREAK 12
#define MEASURE_PICKUP 13
#define MEASURE_PICKUP_LOAD 14
#define MEASURE_DROP_LIFE 15
#define MEASURE_DROP_LIMIT 16
#define MEASURE_DAMAGE 17
#define MEASURE_LADDER 18
#define MEASURE_LADDER_EXIT 19
#define MEASURE_CROUCH 20
#define MEASURE_CROUCH_GAP 21
// The lean tries are in mapgen_lean.inc.
#define MEASURE_LEAN 22
// The hit-group tries are in mapgen_hitgroup.inc.
#define MEASURE_HITGROUP 23
// The magazine sequence tries are in mapgen_magazine.inc.
#define MEASURE_MAGAZINE_SEQUENCE 24
// The flashbang tries are in mapgen_flash.inc.
#define MEASURE_FLASH 25
// The light tries, which need a stock Insurgent bot, are in mapgen_light.inc.
#define MEASURE_LIGHT 26
// The cache tries are in mapgen_measure_cache.inc.
#define MEASURE_CACHE 27
// The suppression tries are in mapgen_measure_suppression.inc.
#define MEASURE_SUPPRESSION 28
// The stance tries are in mapgen_ladder.inc.
#define MEASURE_STANCE 29
// The off-aim pickup tries are in mapgen_pickup.inc.
#define MEASURE_PICKUP_AIM 30
// The reload-press tries (fire or a throw during a reload, a throw or a reload while sprinting, a throw after
// the sprint ends, an underbarrel reload) are in mapgen_magazine.inc.
#define MEASURE_RELOAD_PRESS 31
// The launcher tries are in mapgen_pickup.inc, after the pickup tries.
#define MEASURE_LAUNCHER 32
// The kit-change tries are in mapgen_pickup.inc, after the pickup tries.
#define MEASURE_KIT_CHANGE 33
// The drop_settle tries are in mapgen_pickup.inc, after the kit-change tries.
#define MEASURE_DROP_SETTLE 34
// The grenade_bounce tries are in mapgen_bounce.inc.
#define MEASURE_BOUNCE 35
// The ammunition tries (mapgen_ammo.inc); the input is the step.
#define MEASURE_AMMO 36
// The combat rule tries are in mapgen_combat.inc.
#define MEASURE_HIT_SLOW 37
#define MEASURE_SPAWN_PROTECTION 38
#define MEASURE_BOT_DAMAGE 39
// The stock-fire tries, which need a stock Insurgent bot, are in mapgen_stock_fire.inc.
#define MEASURE_STOCK_FIRE 40
// The movement tries (mapgen_movement.inc); the input is the case and the height the number of the try.
#define MEASURE_MOVEMENT 41
// The bot-fire tries, which need a stock Insurgent bot, are in mapgen_bot_fire.inc.
#define MEASURE_BOT_FIRE 42
// The variants of a reload-press try, each its own step.
#define RELOAD_PRESS_FIRE 0
#define RELOAD_PRESS_THROW 1
#define RELOAD_PRESS_SPRINT_THROW 2
#define RELOAD_PRESS_SPRINT_RELOAD 3
#define RELOAD_PRESS_RELEASE_THROW 4
#define RELOAD_PRESS_UNDERBARREL 5
// The most rounds of the light tries (mapgen_light.inc) that mapgen_puppet_measure_light_rounds can ask for.
#define MEASURE_LIGHT_MAX_ROUNDS 30
#define MEASURE_VARIANT_HOLD 0
#define MEASURE_VARIANT_DOUBLE 1
#define MEASURE_VARIANT_CROUCH 2
#define MEASURE_RELOAD_TACTICAL 0
#define MEASURE_RELOAD_EMPTY 1
#define MEASURE_RELOAD_INTERRUPT 2
// Room for every try of a measurement run: its weapons, the body steps, every planned gap try and the
// off-aim pickup tries (174 of them), and the launcher tries (67 for each launcher).
#define MEASURE_MAX_TRIES 1536
#define MEASURE_MAX_WEAPONS 8
#define MEASURE_JUMP_TRIES 5
#define MEASURE_RELOAD_TRIES 3
// Long enough for the stamina a jump costs to come back before the next try.
#define MEASURE_SETTLE_SECONDS 2.0
#define MEASURE_EQUIP_SECONDS 5.0
#define MEASURE_LANDED_AFTER 0.2
// A person's tap of the jump key lasts several ticks; the press lasts this long, then jump is let go.
#define MEASURE_JUMP_PRESS_SECONDS 0.1
#define MEASURE_TICK_LOG_SECONDS 1.0
#define MEASURE_SWITCH_SECONDS 1.0
#define MEASURE_JUMP_SECONDS 3.0
#define MEASURE_MANTLE_SECONDS 3.0
// A reload that has not ended this long after the press fails; the longest reload in the game is
// well under it.
#define MEASURE_RELOAD_SECONDS 15.0
#define MEASURE_CLIP_LOG_SECONDS 0.1
// The player's magazine inventory: a CUtlMap<int, CINSWeaponMagazines*, unsigned short> at this
// offset in CINSPlayer, keyed by the weapon's ammo type. The offset is the one tug2 reads on the live
// server. The layout is the Source SDK 2013 CUtlRBTree with 16-bit indices, as a dump of these words
// on the build service's round server showed: the less function (+0x00), the element pointer
// (+0x04), the allocation count (+0x08), the grow size (+0x0c), the root and the element count
// (16 bits each, +0x10), the first free and the last allocated slot (16 bits each, +0x14, 0xffff for
// none) and a second copy of the element pointer (+0x18). A node is 16 bytes: four 16-bit links
// (left first; a free node links left to itself), then the key (+0x08) and the value (+0x0c).
#define MEASURE_MAGAZINE_MAP 0x17d8
#define MEASURE_MAP_ELEMENTS 0x04
#define MEASURE_MAP_ALLOCATED 0x08
#define MEASURE_MAP_LAST 0x16
#define MEASURE_MAP_MIRROR 0x18
#define MEASURE_NODE_SIZE 16
#define MEASURE_NODE_KEY 0x08
#define MEASURE_NODE_VALUE 0x0c
// The largest allocation count of the magazine map the probe accepts: a player has one entry per
// ammo type of the weapons it carried, and a larger count means the words read are not the map.
#define MEASURE_MAGAZINE_NODES 256
// Firing a full magazine dry one tap at a time fails after this long; the largest magazine at the
// slowest cycle empties well inside it.
#define MEASURE_DRY_SECONDS 60.0
// The reserve a reload try gives the weapon's ammo type: the value tug2's gg2_bot_smoke_suppress.sp
// tops its bots up to, more than any magazine takes.
#define MEASURE_RESERVE_ROUNDS 150
// How many magazines a reload try adds to the player's magazine inventory before it presses reload.
#define MEASURE_ADD_MAGAZINES 3
// The largest allocation count of the magazine list that the direct write accepts: a larger value
// means the words read are not that list.
#define MEASURE_MAGAZINE_SLOTS 64
// The most magazines a magazines line lists; a longer list is not logged. The reader accepts no more.
#define MEASURE_LIST_MAGAZINES 8
// The rounds short of full of each magazine that a tactical try writes, by position in the list: the
// fullest sits between two others, so taking the first, the last or the fullest loads a magazine
// with a different count.
int MEASURE_TACTICAL_SHORT[MEASURE_ADD_MAGAZINES] = {1, 0, 2};
// The cycle of an automatic weapon is timed over this many intervals between shots, trigger held.
#define MEASURE_AUTO_INTERVALS 10
// A held trigger that fires no further shot this long past the cycle of its first shot is on a
// weapon that fires one round per press.
#define MEASURE_SEMI_WAIT 0.5
// How far below the ledge top a standing origin still counts as on the ledge.
#define MEASURE_LEDGE_SLACK 2.0
// How far east of its station each ledge's face is (fixture_measure, tests/fixtures/src).
#define MEASURE_LEDGE_AHEAD 64.0
// Half the width of a player's hull: an origin this far short of the face still rests on the top.
#define MEASURE_HALF_WIDTH 16.0
// How far the puppet walks before it jumps at a ledge: its front is then 24 units from the face.
#define MEASURE_MANTLE_RUNUP 24.0
// m_iGameState once the round runs past its freeze.
#define MEASURE_GAME_STATE_RUNNING 4
#define MEASURE_WAIT_LOG_SECONDS 1.0
#define MEASURE_KIT_SECONDS 3.0
// A try that has not ended MEASURE_TRY_LIMIT_SECONDS game seconds after it began fails with the reason
// try_timeout, and the rest of its step is dropped: an act that cannot end (an error on every command)
// costs one try's time, and the run goes on with the next step. The longest honest try, a wall try, ends
// by itself after MEASURE_WALL_SECONDS of act plus its equip and settle.
#define MEASURE_TRY_LIMIT_SECONDS 180.0
// The wall test fires at most this many rounds per weapon and stance (mapgen_puppet_measure_wall_rounds
// picks fewer), and fails a try that has not fired them this long after it began to fire: reloads
// included, the slowest weapon fires them well inside it.
#define MEASURE_WALL_ROUNDS 30
#define MEASURE_WALL_SECONDS 120.0
// The most views the wall test holds in one run, one set of tries each.
#define MEASURE_WALL_MAX_VIEWS 8
// The aim-distance test (mapgen_puppet_measure_aim_range): from the measure_aim_range station the
// puppet fires at each func_breakable measure_aim_range_<distance>, one try per wall and mode with the
// first weapon of mapgen_puppet_measure_weapons. A mode is a stance, a speed and the iron sights, each
// chosen by its own ConVar (default stand, still, hip fire). A moving try strafes across the line of
// fire, turning back MEASURE_AIM_RANGE_STRAFE units to either side of the station; walk holds INS_WALK
// and run is the plain move, without sprint. A shot waits until the stance is reached and the
// iron-sights bit of m_iPlayerFlags matches the mode, and its line gives the stance, the horizontal
// speed and the sights bit read at the trigger press. The aim offsets are drawn by the engine check with the
// brain's own rule and come in the file MEASURE_AIM_RANGE_FILE, one "distance yaw pitch" line per shot
// (degrees), the shots of one wall together. Shot k of a wall turns the view from the wall's centre by
// offset k. The file follows the leader spots file of mapgen_director.sp; SourceMod's File API reads
// it as tug2's gg2_strip_entities.sp reads its configuration (BuildPath(Path_SM), OpenFile).
#define MEASURE_AIM_RANGE_FILE "data/mapgen_aim_range.txt"
#define MEASURE_AIM_RANGE_WALLS 8
#define MEASURE_AIM_RANGE_SHOTS 512
#define MEASURE_AIM_RANGE_PREFIX "measure_aim_range_"
// Game seconds between two shots of the aim-distance test, so the recoil of one shot has settled
// before the next: each shot then spreads by the weapon alone, as a first shot does.
#define MEASURE_AIM_RANGE_GAP 0.5
#define MEASURE_AIM_RANGE_STRAFE 128.0
// The burst test (mapgen_puppet_measure_burst) uses the walls and the stations of the aim-distance test,
// and the first column of its file: MEASURE_BURST_TRIES tries per weapon and wall, each of which holds the trigger for
// MEASURE_BURST_SHOTS rounds with the view on the centre of the wall (no offset) and a command seed of its
// own for each command. The press comes each time the weapon is ready, so the rounds follow the weapon's
// own cycle, with no wait between them.
#define MEASURE_BURST_SHOTS 10
// The bursts of one weapon at one wall: one try each, so that each round number has this many impacts.
#define MEASURE_BURST_TRIES 20
// The speeds of the aim-distance test, in MEASURE_AIM_STILL, MEASURE_AIM_WALK, MEASURE_AIM_RUN order.
char MEASURE_AIM_SPEEDS[][] = {"still", "walk", "run"};
// The suppression levels an aim-distance try can hold, as mapgen_puppet_measure_aim_range_levels names them.
// A try holds its level at each command, as the suppression spread tries do; with none chosen, a try holds
// no level and logs no aim_range_level line.
char MEASURE_AIM_LEVELS[][] = {"0", "50", "100"};
#define MEASURE_AIM_STILL 0
#define MEASURE_AIM_WALK 1
#define MEASURE_AIM_RUN 2
// The walk input of Insurgency (INS_WALK in tug2's insurgencydy.inc).
#define INS_WALK_SLOW (1 << 16)
// The aim input, which raises the iron sights (INS_AIM, defined by mapgen_grenade.inc after this file).
#define MEASURE_AIM_INPUT (1 << 18)
// The iron-sights bit of m_iPlayerFlags (CINSPlayer::GetPlayerFlags, read by CINSWeapon::InIronsights),
// as mapgen_ladder.inc reads it.
#define MEASURE_AIM_SIGHTS_FLAG 0x1
// As in sdkhooks.inc's DMG_BULLET, the damage type of a bullet (mapgen_bullet.inc is included later).
#define MEASURE_BULLET_DAMAGE (1 << 1)

#define MEASURE_TELEPORT 0
#define MEASURE_SETTLE 1
#define MEASURE_ACT 2
#define MEASURE_DONE 3

// In MEASURE_VARIANT_HOLD, MEASURE_VARIANT_DOUBLE, MEASURE_VARIANT_CROUCH order.
char MEASURE_VARIANTS[][] = {"hold", "double", "crouch"};
// In MEASURE_RELOAD_TACTICAL, MEASURE_RELOAD_EMPTY, MEASURE_RELOAD_INTERRUPT order.
char MEASURE_RELOAD_KINDS[][] = {"tactical", "empty", "interrupt"};
// The steps of a run, in the order they run for a weapon. A reload step is MEASURE_STEP_RELOAD plus
// the reload kind, so the names follow MEASURE_RELOAD_KINDS.
#define MEASURE_STEP_JUMP 0
#define MEASURE_STEP_MANTLE 1
#define MEASURE_STEP_RELOAD 2
#define MEASURE_STEP_WALL 5
#define MEASURE_STEP_SLIDE 6
#define MEASURE_STEP_RACK 7
#define MEASURE_STEP_RACK_KIT 8
#define MEASURE_STEP_GRENADE 9
#define MEASURE_STEP_GRENADE_CANCEL 10
#define MEASURE_STEP_GRENADE_DEATH 11
#define MEASURE_STEP_DOOR 12
#define MEASURE_STEP_DOOR_SHOT 13
#define MEASURE_STEP_BREAKABLE 14
#define MEASURE_STEP_PICKUP 15
#define MEASURE_STEP_PICKUP_LOAD 16
#define MEASURE_STEP_DROP_LIFE 17
#define MEASURE_STEP_DROP_LIMIT 18
#define MEASURE_STEP_DAMAGE 19
#define MEASURE_STEP_LADDER 20
#define MEASURE_STEP_LADDER_EXIT 21
#define MEASURE_STEP_CROUCH 22
#define MEASURE_STEP_CROUCH_GAP 23
#define MEASURE_STEP_LEAN 24
#define MEASURE_STEP_HITGROUP 25
#define MEASURE_STEP_MAGAZINE_SEQUENCE 26
#define MEASURE_STEP_FLASH 27
#define MEASURE_STEP_LIGHT 28
#define MEASURE_STEP_CACHE 29
#define MEASURE_STEP_SUPPRESSION 30
#define MEASURE_STEP_STANCE 31
#define MEASURE_STEP_PICKUP_AIM 32
// The reload-press steps, in the order of their variants (RELOAD_PRESS_FIRE and on, mapgen_magazine.inc).
#define MEASURE_STEP_RELOAD_FIRE 33
// After the six reload-press steps.
#define MEASURE_STEP_LAUNCHER_FIRE 39
#define MEASURE_STEP_KIT_CHANGE 40
#define MEASURE_STEP_DROP_SETTLE 41
#define MEASURE_STEP_BOUNCE 42
// An ammunition step is MEASURE_STEP_AMMO plus the try's variant.
#define MEASURE_STEP_AMMO 43
#define MEASURE_STEP_AMMO_PICKUP 46
// The input of a load try (MEASURE_PICKUP_LOAD) that starts from emptied magazines.
#define AMMO_PICKUP_INPUT 1
#define MEASURE_STEP_HIT_SLOW 47
#define MEASURE_STEP_SPAWN_PROTECTION 48
#define MEASURE_STEP_BOT_DAMAGE 49
#define MEASURE_STEP_STOCK_FIRE 50
#define MEASURE_STEP_MOVEMENT 51
#define MEASURE_STEP_BOT_FIRE 52
char MEASURE_STEP_NAMES[][] = {"jump", "mantle", "reload_tactical", "reload_empty", "reload_interrupt", "wall", "slide", "rack", "rack_kit", "grenade", "grenade_cancel", "grenade_death", "door", "door_shot", "breakable", "pickup", "pickup_load", "drop_life", "drop_limit", "damage", "ladder", "ladder_exit", "crouch", "crouch_gap", "lean", "hitgroup", "magazine_sequence", "flash", "light", "cache", "suppression", "stance", "pickup_aim", "reload_fire", "reload_throw", "sprint_throw", "sprint_reload", "sprint_release_throw", "underbarrel_reload", "launcher_fire", "kit_change_at", "drop_settle", "grenade_bounce", "ammo_dry", "ammo_hold", "ammo_spares", "ammo_pickup", "hit_slow", "spawn_protection", "bot_damage", "stock_fire", "movement", "bot_fire"};

// The inputs of a rack try (MeasureRackAct) and how the puppet gets the weapon, as the rack line names them.
#define MEASURE_RACK_WAIT 0
#define MEASURE_RACK_FIRE 1
#define MEASURE_RACK_REDRAW 2
char MEASURE_RACK_VARIANTS[][] = {"wait", "fire", "redraw"};
#define MEASURE_SOURCE_GIVE 0
#define MEASURE_SOURCE_PICKUP 1
#define MEASURE_SOURCE_RESUPPLY 2
#define MEASURE_SOURCE_SPAWN 3
char MEASURE_RACK_SOURCES[][] = {"give", "pickup", "resupply", "spawn"};
// A rack try ends this long after its draw; a kit try after this long per weapon.
#define MEASURE_RACK_SECONDS 15.0
// The most weapons of a kit the kit try cycles through (the reader's limit).
#define MEASURE_KIT_WEAPONS 16

// The inputs of a slide try. hold keeps duck held after the press, tap presses it for one command, fire
// holds duck and fire and turns the view while the player slides, and gap slides once, lets go of every
// key for the try's pause, sprints again and slides a second time; only that second slide is logged, as
// a hold.
#define MEASURE_SLIDE_HOLD 0
#define MEASURE_SLIDE_TAP 1
#define MEASURE_SLIDE_FIRE 2
#define MEASURE_SLIDE_GAP 3
char MEASURE_SLIDE_VARIANTS[][] = {"hold", "tap", "fire", "hold"};
#define MEASURE_GROUND_FLAT 0
#define MEASURE_GROUND_UP 1
#define MEASURE_GROUND_DOWN 2
char MEASURE_GROUNDS[][] = {"flat", "up", "down"};
// The sprint before the press of duck: the theater's slide/min_sprint_time is 1.2 s, so 2 s is past it.
#define MEASURE_SLIDE_SPRINT 2.0
// The sprints of the tries that look for the shortest sprint that slides.
float MEASURE_SLIDE_SHORT_SPRINTS[] = {0.6, 0.9, 1.2, 1.5};
// The pauses of the gap tries, and the sprint after the pause, which the gap of the line includes.
float MEASURE_SLIDE_PAUSES[] = {0.0, 0.5, 1.0, 2.0};
#define MEASURE_SLIDE_SECOND_SPRINT 1.5
// The speed is sampled every MEASURE_SLIDE_SAMPLE seconds from the press, at most MEASURE_SLIDE_SAMPLES
// times (the reader's limit).
#define MEASURE_SLIDE_SAMPLE 0.1
#define MEASURE_SLIDE_SAMPLES 15
// Crouching from a sprint without a slide brakes to the crouch run speed (108) within a few tenths of a
// second; a player still above MEASURE_SLIDE_FAST MEASURE_SLIDE_CHECK seconds after the press slid.
#define MEASURE_SLIDE_CHECK 0.25
#define MEASURE_SLIDE_FAST 160.0
// The slide ends when the speed is down to the crouch run speed, with a margin, or after
// MEASURE_SLIDE_SECONDS.
#define MEASURE_SLIDE_END_SPEED 118.0
#define MEASURE_SLIDE_SECONDS 4.0
// After the slide the puppet holds duck and stands still this long, then reads the crouched eye height.
#define MEASURE_SLIDE_CROUCH_SECONDS 1.5
// The fire input turns the view by MEASURE_SLIDE_TURN degrees over MEASURE_SLIDE_TURN_SECONDS from the
// press; the view after each command within MEASURE_SLIDE_AIM_DEGREES of the turn sent is aiming.
#define MEASURE_SLIDE_TURN 30.0
#define MEASURE_SLIDE_TURN_SECONDS 0.5
#define MEASURE_SLIDE_AIM_DEGREES 2.0
// The slide state. The netprops of the Insurgency player, dumped from the game, have no slide-state
// prop of its own. The slide is bit 0x40 of m_iPlayerFlags (CINSPlayerShared), as tug2 read it from
// server_srv.so; the other bits are 0x1 iron sights, 0x2 bipod, 0x4 sprint and 0x20 focus. The slide
// line names the bit when it was set while the player slid, or none.
#define MEASURE_SLIDE_FLAG 0x40
#define MEASURE_SLIDE_STATE "m_iPlayerFlags_0x40"

ConVar g_measure;
ConVar g_measureWeapons;
ConVar g_measureKitWeapons;
ConVar g_measureClasses;
ConVar g_measureWall;
ConVar g_measureWallAngles;
ConVar g_measureWallRounds;
ConVar g_measureWallStances;
ConVar g_measureAimRange;
ConVar g_measureBurst;
ConVar g_measureSteps;
ConVar g_measureLightRounds;
// The tries the running step ran and failed, the reason of its first failure ("" without one), and
// whether a try ended the step early (MeasureSkipStep).
int g_stepTries = 0;
int g_stepFailed = 0;
// Whether a try ran out of time, which drops the rest of its step as a failure, and the game time the
// running try began.
bool g_stepAbort = false;
float g_tryBegan = 0.0;
// The try a new round resumes at: the first try of the step a round end cut short, 0 for none.
int g_measureResume = 0;
char g_stepReason[32];
bool g_stepSkip = false;
// The rounds of each wall try and the stances the wall test takes (STANCE_NAMES order), read from
// their ConVars when the measurements begin.
int g_wallRounds = MEASURE_WALL_ROUNDS;
bool g_wallStances[3] = {true, true, true};
// The fixed views (pitch, yaw) of the wall test, read from its ConVar when the measurements begin.
float g_wallAngles[MEASURE_WALL_MAX_VIEWS][3];
int g_wallViews = 0;
// The index into g_wallAngles of each wall try.
int g_tryView[MEASURE_MAX_TRIES];
// Whether the last command of a wall try pressed prone, so each press is a rising edge.
bool g_wallProneDown = false;
// The aim-distance test: whether each try is one of its walls (g_tryView is then the wall's index),
// each wall's distance from its name, entity reference and centre, the first and count of its offsets
// in g_rangeOffset (yaw, pitch), the view toward the centre of the running try's wall that the offset
// turns from, and the game time of its last shot.
bool g_tryRange[MEASURE_MAX_TRIES];
// Whether an aim-distance try is a burst: no offsets, MEASURE_BURST_SHOTS rounds held without a wait.
bool g_tryBurst[MEASURE_MAX_TRIES];
int g_rangeWalls = 0;
int g_rangeDistance[MEASURE_AIM_RANGE_WALLS];
int g_rangeWall[MEASURE_AIM_RANGE_WALLS];
float g_rangeCentre[MEASURE_AIM_RANGE_WALLS][3];
int g_rangeFirst[MEASURE_AIM_RANGE_WALLS];
int g_rangeCount[MEASURE_AIM_RANGE_WALLS];
float g_rangeOffset[MEASURE_AIM_RANGE_SHOTS][2];
float g_rangeView[3];
float g_rangeLastShot = -1000.0;
int g_rangeFireTick = 0; // the server tick of the last trigger press of an aim-distance try
// The mode of each aim-distance try (its stance is g_tryVariant), the side (1 right, -1 left) a moving
// try strafes to, and the stance, horizontal speed and sights bit read at the last trigger press.
int g_tryAimSpeed[MEASURE_MAX_TRIES];
bool g_tryAimSights[MEASURE_MAX_TRIES];
// The suppression level an aim-distance try holds, or -1 for none.
float g_tryAimLevel[MEASURE_MAX_TRIES];
int g_rangeSide = 1;
int g_rangeFireStance = 0;
float g_rangeFireSpeed = 0.0;
// The eye at the last trigger press, read before the command moves the puppet: where the bullet leaves from.
float g_rangeFireEye[3];
int g_rangeFireSights = 0;
ConVar g_measureAimStances;
ConVar g_measureAimSpeeds;
ConVar g_measureAimSights;
ConVar g_measureAimLevels;

// The puppet that measures in this round, 0 before one is chosen.
int g_measureClient = 0;
int g_measureState = MEASURE_DONE;
int g_measureTry = 0;
int g_measureTries = 0;
int g_tryKind[MEASURE_MAX_TRIES];
int g_tryHeight[MEASURE_MAX_TRIES];
int g_tryVariant[MEASURE_MAX_TRIES];
float g_tryStation[MEASURE_MAX_TRIES][3];
char g_tryWeapon[MEASURE_MAX_TRIES][64];
// The ground, the sprint seconds and the pause of a slide try (-1 for a try with one slide).
int g_tryGround[MEASURE_MAX_TRIES];
float g_trySprint[MEASURE_MAX_TRIES];
float g_tryPause[MEASURE_MAX_TRIES];
// How a rack or kit try gets its weapons (MEASURE_RACK_SOURCES).
int g_trySource[MEASURE_MAX_TRIES];
// The running rack try: the game time of the draw, of the first command the weapon could fire, of the
// first press of fire (-1 before each) and the clip at that press. The running kit try: its weapons,
// the one it waits for and the game time of the first switch.
float g_rackDrawAt = -1.0;
float g_rackReadyAt = -1.0;
float g_rackPressAt = -1.0;
int g_rackClip = -1;
// Whether the map has a Security spawn zone for the resupply and kit tries (MeasureResupplyZone).
bool g_zoneFound = false;
// Whether a pickup try has picked its weapon up and a resupply try has resupplied.
bool g_rackPickedUp = false;
bool g_rackResupplied = false;
int g_kitWeapons[MEASURE_KIT_WEAPONS];
int g_kitCount = 0;
int g_kitIndex = 0;
float g_kitStart = 0.0;
// When a rack try asked for the class of its weapon (MeasureJoinClass), and that try's index (-1 for none).
float g_rackClassAt = 0.0;
int g_rackClassTry = -1;
// The running slide try: when its sprint began and how long it lasts, the press of duck (-1 before),
// the end of a gap try's first slide (-1 before), the position, speed and clip at the press, the speed
// samples, the lowest eye height, whether it slid, the values at the end of the slide, the largest
// difference between the view after a command and the view sent, and the slide state seen.
float g_slidePhaseAt = 0.0;
float g_slideSprintFor = 0.0;
float g_slidePressAt = -1.0;
float g_slideFirstEnd = -1.0;
float g_slidePress[3];
float g_slideStartSpeed = 0.0;
int g_slideClip = -1;
char g_slideSpeeds[64];
int g_slideSamples = 0;
float g_slideMinEye = 0.0;
bool g_slideSlid = false;
bool g_slideChecked = false;
float g_slideSeconds = 0.0;
float g_slideEndSpeed = 0.0;
float g_slideDistance = 0.0;
int g_slideStanceEnd = 0;
int g_slideShots = -1;
float g_slideAimError = 0.0;
float g_slideYawSent = 0.0;
char g_slideState[32];
// The state of the running try: when its state began, the standing origin, the highest origin
// height, the step inside the act, and the weapon given for a reload.
float g_measureSince = 0.0;
float g_measureStart[3];
float g_measureTop = 0.0;
int g_measureStep = 0;
int g_measureWeapon = INVALID_ENT_REFERENCE;
// The ammo of the running reload try, for the measure_ammo line: the magazine before it was
// emptied and the reserve after the fill, both read at the press (-1 before the press), and whether
// the weapon was seen reloading.
int g_measureClipBefore = -1;
int g_measureReserveBefore = -1;
bool g_measureReloading = false;
// The seconds from the press to the first command that saw the weapon in a reload (-1 before), and
// the decoded magazine list read just after the fill at the press ("" when it could not be read).
float g_measureInReloadAt = -1.0;
char g_measureListBefore[MEASURE_LIST_MAGAZINES * 5 + 1];
// The fire part of a weapon try: the cycle of the tapped first shot (m_flNextPrimaryAttack less the
// press), then with the trigger held: when the hold began (-1 before), how many shots it saw, the
// game time of the first and the last, and the clip after the last.
float g_measureHoldAt = -1.0;
int g_measureShots = 0;
float g_measureFirstShotAt = 0.0;
float g_measureLastShotAt = 0.0;
int g_measureLastClip = 0;
float g_measureSemiCycle = 0.0;
// The game time the reload of the running try ended (m_bInReload 0 with a loaded clip), -1 before.
float g_measureEndAt = -1.0;
// The fire part of a weapon try: the magazine of the given weapon, read before its shot, and the game
// time of the command that fired it. The reload part: the time and the clip of the last loaded round,
// how many times the clip rose, the seconds from the press to the first rise, and when the next
// measure_clip line is due.
int g_measureMagazine = 0;
float g_measureShot = 0.0;
float g_measureRoundAt = 0.0;
int g_measureRoundClip = 0;
int g_measureRises = 0;
float g_measureFirstRound = 0.0;
float g_measureClipLogAt = 0.0;
// Whether the previous command of an empty try pressed attack, so each press is a rising edge.
bool g_measureTriggerDown = false;
// The game time an interrupt try pressed fire after the second loaded round, -1 before the press.
float g_measureFireAt = -1.0;
// The game time of the puppet's first weapon_fire event after that press, -1 before the shot.
float g_measureFiredAt = -1.0;
// When the plugin next calls the switch to the weapon of a reload try.
float g_measureNextSwitch = 0.0;
// CBasePlayer::Weapon_Switch, null when SourceMod's gamedata has no offset for it.
Handle g_weaponSwitch = null;
// CINSWeaponMagazines::RoundCount, null when the gamedata lacks it.
Handle g_roundCount = null;
// CINSWeaponMagazines::AddMags, CINSPlayer::Resupply and CBaseCombatWeapon::GetMaxClip1, null when
// the gamedata lacks them.
Handle g_addMags = null;
Handle g_resupply = null;
Handle g_giveAmmo = null;
Handle g_getMaxClip = null;
// The classname of the weapon the puppet held when the measurements began.
char g_measureFirst[64];
// For the measure_mantle_try line: the x of the origin and the forward (+x) velocity when the
// puppet jumped, and the highest forward velocity of the try.
float g_measureJumpX = 0.0;
float g_measureJumpVx = 0.0;
float g_measureMaxVx = 0.0;
// The buttons the last measuring command sent, for the measure_tick line.
int g_measureButtons = 0;
// When the plugin last logged a measure_wait line and last ran the spawn or kit step of a waiting
// puppet.
float g_measureWaitLog = -1000.0;
float g_measureKit = -1000.0;

void MeasureCreateConVars()
{
    g_measure = CreateConVar("mapgen_puppet_measure", "0", "1: the first ready puppet runs the engine measurements of fixture_measure and the brain gets no requests", _, true, 0.0, true, 1.0);
    g_measureWeapons = CreateConVar("mapgen_puppet_measure_weapons", "", "Comma-separated weapon classnames whose fire cycle, magazine and reload time the measurement takes");
    g_measureClasses = CreateConVar("mapgen_puppet_measure_classes", "", "Comma-separated weapon=squad:slot, the Security squad slot whose class can carry each weapon, read from the theater; empty keeps the puppet's class");
    g_measureKitWeapons = CreateConVar("mapgen_puppet_measure_kit", "", "Comma-separated weapon classnames the rack_kit tries buy into the kit, in order; empty buys mapgen_puppet_measure_weapons");
    g_measureWall = CreateConVar("mapgen_puppet_measure_wall", "0", "1: the measurement runs only the wall test, mapgen_puppet_measure_wall_rounds rounds per weapon and stance at fixed view angles", _, true, 0.0, true, 1.0);
    g_measureWallAngles = CreateConVar("mapgen_puppet_measure_wall_angles", "0 0", "The views the wall test holds, in turn: pitch and yaw in degrees, views separated by commas");
    g_measureWallRounds = CreateConVar("mapgen_puppet_measure_wall_rounds", "30", "The rounds each wall try fires, at most MEASURE_WALL_ROUNDS", _, true, 1.0, true, float(MEASURE_WALL_ROUNDS));
    g_measureLightRounds = CreateConVar("mapgen_puppet_measure_light_rounds", "3", "The rounds of the light tries: each round tries every room from each bot station; the full measurement asks for 30", _, true, 1.0, true, float(MEASURE_LIGHT_MAX_ROUNDS));
    g_measureWallStances = CreateConVar("mapgen_puppet_measure_wall_stances", "stand,crouch,prone", "The stances the wall test takes, separated by commas");
    g_measureAimStances = CreateConVar("mapgen_puppet_measure_aim_range_stances", "stand", "The stances the aim-distance test takes, separated by commas: stand, crouch, prone");
    g_measureAimSpeeds = CreateConVar("mapgen_puppet_measure_aim_range_speeds", "still", "The speeds the aim-distance test takes, separated by commas: still, walk, run (no sprint)");
    g_measureAimSights = CreateConVar("mapgen_puppet_measure_aim_range_sights", "0", "The iron sights the aim-distance test takes, separated by commas: 0 hip fire, 1 iron sights");
    g_measureAimLevels = CreateConVar("mapgen_puppet_measure_aim_range_levels", "", "The suppression levels the aim-distance test holds, separated by commas: 0, 50, 100; empty holds none");
    g_measureBurst = CreateConVar("mapgen_puppet_measure_burst", "0", "1: the measurement runs only the burst test: one try per weapon and measure_aim_range_<distance> wall that holds the trigger for 10 rounds, each command with its own seed; the walls are the distances of data/mapgen_aim_range.txt", _, true, 0.0, true, 1.0);
    g_measureAimRange = CreateConVar("mapgen_puppet_measure_aim_range", "0", "1: the measurement runs only the aim-distance test: one try per measure_aim_range_<distance> wall, each shot turned by the next offset of data/mapgen_aim_range.txt", _, true, 0.0, true, 1.0);
    g_measureSteps = CreateConVar("mapgen_puppet_measure_steps", "", "Comma-separated measurement steps to run (jump, mantle, reload_tactical, reload_empty, reload_interrupt, wall, slide, rack, rack_kit, grenade, grenade_cancel, grenade_death, door, door_shot, breakable, pickup, pickup_load, drop_life, drop_limit, damage, ladder, ladder_exit, crouch, crouch_gap, lean, hitgroup, magazine_sequence, flash, light, cache, suppression, stance, pickup_aim, reload_fire, reload_throw, sprint_throw, sprint_reload, sprint_release_throw, underbarrel_reload, launcher_fire, kit_change_at, drop_settle, grenade_bounce, ammo_dry, ammo_hold, ammo_spares, ammo_pickup, hit_slow, spawn_protection, bot_damage, stock_fire, movement, bot_fire); empty runs every step");
    GrenadeCreateConVars();
    FlashCreateConVars();
    CacheCreateConVars();
    SuppressionCreateConVars();
    CombatCreateConVars();
    DamageCreateConVars();
    PickupCreateConVars();
    KitChangeCreateConVars();
    MagazineCreateConVars();
    LauncherCreateConVars();
    DropCreateConVars();
    BounceCreateConVars();
    AmmoCreateConVars();
    ViewKickCreateConVars();
    MoveCreateConVars();
    BotFireCreateConVars();
}

// Prepares the call of CBasePlayer::Weapon_Switch(CBaseCombatWeapon *weapon, int viewmodelindex)
// from the offset in SourceMod's sdkhooks.games gamedata.
void MeasurePrepareSwitch()
{
    GameData conf = new GameData("sdkhooks.games");
    if (conf == null)
    {
        return;
    }
    StartPrepSDKCall(SDKCall_Player);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Virtual, "Weapon_Switch"))
    {
        PrepSDKCall_AddParameter(SDKType_CBaseEntity, SDKPass_Pointer);
        PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
        PrepSDKCall_SetReturnInfo(SDKType_Bool, SDKPass_Plain);
        g_weaponSwitch = EndPrepSDKCall();
    }
    delete conf;
}

// Prepares the calls of CINSWeaponMagazines::RoundCount() and AddMags(int count) on the player's
// magazine object of an ammo type (MeasureMagazines), of CINSPlayer::Resupply(), of
// CINSPlayer::GiveAmmo(count, ammoType, suppressSound) and of the weapon's
// CBaseCombatWeapon::GetMaxClip1(), from mapgen_director.games.
void MeasurePrepareMagazines()
{
    GameData conf = new GameData("mapgen_director.games");
    if (conf == null)
    {
        return;
    }
    StartPrepSDKCall(SDKCall_Raw);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSWeaponMagazines::RoundCount"))
    {
        PrepSDKCall_SetReturnInfo(SDKType_PlainOldData, SDKPass_Plain);
        g_roundCount = EndPrepSDKCall();
    }
    StartPrepSDKCall(SDKCall_Raw);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSWeaponMagazines::AddMags"))
    {
        PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
        g_addMags = EndPrepSDKCall();
    }
    StartPrepSDKCall(SDKCall_Player);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSPlayer::Resupply"))
    {
        g_resupply = EndPrepSDKCall();
    }
    StartPrepSDKCall(SDKCall_Player);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSPlayer::GiveAmmo"))
    {
        PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
        PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
        PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);
        PrepSDKCall_SetReturnInfo(SDKType_PlainOldData, SDKPass_Plain);
        g_giveAmmo = EndPrepSDKCall();
    }
    StartPrepSDKCall(SDKCall_Entity);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Virtual, "CBaseCombatWeapon::GetMaxClip1"))
    {
        PrepSDKCall_SetReturnInfo(SDKType_PlainOldData, SDKPass_Plain);
        g_getMaxClip = EndPrepSDKCall();
    }
    AmmoPrepare(conf);
    StockFirePrepare(conf);
    delete conf;
}

// Makes `weapon` the puppet's active weapon. Returns `weapon` when the game switched to it, -1 when
// it refused or the plugin has no Weapon_Switch call.
int MeasureSwitch(int client, int weapon)
{
    if (g_weaponSwitch == null || weapon <= 0 || !IsValidEntity(weapon))
    {
        return -1;
    }
    return SDKCall(g_weaponSwitch, client, weapon, 0) ? weapon : -1;
}

bool Measuring()
{
    return g_measure.BoolValue;
}

// Forgets the running measurement. A round that ends mid-run restarts the plugin here; the next round
// resumes at the first try of the step that was cut short, so the steps that ended are not run again.
// An aim-distance try resumes at the try itself: its step (one try per wall and mode) outlasts a
// round, and each of its tries logs its own shots, so the tries that ended need no second run.
void MeasureReset()
{
    g_measureResume = 0;
    if (g_measureClient != 0 && g_measureState != MEASURE_DONE && g_measureTry < g_measureTries)
    {
        int first = g_measureTry;
        while (!g_tryRange[g_measureTry] && first > 0 && MeasureSameStep(first - 1, g_measureTry))
        {
            first--;
        }
        g_measureResume = first;
    }
    g_measureClient = 0;
    g_measureState = MEASURE_DONE;
    g_measureTries = 0;
    g_measureTry = 0;
    g_measureWeapon = INVALID_ENT_REFERENCE;
    g_measureWaitLog = -1000.0;
    g_measureKit = -1000.0;
    SuppressionForgetRound();
    CombatCleanup();
}

void MeasureForget(int client)
{
    if (client == g_measureClient)
    {
        MeasureReset();
    }
}

// The origin of the info_target named `name`; false when the map has none.
bool MeasureStation(const char[] name, float origin[3])
{
    int entity = -1;
    char found[64];
    while ((entity = FindEntityByClassname(entity, "info_target")) != -1)
    {
        GetEntPropString(entity, Prop_Data, "m_iName", found, sizeof(found));
        if (StrEqual(found, name))
        {
            GetEntPropVector(entity, Prop_Data, "m_vecAbsOrigin", origin);
            return true;
        }
    }
    return false;
}

// The step of a try of `kind` with `input` (the reload kind of a reload try).
int MeasureStepOf(int kind, int input)
{
    if (kind == MEASURE_JUMP)
    {
        return MEASURE_STEP_JUMP;
    }
    if (kind == MEASURE_MANTLE)
    {
        return MEASURE_STEP_MANTLE;
    }
    if (kind == MEASURE_RELOAD)
    {
        return MEASURE_STEP_RELOAD + input;
    }
    if (kind == MEASURE_SLIDE)
    {
        return MEASURE_STEP_SLIDE;
    }
    if (kind == MEASURE_RACK)
    {
        return MEASURE_STEP_RACK;
    }
    if (kind == MEASURE_RACK_KIT)
    {
        return MEASURE_STEP_RACK_KIT;
    }
    if (kind == MEASURE_GRENADE)
    {
        return MEASURE_STEP_GRENADE;
    }
    if (kind == MEASURE_GRENADE_CANCEL)
    {
        return MEASURE_STEP_GRENADE_CANCEL;
    }
    if (kind == MEASURE_GRENADE_DEATH)
    {
        return MEASURE_STEP_GRENADE_DEATH;
    }
    if (kind == MEASURE_DOOR)
    {
        return MEASURE_STEP_DOOR;
    }
    if (kind == MEASURE_DOOR_SHOT)
    {
        return MEASURE_STEP_DOOR_SHOT;
    }
    if (kind == MEASURE_BREAK)
    {
        return MEASURE_STEP_BREAKABLE;
    }
    if (kind == MEASURE_PICKUP)
    {
        return MEASURE_STEP_PICKUP;
    }
    if (kind == MEASURE_PICKUP_LOAD)
    {
        return input == AMMO_PICKUP_INPUT ? MEASURE_STEP_AMMO_PICKUP : MEASURE_STEP_PICKUP_LOAD;
    }
    if (kind == MEASURE_DROP_LIFE)
    {
        return MEASURE_STEP_DROP_LIFE;
    }
    if (kind == MEASURE_DROP_LIMIT)
    {
        return MEASURE_STEP_DROP_LIMIT;
    }
    if (kind == MEASURE_DAMAGE)
    {
        return MEASURE_STEP_DAMAGE;
    }
    if (kind == MEASURE_LADDER)
    {
        return MEASURE_STEP_LADDER;
    }
    if (kind == MEASURE_LADDER_EXIT)
    {
        return MEASURE_STEP_LADDER_EXIT;
    }
    if (kind == MEASURE_CROUCH)
    {
        return MEASURE_STEP_CROUCH;
    }
    if (kind == MEASURE_CROUCH_GAP)
    {
        return MEASURE_STEP_CROUCH_GAP;
    }
    if (kind == MEASURE_LEAN)
    {
        return MEASURE_STEP_LEAN;
    }
    if (kind == MEASURE_HITGROUP)
    {
        return MEASURE_STEP_HITGROUP;
    }
    if (kind == MEASURE_MAGAZINE_SEQUENCE)
    {
        return MEASURE_STEP_MAGAZINE_SEQUENCE;
    }
    if (kind == MEASURE_FLASH)
    {
        return MEASURE_STEP_FLASH;
    }
    if (kind == MEASURE_LIGHT)
    {
        return MEASURE_STEP_LIGHT;
    }
    if (kind == MEASURE_CACHE)
    {
        return MEASURE_STEP_CACHE;
    }
    if (kind == MEASURE_SUPPRESSION)
    {
        return MEASURE_STEP_SUPPRESSION;
    }
    if (kind == MEASURE_STANCE)
    {
        return MEASURE_STEP_STANCE;
    }
    if (kind == MEASURE_PICKUP_AIM)
    {
        return MEASURE_STEP_PICKUP_AIM;
    }
    if (kind == MEASURE_RELOAD_PRESS)
    {
        return MEASURE_STEP_RELOAD_FIRE + input;
    }
    if (kind == MEASURE_LAUNCHER)
    {
        return MEASURE_STEP_LAUNCHER_FIRE;
    }
    if (kind == MEASURE_KIT_CHANGE)
    {
        return MEASURE_STEP_KIT_CHANGE;
    }
    if (kind == MEASURE_DROP_SETTLE)
    {
        return MEASURE_STEP_DROP_SETTLE;
    }
    if (kind == MEASURE_BOUNCE)
    {
        return MEASURE_STEP_BOUNCE;
    }
    if (kind == MEASURE_AMMO)
    {
        return MEASURE_STEP_AMMO + input;
    }
    if (CombatKind(kind))
    {
        return MEASURE_STEP_HIT_SLOW + kind - MEASURE_HIT_SLOW;
    }
    if (kind == MEASURE_STOCK_FIRE)
    {
        return MEASURE_STEP_STOCK_FIRE;
    }
    if (kind == MEASURE_MOVEMENT)
    {
        return MEASURE_STEP_MOVEMENT;
    }
    if (kind == MEASURE_BOT_FIRE)
    {
        return MEASURE_STEP_BOT_FIRE;
    }
    return MEASURE_STEP_WALL;
}

// Whether mapgen_puppet_measure_steps names `step`; an empty list names every step.
bool MeasureStepChosen(int step)
{
    char list[256];
    char names[sizeof(MEASURE_STEP_NAMES)][32];
    g_measureSteps.GetString(list, sizeof(list));
    TrimString(list);
    if (list[0] == '\0')
    {
        return true;
    }
    int count = ExplodeString(list, ",", names, sizeof(names), sizeof(names[]));
    for (int i = 0; i < count; i++)
    {
        TrimString(names[i]);
        if (StrEqual(names[i], MEASURE_STEP_NAMES[step]))
        {
            return true;
        }
    }
    return false;
}

// Whether tries `a` and `b` belong to one step: the same step and the same weapon.
bool MeasureSameStep(int a, int b)
{
    return MeasureStepOf(g_tryKind[a], g_tryVariant[a]) == MeasureStepOf(g_tryKind[b], g_tryVariant[b])
        && StrEqual(g_tryWeapon[a], g_tryWeapon[b]);
}

void MeasureClearStep()
{
    g_stepTries = 0;
    g_stepFailed = 0;
    g_stepReason[0] = '\0';
    g_stepSkip = false;
    g_stepAbort = false;
}

// Logs the result of the step of try `t`, which ran its last try, and clears the step's counts.
void MeasureEndStep(int client, int t)
{
    char map[64];
    GetCurrentMap(map, sizeof(map));
    char status[16] = "ok";
    if (g_stepSkip)
    {
        strcopy(status, sizeof(status), "skipped");
    }
    else if (g_stepFailed > 0)
    {
        strcopy(status, sizeof(status), "failed");
    }
    LogToGame("mapgen_puppet measure step map=%s uid=%d name=%s weapon=%s status=%s reason=%s tries=%d failed=%d",
        map, GetClientUserId(client), MEASURE_STEP_NAMES[MeasureStepOf(g_tryKind[t], g_tryVariant[t])],
        g_tryWeapon[t][0] == '\0' ? "none" : g_tryWeapon[t], status, g_stepReason[0] == '\0' ? "none" : g_stepReason,
        g_stepTries, g_stepFailed);
    MeasureClearStep();
}

// Ends the running try and the rest of its step without a failure: the try found that the step does
// not apply to its weapon.
void MeasureSkipStep(int client, const char[] reason)
{
    int t = g_measureTry;
    // A reload try names its reload kind; any other try names its step.
    char kind[32];
    if (g_tryKind[t] == MEASURE_RELOAD)
    {
        strcopy(kind, sizeof(kind), MEASURE_RELOAD_KINDS[g_tryVariant[t]]);
    }
    else
    {
        strcopy(kind, sizeof(kind), MEASURE_STEP_NAMES[MeasureStepOf(g_tryKind[t], g_tryVariant[t])]);
    }
    LogToGame("mapgen_puppet measure_skip uid=%d weapon=%s kind=%s reason=%s",
        GetClientUserId(client), g_tryWeapon[t], kind, reason);
    g_stepSkip = true;
    strcopy(g_stepReason, sizeof(g_stepReason), reason);
    MeasureNext(client);
}

void MeasureAdd(int kind, const float station[3], int height, int input, const char[] weapon)
{
    if (g_measureTries >= MEASURE_MAX_TRIES || !MeasureStepChosen(MeasureStepOf(kind, input)))
    {
        return;
    }
    g_tryKind[g_measureTries] = kind;
    g_tryStation[g_measureTries] = station;
    g_tryHeight[g_measureTries] = height;
    g_tryVariant[g_measureTries] = input;
    g_tryView[g_measureTries] = 0;
    g_tryRange[g_measureTries] = false;
    g_tryBurst[g_measureTries] = false;
    g_tryAimSpeed[g_measureTries] = MEASURE_AIM_STILL;
    g_tryAimSights[g_measureTries] = false;
    g_tryAimLevel[g_measureTries] = -1.0;
    g_tryGround[g_measureTries] = MEASURE_GROUND_FLAT;
    g_trySprint[g_measureTries] = MEASURE_SLIDE_SPRINT;
    g_tryPause[g_measureTries] = -1.0;
    g_trySource[g_measureTries] = MEASURE_SOURCE_GIVE;
    strcopy(g_tryWeapon[g_measureTries], sizeof(g_tryWeapon[]), weapon);
    g_measureTries++;
}

void MeasureAddSlide(const float station[3], int ground, int input, float sprint, float pause, const char[] weapon)
{
    int before = g_measureTries;
    MeasureAdd(MEASURE_SLIDE, station, 0, input, weapon);
    if (g_measureTries > before)
    {
        g_tryGround[before] = ground;
        g_trySprint[before] = sprint;
        g_tryPause[before] = pause;
    }
}

void MeasureAddRack(int kind, const float station[3], int input, int source, const char[] weapon)
{
    int before = g_measureTries;
    MeasureAdd(kind, station, 0, input, weapon);
    if (g_measureTries > before)
    {
        g_trySource[before] = source;
    }
}

// The slide tries of one weapon, at the stations the map has. The tries that look for the shortest
// sprint and the shortest pause between slides run only with the first weapon of the run.
void MeasureAddSlides(const char[] weapon, bool first)
{
    float flat[3], up[3], down[3];
    if (MeasureStation("measure_slide", flat))
    {
        MeasureAddSlide(flat, MEASURE_GROUND_FLAT, MEASURE_SLIDE_HOLD, MEASURE_SLIDE_SPRINT, -1.0, weapon);
        MeasureAddSlide(flat, MEASURE_GROUND_FLAT, MEASURE_SLIDE_HOLD, MEASURE_SLIDE_SPRINT, -1.0, weapon);
        MeasureAddSlide(flat, MEASURE_GROUND_FLAT, MEASURE_SLIDE_TAP, MEASURE_SLIDE_SPRINT, -1.0, weapon);
        MeasureAddSlide(flat, MEASURE_GROUND_FLAT, MEASURE_SLIDE_FIRE, MEASURE_SLIDE_SPRINT, -1.0, weapon);
        for (int i = 0; first && i < sizeof(MEASURE_SLIDE_SHORT_SPRINTS); i++)
        {
            MeasureAddSlide(flat, MEASURE_GROUND_FLAT, MEASURE_SLIDE_HOLD, MEASURE_SLIDE_SHORT_SPRINTS[i], -1.0, weapon);
        }
        for (int i = 0; first && i < sizeof(MEASURE_SLIDE_PAUSES); i++)
        {
            MeasureAddSlide(flat, MEASURE_GROUND_FLAT, MEASURE_SLIDE_GAP, MEASURE_SLIDE_SPRINT, MEASURE_SLIDE_PAUSES[i], weapon);
        }
    }
    if (MeasureStation("measure_slide_up", up))
    {
        MeasureAddSlide(up, MEASURE_GROUND_UP, MEASURE_SLIDE_HOLD, MEASURE_SLIDE_SPRINT, -1.0, weapon);
    }
    if (MeasureStation("measure_slide_down", down))
    {
        MeasureAddSlide(down, MEASURE_GROUND_DOWN, MEASURE_SLIDE_HOLD, MEASURE_SLIDE_SPRINT, -1.0, weapon);
    }
}

// Builds the list of tries from the stations of the map and the weapon ConVar.
void MeasureBegin(int client)
{
    g_measureClient = client;
    g_measureTries = 0;
    g_measureTry = 0;
    float station[3];
    // The run's first weapon, which the door shot tries fire.
    char firstWeapon[64];
    // The aim-distance test holds views as the wall test does, so it skips the other steps too.
    bool range = g_measureAimRange.BoolValue || g_measureBurst.BoolValue;
    bool wall = g_measureWall.BoolValue || range;
    if (range)
    {
        MeasureLoadAimRange();
    }
    if (wall)
    {
        BulletHookAimWall();
        char text[256];
        char views[MEASURE_WALL_MAX_VIEWS][32];
        char parts[2][16];
        g_measureWallAngles.GetString(text, sizeof(text));
        int count = ExplodeString(text, ",", views, sizeof(views), sizeof(views[]));
        g_wallViews = 0;
        for (int v = 0; v < count && v < MEASURE_WALL_MAX_VIEWS; v++)
        {
            TrimString(views[v]);
            if (views[v][0] == '\0')
            {
                continue;
            }
            parts[1][0] = '\0';
            ExplodeString(views[v], " ", parts, sizeof(parts), sizeof(parts[]));
            g_wallAngles[g_wallViews][0] = StringToFloat(parts[0]);
            g_wallAngles[g_wallViews][1] = StringToFloat(parts[1]);
            g_wallAngles[g_wallViews][2] = 0.0;
            g_wallViews++;
        }
        g_wallRounds = g_measureWallRounds.IntValue;
        char stances[3][16];
        g_measureWallStances.GetString(text, sizeof(text));
        int named = ExplodeString(text, ",", stances, sizeof(stances), sizeof(stances[]));
        for (int stance = 0; stance < sizeof(STANCE_NAMES); stance++)
        {
            g_wallStances[stance] = false;
        }
        for (int i = 0; i < named; i++)
        {
            TrimString(stances[i]);
            int stance = IndexOf(stances[i], STANCE_NAMES, sizeof(STANCE_NAMES));
            if (stance >= 0)
            {
                g_wallStances[stance] = true;
            }
        }
    }
    // The resupply tries stand in the Security spawn zone, where inventory_resupply works; without
    // one they stand at measure_reload and fail with no_resupply_zone.
    float zone[3];
    g_zoneFound = MeasureResupplyZone(zone);
    MeasureNoResupplyDelay();
    MeasureSupplySettings();
    if (!wall && MeasureStation("measure_reload", station))
    {
        if (!g_zoneFound)
        {
            zone = station;
        }
        // First, before the jump: the kit tries buy their own kit, so no other try depends on them.
        MeasureAddRack(MEASURE_RACK_KIT, zone, 0, MEASURE_SOURCE_SPAWN, "");
        MeasureAddRack(MEASURE_RACK_KIT, zone, 0, MEASURE_SOURCE_RESUPPLY, "");
    }
    if (!wall && MeasureStation("measure_jump", station))
    {
        for (int i = 0; i < MEASURE_JUMP_TRIES; i++)
        {
            MeasureAdd(MEASURE_JUMP, station, 0, 0, "");
        }
    }
    int entity = -1;
    char name[64];
    while ((entity = FindEntityByClassname(entity, "info_target")) != -1)
    {
        GetEntPropString(entity, Prop_Data, "m_iName", name, sizeof(name));
        if (wall || StrContains(name, "measure_mantle_") != 0)
        {
            continue;
        }
        int height = StringToInt(name[15]);
        if (height <= 0)
        {
            continue;
        }
        GetEntPropVector(entity, Prop_Data, "m_vecAbsOrigin", station);
        MeasureAdd(MEASURE_MANTLE, station, height, MEASURE_VARIANT_HOLD, "");
        MeasureAdd(MEASURE_MANTLE, station, height, MEASURE_VARIANT_DOUBLE, "");
        MeasureAdd(MEASURE_MANTLE, station, height, MEASURE_VARIANT_CROUCH, "");
    }
    if (MeasureStation("measure_reload", station))
    {
        char list[512];
        char weapons[MEASURE_MAX_WEAPONS][64];
        g_measureWeapons.GetString(list, sizeof(list));
        int count = ExplodeString(list, ",", weapons, MEASURE_MAX_WEAPONS, sizeof(weapons[]));
        bool slideFirst = true;
        for (int w = 0; w < count; w++)
        {
            TrimString(weapons[w]);
            if (weapons[w][0] == '\0')
            {
                continue;
            }
            if (firstWeapon[0] == '\0')
            {
                strcopy(firstWeapon, sizeof(firstWeapon), weapons[w]);
            }
            if (range)
            {
                // One try per wall, all with the first weapon; a burst run does each weapon.
                if (w == 0 || g_measureBurst.BoolValue)
                {
                    MeasureAddAimRange(weapons[w]);
                }
                continue;
            }
            if (wall)
            {
                // One try per view and chosen stance, in the ConVar's order of views and STANCE_NAMES order.
                for (int v = 0; v < g_wallViews; v++)
                {
                    for (int stance = 0; stance < sizeof(STANCE_NAMES); stance++)
                    {
                        if (!g_wallStances[stance])
                        {
                            continue;
                        }
                        MeasureAdd(MEASURE_WALL, station, 0, stance, weapons[w]);
                        if (g_measureTries > 0)
                        {
                            g_tryView[g_measureTries - 1] = v;
                        }
                    }
                }
                continue;
            }
            // One step per reload kind: its tries run one after another, tactical, empty, then interrupt.
            for (int reload = MEASURE_RELOAD_TACTICAL; reload <= MEASURE_RELOAD_INTERRUPT; reload++)
            {
                for (int i = 0; i < MEASURE_RELOAD_TRIES; i++)
                {
                    MeasureAdd(MEASURE_RELOAD, station, 0, reload, weapons[w]);
                }
            }
            MeasureAddSlides(weapons[w], slideFirst);
            slideFirst = false;
            StanceAddTries(weapons[w]);
            ReloadPressAddTries(weapons[w]);
            for (int source = MEASURE_SOURCE_GIVE; source <= MEASURE_SOURCE_RESUPPLY; source++)
            {
                for (int input = MEASURE_RACK_WAIT; input <= MEASURE_RACK_REDRAW; input++)
                {
                    if (source == MEASURE_SOURCE_RESUPPLY)
                    {
                        MeasureAddRack(MEASURE_RACK, zone, input, source, weapons[w]);
                    }
                    else
                    {
                        MeasureAddRack(MEASURE_RACK, station, input, source, weapons[w]);
                    }
                }
            }
        }
    }
    if (!wall)
    {
        GrenadeAddTries();
        DoorAddTries(firstWeapon);
        BreakAddTries(firstWeapon);
        PickupAddTries();
        FlashAddTries();
        LightAddTries();
        StockFireAddTries();
        CacheAddTries();
        SuppressionAddTries();
        CombatAddTries();
        ReloadPressAddThrows();
        DropAddTries();
        BounceAddTries();
        MoveAddTries();
        DamageAddTries();
        LadderAddTries();
        LeanAddTries();
        HitGroupAddTries();
        LauncherAddTries();
        KitChangeAddTries(zone);
        AmmoAddTries(zone);
        BotFireAddTries();
        if (MeasureStation("measure_reload", station))
        {
            MagazineAddTries(station, firstWeapon);
        }
    }
    MeasureClearStep();
    if (g_measureResume < g_measureTries)
    {
        g_measureTry = g_measureResume;
    }
    g_measureResume = 0;
    g_tryBegan = GetGameTime();
    char held[64];
    MeasureActiveWeapon(client, held, sizeof(held));
    strcopy(g_measureFirst, sizeof(g_measureFirst), held);
    int flags = GetEntityFlags(client);
    SetupLog("mapgen_puppet measure_start uid=%d tries=%d alive=%d weapon=%s flags=%d frozen=%d on_ground=%d movetype=%d game_state=%d",
        GetClientUserId(client), g_measureTries, IsPlayerAlive(client), held, flags, (flags & FL_FROZEN) != 0,
        (flags & FL_ONGROUND) != 0, view_as<int>(GetEntityMoveType(client)), GameRules_GetProp("m_iGameState"));
    MeasureLogCalls(client);
    g_measureState = g_measureTries > 0 ? MEASURE_TELEPORT : MEASURE_DONE;
    if (g_measureTries == 0)
    {
        // No station, or a step list that names no step: end the run now instead of leaving it waiting.
        char steps[256];
        g_measureSteps.GetString(steps, sizeof(steps));
        LogToGame("mapgen_puppet measure_failed uid=%d reason=no_stations steps=%s", GetClientUserId(client),
            steps[0] == '\0' ? "all" : steps);
        LogToGame("mapgen_puppet measure_done uid=%d tries=0", GetClientUserId(client));
    }
}

void MeasureDropWeapon(int client)
{
    int weapon = EntRefToEntIndex(g_measureWeapon);
    g_measureWeapon = INVALID_ENT_REFERENCE;
    if (weapon != INVALID_ENT_REFERENCE && weapon > 0)
    {
        RemovePlayerItem(client, weapon);
        AcceptEntityInput(weapon, "Kill");
    }
}

// The puppet's weapon of class `name`, -1 when it owns none.
int MeasureOwnedWeapon(int client, const char[] name)
{
    int slots = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
    char found[64];
    for (int i = 0; i < slots; i++)
    {
        int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", i);
        if (weapon <= 0 || !IsValidEntity(weapon))
        {
            continue;
        }
        GetEntityClassname(weapon, found, sizeof(found));
        if (StrEqual(found, name))
        {
            return weapon;
        }
    }
    return -1;
}

// Logs one step of giving or equipping a weapon: what it returned and the active weapon after it.
void MeasureLogStep(int client, const char[] weapon, const char[] step, int result)
{
    char held[64];
    MeasureActiveWeapon(client, held, sizeof(held));
    int owner = -1;
    if (result > 0 && IsValidEntity(result))
    {
        owner = GetEntPropEnt(result, Prop_Send, "m_hOwnerEntity");
    }
    LogToGame("mapgen_puppet measure_equip_step uid=%d weapon=%s step=%s result=%d owner=%d active=%s",
        GetClientUserId(client), weapon, step, result, owner, held);
}

// Gives the puppet back the weapon it began with when it owns none of that class, and makes it
// active. The same steps as for a measured weapon, each logged.
void MeasureRestoreWeapon(int client)
{
    if (g_measureFirst[0] == '\0' || StrEqual(g_measureFirst, "none"))
    {
        return;
    }
    int weapon = MeasureOwnedWeapon(client, g_measureFirst);
    if (weapon == -1)
    {
        weapon = GivePlayerItem(client, g_measureFirst);
        MeasureLogStep(client, g_measureFirst, "restore_give", weapon);
        if (weapon != -1 && GetEntPropEnt(weapon, Prop_Send, "m_hOwnerEntity") != client)
        {
            EquipPlayerWeapon(client, weapon);
            MeasureLogStep(client, g_measureFirst, "restore_equip", weapon);
        }
    }
    MeasureLogStep(client, g_measureFirst, "restore_switch", MeasureSwitch(client, weapon));
    char held[64];
    MeasureActiveWeapon(client, held, sizeof(held));
    LogToGame("mapgen_puppet measure_restore uid=%d weapon=%s result=%d active=%s", GetClientUserId(client), g_measureFirst, weapon, held);
}

// Ends the running try. The last try of a step logs the step's line; a skipped step drops its
// remaining tries. The next step starts from the same reset as every try: a weapon try strips the
// puppet and gives a new weapon, and a reload fills the reserve and the magazines at its press.
void MeasureNext(int client)
{
    int t = g_measureTry;
    bool gave = g_tryKind[t] == MEASURE_RELOAD || g_tryKind[t] == MEASURE_WALL || g_tryKind[t] == MEASURE_SLIDE
        || g_tryKind[t] == MEASURE_RACK || GrenadeKind(g_tryKind[t]) || g_tryKind[t] == MEASURE_DOOR_SHOT
        || BreakGivesWeapon(t) || PickupKind(g_tryKind[t]) || DamageKind(g_tryKind[t])
        || g_tryKind[t] == MEASURE_MAGAZINE_SEQUENCE || CacheGivesWeapon(t) || SuppressionKind(g_tryKind[t])
        || StanceKind(g_tryKind[t]) || ReloadPressKind(g_tryKind[t]) || LauncherKind(g_tryKind[t]) || DropKind(g_tryKind[t]) || g_tryKind[t] == MEASURE_KIT_CHANGE
        || AmmoKind(g_tryKind[t]) || CombatGivesWeapon(g_tryKind[t]) || MoveKind(g_tryKind[t]);
    if (g_tryKind[t] == MEASURE_KIT_CHANGE)
    {
        KitChangeEnd();
    }
    MeasureDropWeapon(client);
    if (gave)
    {
        MeasureRestoreWeapon(client);
    }
    g_stepTries++;
    int next = t + 1;
    while (g_stepSkip && next < g_measureTries && MeasureSameStep(t, next))
    {
        next++;
    }
    while (g_stepAbort && next < g_measureTries && MeasureSameStep(t, next))
    {
        next++;
    }
    while (next < g_measureTries && LadderGapSkipped(next))
    {
        next++;
    }
    if (next >= g_measureTries || !MeasureSameStep(t, next))
    {
        MeasureEndStep(client, t);
    }
    // Friendly fire stays on through a run of damage or launcher tries and goes back after it.
    if ((DamageKind(g_tryKind[t]) || LauncherKind(g_tryKind[t])) && (next >= g_measureTries || g_tryKind[next] != g_tryKind[t]))
    {
        DamageRestore();
    }
    g_measureTry = next;
    if (g_measureTry >= g_measureTries)
    {
        g_measureState = MEASURE_DONE;
        LogToGame("mapgen_puppet measure_done uid=%d tries=%d", GetClientUserId(client), g_measureTries);
        return;
    }
    g_measureState = MEASURE_TELEPORT;
    g_tryBegan = GetGameTime();
}

void MeasureFail(int client, const char[] reason)
{
    // A cache try that fails leaves no cache and puts ins_cache_health back.
    if (CacheKind(g_tryKind[g_measureTry]))
    {
        CacheRemove();
    }
    // A launcher try that fails removes its wall and puts the puppets' health back.
    if (LauncherKind(g_tryKind[g_measureTry]))
    {
        LauncherCleanup(client);
    }
    // A suppression try that fails puts its target's team back.
    if (SuppressionKind(g_tryKind[g_measureTry]))
    {
        SuppressionRestore();
    }
    // A combat try that fails puts its victim, its hooks and bot_damage back.
    if (CombatKind(g_tryKind[g_measureTry]))
    {
        CombatCleanup();
    }
    // A hit try that fails puts the runner's health and the friendly fire back.
    if (MoveKind(g_tryKind[g_measureTry]))
    {
        MoveCleanup();
    }
    // A drop_settle try that fails removes the item it dropped or threw.
    if (DropKind(g_tryKind[g_measureTry]))
    {
        DropRemoveItem();
    }
    if (g_tryKind[g_measureTry] == MEASURE_RELOAD)
    {
        MeasureLogAmmo(client);
    }
    char held[64];
    MeasureActiveWeapon(client, held, sizeof(held));
    // A rack or kit try names its source (and a rack try its input), so the reader can tell which try failed.
    char extra[64];
    int kind = g_tryKind[g_measureTry];
    if (kind == MEASURE_RACK)
    {
        Format(extra, sizeof(extra), " source=%s variant=%s", MEASURE_RACK_SOURCES[g_trySource[g_measureTry]], MEASURE_RACK_VARIANTS[g_tryVariant[g_measureTry]]);
    }
    else if (kind == MEASURE_RACK_KIT)
    {
        Format(extra, sizeof(extra), " source=%s", MEASURE_RACK_SOURCES[g_trySource[g_measureTry]]);
    }
    else if (StrEqual(reason, "stance"))
    {
        // The stance the try wanted and what the game had, so a run shows why the stance was not taken.
        int want = g_tryKind[g_measureTry] == MEASURE_WALL ? g_tryVariant[g_measureTry] : LadderStance(g_measureTry);
        Format(extra, sizeof(extra), " want=%d current=%d desired=%d", want,
            GetEntProp(client, Prop_Send, "m_iCurrentStance"), MeasureDesiredStance(client));
    }
    LogToGame("mapgen_puppet measure_failed uid=%d kind=%d weapon=%s active=%s reason=%s%s", GetClientUserId(client), kind, g_tryWeapon[g_measureTry], held, reason, extra);
    g_stepFailed++;
    if (g_stepReason[0] == '\0')
    {
        strcopy(g_stepReason, sizeof(g_stepReason), reason);
    }
    MeasureNext(client);
}

// The magazine of `weapon`, -1 when it has none.
int MeasureClip(int weapon)
{
    if (weapon <= 0 || !IsValidEntity(weapon) || !HasEntProp(weapon, Prop_Send, "m_iClip1"))
    {
        return -1;
    }
    return GetEntProp(weapon, Prop_Send, "m_iClip1");
}

// The index into the player's m_iAmmo of `weapon`'s ammo type, -1 when it has none. The type is one
// byte, so it is masked back to unsigned before it is used as an index (tug2's LoadoutSaverSlots.sp).
int MeasureAmmoType(int client, int weapon)
{
    if (weapon <= 0 || !IsValidEntity(weapon) || !HasEntProp(weapon, Prop_Send, "m_iPrimaryAmmoType"))
    {
        return -1;
    }
    int type = GetEntProp(weapon, Prop_Send, "m_iPrimaryAmmoType") & 0xFF;
    if (type >= GetEntPropArraySize(client, Prop_Send, "m_iAmmo"))
    {
        return -1;
    }
    return type;
}

// The player's reserve of `weapon`'s ammo type, -1 when the weapon has no ammo type.
int MeasureReserve(int client, int weapon)
{
    int type = MeasureAmmoType(client, weapon);
    if (type < 0)
    {
        return -1;
    }
    return GetEntProp(client, Prop_Send, "m_iAmmo", _, type);
}

// Gives the player MEASURE_RESERVE_ROUNDS of `weapon`'s ammo type, so a reload has rounds to load.
void MeasureFillReserve(int client, int weapon)
{
    int type = MeasureAmmoType(client, weapon);
    if (type >= 0)
    {
        SetEntProp(client, Prop_Send, "m_iAmmo", MEASURE_RESERVE_ROUNDS, _, type);
    }
}

// Notes the game time of the measuring puppet's first weapon_fire event after an interrupt try
// pressed fire: the shot of the interrupt, whether or not the clip shows it yet.
void MeasureWeaponFire(int client)
{
    if (client != 0 && client == g_measureClient && g_measureState != MEASURE_DONE
        && g_measureFireAt >= 0.0 && g_measureFiredAt < 0.0)
    {
        g_measureFiredAt = GetGameTime();
    }
}

// Logs the ammo of the running reload try: the values read at the press and the ones read now.
void MeasureLogAmmo(int client)
{
    int weapon = EntRefToEntIndex(g_measureWeapon);
    if (weapon == INVALID_ENT_REFERENCE)
    {
        weapon = -1;
    }
    LogToGame("mapgen_puppet measure_ammo uid=%d weapon=%s clip_before=%d clip_after=%d reserve_before=%d reserve_after=%d in_reload=%d",
        GetClientUserId(client), g_tryWeapon[g_measureTry], g_measureClipBefore, MeasureClip(weapon),
        g_measureReserveBefore, weapon == -1 ? -1 : MeasureReserve(client, weapon), g_measureReloading);
}

// Logs the clip, the reserve and m_bInReload of the reloading weapon, `seconds` after the press.
void MeasureLogClip(int client, int weapon, float seconds)
{
    LogToGame("mapgen_puppet measure_clip uid=%d weapon=%s seconds=%.3f clip=%d reserve=%d in_reload=%d",
        GetClientUserId(client), g_tryWeapon[g_measureTry], seconds, MeasureClip(weapon),
        MeasureReserve(client, weapon), InReload(weapon));
}

// The magazine size in `weapon`'s script data (CBaseCombatWeapon::GetMaxClip1), -1 without the call.
// The weapon's data, not m_iClip1, gives the size: the clip read after a shot or in the tick of one is
// a round short.
int MeasureMaxClip(int weapon)
{
    if (g_getMaxClip == null || weapon <= 0 || !IsValidEntity(weapon))
    {
        return -1;
    }
    return SDKCall(g_getMaxClip, weapon);
}

// Whether `address` can be an address to read: SourcePawn ints are signed, so a high address arrives
// negative, and only the null page is rejected (tug2's gg2_theater_items.sp).
bool MeasureIsPointer(int address)
{
    return address < 0 || address >= 0x10000;
}

// The player's CINSWeaponMagazines object of `weapon`'s ammo type, Address_Null without one. It is
// read from the player's magazine map (MEASURE_MAGAZINE_MAP), never through
// CINSPlayer::GetMagazines: that call creates the entry it is asked for, so a probe calling it
// changes the inventory it measures. A read past the map's last used slot crashed tug2's test
// server, so the map is followed only when its words have the map's shape: the element pointer
// equals the tree's own copy of it, the allocation count is in range and the last allocated slot is
// inside it. Then only slots 0 to the last allocated one are read, a free slot is skipped, and the
// value is taken only when it is a pointer to an object whose first word is the same ammo type, as
// in every object an operator run dumped.
Address MeasureMagazines(int client, int weapon)
{
    int type = MeasureAmmoType(client, weapon);
    Address player = GetEntityAddress(client);
    if (type < 0 || !MeasureIsPointer(view_as<int>(player)))
    {
        return Address_Null;
    }
    Address map = player + view_as<Address>(MEASURE_MAGAZINE_MAP);
    int elements = LoadFromAddress(map + view_as<Address>(MEASURE_MAP_ELEMENTS), NumberType_Int32);
    int allocated = LoadFromAddress(map + view_as<Address>(MEASURE_MAP_ALLOCATED), NumberType_Int32);
    int last = LoadFromAddress(map + view_as<Address>(MEASURE_MAP_LAST), NumberType_Int16) & 0xFFFF;
    int mirror = LoadFromAddress(map + view_as<Address>(MEASURE_MAP_MIRROR), NumberType_Int32);
    if (!MeasureIsPointer(elements) || elements != mirror || allocated <= 0 || allocated > MEASURE_MAGAZINE_NODES
        || last >= allocated)
    {
        return Address_Null;
    }
    for (int slot = 0; slot <= last; slot++)
    {
        Address node = view_as<Address>(elements) + view_as<Address>(slot * MEASURE_NODE_SIZE);
        int left = LoadFromAddress(node, NumberType_Int16) & 0xFFFF;
        if (left == slot || LoadFromAddress(node + view_as<Address>(MEASURE_NODE_KEY), NumberType_Int32) != type)
        {
            continue;
        }
        int value = LoadFromAddress(node + view_as<Address>(MEASURE_NODE_VALUE), NumberType_Int32);
        if (MeasureIsPointer(value) && LoadFromAddress(view_as<Address>(value), NumberType_Int32) == type)
        {
            return view_as<Address>(value);
        }
        return Address_Null;
    }
    return Address_Null;
}

// Fills the player's magazine inventory of `weapon`'s ammo type. A magazine reload swaps the
// magazine in the gun for one from that inventory, not from m_iAmmo: a weapon given after the kit was
// removed has none there, so without the fill a tactical reload loads an empty magazine and an empty
// reload loads the part-used one an earlier reload put back. The fill never adds an entry to the
// player's magazine map: without one (the game adds it on its own first use of that ammo type),
// AddMags and the write have no object and the line says "none". The fill is AddMags with
// MEASURE_ADD_MAGAZINES magazines; without that call, the game's own CINSPlayer::Resupply; without
// either, MeasureWriteMagazines; with `staggered`, the write gives each magazine
// MEASURE_TACTICAL_SHORT fewer rounds than full. Logs the call made ("add_mags", "resupply", "write" or "none") and
// the inventory's RoundCount before and after.
void MeasureAddMagazines(int client, int weapon, bool staggered)
{
    Address magazines = MeasureMagazines(client, weapon);
    int before = -1;
    int after = -1;
    char call[16] = "none";
    if (magazines != Address_Null && g_roundCount != null)
    {
        before = SDKCall(g_roundCount, magazines);
    }
    if (magazines != Address_Null && g_addMags != null)
    {
        SDKCall(g_addMags, magazines, MEASURE_ADD_MAGAZINES);
        strcopy(call, sizeof(call), "add_mags");
    }
    else if (g_resupply != null)
    {
        SDKCall(g_resupply, client);
        strcopy(call, sizeof(call), "resupply");
    }
    else if (magazines != Address_Null && MeasureWriteMagazines(magazines, MEASURE_ADD_MAGAZINES, g_measureMagazine, staggered))
    {
        strcopy(call, sizeof(call), "write");
    }
    // Resupply may give the player a new inventory object: read the count from the one there now.
    magazines = MeasureMagazines(client, weapon);
    if (magazines != Address_Null && g_roundCount != null)
    {
        after = SDKCall(g_roundCount, magazines);
    }
    LogToGame("mapgen_puppet measure_add_mags uid=%d weapon=%s count=%d call=%s rounds_before=%d rounds_after=%d",
        GetClientUserId(client), g_tryWeapon[g_measureTry], MEASURE_ADD_MAGAZINES, call, before, after);
}

// Replaces the magazines in the inventory `magazines` with `count` full magazines of `size` rounds
// (with `staggered`, each MEASURE_TACTICAL_SHORT rounds short of full when `size` allows), by a write into the object, and returns whether it kept the write. Neither AddMags nor Resupply
// resolves in the game's server_srv.so. The measure_magazines probe of an operator run shows, from
// word 2 of the object, the layout of a CUtlVector of round counts, one per magazine: the memory
// pointer (word 2), its allocation count (word 3, 13), its grow size (word 4), the count of magazines
// (word 5, 0 and then 1 once a reload put a 17-round magazine back, when RoundCount read 17) and the
// element pointer (word 6, equal to word 2). The write runs only when the words read have that
// shape and the memory holds `count` entries, and it is kept only when the game's own RoundCount
// then reads the rounds written; otherwise the old entries and count are written back.
bool MeasureWriteMagazines(Address magazines, int count, int size, bool staggered)
{
    if (g_roundCount == null || size <= 0 || count <= 0 || count > MEASURE_ADD_MAGAZINES)
    {
        return false;
    }
    Address memory = view_as<Address>(LoadFromAddress(magazines + view_as<Address>(8), NumberType_Int32));
    int allocated = LoadFromAddress(magazines + view_as<Address>(12), NumberType_Int32);
    int used = LoadFromAddress(magazines + view_as<Address>(20), NumberType_Int32);
    Address elements = view_as<Address>(LoadFromAddress(magazines + view_as<Address>(24), NumberType_Int32));
    if (!MeasureIsPointer(view_as<int>(memory)) || memory != elements || allocated < count || allocated > MEASURE_MAGAZINE_SLOTS
        || used < 0 || used > allocated)
    {
        return false;
    }
    int old[MEASURE_ADD_MAGAZINES];
    int total = 0;
    for (int i = 0; i < count; i++)
    {
        int rounds = size;
        if (staggered && size > MEASURE_TACTICAL_SHORT[i])
        {
            rounds = size - MEASURE_TACTICAL_SHORT[i];
        }
        old[i] = LoadFromAddress(memory + view_as<Address>(4 * i), NumberType_Int32);
        StoreToAddress(memory + view_as<Address>(4 * i), rounds, NumberType_Int32);
        total += rounds;
    }
    StoreToAddress(magazines + view_as<Address>(20), count, NumberType_Int32);
    if (SDKCall(g_roundCount, magazines) == total)
    {
        return true;
    }
    for (int i = 0; i < count; i++)
    {
        StoreToAddress(memory + view_as<Address>(4 * i), old[i], NumberType_Int32);
    }
    StoreToAddress(magazines + view_as<Address>(20), used, NumberType_Int32);
    return false;
}

// Decodes the magazine list of the inventory `magazines` into `out` as round counts separated by
// "_" in list order ("none" for no magazine), and returns whether it could. The list is the
// CUtlVector that MeasureWriteMagazines writes: element pointer at byte 24 (equal to the memory
// pointer at byte 8), count at byte 20, one 32-bit round count per magazine. A pointer pair that
// differs, a count outside 0 to the allocation count, or more than MEASURE_LIST_MAGAZINES magazines
// means the words are not that list, and nothing is read through the pointer.
bool MeasureReadMagazines(Address magazines, char[] out, int size)
{
    if (magazines == Address_Null)
    {
        return false;
    }
    Address memory = view_as<Address>(LoadFromAddress(magazines + view_as<Address>(8), NumberType_Int32));
    int allocated = LoadFromAddress(magazines + view_as<Address>(12), NumberType_Int32);
    int used = LoadFromAddress(magazines + view_as<Address>(20), NumberType_Int32);
    Address elements = view_as<Address>(LoadFromAddress(magazines + view_as<Address>(24), NumberType_Int32));
    if (memory != elements || used < 0 || used > allocated || allocated > MEASURE_MAGAZINE_SLOTS
        || used > MEASURE_LIST_MAGAZINES || (used > 0 && !MeasureIsPointer(view_as<int>(memory))))
    {
        return false;
    }
    strcopy(out, size, used == 0 ? "none" : "");
    for (int i = 0; i < used; i++)
    {
        int rounds = LoadFromAddress(memory + view_as<Address>(4 * i), NumberType_Int32);
        if (rounds < 0 || rounds > 1000)
        {
            return false;
        }
        Format(out, size, "%s%s%d", out, i == 0 ? "" : "_", rounds);
    }
    return true;
}

// Logs the magazines line of a tactical try that ended: the clip at the press and now, the seconds
// from the press to the first command in a reload (-1 when none was) and to the end, and the decoded
// list read at the press and now. Writes nothing when the list now cannot be read.
void MeasureLogMagazineList(int client, int weapon, int clip, float seconds)
{
    char after[MEASURE_LIST_MAGAZINES * 5 + 1];
    if (!MeasureReadMagazines(MeasureMagazines(client, weapon), after, sizeof(after)))
    {
        return;
    }
    char start[16] = "-1";
    if (g_measureInReloadAt >= 0.0)
    {
        Format(start, sizeof(start), "%.3f", g_measureInReloadAt);
    }
    char map[64];
    GetCurrentMap(map, sizeof(map));
    LogToGame("mapgen_puppet measure magazines map=%s uid=%d weapon=%s clip_before=%d clip_after=%d start=%s end=%.3f before=%s after=%s",
        map, GetClientUserId(client), g_tryWeapon[g_measureTry], g_measureClipBefore, clip, start, seconds,
        g_measureListBefore, after);
}

// Logs which game calls of the measurement the plugin prepared from the gamedata (1) and which it
// could not (0): a fill or a probe that never ran shows here, not only as a missing value.
void MeasureLogCalls(int client)
{
    LogToGame("mapgen_puppet measure_calls uid=%d weapon_switch=%d round_count=%d add_mags=%d resupply=%d max_clip=%d",
        GetClientUserId(client), g_weaponSwitch != null, g_roundCount != null,
        g_addMags != null, g_resupply != null, g_getMaxClip != null);
}

// Logs the magazine inventory of `weapon`'s ammo type, `seconds` after the reload press: the
// object's address (0 when the player's magazine map has none), its RoundCount (-1 without it) and
// the round count of each magazine separated by "_" ("none" without a magazine or an object,
// "unreadable" when the list does not have the shape MeasureReadMagazines checks).
void MeasureLogMagazines(int client, int weapon, float seconds)
{
    int type = MeasureAmmoType(client, weapon);
    Address magazines = MeasureMagazines(client, weapon);
    int rounds = -1;
    char list[MEASURE_LIST_MAGAZINES * 5 + 1];
    strcopy(list, sizeof(list), "none");
    if (magazines != Address_Null)
    {
        if (g_roundCount != null)
        {
            rounds = SDKCall(g_roundCount, magazines);
        }
        if (!MeasureReadMagazines(magazines, list, sizeof(list)))
        {
            strcopy(list, sizeof(list), "unreadable");
        }
    }
    LogToGame("mapgen_puppet measure_magazines uid=%d weapon=%s seconds=%.3f type=%d address=%d rounds=%d magazines=%s",
        GetClientUserId(client), g_tryWeapon[g_measureTry], seconds, type, view_as<int>(magazines), rounds, list);
}

// The classname of the puppet's active weapon, "none" when it holds none.
void MeasureActiveWeapon(int client, char[] name, int size)
{
    int active = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (active <= 0 || !IsValidEntity(active))
    {
        strcopy(name, size, "none");
        return;
    }
    GetEntityClassname(active, name, size);
}

// Removes every weapon the puppet holds, so the slot of a weapon it is given is free. The loop over
// m_hMyWeapons, RemovePlayerItem and the "Kill" input are tug2's gg2_bomber.sp.
void MeasureStripWeapons(int client)
{
    int slots = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
    for (int i = 0; i < slots; i++)
    {
        int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", i);
        if (weapon <= 0 || !IsValidEntity(weapon))
        {
            continue;
        }
        RemovePlayerItem(client, weapon);
        AcceptEntityInput(weapon, "Kill");
    }
}

// Runs after the game ran the measuring puppet's command: the origin and velocity it moved to. The
// highest point of a try is taken here, so the tick of a jump and the ticks after it all count.
void MeasureRunCmdPost(int client)
{
    CombatRunCmdPost(client);
    // Before the check of the client: the player that moves in a hit try is not the measuring puppet.
    MoveRunCmdPost(client);
    if (client != g_measureClient || g_measureState != MEASURE_ACT)
    {
        return;
    }
    float origin[3];
    GetClientAbsOrigin(client, origin);
    if (origin[2] > g_measureTop)
    {
        g_measureTop = origin[2];
    }
    float elapsed = GetGameTime() - g_measureSince;
    if (g_tryKind[g_measureTry] == MEASURE_WALL)
    {
        MeasureWallShot(client);
        return;
    }
    if (g_tryKind[g_measureTry] == MEASURE_SLIDE)
    {
        MeasureSlideAim(client);
        return;
    }
    if (g_tryKind[g_measureTry] != MEASURE_JUMP || elapsed > MEASURE_TICK_LOG_SECONDS)
    {
        return;
    }
    float velocity[3];
    GetEntPropVector(client, Prop_Data, "m_vecVelocity", velocity);
    int flags = GetEntityFlags(client);
    float stamina = -1.0;
    if (HasEntProp(client, Prop_Send, "m_flStamina"))
    {
        stamina = GetEntPropFloat(client, Prop_Send, "m_flStamina");
    }
    LogToGame("mapgen_puppet measure_tick uid=%d try=%d t=%.3f buttons=%d rise=%.2f vz=%.1f on_ground=%d ducking=%d stamina=%.1f",
        GetClientUserId(client), g_measureTry, elapsed, g_measureButtons, origin[2] - g_measureStart[2], velocity[2],
        (flags & FL_ONGROUND) != 0, (flags & FL_DUCKING) != 0, stamina);
}

// True when `client` may start the measurements; otherwise `reason` names the first thing missing.
bool MeasureReady(int client, char[] reason, int size)
{
    int flags = GetEntityFlags(client);
    if (!PuppetSpawned(client))
    {
        strcopy(reason, size, "not_spawned");
    }
    else if (GameRules_GetProp("m_iGameState") != MEASURE_GAME_STATE_RUNNING)
    {
        strcopy(reason, size, "round_not_running");
    }
    else if ((flags & FL_FROZEN) != 0 || GetEntityMoveType(client) == MOVETYPE_NONE)
    {
        strcopy(reason, size, "frozen");
    }
    else if (GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") <= 0)
    {
        strcopy(reason, size, "no_weapon");
    }
    else
    {
        return true;
    }
    return false;
}

// One command of a puppet that is not ready to measure: logs why, and runs the spawn or kit step
// again when that is what it lacks.
void MeasureWait(int client, const char[] reason)
{
    float now = GetGameTime();
    char action[16];
    strcopy(action, sizeof(action), "none");
    if (now - g_measureKit >= MEASURE_KIT_SECONDS)
    {
        if (StrEqual(reason, "not_spawned"))
        {
            g_measureKit = now;
            SpawnPuppet(client, PuppetAge(client));
            strcopy(action, sizeof(action), "spawn");
        }
        else if (StrEqual(reason, "no_weapon"))
        {
            g_measureKit = now;
            FakeClientCommand(client, "inventory_confirm");
            strcopy(action, sizeof(action), ForceRespawnPuppet(client) ? "kit" : "no_gamedata");
        }
    }
    if (now - g_measureWaitLog < MEASURE_WAIT_LOG_SECONDS)
    {
        return;
    }
    g_measureWaitLog = now;
    char held[64];
    MeasureActiveWeapon(client, held, sizeof(held));
    int flags = GetEntityFlags(client);
    LogToGame("mapgen_puppet measure_wait uid=%d reason=%s action=%s alive=%d weapon=%s flags=%d frozen=%d movetype=%d game_state=%d",
        GetClientUserId(client), reason, action, IsPlayerAlive(client), held, flags, (flags & FL_FROZEN) != 0,
        view_as<int>(GetEntityMoveType(client)), GameRules_GetProp("m_iGameState"));
}

// Fills the user command of the measuring puppet. Other puppets get an empty command. Only
// MeasurePuppet begins the measurement; another ready puppet waits for it.
Action MeasureRunCmd(int client, int &buttons, float vel[3], float angles[3])
{
    if (FireControlOn())
    {
        return FireControlRunCmd(client, buttons, vel);
    }
    if (g_measureClient == 0)
    {
        char reason[32];
        if (!MeasureReady(client, reason, sizeof(reason)))
        {
            MeasureWait(client, reason);
            return Plugin_Continue;
        }
        if (client != MeasurePuppet())
        {
            return Plugin_Continue;
        }
        MeasureBegin(client);
    }
    buttons &= ~(INS_FORWARD | INS_BACKWARD | INS_LEFT | INS_RIGHT | INS_DUCK | INS_PRONE | INS_ATTACK1 | INS_JUMP | INS_RELOAD
        | INS_LEAN_LEFT | INS_LEAN_RIGHT);
    vel[0] = 0.0;
    vel[1] = 0.0;
    vel[2] = 0.0;
    angles[0] = 0.0;
    angles[1] = 0.0;
    angles[2] = 0.0;
    DamageTargetView(client, angles);
    DamageTargetButtons(client, buttons);
    SuppressionTargetView(client, angles);
    CombatOtherCmd(client, buttons, vel, angles);
    if (client == g_measureClient && g_measureState != MEASURE_DONE && CombatKind(g_tryKind[g_measureTry]))
    {
        CombatView(client, angles);
    }
    MoveRunnerCmd(client, buttons, vel, angles);
    if (client == g_measureClient && g_measureState != MEASURE_DONE && g_tryKind[g_measureTry] == MEASURE_WALL)
    {
        int view = g_tryView[g_measureTry];
        angles[0] = g_wallAngles[view][0];
        angles[1] = g_wallAngles[view][1];
        if (g_tryRange[g_measureTry])
        {
            MeasureAimRangeView(client, angles);
            ViewKickView(client, angles);
            MeasureAimRangeMove(client, buttons, vel);
        }
        buttons |= MeasureWallStance(client, g_tryVariant[g_measureTry]);
    }
    if (client == g_measureClient && g_measureState != MEASURE_DONE && g_tryKind[g_measureTry] == MEASURE_SLIDE)
    {
        angles[1] = MeasureSlideYaw();
    }
    if (client == g_measureClient && g_measureState != MEASURE_DONE && g_tryKind[g_measureTry] == MEASURE_DOOR_SHOT)
    {
        DoorShotView(client, angles);
    }
    if (client == g_measureClient && g_measureState != MEASURE_DONE && BreakKind(g_tryKind[g_measureTry]))
    {
        BreakView(client, angles);
    }
    if (client == g_measureClient && g_measureState != MEASURE_DONE && DamageKind(g_tryKind[g_measureTry]))
    {
        DamageView(client, angles);
    }
    if (client == g_measureClient && g_measureState != MEASURE_DONE && PickupKind(g_tryKind[g_measureTry]))
    {
        PickupView(client, angles);
    }
    if (client == g_measureClient && g_measureState != MEASURE_DONE && LauncherKind(g_tryKind[g_measureTry]))
    {
        LauncherView(client, angles);
    }
    if (client == g_measureClient && g_measureState != MEASURE_DONE && MoveKind(g_tryKind[g_measureTry]))
    {
        MoveView(client, angles);
    }
    if (client == g_measureClient && g_measureState != MEASURE_DONE && DropKind(g_tryKind[g_measureTry]))
    {
        DropView(angles);
    }
    if (client == g_measureClient && g_measureState != MEASURE_DONE && g_tryKind[g_measureTry] == MEASURE_FLASH)
    {
        FlashView(client, angles);
    }
    if (client == g_measureClient && g_measureState != MEASURE_DONE && CacheKind(g_tryKind[g_measureTry]))
    {
        CacheView(client, angles);
    }
    if (client == g_measureClient && g_measureState != MEASURE_DONE && SuppressionKind(g_tryKind[g_measureTry]))
    {
        SuppressionView(client, angles);
    }
    if (client == g_measureClient && g_measureState != MEASURE_DONE && g_tryKind[g_measureTry] == MEASURE_BOT_FIRE)
    {
        BotFireView(angles);
    }
    if (client == g_measureClient && g_measureState != MEASURE_DONE && LadderKind(g_tryKind[g_measureTry]))
    {
        LadderView(angles);
        // A crouch or gap try holds its stance from the teleport on, as a wall try does.
        if (g_measureState != MEASURE_ACT)
        {
            buttons |= LadderStanceButtons(client, g_measureTry);
        }
    }
    // The view goes to the player as well as to the command, or the engine keeps the old view.
    TeleportEntity(client, NULL_VECTOR, angles, NULL_VECTOR);
    HoldFireAngles(client, angles);
    if (client != g_measureClient || g_measureState == MEASURE_DONE)
    {
        return Plugin_Changed;
    }

    int t = g_measureTry;
    float now = GetGameTime();
    float origin[3];
    GetClientAbsOrigin(client, origin);
    bool onGround = (GetEntityFlags(client) & FL_ONGROUND) != 0;

    // Checked before the act runs, so an act that raises an error on every command still ends.
    if (now - g_tryBegan >= MEASURE_TRY_LIMIT_SECONDS)
    {
        g_stepAbort = true;
        strcopy(g_stepReason, sizeof(g_stepReason), "try_timeout");
        MeasureFail(client, "try_timeout");
        return Plugin_Changed;
    }

    if (g_measureState == MEASURE_TELEPORT)
    {
        // A movement try can fail before its preparation, and its cleanup moves the damage target: forget the
        // one that an earlier damage try left.
        if (MoveKind(g_tryKind[t]))
        {
            DamageReset();
        }
        if (GrenadeWaitClear(client, now))
        {
            return Plugin_Changed;
        }
        float still[3] = {0.0, 0.0, 0.0};
        TeleportEntity(client, g_tryStation[t], angles, still);
        if (g_tryKind[t] == MEASURE_RELOAD || g_tryKind[t] == MEASURE_WALL || g_tryKind[t] == MEASURE_SLIDE
            || GrenadeKind(g_tryKind[t]) || g_tryKind[t] == MEASURE_DOOR_SHOT || BreakGivesWeapon(t)
            || DamageKind(g_tryKind[t]) || g_tryKind[t] == MEASURE_MAGAZINE_SEQUENCE || CacheGivesWeapon(t)
            || SuppressionKind(g_tryKind[t]) || StanceKind(g_tryKind[t]) || ReloadPressKind(g_tryKind[t])
            || LauncherKind(g_tryKind[t]) || AmmoGivesWeapon(t) || CombatGivesWeapon(g_tryKind[t]) || MoveKind(g_tryKind[t])
            || DropKind(g_tryKind[t]))
        {
            g_measureClipBefore = -1;
            g_measureReserveBefore = -1;
            g_measureReloading = false;
            MeasureStripWeapons(client);
            MeasureLogStep(client, g_tryWeapon[t], "strip", 0);
            // A cancel try switches to a second weapon, given before the throwable so the switch to
            // the throwable comes last.
            if (g_tryKind[t] == MEASURE_GRENADE_CANCEL && !GrenadeGiveOther(client))
            {
                MeasureFail(client, "no_other_weapon");
                return Plugin_Changed;
            }
            // A reload_throw try owns its throwable too, given before the gun so the gun is drawn last.
            if (g_tryKind[t] == MEASURE_RELOAD_PRESS && g_tryVariant[t] == RELOAD_PRESS_THROW && !ReloadPressGiveGrenade(client))
            {
                MeasureFail(client, "no_grenade");
                return Plugin_Changed;
            }
            int weapon = GivePlayerItem(client, g_tryWeapon[t]);
            MeasureLogStep(client, g_tryWeapon[t], "give", weapon);
            if (weapon == -1)
            {
                MeasureFail(client, "give");
                return Plugin_Changed;
            }
            g_measureWeapon = EntIndexToEntRef(weapon);
            if (GetEntPropEnt(weapon, Prop_Send, "m_hOwnerEntity") != client)
            {
                EquipPlayerWeapon(client, weapon);
                MeasureLogStep(client, g_tryWeapon[t], "equip", weapon);
            }
            if (GrenadeKind(g_tryKind[t]))
            {
                if (!GrenadeFillReserve(client, weapon))
                {
                    MeasureFail(client, "no_ammo_type");
                    return Plugin_Changed;
                }
                MeasureLogStep(client, g_tryWeapon[t], "reserve", weapon);
            }
            // A sprint throw try of either kind holds a throwable, which needs its reserve as a grenade try's does.
            if ((ReloadPressThrowable(t) || DropThrowable(t)) && !GrenadeFillReserve(client, weapon))
            {
                MeasureFail(client, "no_ammo_type");
                return Plugin_Changed;
            }
            MeasureLogStep(client, g_tryWeapon[t], "switch", MeasureSwitch(client, weapon));
            g_measureNextSwitch = now + MEASURE_SWITCH_SECONDS;
            // A shot try shoots at a closed door.
            if (g_tryKind[t] == MEASURE_DOOR_SHOT && !DoorPrepare(client, t))
            {
                return Plugin_Changed;
            }
        }
        else if (DoorKind(g_tryKind[t]) && !DoorPrepare(client, t))
        {
            return Plugin_Changed;
        }
        else if (PickupKind(g_tryKind[t]))
        {
            PickupPrepare(client, t);
        }
        // A launcher try settles where the fire of an earlier incendiary round may still burn.
        if (LauncherKind(g_tryKind[t]))
        {
            LauncherRaiseHealth(client);
        }
        else if (LadderKind(g_tryKind[t]))
        {
            LadderPrepare(client);
        }
        else if (g_tryKind[t] == MEASURE_RACK)
        {
            // The try gets its weapon only when it acts, so the draw is part of what it times.
            MeasureStripWeapons(client);
            MeasureLogStep(client, g_tryWeapon[t], "strip", 0);
            g_measureWeapon = INVALID_ENT_REFERENCE;
        }
        // A breakable try begins at its own copy of the breakable, which the settle finds.
        if (BreakKind(g_tryKind[t]))
        {
            BreakPrepare();
        }
        g_measureSince = now;
        g_measureState = MEASURE_SETTLE;
        return Plugin_Changed;
    }

    if (g_measureState == MEASURE_SETTLE)
    {
        bool ducking = (GetEntityFlags(client) & FL_DUCKING) != 0;
        bool ready = onGround && !ducking && now - g_measureSince >= MEASURE_SETTLE_SECONDS;
        int settleStance = g_tryKind[t] == MEASURE_WALL ? g_tryVariant[t] : LadderStance(t);
        if (settleStance >= 0)
        {
            // A wall, crouch or gap try settles in its own stance, ducking or prone.
            bool inStance = GetEntProp(client, Prop_Send, "m_iCurrentStance") == settleStance;
            ready = onGround && inStance && now - g_measureSince >= MEASURE_SETTLE_SECONDS;
            if (!inStance && now - g_measureSince >= MEASURE_SETTLE_SECONDS + MEASURE_EQUIP_SECONDS)
            {
                MeasureFail(client, "stance");
                return Plugin_Changed;
            }
        }
        if (BreakKind(g_tryKind[t]))
        {
            // A breakable try begins once its new breakable stands.
            ready = ready && BreakFound();
            if (!ready && now - g_measureSince >= MEASURE_SETTLE_SECONDS + MEASURE_EQUIP_SECONDS)
            {
                MeasureFail(client, "no_breakable");
                return Plugin_Changed;
            }
        }
        if (DoorKind(g_tryKind[t]))
        {
            // A door try begins only at a closed door.
            ready = ready && DoorClosed();
            if (!ready && now - g_measureSince >= MEASURE_SETTLE_SECONDS + MEASURE_EQUIP_SECONDS)
            {
                MeasureFail(client, "door_open");
                return Plugin_Changed;
            }
        }
        if (g_tryKind[t] == MEASURE_RELOAD || g_tryKind[t] == MEASURE_WALL || g_tryKind[t] == MEASURE_SLIDE
            || GrenadeKind(g_tryKind[t]) || g_tryKind[t] == MEASURE_DOOR_SHOT || BreakGivesWeapon(t)
            || DamageKind(g_tryKind[t]) || g_tryKind[t] == MEASURE_MAGAZINE_SEQUENCE || CacheGivesWeapon(t)
            || SuppressionKind(g_tryKind[t]) || StanceKind(g_tryKind[t]) || ReloadPressKind(g_tryKind[t])
            || LauncherKind(g_tryKind[t]) || AmmoGivesWeapon(t) || CombatGivesWeapon(g_tryKind[t]) || MoveKind(g_tryKind[t])
            || DropKind(g_tryKind[t]))
        {
            int weapon = EntRefToEntIndex(g_measureWeapon);
            bool active = weapon != INVALID_ENT_REFERENCE && GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") == weapon;
            ready = ready && active;
            if (!ready && now - g_measureSince >= MEASURE_SETTLE_SECONDS + MEASURE_EQUIP_SECONDS)
            {
                MeasureFail(client, "equip");
                return Plugin_Changed;
            }
            if (!active && now >= g_measureNextSwitch)
            {
                MeasureLogStep(client, g_tryWeapon[t], "switch", MeasureSwitch(client, weapon));
                g_measureNextSwitch = now + MEASURE_SWITCH_SECONDS;
            }
            if (ready)
            {
                // Count shots from this weapon's own clip: the last clip seen belongs to the try
                // before, often another weapon, and a fuller one would read as shots never fired.
                g_measureLastClip = MeasureClip(weapon);
                char held[64];
                MeasureActiveWeapon(client, held, sizeof(held));
                LogToGame("mapgen_puppet measure_equip uid=%d weapon=%s active=%s", GetClientUserId(client), g_tryWeapon[t], held);
            }
        }
        if (ready)
        {
            g_measureStart = origin;
            g_measureTop = origin[2];
            g_measureStep = 0;
            g_measureShots = 0;
            g_measureTriggerDown = false;
            g_measureJumpX = origin[0];
            g_measureJumpVx = 0.0;
            g_measureMaxVx = 0.0;
            g_measureSince = now;
            g_measureState = MEASURE_ACT;
            if (g_tryKind[t] == MEASURE_SLIDE)
            {
                MeasureSlideBegin(now, g_trySprint[t]);
                g_slideFirstEnd = -1.0;
            }
            g_rackDrawAt = -1.0;
            g_rackReadyAt = -1.0;
            g_rackPressAt = -1.0;
            g_rackClip = -1;
            g_rackPickedUp = false;
            g_rackResupplied = false;
            g_kitCount = 0;
            g_kitIndex = 0;
            g_measureFireAt = -1.0;
            g_measureFiredAt = -1.0;
            GrenadeReset();
        }
        return Plugin_Changed;
    }

    float elapsed = now - g_measureSince;
    char map[64];
    GetCurrentMap(map, sizeof(map));
    int uid = GetClientUserId(client);
    if (origin[2] > g_measureTop)
    {
        g_measureTop = origin[2];
    }

    if (g_tryKind[t] == MEASURE_JUMP)
    {
        if (g_measureStep == 0 && elapsed < MEASURE_JUMP_PRESS_SECONDS)
        {
            // Pressed from the first tick of the act: the settle sent no jump, so this is a rising edge.
            buttons |= INS_JUMP;
        }
        else if (g_measureStep == 0)
        {
            // Let go, so the game sees press then release.
            g_measureStep = 1;
        }
        else if ((onGround && elapsed >= MEASURE_LANDED_AFTER) || elapsed >= MEASURE_JUMP_SECONDS)
        {
            LogToGame("mapgen_puppet measure jump_apex map=%s uid=%d apex=%.2f", map, uid, g_measureTop - g_measureStart[2]);
            MeasureNext(client);
        }
        g_measureButtons = buttons;
        return Plugin_Changed;
    }

    if (g_tryKind[t] == MEASURE_SLIDE)
    {
        MeasureSlideAct(client, buttons, vel, now, origin, map, uid);
        g_measureButtons = buttons;
        return Plugin_Changed;
    }

    if (g_tryKind[t] == MEASURE_MANTLE)
    {
        float velocity[3];
        GetEntPropVector(client, Prop_Data, "m_vecAbsVelocity", velocity);
        if (velocity[0] > g_measureMaxVx)
        {
            g_measureMaxVx = velocity[0];
        }
        bool onTop = origin[2] >= g_measureStart[2] + float(g_tryHeight[t]) - MEASURE_LEDGE_SLACK
            && origin[0] >= g_measureStart[0] + MEASURE_LEDGE_AHEAD - MEASURE_HALF_WIDTH;
        bool stood = onGround && onTop;
        if (stood || elapsed >= MEASURE_MANTLE_SECONDS)
        {
            LogToGame("mapgen_puppet measure mantle map=%s uid=%d variant=%s height=%d start_x=%.1f start_y=%.1f start_z=%.1f end_x=%.1f end_y=%.1f end_z=%.1f on_ground=%d",
                map, uid, MEASURE_VARIANTS[g_tryVariant[t]], g_tryHeight[t], g_measureStart[0], g_measureStart[1],
                g_measureStart[2], origin[0], origin[1], origin[2], onGround ? 1 : 0);
            LogToGame("mapgen_puppet measure_mantle_try uid=%d try=%d variant=%s height=%d step=%d t=%.3f jump_x=%.1f jump_vx=%.1f max_vx=%.1f end_vx=%.1f end_vz=%.1f rise=%.2f",
                uid, t, MEASURE_VARIANTS[g_tryVariant[t]], g_tryHeight[t], g_measureStep, elapsed, g_measureJumpX,
                g_measureJumpVx, g_measureMaxVx, velocity[0], velocity[2], g_measureTop - g_measureStart[2]);
            MeasureNext(client);
            return Plugin_Changed;
        }
        // Forward input on every tick of the try, in the air as on the floor.
        vel[0] = MOVE_INPUT;
        buttons |= INS_FORWARD;
        if (g_measureStep == 0)
        {
            // The run-up: jump released, so the press at its end is a rising edge.
            if (origin[0] - g_measureStart[0] < MEASURE_MANTLE_RUNUP)
            {
                return Plugin_Changed;
            }
            g_measureJumpX = origin[0];
            g_measureJumpVx = velocity[0];
            buttons |= INS_JUMP;
            g_measureStep = 1;
            return Plugin_Changed;
        }
        if (g_tryVariant[t] == MEASURE_VARIANT_HOLD)
        {
            buttons |= INS_JUMP;
            return Plugin_Changed;
        }
        // The double and the crouch: the first jump was a one-tick tap; wait for the rise, then for
        // the apex.
        if (g_measureStep == 1 && velocity[2] > 0.0)
        {
            g_measureStep = 2;
        }
        else if (g_measureStep == 2 && velocity[2] <= 0.0)
        {
            // Past the apex: the double jumps again, the crouch ducks; each holds its button.
            g_measureStep = 3;
        }
        if (g_measureStep == 3 && g_tryVariant[t] == MEASURE_VARIANT_CROUCH)
        {
            buttons |= INS_DUCK;
        }
        else if (g_measureStep == 3)
        {
            buttons |= INS_JUMP;
        }
        return Plugin_Changed;
    }

    if (g_tryKind[t] == MEASURE_WALL)
    {
        MeasureWallAct(client, buttons, elapsed);
        return Plugin_Changed;
    }

    if (g_tryKind[t] == MEASURE_RACK)
    {
        MeasureRackAct(client, buttons, now, map, uid);
        return Plugin_Changed;
    }

    if (g_tryKind[t] == MEASURE_RACK_KIT)
    {
        MeasureKitAct(client, now, map, uid);
        return Plugin_Changed;
    }

    if (g_tryKind[t] == MEASURE_KIT_CHANGE)
    {
        KitChangeAct(client, now, map, uid);
        return Plugin_Changed;
    }

    if (GrenadeKind(g_tryKind[t]))
    {
        GrenadeAct(client, buttons, now, map, uid);
        return Plugin_Changed;
    }

    if (g_tryKind[t] == MEASURE_FLASH)
    {
        FlashAct(client, now, map, uid);
        return Plugin_Changed;
    }

    if (g_tryKind[t] == MEASURE_LIGHT)
    {
        LightAct(client, now, map, uid);
        return Plugin_Changed;
    }

    if (g_tryKind[t] == MEASURE_STOCK_FIRE)
    {
        StockFireAct(client, now, map, uid);
        return Plugin_Changed;
    }

    if (g_tryKind[t] == MEASURE_BOT_FIRE)
    {
        BotFireAct(client, now, map, uid);
        return Plugin_Changed;
    }

    if (CacheKind(g_tryKind[t]))
    {
        CacheAct(client, buttons, now, map, uid);
        return Plugin_Changed;
    }

    if (SuppressionKind(g_tryKind[t]))
    {
        SuppressionAct(client, buttons, now, map, uid);
        return Plugin_Changed;
    }

    if (CombatKind(g_tryKind[t]))
    {
        CombatAct(client, buttons, now, map, uid);
        return Plugin_Changed;
    }

    if (StanceKind(g_tryKind[t]))
    {
        StanceAct(client, buttons, now, map, uid);
        return Plugin_Changed;
    }

    if (ReloadPressKind(g_tryKind[t]))
    {
        ReloadPressAct(client, buttons, vel, now, map, uid);
        return Plugin_Changed;
    }

    if (AmmoKind(g_tryKind[t]))
    {
        AmmoAct(client, buttons, now, map, uid);
        return Plugin_Changed;
    }

    if (MoveKind(g_tryKind[t]))
    {
        MoveAct(client, buttons, vel, now, map, uid);
        return Plugin_Changed;
    }

    if (DropKind(g_tryKind[t]))
    {
        DropAct(client, buttons, now, map, uid);
        return Plugin_Changed;
    }

    if (g_tryKind[t] == MEASURE_DOOR_SHOT)
    {
        DoorShotAct(client, buttons, now, map, uid);
        return Plugin_Changed;
    }

    if (BreakKind(g_tryKind[t]))
    {
        BreakAct(client, buttons, now, map, uid);
        return Plugin_Changed;
    }

    if (DamageKind(g_tryKind[t]))
    {
        DamageAct(client, buttons, now);
        return Plugin_Changed;
    }

    if (LauncherKind(g_tryKind[t]))
    {
        LauncherAct(client, buttons, vel, now);
        return Plugin_Changed;
    }

    if (PickupKind(g_tryKind[t]))
    {
        PickupAct(client, buttons, now, map, uid);
        return Plugin_Changed;
    }

    if (DoorKind(g_tryKind[t]))
    {
        DoorAct(client, buttons, vel, now, origin, map, uid);
        g_measureButtons = buttons;
        return Plugin_Changed;
    }

    if (LadderKind(g_tryKind[t]))
    {
        LadderAct(client, buttons, vel, now, origin, map, uid);
        g_measureButtons = buttons;
        return Plugin_Changed;
    }

    if (g_tryKind[t] == MEASURE_MAGAZINE_SEQUENCE)
    {
        MagazineAct(client, buttons, now, map, uid);
        g_measureButtons = buttons;
        return Plugin_Changed;
    }

    int weapon = EntRefToEntIndex(g_measureWeapon);
    if (weapon == INVALID_ENT_REFERENCE)
    {
        MeasureFail(client, "weapon_gone");
        return Plugin_Changed;
    }
    if (g_measureStep == 3 && InReload(weapon))
    {
        if (!g_measureReloading)
        {
            g_measureInReloadAt = GetGameTime() - g_measureSince;
        }
        g_measureReloading = true;
    }
    int clip = MeasureClip(weapon);
    if (g_measureStep == 0 && WeaponReady(weapon) && !InReload(weapon))
    {
        // The first shot of the given weapon, read while it is idle. The attack button was cleared in
        // every earlier command, so this press is a rising edge and a semi-automatic weapon fires too.
        // The magazine size comes from the weapon's data.
        g_measureMagazine = MeasureMaxClip(weapon);
        if (g_measureMagazine <= 0)
        {
            MeasureFail(client, "no_max_clip");
            return Plugin_Changed;
        }
        if (clip <= 0)
        {
            MeasureFail(client, "empty");
            return Plugin_Changed;
        }
        // A tap: attack goes down in this command only. A bolt or pump weapon works its action when
        // the trigger is released, and only then does its clip drop, so a held trigger never shows its
        // shot.
        buttons |= INS_ATTACK1;
        g_measureShot = now;
        g_measureShots = 0;
        g_measureLastClip = clip;
        g_measureHoldAt = -1.0;
        g_measureSince = now;
        g_measureStep = 1;
    }
    else if (g_measureStep == 0)
    {
        if (elapsed >= MEASURE_RELOAD_SECONDS)
        {
            MeasureFail(client, "not_ready");
        }
    }
    else if (g_measureStep == 1)
    {
        // The tapped shot left the gun when the clip dropped. The game set the next fire time then:
        // as an absolute game time, as tug2's bm2_respawn.sp writes it, so the cycle of one shot is
        // that time less the press.
        if (clip >= 0 && clip < g_measureLastClip)
        {
            g_measureSemiCycle = GetEntPropFloat(weapon, Prop_Send, "m_flNextPrimaryAttack") - g_measureShot;
            g_measureLastClip = clip;
            g_measureSince = now;
            g_measureStep = 5;
        }
        else if (elapsed >= MEASURE_RELOAD_SECONDS)
        {
            MeasureFail(client, "no_shot");
        }
    }
    else if (g_measureStep == 5)
    {
        // Once the weapon can fire again the trigger goes down and stays down. Each drop of the clip
        // is a shot; an automatic weapon goes on firing, a semi-automatic, bolt or pump one does not.
        if (g_measureHoldAt < 0.0 && !(WeaponReady(weapon) && !InReload(weapon)))
        {
            if (elapsed >= MEASURE_RELOAD_SECONDS)
            {
                MeasureFail(client, "not_ready");
            }
            return Plugin_Changed;
        }
        if (g_measureHoldAt < 0.0)
        {
            g_measureHoldAt = now;
        }
        if (clip >= 0 && clip < g_measureLastClip)
        {
            if (g_measureShots == 0)
            {
                g_measureFirstShotAt = now;
            }
            g_measureShots++;
            g_measureLastShotAt = now;
            g_measureLastClip = clip;
        }
        float quiet = g_measureShots > 0 ? g_measureLastShotAt : g_measureHoldAt;
        bool timed = g_measureShots > MEASURE_AUTO_INTERVALS;
        bool stopped = clip == 0 || now - quiet >= g_measureSemiCycle + MEASURE_SEMI_WAIT;
        if (timed || stopped)
        {
            // auto: the mean interval between the shots of the held trigger. semi: the cycle of the
            // tapped shot, as the held trigger fired no second shot. shots counts the tap too.
            bool automatic = g_measureShots > 1;
            float cycle = automatic
                ? (g_measureLastShotAt - g_measureFirstShotAt) / float(g_measureShots - 1)
                : g_measureSemiCycle;
            LogToGame("mapgen_puppet measure fire map=%s uid=%d weapon=%s magazine=%d cycle=%.4f mode=%s shots=%d", map, uid, g_tryWeapon[t], g_measureMagazine, cycle, automatic ? "auto" : "semi", g_measureShots + 1);
            g_measureStep = g_tryVariant[t] == MEASURE_RELOAD_TACTICAL ? 2 : 4;
            // This command sends no attack, so the next press of a dry fire is a rising edge.
            g_measureTriggerDown = false;
            g_measureSince = now;
        }
        else
        {
            buttons |= INS_ATTACK1;
        }
    }
    else if (g_measureStep == 4)
    {
        // An empty or an interrupt try fires the weapon dry before its reload.
        if (clip == 0)
        {
            g_measureStep = 2;
            g_measureSince = now;
        }
        else if (elapsed >= MEASURE_DRY_SECONDS)
        {
            MeasureFail(client, "not_dry");
        }
        else if (!g_measureTriggerDown && WeaponReady(weapon) && !InReload(weapon))
        {
            buttons |= INS_ATTACK1;
            g_measureTriggerDown = true;
        }
        else
        {
            g_measureTriggerDown = false;
        }
    }
    else if (g_measureStep == 2 && WeaponReady(weapon) && !InReload(weapon))
    {
        if (g_tryVariant[t] != MEASURE_RELOAD_TACTICAL && clip != 0)
        {
            MeasureFail(client, "not_empty");
            return Plugin_Changed;
        }
        // The press counts only once the weapon can act: a weapon still drawing or working its
        // action ignores it. The game reads the full reserve and the clip the try left when it runs
        // this command's reload press, and the time is counted from it.
        g_measureClipBefore = MeasureClip(weapon);
        bool tactical = g_tryVariant[t] == MEASURE_RELOAD_TACTICAL;
        MeasureAddMagazines(client, weapon, tactical);
        if (!tactical || !MeasureReadMagazines(MeasureMagazines(client, weapon), g_measureListBefore, sizeof(g_measureListBefore)))
        {
            g_measureListBefore[0] = '\0';
        }
        g_measureInReloadAt = -1.0;
        MeasureFillReserve(client, weapon);
        g_measureReserveBefore = MeasureReserve(client, weapon);
        buttons |= INS_RELOAD;
        g_measureSince = now;
        g_measureRoundAt = now;
        g_measureRoundClip = g_measureClipBefore;
        g_measureRises = 0;
        g_measureFirstRound = 0.0;
        g_measureClipLogAt = now;
        g_measureFireAt = -1.0;
        g_measureFiredAt = -1.0;
        g_measureEndAt = -1.0;
        g_measureStep = 3;
    }
    else if (g_measureStep == 2)
    {
        if (elapsed >= MEASURE_RELOAD_SECONDS)
        {
            MeasureFail(client, "not_ready");
        }
    }
    else
    {
        if (now >= g_measureClipLogAt)
        {
            MeasureLogClip(client, weapon, elapsed);
            MeasureLogMagazines(client, weapon, elapsed);
            g_measureClipLogAt = now + MEASURE_CLIP_LOG_SECONDS;
        }
        bool interrupt = g_tryVariant[t] == MEASURE_RELOAD_INTERRUPT;
        bool dropped = clip >= 0 && clip < g_measureRoundClip;
        if (interrupt && g_measureFireAt >= 0.0 && (g_measureFiredAt >= 0.0 || dropped))
        {
            // The interrupt's shot left the gun: the game sent the puppet's weapon_fire event, or the
            // clip dropped. A pump or bolt weapon drops its clip only when the trigger is released,
            // and the trigger stays down, so the event is what shows its shot. Where the bullet
            // lands plays no part. The reload stopped when the shot came before the magazine was
            // full again.
            int loaded = g_measureRoundClip;
            float shotAt = g_measureFiredAt >= 0.0 ? g_measureFiredAt : now;
            MeasureLogAmmo(client);
            LogToGame("mapgen_puppet measure interrupt map=%s uid=%d weapon=%s loaded=%d stopped=%d seconds=%.3f", map, uid, g_tryWeapon[t], loaded, loaded < g_measureMagazine, shotAt - g_measureFireAt);
            MeasureNext(client);
            return Plugin_Changed;
        }
        // A weapon that loads round by round raises the clip one round at a time while it reloads; a
        // magazine weapon fills it once.
        if (dropped)
        {
            // A magazine reload drops the clip to 0 first; the rise that counts is from the lowest.
            g_measureRoundClip = clip;
        }
        else if (clip > g_measureRoundClip)
        {
            if (g_measureRises == 0)
            {
                g_measureFirstRound = elapsed;
            }
            else
            {
                LogToGame("mapgen_puppet measure reload_round map=%s uid=%d weapon=%s seconds=%.4f", map, uid, g_tryWeapon[t], now - g_measureRoundAt);
            }
            g_measureRises++;
            g_measureRoundAt = now;
            g_measureRoundClip = clip;
        }
        bool roundByRound = g_measureRises > 1;
        if (roundByRound)
        {
            ReloadPressNoteRoundByRound(g_tryWeapon[t]);
        }
        // The reload ends in the first command that sees m_bInReload at 0 with a loaded clip; its
        // clip is read only once the weapon is idle too (it can fire again).
        if (InReload(weapon))
        {
            g_measureEndAt = -1.0;
        }
        else if (g_measureEndAt < 0.0 && clip > 0 && g_measureRises > 0)
        {
            g_measureEndAt = now;
        }
        bool ended = g_measureEndAt >= 0.0 && WeaponReady(weapon);
        if (interrupt)
        {
            // After the second loaded round the puppet presses fire and holds it until the shot, as a
            // person does who needs to shoot in the middle of a reload.
            if (g_measureFireAt < 0.0 && g_measureRises >= 2)
            {
                g_measureFireAt = now;
            }
            if (g_measureFireAt >= 0.0)
            {
                buttons |= INS_ATTACK1;
                if (now - g_measureFireAt >= MEASURE_RELOAD_SECONDS)
                {
                    MeasureFail(client, "no_interrupt_shot");
                }
            }
            else if (ended)
            {
                // A weapon that loads its magazine at once has no round to interrupt after: the step
                // does not apply to it, and its other interrupt tries are dropped.
                MeasureSkipStep(client, "not_round_by_round");
            }
            else if (elapsed >= MEASURE_RELOAD_SECONDS)
            {
                MeasureFail(client, "no_second_round");
            }
            return Plugin_Changed;
        }
        if (ended || (roundByRound && elapsed >= MEASURE_RELOAD_SECONDS))
        {
            // The same span for every weapon and kind: from the press to the end of the reload (to
            // the end of the try when a round-by-round reload ran out of time). The line also gives
            // the press to the first round and to the last round: the reader takes the time a reload
            // spends on more than its rounds, such as chambering after an empty gun, from them.
            float seconds = ended ? g_measureEndAt - g_measureSince : elapsed;
            float last = g_measureRoundAt - g_measureSince;
            // A magazine weapon whose inventory could not be filled loads a part-used magazine that
            // an earlier reload put back. Its time is still the reload's time, so the line is
            // written; full=0 tells the reader its clip is not the magazine size.
            bool full = clip >= g_measureMagazine;
            MeasureLogAmmo(client);
            if (ended && g_measureListBefore[0] != '\0')
            {
                MeasureLogMagazineList(client, weapon, clip, seconds);
            }
            LogToGame("mapgen_puppet measure reload map=%s uid=%d weapon=%s kind=%s seconds=%.3f clip_after=%d full=%d first=%.3f last=%.3f end=%.3f ended=%d", map, uid, g_tryWeapon[t], MEASURE_RELOAD_KINDS[g_tryVariant[t]], seconds, clip, full, g_measureFirstRound, last, seconds, ended);
            MeasureNext(client);
        }
        else if (g_measureReloading && !InReload(weapon) && g_measureRises == 0 && WeaponReady(weapon))
        {
            // The reload ran and ended without the clip rising: the game loaded an empty magazine.
            MeasureFail(client, "no_loaded_magazine");
        }
        else if (elapsed >= MEASURE_RELOAD_SECONDS && g_measureRises == 0)
        {
            MeasureFail(client, "no_ammo_change");
        }
        else if (elapsed >= MEASURE_RELOAD_SECONDS)
        {
            MeasureFail(client, "reload_not_done");
        }
    }
    return Plugin_Changed;
}

// The stance the game takes the player to (m_iDesiredStance), -1 when no change runs or the player has
// no such prop.
int MeasureDesiredStance(int client)
{
    return HasEntProp(client, Prop_Send, "m_iDesiredStance") ? GetEntProp(client, Prop_Send, "m_iDesiredStance") : -1;
}

// The stance buttons of a try in `stance` (STANCE_NAMES order): duck held to crouch, one press of
// prone, released in the next command, while the puppet is not prone yet, and one press of prone to
// get up while a puppet that should stand is still prone (prone is a toggle, so a puppet left prone
// by the try before stays prone without it). The press to get up waits while the game already takes the
// player up (m_iDesiredStance stand or crouch). Once the player is in a stance, the game sets
// m_iDesiredStance back to -1 (CINSGameMovement::StanceTransition, server_srv.so 0x229670, sha256
// 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483), so a settled prone player wants
// -1, not prone.
int MeasureWallStance(int client, int stance)
{
    int buttons = 0;
    if (stance == 1)
    {
        buttons |= INS_DUCK;
    }
    bool prone = GetEntProp(client, Prop_Send, "m_iCurrentStance") == STANCE_PRONE;
    if (stance == STANCE_PRONE && !prone && !g_wallProneDown)
    {
        buttons |= INS_PRONE;
    }
    int desired = MeasureDesiredStance(client);
    bool rising = desired == 0 || desired == 1;
    if (stance == 0 && prone && !rising && !g_wallProneDown)
    {
        buttons |= INS_PRONE;
    }
    g_wallProneDown = (buttons & INS_PRONE) != 0;
    return buttons;
}

// One command of a wall try: taps the trigger each time the weapon can fire, so every weapon fires
// one round per press at its own cycle, and reloads an empty magazine with a filled reserve. The try
// ends after g_wallRounds shots (wall_done) or fails after MEASURE_WALL_SECONDS.
void MeasureWallAct(int client, int &buttons, float elapsed)
{
    int t = g_measureTry;
    int weapon = EntRefToEntIndex(g_measureWeapon);
    if (weapon == INVALID_ENT_REFERENCE)
    {
        MeasureFail(client, "weapon_gone");
        return;
    }
    if (g_tryRange[t])
    {
        // An aim-distance run has only these tries: each fires one shot per offset of its wall.
        g_wallRounds = g_tryBurst[t] ? MEASURE_BURST_SHOTS : g_rangeCount[g_tryView[t]];
    }
    if (g_measureShots >= g_wallRounds)
    {
        if (ViewKickWatching())
        {
            return;
        }
        ViewKickEnd();
        LogToGame("mapgen_puppet wall_done uid=%d weapon=%s stance=%s shots=%d", GetClientUserId(client), g_tryWeapon[t],
            STANCE_NAMES[g_tryVariant[t]], g_measureShots);
        MeasureNext(client);
        return;
    }
    if (elapsed >= MEASURE_WALL_SECONDS)
    {
        MeasureFail(client, "wall_timeout");
        return;
    }
    int clip = MeasureClip(weapon);
    // g_measureStep is 1 when the last command pressed reload, g_measureTriggerDown when it pressed
    // the trigger: each press is a rising edge.
    bool reloadDown = g_measureStep == 1;
    bool triggerDown = g_measureTriggerDown;
    g_measureStep = 0;
    g_measureTriggerDown = false;
    if (g_tryRange[t] && clip == 0)
    {
        // An aim-distance try fires more rounds than one magazine holds, and the magazine inventory of
        // a given weapon has no refill call on the round server (AddMags and Resupply do not resolve,
        // and the write needs magazine slots that only the game's own first reload makes). So the try
        // fills the clip in place, as tug2's gg2_bot_smoke_suppress.sp refills a bot's clip with
        // m_iClip1, and does not reload: the test measures aim, not reloads. A fill that does not hold
        // ends the try at once.
        int size = MeasureMaxClip(weapon);
        if (size > 0)
        {
            SetEntProp(weapon, Prop_Send, "m_iClip1", size);
        }
        if (size <= 0 || MeasureClip(weapon) != size)
        {
            MeasureFail(client, "no_refill");
            return;
        }
        g_measureLastClip = size;
        return;
    }
    if (clip == 0 && !InReload(weapon) && !reloadDown)
    {
        MeasureFillReserve(client, weapon);
        MeasureAddMagazines(client, weapon, false);
        buttons |= INS_RELOAD;
        g_measureStep = 1;
    }
    else if (clip > 0 && !triggerDown && CanFire(client, weapon) && !InReload(weapon)
        && (!g_tryRange[t] || ((g_tryBurst[t] || GetGameTime() - g_rangeLastShot >= MEASURE_AIM_RANGE_GAP)
            && MeasureAimRangeReady(client))))
    {
        buttons |= INS_ATTACK1;
        g_measureTriggerDown = true;
        g_rangeFireTick = GetGameTickCount();
        g_rangeFireStance = MeasureAimRangeStance(client);
        g_rangeFireSpeed = MeasureHorizontalSpeed(client);
        g_rangeFireSights = MeasureAimRangeSights(client) ? 1 : 0;
        GetClientEyePosition(client, g_rangeFireEye);
    }
    g_measureLastClip = clip;
}

// What a round of a wall try depends on, in the tick in which the round is counted: the gun and the one in the hands,
// the stance, the player flags and the upgrade in each slot (255 is none). A result about a condition counts only if
// this line shows that the condition was on. The line format is the contract with mapgen.build.measured_state.
void MeasureStateLog(int client, int weapon)
{
    char slots[192] = "-";
    if (HasEntProp(weapon, Prop_Send, "m_upgradeSlots"))
    {
        slots[0] = '\0';
        for (int i = 0; i < GetEntPropArraySize(weapon, Prop_Send, "m_upgradeSlots"); i++)
        {
            Format(slots, sizeof(slots), "%s%s%d", slots, i == 0 ? "" : ",", GetEntProp(weapon, Prop_Send, "m_upgradeSlots", _, i));
        }
    }
    LogToGame("mapgen_puppet measure_state try=%d tick=%d rounds=%d weapon=%s entity=%d held=%d stance=%d flags=%d slots=%s",
        g_measureTry, GetGameTickCount(), g_measureShots, g_tryWeapon[g_measureTry], weapon,
        GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon"), GetEntProp(client, Prop_Send, "m_iCurrentStance"),
        GetEntProp(client, Prop_Send, "m_iPlayerFlags"), slots);
}

// After a command of a wall try: each drop of the clip is a shot, logged with the view the puppet held
// and both CINSWeapon::FindMuzzle results. The wall_hit lines of the same command come first.
void MeasureWallShot(int client)
{
    int t = g_measureTry;
    int weapon = EntRefToEntIndex(g_measureWeapon);
    int clip = weapon == INVALID_ENT_REFERENCE ? -1 : MeasureClip(weapon);
    if (clip < 0 || clip >= g_measureLastClip)
    {
        return;
    }
    g_measureShots += g_measureLastClip - clip;
    g_measureLastClip = clip;
    g_rangeLastShot = GetGameTime();
    MeasureStateLog(client, weapon);
    char eyeText[64];
    char viewText[32];
    char muzzleFalse[96];
    char muzzleTrue[96];
    BulletEyeText(client, eyeText, sizeof(eyeText), viewText, sizeof(viewText));
    BulletMuzzles(client, muzzleFalse, muzzleTrue, sizeof(muzzleFalse));
    LogToGame("mapgen_puppet wall_shot uid=%d weapon=%s stance=%s shot=%d clip=%d eye=%s view=%s find_muzzle_false=%s find_muzzle_true=%s fire_angles=%d t=%.3f",
        GetClientUserId(client), g_tryWeapon[t], STANCE_NAMES[g_tryVariant[t]], g_measureShots, clip, eyeText, viewText,
        muzzleFalse, muzzleTrue, g_fireAngles.IntValue, GetGameTime() - g_measureSince);
}

// Starts the sprint of a slide try, `sprint` seconds long, and clears what the slide will measure.
void MeasureSlideBegin(float now, float sprint)
{
    g_measureStep = 0;
    g_slidePhaseAt = now;
    g_slideSprintFor = sprint;
    g_slidePressAt = -1.0;
    g_slideSpeeds[0] = '\0';
    g_slideSamples = 0;
    g_slideMinEye = 1000.0;
    g_slideSlid = false;
    g_slideChecked = false;
    g_slideShots = -1;
    g_slideAimError = 0.0;
    g_slideState[0] = '\0';
}

// The view yaw of a slide try: east, west on the slope's platform, and for the fire input a turn from
// the press of duck.
float MeasureSlideYaw()
{
    int t = g_measureTry;
    float yaw = g_tryGround[t] == MEASURE_GROUND_DOWN ? 180.0 : 0.0;
    if (g_tryVariant[t] == MEASURE_SLIDE_FIRE && g_slidePressAt >= 0.0 && g_measureState == MEASURE_ACT)
    {
        float turned = (GetGameTime() - g_slidePressAt) / MEASURE_SLIDE_TURN_SECONDS;
        yaw += MEASURE_SLIDE_TURN * (turned < 1.0 ? turned : 1.0);
    }
    g_slideYawSent = yaw;
    return yaw;
}

// After a command of the fire input while the player slides: how far the view the game kept is from the
// view sent.
void MeasureSlideAim(int client)
{
    int t = g_measureTry;
    if (g_tryVariant[t] != MEASURE_SLIDE_FIRE || g_measureStep != 1)
    {
        return;
    }
    float eyes[3];
    GetClientEyeAngles(client, eyes);
    float error = FloatAbs(AngleDiff(eyes[1], g_slideYawSent));
    if (error > g_slideAimError)
    {
        g_slideAimError = error;
    }
}

// The difference of two angles in degrees, from -180 to 180.
float AngleDiff(float a, float b)
{
    float d = a - b;
    while (d > 180.0)
    {
        d -= 360.0;
    }
    while (d < -180.0)
    {
        d += 360.0;
    }
    return d;
}

float MeasureHorizontalSpeed(int client)
{
    float velocity[3];
    GetEntPropVector(client, Prop_Data, "m_vecAbsVelocity", velocity);
    return SquareRoot(velocity[0] * velocity[0] + velocity[1] * velocity[1]);
}

// The height of the eyes above the feet. The Insurgency player has no view offset send prop, so this
// reads the eye position as tug2's plugins do (GetClientEyePosition) and takes the origin from it.
float MeasureEyeHeight(int client)
{
    float eye[3], feet[3];
    GetClientEyePosition(client, eye);
    GetClientAbsOrigin(client, feet);
    return eye[2] - feet[2];
}

// Whether the slide bit of m_iPlayerFlags is set.
bool MeasureSliding(int client)
{
    return (GetEntProp(client, Prop_Send, "m_iPlayerFlags") & MEASURE_SLIDE_FLAG) != 0;
}

// Adds a speed sample, a whole number of at most three digits, to the speeds of the slide.
void MeasureSlideSample(float speed)
{
    if (g_slideSamples >= MEASURE_SLIDE_SAMPLES)
    {
        return;
    }
    int whole = RoundToNearest(speed);
    if (whole > 999)
    {
        whole = 999;
    }
    char part[8];
    Format(part, sizeof(part), g_slideSamples == 0 ? "%d" : "_%d", whole);
    StrCat(g_slideSpeeds, sizeof(g_slideSpeeds), part);
    g_slideSamples++;
}

// One command of a slide try. Step 0 sprints forward, step 1 slides from the press of duck until the
// speed is down to the crouch run speed, step 2 stands still crouched and logs the line, and step 3 is
// the pause of a gap try between its two slides.
void MeasureSlideAct(int client, int &buttons, float vel[3], float now, const float origin[3], const char[] map, int uid)
{
    int t = g_measureTry;
    int input = g_tryVariant[t];
    int weapon = EntRefToEntIndex(g_measureWeapon);
    float speed = MeasureHorizontalSpeed(client);
    if (g_measureStep == 0)
    {
        vel[0] = MOVE_INPUT;
        buttons |= INS_FORWARD | INS_SPRINT;
        if (now - g_slidePhaseAt < g_slideSprintFor)
        {
            return;
        }
        buttons &= ~INS_SPRINT;
        buttons |= INS_DUCK;
        if (input == MEASURE_SLIDE_FIRE)
        {
            buttons |= INS_ATTACK1;
            g_slideClip = MeasureClip(weapon);
        }
        g_slidePressAt = now;
        g_slidePress = origin;
        g_slideStartSpeed = speed;
        MeasureSlideSample(speed);
        g_measureStep = 1;
        return;
    }
    if (g_measureStep == 1)
    {
        float since = now - g_slidePressAt;
        vel[0] = MOVE_INPUT;
        buttons |= INS_FORWARD;
        if (input != MEASURE_SLIDE_TAP)
        {
            buttons |= INS_DUCK;
        }
        if (input == MEASURE_SLIDE_FIRE)
        {
            buttons |= INS_ATTACK1;
        }
        float eye = MeasureEyeHeight(client);
        if (eye < g_slideMinEye)
        {
            g_slideMinEye = eye;
        }
        if (g_slideState[0] == '\0' && MeasureSliding(client))
        {
            strcopy(g_slideState, sizeof(g_slideState), MEASURE_SLIDE_STATE);
        }
        if (since >= MEASURE_SLIDE_SAMPLE * float(g_slideSamples))
        {
            MeasureSlideSample(speed);
            LogToGame("mapgen_puppet measure_slide_tick uid=%d try=%d t=%.3f speed=%.1f stance=%d ducking=%d on_ground=%d eye=%.2f",
                uid, t, since, speed, GetEntProp(client, Prop_Send, "m_iCurrentStance"),
                (GetEntityFlags(client) & FL_DUCKING) != 0, (GetEntityFlags(client) & FL_ONGROUND) != 0, eye);
        }
        if (since < MEASURE_SLIDE_CHECK)
        {
            return;
        }
        if (!g_slideChecked)
        {
            g_slideChecked = true;
            g_slideSlid = speed > MEASURE_SLIDE_FAST;
        }
        if (speed > MEASURE_SLIDE_END_SPEED && since < MEASURE_SLIDE_SECONDS)
        {
            return;
        }
        g_slideSeconds = since;
        g_slideEndSpeed = speed;
        float dx = origin[0] - g_slidePress[0];
        float dy = origin[1] - g_slidePress[1];
        g_slideDistance = SquareRoot(dx * dx + dy * dy);
        g_slideStanceEnd = GetEntProp(client, Prop_Send, "m_iCurrentStance");
        if (input == MEASURE_SLIDE_FIRE && g_slideClip >= 0)
        {
            g_slideShots = g_slideClip - MeasureClip(weapon);
        }
        g_slidePhaseAt = now;
        if (input == MEASURE_SLIDE_GAP && g_slideFirstEnd < 0.0)
        {
            g_slideFirstEnd = now;
            g_measureStep = 3;
        }
        else
        {
            g_measureStep = 2;
        }
        return;
    }
    if (g_measureStep == 3)
    {
        if (now - g_slidePhaseAt >= g_tryPause[t])
        {
            float firstEnd = g_slideFirstEnd;
            MeasureSlideBegin(now, MEASURE_SLIDE_SECOND_SPRINT);
            g_slideFirstEnd = firstEnd;
        }
        return;
    }
    buttons |= INS_DUCK;
    if (now - g_slidePhaseAt < MEASURE_SLIDE_CROUCH_SECONDS)
    {
        return;
    }
    char gap[16] = "-1";
    if (g_slideFirstEnd >= 0.0)
    {
        Format(gap, sizeof(gap), "%.3f", g_slidePressAt - g_slideFirstEnd);
    }
    int aim = -1;
    if (input == MEASURE_SLIDE_FIRE)
    {
        aim = g_slideAimError <= MEASURE_SLIDE_AIM_DEGREES ? 1 : 0;
    }
    int shots = g_slideShots < 0 ? -1 : g_slideShots;
    if (input == MEASURE_SLIDE_FIRE && shots < 0)
    {
        // The weapon has no clip to count shots from: the try says nothing about fire.
        aim = -1;
    }
    LogToGame("mapgen_puppet measure slide map=%s uid=%d weapon=%s variant=%s ground=%s sprint=%.3f gap=%s slid=%d start_speed=%.1f end_speed=%.1f speeds=%s seconds=%.3f distance=%.1f eye=%.2f crouch_eye=%.2f stance_end=%d shots=%d aim=%d state=%s",
        map, uid, g_tryWeapon[t], MEASURE_SLIDE_VARIANTS[input], MEASURE_GROUNDS[g_tryGround[t]], g_slideSprintFor, gap,
        g_slideSlid ? 1 : 0, g_slideStartSpeed, g_slideEndSpeed, g_slideSpeeds, g_slideSeconds, g_slideDistance,
        g_slideMinEye, MeasureEyeHeight(client), g_slideStanceEnd, shots, aim, g_slideState[0] == '\0' ? "none" : g_slideState);
    MeasureNext(client);
}

// Seconds for a rack line: "-1" for a time the try does not have (below 0), else four decimals.
void MeasureRackSeconds(float seconds, char[] out, int size)
{
    if (seconds < 0.0)
    {
        strcopy(out, size, "-1");
        return;
    }
    Format(out, size, "%.4f", seconds);
}

// Whether `weapon` is the puppet's active weapon and can fire: m_flNextPrimaryAttack is at or before
// the game time and it does not reload.
bool MeasureRackReady(int client, int weapon)
{
    return GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") == weapon && WeaponReady(weapon) && !InReload(weapon);
}

// Presses fire in this command and notes the press: the clip, and the weapon_fire event to wait for.
void MeasureRackPress(int &buttons, int weapon, float now)
{
    buttons |= INS_ATTACK1;
    g_measureTriggerDown = true;
    if (g_rackPressAt < 0.0)
    {
        g_rackPressAt = now;
        g_rackClip = MeasureClip(weapon);
        g_measureFireAt = now;
        g_measureFiredAt = -1.0;
    }
}

// The game time of the shot after the press, -1 before it: the weapon_fire event, or a drop of the clip
// (a bolt or pump weapon drops its clip only when the trigger is let go).
float MeasureRackShot(int weapon, float now)
{
    if (g_rackPressAt < 0.0)
    {
        return -1.0;
    }
    if (g_measureFiredAt >= 0.0)
    {
        return g_measureFiredAt;
    }
    int clip = MeasureClip(weapon);
    return clip >= 0 && g_rackClip >= 0 && clip < g_rackClip ? now : -1.0;
}

// Draws `weapon` again: out of the inventory, back in and switched to. The draw starts the timed part.
void MeasureRackDraw(int client, int weapon, float now, bool again)
{
    if (again)
    {
        RemovePlayerItem(client, weapon);
        EquipPlayerWeapon(client, weapon);
    }
    MeasureLogStep(client, g_tryWeapon[g_measureTry], again ? "redraw" : "switch", MeasureSwitch(client, weapon));
    g_rackDrawAt = now;
    g_measureNextSwitch = now + MEASURE_SWITCH_SECONDS;
}

// Whether the map has a Security spawn zone (ins_spawnzone with TeamNum 2), and in `out` a point on the
// floor at its centre. A spawn zone of the team is where inventory_resupply refills a player.
bool MeasureResupplyZone(float out[3])
{
    int zone = -1;
    while ((zone = FindEntityByClassname(zone, "ins_spawnzone")) != -1)
    {
        if (GetEntProp(zone, Prop_Send, "m_iTeamNum") != SECURITY_TEAM)
        {
            continue;
        }
        float origin[3], mins[3], maxs[3];
        GetEntPropVector(zone, Prop_Data, "m_vecAbsOrigin", origin);
        GetEntPropVector(zone, Prop_Send, "m_vecMins", mins);
        GetEntPropVector(zone, Prop_Send, "m_vecMaxs", maxs);
        out[0] = origin[0] + (mins[0] + maxs[0]) / 2.0;
        out[1] = origin[1] + (mins[1] + maxs[1]) / 2.0;
        out[2] = origin[2] + mins[2] + 8.0;
        return true;
    }
    return false;
}

// The co-op resupply delay cvars (design/game-mechanics.md, "Resupply delay"). The checkpoint cfg makes
// the delay a flat 15 s, and a player who resupplied must wait that long before the next resupply. The
// game ignores a resupply in the delay, and the rack resupply tries resupply twice within seconds.
char MEASURE_RESUPPLY_DELAY_CVARS[][] = {
    "mp_player_resupply_coop_delay_base",
    "mp_player_resupply_coop_delay_max",
    "mp_player_resupply_coop_delay_penalty",
    "mp_player_resupply_delay_base",
    "mp_player_resupply_delay_max",
};

// Sets the resupply delay to 0 for the measurement, so that every inventory_resupply in a spawn zone
// refills. The resupply tries time the rack, not the delay. Logs each cvar that it set.
void MeasureNoResupplyDelay()
{
    for (int i = 0; i < sizeof(MEASURE_RESUPPLY_DELAY_CVARS); i++)
    {
        ConVar cvar = FindConVar(MEASURE_RESUPPLY_DELAY_CVARS[i]);
        if (cvar != null)
        {
            cvar.SetInt(0);
            LogToGame("mapgen_puppet measure_setting name=%s value=%d", MEASURE_RESUPPLY_DELAY_CVARS[i], cvar.IntValue);
        }
    }
}

// The round time of a measurement run, in game seconds. A co-op checkpoint round that runs out of time
// ends with an Insurgent win (900 game seconds by default), and the round restart that follows takes the
// round server down before the run is done. The game reads mp_roundtime when it enters preround
// (CINSRules::State_Enter_PREROUND keeps it as m_flRoundLength, which State_Enter_RND_RUNNING starts the
// timer from), so the value has to stand before the first preround. A run is cut off after 10 wall
// minutes (the builder's engine_run_seconds), 2,400 game seconds at the timescale of 4: an hour, the
// value tug2's test servers use (gg2_bot_smoke_suppress.md), outlasts every run.
#define MEASURE_ROUND_SECONDS 3600
bool g_measureRoundTimeHooked = false;

// In measurement mode, sets mp_roundtime to MEASURE_ROUND_SECONDS and keeps it there: a mode config or
// the playlist can set it again before a preround, and MeasureRoundTimeChanged puts it back. Lifts the
// cvar's upper bound so the value is not clamped. Logs the value it holds on a measure_setting line.
void MeasureHoldRoundTime()
{
    if (!Measuring())
    {
        return;
    }
    ConVar roundTime = FindConVar("mp_roundtime");
    if (roundTime == null)
    {
        SetupLog("mapgen_puppet measure_setting name=mp_roundtime value=missing");
        return;
    }
    if (!g_measureRoundTimeHooked)
    {
        roundTime.AddChangeHook(MeasureRoundTimeChanged);
        g_measureRoundTimeHooked = true;
    }
    roundTime.SetBounds(ConVarBound_Upper, false);
    roundTime.IntValue = MEASURE_ROUND_SECONDS;
    SetupLog("mapgen_puppet measure_setting name=mp_roundtime value=%d", roundTime.IntValue);
}

public void MeasureRoundTimeChanged(ConVar convar, const char[] oldValue, const char[] newValue)
{
    if (Measuring() && convar.IntValue != MEASURE_ROUND_SECONDS)
    {
        convar.IntValue = MEASURE_ROUND_SECONDS;
    }
}

// The supply points that a measurement puppet has to buy a kit: the value of mp_supply_token_base and
// mp_supply_token_bot_base in the checkpoint cfg (design/game-mechanics.md, "Supply points"). The round
// server of a build runs without that cfg, and the game refuses a buy that costs more than the supply
// left, so the kit tries and the resupply tries could buy only cheap weapons.
#define MEASURE_SUPPLY_TOKENS 120
char MEASURE_SUPPLY_CVARS[][] = {"mp_supply_token_base", "mp_supply_token_bot_base"};
// Whether the last MeasureBuy spent supply points: the game took the weapon into the kit.
bool g_measureBuySpent = false;

// Raises the supply cvars to MEASURE_SUPPLY_TOKENS for the measurement, for the kits given at a spawn.
// Logs each cvar that it set.
void MeasureSupplySettings()
{
    for (int i = 0; i < sizeof(MEASURE_SUPPLY_CVARS); i++)
    {
        ConVar cvar = FindConVar(MEASURE_SUPPLY_CVARS[i]);
        if (cvar != null && cvar.IntValue < MEASURE_SUPPLY_TOKENS)
        {
            cvar.SetInt(MEASURE_SUPPLY_TOKENS);
        }
        if (cvar != null)
        {
            LogToGame("mapgen_puppet measure_setting name=%s value=%d", MEASURE_SUPPLY_CVARS[i], cvar.IntValue);
        }
    }
}

// Sells the puppet's kit and gives it MEASURE_SUPPLY_TOKENS supply points to buy with. The buy
// (CPlayerInventory::PurchaseWeapon at 0x2b1373 of server_srv.so, sha256
// 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483) compares the weapon's cost with the inventory's available tokens (offset 8, read by
// GetAvailableTokens at 0x2ad390), the send prop m_nAvailableTokens that tug2's LoadoutSaverSlots.sp
// places at inventory +8. The received tokens (offset 12, m_nRecievedTokens, the game's own spelling,
// which gg2_supply.sp raises before a spawn) and the supply cvars count only at the next spawn, and the
// sale refunds into the available tokens. So the plugin raises the received tokens as gg2_supply.sp
// does and then the available tokens after the sale.
void MeasureSellKit(int client)
{
    if (GetEntProp(client, Prop_Send, "m_nRecievedTokens") < MEASURE_SUPPLY_TOKENS)
    {
        SetEntProp(client, Prop_Send, "m_nRecievedTokens", MEASURE_SUPPLY_TOKENS);
    }
    FakeClientCommand(client, "inventory_sell_all");
    if (GetEntProp(client, Prop_Send, "m_nAvailableTokens") < MEASURE_SUPPLY_TOKENS)
    {
        SetEntProp(client, Prop_Send, "m_nAvailableTokens", MEASURE_SUPPLY_TOKENS);
    }
}

// The theater id of weapon `classname`, 0 when the game cannot give it: the plugin gives the weapon,
// reads m_hWeaponDefinitionHandle (the id that tug2's LoadoutSaverSlots.sp reads off a held weapon and
// passes to inventory_buy_weapon) and removes the weapon again.
int MeasureWeaponId(int client, const char[] classname)
{
    int weapon = GivePlayerItem(client, classname);
    if (weapon == -1)
    {
        return 0;
    }
    int id = GetEntProp(weapon, Prop_Send, "m_hWeaponDefinitionHandle");
    RemovePlayerItem(client, weapon);
    AcceptEntityInput(weapon, "Kill");
    return id;
}

// Buys `classname` into the puppet's kit as a player does: inventory_buy_weapon with sub-slot -1 (the next
// free one) and fire mode -1 (tug2 LoadoutSaverSlots.sp). The game refuses a weapon the class cannot
// carry, a slot that is full or a weapon that costs more than the supply left. Returns the weapon's id,
// 0 when the game cannot give it. Logs the supply points left (m_nAvailableTokens, which tug2's
// LoadoutSaverSlots.sp reads around a buy) before and after the buy on a measure_buy line, and sets
// g_measureBuySpent when the buy spent points.
int MeasureBuy(int client, const char[] classname)
{
    g_measureBuySpent = false;
    int id = MeasureWeaponId(client, classname);
    if (id > 0)
    {
        int before = GetEntProp(client, Prop_Send, "m_nAvailableTokens");
        FakeClientCommand(client, "inventory_buy_weapon %d -1 0 -1", id);
        int after = GetEntProp(client, Prop_Send, "m_nAvailableTokens");
        g_measureBuySpent = after < before;
        LogToGame("mapgen_puppet measure_buy uid=%d weapon=%s id=%d available_before=%d available_after=%d",
            GetClientUserId(client), classname, id, before, after);
    }
    return id;
}

// The weapon of class `classname` the puppet holds, -1 when it holds none.
int MeasureOwned(int client, const char[] classname)
{
    char name[64];
    int slots = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
    for (int i = 0; i < slots; i++)
    {
        int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", i);
        if (weapon > 0 && IsValidEntity(weapon) && GetEntityClassname(weapon, name, sizeof(name)) && StrEqual(name, classname))
        {
            return weapon;
        }
    }
    return -1;
}

// Lists the puppet's weapons with a magazine (its firearms) into g_kitWeapons; returns how many.
int MeasureListKit(int client)
{
    g_kitCount = 0;
    int slots = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
    for (int i = 0; i < slots && g_kitCount < MEASURE_KIT_WEAPONS; i++)
    {
        int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", i);
        if (weapon > 0 && IsValidEntity(weapon) && MeasureMaxClip(weapon) > 0)
        {
            g_kitWeapons[g_kitCount++] = weapon;
        }
    }
    return g_kitCount;
}

// Resupplies the puppet as a player does: inventory_resupply (tug2 LoadoutSaver.sp and
// LoadoutSaverSlots.sp), which refills a player only in a resupply zone and gives back the kit bought.
// FakeClientCommand runs the command at once, so the kit is in hand when it returns.
void MeasureResupply(int client)
{
    FakeClientCommand(client, "inventory_resupply");
}

// The Security squad slot whose class can carry `weapon`, from mapgen_puppet_measure_classes
// ("weapon=squad:slot,..."). Returns false when the table does not list the weapon.
bool MeasureWeaponClass(const char[] weapon, int &squad, int &slot)
{
    char list[1024];
    char entries[MEASURE_MAX_WEAPONS][96];
    char parts[2][64];
    char place[2][16];
    g_measureClasses.GetString(list, sizeof(list));
    int count = ExplodeString(list, ",", entries, MEASURE_MAX_WEAPONS, sizeof(entries[]));
    for (int i = 0; i < count; i++)
    {
        TrimString(entries[i]);
        if (ExplodeString(entries[i], "=", parts, 2, sizeof(parts[])) == 2 && StrEqual(parts[0], weapon)
            && ExplodeString(parts[1], ":", place, 2, sizeof(place[])) == 2)
        {
            squad = StringToInt(place[0]);
            slot = StringToInt(place[1]);
            return true;
        }
    }
    return false;
}

// Gives the puppet the class of squad slot `squad`, `slot` as a player changes class: `joinsquad`
// (JoinSlot), then once the game confirms the slot, the kit with `inventory_confirm` and a respawn
// (ForceRespawn), because a class gives its kit at a spawn.
void MeasureJoinClass(int client, int squad, int slot, float now)
{
    JoinSlot(client, squad, slot);
    g_rackClassAt = now;
}

// One command of a rack try. Steps: 0 gets the weapon by the try's source, 1 picks a dropped weapon up,
// 2 to 4 fire it once before a pickup, a resupply or a redraw (wait until it can fire, tap, wait for the
// shot and until it can fire again), 10 times the drawn weapon until its shot and logs the rack line.
// A pickup try fires its weapon, drops it and picks it up; a resupply try buys its weapon into the kit,
// resupplies to get it, fires it and resupplies again.
void MeasureRackAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    int source = g_trySource[t];
    int input = g_tryVariant[t];
    if (g_measureStep == 0)
    {
        int given = -1;
        if (source == MEASURE_SOURCE_RESUPPLY)
        {
            if (!g_zoneFound)
            {
                MeasureFail(client, "no_resupply_zone");
                return;
            }
            char classes[8];
            g_measureClasses.GetString(classes, sizeof(classes));
            if (classes[0] != '\0')
            {
                // The puppet buys the weapon with a class that can carry it; no class can, no buy.
                int squad, slot, heldSquad, heldSlot;
                if (!MeasureWeaponClass(g_tryWeapon[t], squad, slot))
                {
                    MeasureFail(client, "not_in_kit");
                    return;
                }
                NetpropSquad(client, heldSquad, heldSlot);
                if ((heldSquad != squad || heldSlot != slot) && g_rackClassTry == t)
                {
                    // The try already changed class, and the game did not keep it.
                    MeasureFail(client, "class_change");
                    return;
                }
                if (heldSquad != squad || heldSlot != slot)
                {
                    g_rackClassTry = t;
                    MeasureJoinClass(client, squad, slot, now);
                    MeasureLogStep(client, g_tryWeapon[t], "class", squad * SLOT_SEARCH + slot);
                    g_measureStep = 20;
                    return;
                }
            }
            MeasureSellKit(client);
            if (MeasureBuy(client, g_tryWeapon[t]) == 0)
            {
                MeasureFail(client, "give");
                return;
            }
            MeasureResupply(client);
            given = MeasureOwned(client, g_tryWeapon[t]);
            MeasureLogStep(client, g_tryWeapon[t], "buy", given);
            if (given == -1)
            {
                // With other firearms in hand, the class did not take the weapon. With none, the game
                // refused the buy (no supply spent), or the resupply gave nothing.
                if (MeasureListKit(client) > 0)
                {
                    MeasureFail(client, "not_in_kit");
                }
                else
                {
                    MeasureFail(client, g_measureBuySpent ? "no_refill" : "buy_refused");
                }
                return;
            }
        }
        else
        {
            given = GivePlayerItem(client, g_tryWeapon[t]);
            MeasureLogStep(client, g_tryWeapon[t], "give", given);
            if (given == -1)
            {
                MeasureFail(client, "give");
                return;
            }
            if (GetEntPropEnt(given, Prop_Send, "m_hOwnerEntity") != client)
            {
                EquipPlayerWeapon(client, given);
            }
        }
        g_measureWeapon = EntIndexToEntRef(given);
        MeasureRackDraw(client, given, now, false);
        g_measureStep = source == MEASURE_SOURCE_GIVE && input != MEASURE_RACK_REDRAW ? 10 : 2;
        return;
    }
    if (g_measureStep == 20 || g_measureStep == 21)
    {
        // Step 20 waits for the game to confirm the new slot and respawns the puppet; step 21 waits until
        // it is alive and starts the try again from its teleport. A puppet that buys in the command it is
        // put back at the station is not yet in the resupply zone, and the resupply gives it nothing: the
        // settle every try starts with keeps it still at the station first, then step 0 buys.
        if (now - g_rackClassAt >= MEASURE_RACK_SECONDS)
        {
            MeasureFail(client, "class_change");
            return;
        }
        if (g_measureStep == 20 && SlotConfirmed(client))
        {
            FakeClientCommand(client, "inventory_confirm");
            if (!ForceRespawnPuppet(client))
            {
                MeasureFail(client, "no_respawn");
                return;
            }
            g_measureStep = 21;
        }
        else if (g_measureStep == 21 && IsPlayerAlive(client))
        {
            g_measureState = MEASURE_TELEPORT;
        }
        return;
    }
    int weapon = EntRefToEntIndex(g_measureWeapon);
    if (weapon == INVALID_ENT_REFERENCE)
    {
        MeasureFail(client, "weapon_gone");
        return;
    }
    if (g_measureStep == 1)
    {
        EquipPlayerWeapon(client, weapon);
        MeasureLogStep(client, g_tryWeapon[t], "pickup", weapon);
        MeasureRackDraw(client, weapon, now, false);
        g_rackPickedUp = true;
        g_measureStep = input == MEASURE_RACK_REDRAW ? 2 : 10;
        return;
    }
    if (now - g_rackDrawAt >= MEASURE_RACK_SECONDS)
    {
        MeasureFail(client, g_measureStep == 10 ? "no_shot" : "not_ready");
        return;
    }
    if (GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") != weapon && now >= g_measureNextSwitch)
    {
        MeasureLogStep(client, g_tryWeapon[t], "switch", MeasureSwitch(client, weapon));
        g_measureNextSwitch = now + MEASURE_SWITCH_SECONDS;
    }
    bool ready = MeasureRackReady(client, weapon);
    // The trigger goes down only when it was up in the command before, so every press is a rising edge.
    bool wasDown = g_measureTriggerDown;
    g_measureTriggerDown = false;
    if (g_measureStep == 2)
    {
        if (ready && !wasDown)
        {
            MeasureRackPress(buttons, weapon, now);
            g_measureStep = 3;
        }
        return;
    }
    if (g_measureStep == 3)
    {
        if (MeasureRackShot(weapon, now) >= 0.0)
        {
            g_measureStep = 4;
        }
        return;
    }
    if (g_measureStep == 4)
    {
        if (!ready)
        {
            return;
        }
        g_rackPressAt = -1.0;
        g_measureFireAt = -1.0;
        if (source == MEASURE_SOURCE_PICKUP && !g_rackPickedUp)
        {
            // A used weapon: fired once, then dropped and picked up in the next command.
            SDKHooks_DropWeapon(client, weapon, NULL_VECTOR, NULL_VECTOR);
            MeasureLogStep(client, g_tryWeapon[t], "drop", weapon);
            g_measureStep = 1;
            return;
        }
        if (source == MEASURE_SOURCE_RESUPPLY && !g_rackResupplied)
        {
            MeasureResupply(client);
            g_rackResupplied = true;
            int refilled = MeasureOwned(client, g_tryWeapon[t]);
            MeasureLogStep(client, g_tryWeapon[t], "resupply", refilled);
            if (refilled != -1)
            {
                LogToGame("mapgen_puppet measure_refill uid=%d weapon=%s before=%d after=%d clip=%d max_clip=%d",
                    GetClientUserId(client), g_tryWeapon[t], weapon, refilled, MeasureClip(refilled), MeasureMaxClip(refilled));
            }
            // The shot left the magazine one round short: a resupply that ran fills it, or gives the
            // kit again as a new weapon (another entity).
            if (refilled == -1 || (refilled == weapon && MeasureClip(refilled) < MeasureMaxClip(refilled)))
            {
                MeasureFail(client, "no_refill");
                return;
            }
            weapon = refilled;
            g_measureWeapon = EntIndexToEntRef(weapon);
            g_rackDrawAt = now;
            if (input == MEASURE_RACK_REDRAW)
            {
                // The redraw comes after the resupply and starts the timed part.
                MeasureRackDraw(client, weapon, now, true);
            }
            g_measureStep = 10;
            return;
        }
        MeasureRackDraw(client, weapon, now, true);
        g_measureStep = 10;
        return;
    }
    if (ready && g_rackReadyAt < 0.0)
    {
        g_rackReadyAt = now;
    }
    float shot = MeasureRackShot(weapon, now);
    if (shot >= 0.0)
    {
        char readyText[16], pressText[16], shotText[16];
        MeasureRackSeconds(g_rackReadyAt < 0.0 ? -1.0 : g_rackReadyAt - g_rackDrawAt, readyText, sizeof(readyText));
        MeasureRackSeconds(g_rackPressAt - g_rackDrawAt, pressText, sizeof(pressText));
        MeasureRackSeconds(shot - g_rackPressAt, shotText, sizeof(shotText));
        LogToGame("mapgen_puppet measure rack map=%s uid=%d weapon=%s source=%s variant=%s ready=%s press=%s shot=%s",
            map, uid, g_tryWeapon[t], MEASURE_RACK_SOURCES[source], MEASURE_RACK_VARIANTS[input], readyText, pressText, shotText);
        MeasureNext(client);
        return;
    }
    if (wasDown)
    {
        return;
    }
    if (input == MEASURE_RACK_FIRE || (ready && g_rackPressAt < 0.0))
    {
        // fire keeps pressing from the draw until the shot; wait and redraw tap once the weapon can fire.
        MeasureRackPress(buttons, weapon, now);
    }
}

// The pistols of the theater (design/game-mechanics.md, "Weapon numbers from the theater report"), the
// secondaries a kit try can buy. The game refuses the ones the puppet's class does not allow.
char MEASURE_SECONDARIES[][] = {"weapon_m9", "weapon_m45", "weapon_m1911", "weapon_makarov", "weapon_model10"};

// Buys the kit of the kit tries: every weapon of mapgen_puppet_measure_kit (or, when it is empty,
// mapgen_puppet_measure_weapons) in turn, after selling the kit the class gave, then the firearms of
// that kit again. The game keeps one weapon for each slot the class has room for and refuses the rest.
// The listed weapons are primaries, and the kit the class spawned with may hold no secondary, so the
// plugin also tries each pistol of MEASURE_SECONDARIES: the kit holds a firearm in every firearm slot
// that the class can fill.
void MeasureBuyKit(int client)
{
    char list[512];
    char weapons[MEASURE_MAX_WEAPONS][64];
    g_measureKitWeapons.GetString(list, sizeof(list));
    if (list[0] == '\0')
    {
        g_measureWeapons.GetString(list, sizeof(list));
    }
    int count = ExplodeString(list, ",", weapons, MEASURE_MAX_WEAPONS, sizeof(weapons[]));
    char held[MEASURE_KIT_WEAPONS][64];
    int owned = MeasureListKit(client);
    for (int k = 0; k < owned; k++)
    {
        GetEntityClassname(g_kitWeapons[k], held[k], sizeof(held[]));
    }
    MeasureSellKit(client);
    for (int w = 0; w < count; w++)
    {
        TrimString(weapons[w]);
        if (weapons[w][0] != '\0')
        {
            MeasureBuy(client, weapons[w]);
        }
    }
    for (int k = 0; k < sizeof(MEASURE_SECONDARIES); k++)
    {
        MeasureBuy(client, MEASURE_SECONDARIES[k]);
    }
    for (int k = 0; k < owned; k++)
    {
        MeasureBuy(client, held[k]);
    }
}

// The weapon slot of `weapon`: the bucket in which GetPlayerWeaponSlot finds it (the SourceMod call that
// tug2's LoadoutSaverSlots.sp reads slots 0, 1 and 3 with), or -1 when it is not the first of a bucket.
int MeasureWeaponSlot(int client, int weapon)
{
    for (int slot = 0; slot < 6; slot++)
    {
        if (GetPlayerWeaponSlot(client, slot) == weapon)
        {
            return slot;
        }
    }
    return -1;
}

// Logs each firearm of the kit that the kit try racks, with its weapon slot (MeasureWeaponSlot), on a
// measure_equip_step line with step kit_slot_N.
void MeasureLogKit(int client)
{
    char weapon[64], step[32];
    for (int k = 0; k < g_kitCount; k++)
    {
        GetEntityClassname(g_kitWeapons[k], weapon, sizeof(weapon));
        Format(step, sizeof(step), "kit_slot_%d", MeasureWeaponSlot(client, g_kitWeapons[k]));
        MeasureLogStep(client, weapon, step, g_kitWeapons[k]);
    }
}

// Starts racking the listed kit: switches to its first weapon.
void MeasureKitStart(int client, float now)
{
    g_kitIndex = 0;
    MeasureSwitch(client, g_kitWeapons[0]);
    g_measureNextSwitch = now + MEASURE_SWITCH_SECONDS;
    g_measureStep = 1;
}

// One command of a kit try. Step 0 buys the kit in the spawn zone. For source spawn it forces a respawn
// and step 2 waits until the puppet is alive with its firearms; for source resupply it removes the
// weapons and resupplies. The time runs from the respawn or the resupply. Step 1 waits until each
// firearm can fire and switches to the next.
void MeasureKitAct(int client, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    if (g_measureStep == 0)
    {
        if (!g_zoneFound)
        {
            MeasureFail(client, "no_resupply_zone");
            return;
        }
        MeasureBuyKit(client);
        g_kitStart = now;
        if (g_trySource[t] == MEASURE_SOURCE_SPAWN)
        {
            if (!ForceRespawnPuppet(client))
            {
                MeasureFail(client, "no_respawn");
                return;
            }
            g_measureStep = 2;
            return;
        }
        MeasureStripWeapons(client);
        MeasureResupply(client);
        if (MeasureListKit(client) == 0)
        {
            MeasureFail(client, "no_refill");
            return;
        }
        MeasureLogKit(client);
        MeasureKitStart(client, now);
        return;
    }
    if (g_measureStep == 2)
    {
        if (now - g_kitStart >= MEASURE_RACK_SECONDS)
        {
            MeasureFail(client, "no_kit");
            return;
        }
        if (IsPlayerAlive(client) && MeasureListKit(client) > 0)
        {
            MeasureLogKit(client);
            MeasureKitStart(client, now);
        }
        return;
    }
    if (now - g_kitStart >= MEASURE_RACK_SECONDS * float(g_kitCount))
    {
        MeasureFail(client, "kit_timeout");
        return;
    }
    int weapon = g_kitWeapons[g_kitIndex];
    if (!IsValidEntity(weapon))
    {
        MeasureFail(client, "weapon_gone");
        return;
    }
    if (!MeasureRackReady(client, weapon))
    {
        if (GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") != weapon && now >= g_measureNextSwitch)
        {
            MeasureSwitch(client, weapon);
            g_measureNextSwitch = now + MEASURE_SWITCH_SECONDS;
        }
        return;
    }
    g_kitIndex++;
    if (g_kitIndex < g_kitCount)
    {
        MeasureSwitch(client, g_kitWeapons[g_kitIndex]);
        g_measureNextSwitch = now + MEASURE_SWITCH_SECONDS;
        return;
    }
    LogToGame("mapgen_puppet measure rack_kit map=%s uid=%d kit=class source=%s weapons=%d seconds=%.4f",
        map, uid, MEASURE_RACK_SOURCES[g_trySource[t]], g_kitCount, now - g_kitStart);
    MeasureNext(client);
}

// Reads the aim-distance offsets of MEASURE_AIM_RANGE_FILE and finds each wall the file names, with
// its centre, and hooks its bullet damage. A line whose wall the map lacks, or past the limits, is
// left out; the measure_aim_range line says what was read.
void MeasureLoadAimRange()
{
    g_rangeWalls = 0;
    char path[PLATFORM_MAX_PATH];
    BuildPath(Path_SM, path, sizeof(path), MEASURE_AIM_RANGE_FILE);
    File file = OpenFile(path, "r");
    if (file == null)
    {
        LogToGame("mapgen_puppet measure_aim_range walls=0 shots=0 file=none");
        return;
    }
    char line[96];
    char parts[3][32];
    int shots = 0;
    while (shots < MEASURE_AIM_RANGE_SHOTS && file.ReadLine(line, sizeof(line)))
    {
        TrimString(line);
        if (ExplodeString(line, " ", parts, sizeof(parts), sizeof(parts[])) != 3)
        {
            continue;
        }
        int distance = StringToInt(parts[0]);
        int wall = g_rangeWalls - 1;
        if (wall < 0 || g_rangeDistance[wall] != distance)
        {
            if (g_rangeWalls >= MEASURE_AIM_RANGE_WALLS || !MeasureAimRangeWall(g_rangeWalls, distance))
            {
                continue;
            }
            wall = g_rangeWalls;
            g_rangeFirst[wall] = shots;
            g_rangeCount[wall] = 0;
            g_rangeWalls++;
        }
        g_rangeOffset[shots][0] = StringToFloat(parts[1]);
        g_rangeOffset[shots][1] = StringToFloat(parts[2]);
        g_rangeCount[wall]++;
        shots++;
    }
    delete file;
    LogToGame("mapgen_puppet measure_aim_range walls=%d shots=%d file=read", g_rangeWalls, shots);
}

// Finds the func_breakable measure_aim_range_<distance> as wall `index`: its centre, its reference, and
// the hook of its bullet damage. False when the map has no such wall.
bool MeasureAimRangeWall(int index, int distance)
{
    char wanted[64];
    Format(wanted, sizeof(wanted), "%s%d", MEASURE_AIM_RANGE_PREFIX, distance);
    int entity = -1;
    char name[64];
    while ((entity = FindEntityByClassname(entity, "func_breakable")) != -1)
    {
        GetEntPropString(entity, Prop_Data, "m_iName", name, sizeof(name));
        if (!StrEqual(name, wanted))
        {
            continue;
        }
        float origin[3];
        float mins[3];
        float maxs[3];
        GetEntPropVector(entity, Prop_Data, "m_vecAbsOrigin", origin);
        GetEntPropVector(entity, Prop_Send, "m_vecMins", mins);
        GetEntPropVector(entity, Prop_Send, "m_vecMaxs", maxs);
        for (int i = 0; i < 3; i++)
        {
            g_rangeCentre[index][i] = origin[i] + (mins[i] + maxs[i]) / 2.0;
        }
        g_rangeDistance[index] = distance;
        g_rangeWall[index] = EntIndexToEntRef(entity);
        SDKUnhook(entity, SDKHook_OnTakeDamagePost, MeasureAimRangeDamage);
        SDKHook(entity, SDKHook_OnTakeDamagePost, MeasureAimRangeDamage);
        return true;
    }
    return false;
}

// The names of `names` that the comma-separated value of `convar` lists, as flags in `chosen`.
void MeasureAimRangeChosen(ConVar convar, const char[][] names, int count, bool[] chosen)
{
    char text[64];
    char parts[4][16];
    convar.GetString(text, sizeof(text));
    int listed = ExplodeString(text, ",", parts, sizeof(parts), sizeof(parts[]));
    for (int i = 0; i < count; i++)
    {
        chosen[i] = false;
    }
    for (int i = 0; i < listed; i++)
    {
        TrimString(parts[i]);
        int index = IndexOf(parts[i], names, count);
        if (index >= 0)
        {
            chosen[index] = true;
        }
    }
}

// One try per wall and mode of the aim-distance test with `weapon`, at measure_aim_range: for each wall,
// the chosen stances in STANCE_NAMES order, each with the chosen speeds in MEASURE_AIM_SPEEDS order, each
// with hip fire, then iron sights, each at the chosen suppression levels in MEASURE_AIM_LEVELS order (one
// try that holds no level when none is chosen).
void MeasureAddAimRange(const char[] weapon)
{
    float station[3];
    if (!MeasureStation("measure_aim_range", station))
    {
        return;
    }
    if (g_measureBurst.BoolValue)
    {
        // A burst try is standing, still, hip fire, with no held level: MEASURE_BURST_TRIES for each wall,
        // each after the settle of a try, so that the recoil of the burst before is gone.
        for (int wall = 0; wall < g_rangeWalls; wall++)
        {
            for (int again = 0; again < MEASURE_BURST_TRIES; again++)
            {
                int before = g_measureTries;
                MeasureAdd(MEASURE_WALL, station, 0, 0, weapon);
                if (g_measureTries > before)
                {
                    g_tryView[before] = wall;
                    g_tryRange[before] = true;
                    g_tryBurst[before] = true;
                }
            }
        }
        return;
    }
    char sightNames[][] = {"0", "1"};
    bool stances[3];
    bool speeds[3];
    bool sights[2];
    bool levels[3];
    MeasureAimRangeChosen(g_measureAimLevels, MEASURE_AIM_LEVELS, sizeof(MEASURE_AIM_LEVELS), levels);
    bool anyLevel = false;
    for (int level = 0; level < sizeof(levels); level++)
    {
        anyLevel = anyLevel || levels[level];
    }
    MeasureAimRangeChosen(g_measureAimStances, STANCE_NAMES, sizeof(STANCE_NAMES), stances);
    MeasureAimRangeChosen(g_measureAimSpeeds, MEASURE_AIM_SPEEDS, sizeof(MEASURE_AIM_SPEEDS), speeds);
    MeasureAimRangeChosen(g_measureAimSights, sightNames, sizeof(sightNames), sights);
    for (int wall = 0; wall < g_rangeWalls; wall++)
    {
        for (int stance = 0; stance < sizeof(stances); stance++)
        {
            for (int speed = 0; speed < sizeof(speeds); speed++)
            {
                for (int sight = 0; sight < sizeof(sights); sight++)
                {
                    if (!stances[stance] || !speeds[speed] || !sights[sight])
                    {
                        continue;
                    }
                    for (int level = anyLevel ? 0 : -1; level < sizeof(levels); level++)
                    {
                        if (level >= 0 && !levels[level])
                        {
                            continue;
                        }
                        int before = g_measureTries;
                        MeasureAdd(MEASURE_WALL, station, 0, stance, weapon);
                        if (g_measureTries > before)
                        {
                            g_tryView[before] = wall;
                            g_tryRange[before] = true;
                            g_tryAimSpeed[before] = speed;
                            g_tryAimSights[before] = sight == 1;
                            g_tryAimLevel[before] = level >= 0 ? StringToFloat(MEASURE_AIM_LEVELS[level]) : -1.0;
                        }
                        if (level < 0)
                        {
                            break;
                        }
                    }
                }
            }
        }
    }
}

// The stance the player is in (STANCE_NAMES order), stand for a value outside it.
int MeasureAimRangeStance(int client)
{
    int stance = GetEntProp(client, Prop_Send, "m_iCurrentStance");
    return stance >= 0 && stance < sizeof(STANCE_NAMES) ? stance : 0;
}

// Whether `client` is the measuring puppet in a running aim-distance try, whose commands get their own
// random seed (CommandSeed) so that each shot draws its own spread.
bool MeasureAimRangeSeeds(int client)
{
    return Measuring() && client == g_measureClient && g_measureState != MEASURE_DONE
        && g_measureTry < g_measureTries && g_tryRange[g_measureTry];
}

// Whether the player's iron sights are up.
bool MeasureAimRangeSights(int client)
{
    return (GetEntProp(client, Prop_Send, "m_iPlayerFlags") & MEASURE_AIM_SIGHTS_FLAG) != 0;
}

// Whether the running aim-distance try may shoot: the player is in its stance with the sights as its
// mode wants them.
bool MeasureAimRangeReady(int client)
{
    int t = g_measureTry;
    return GetEntProp(client, Prop_Send, "m_iCurrentStance") == g_tryVariant[t]
        && MeasureAimRangeSights(client) == g_tryAimSights[t];
}

// The inputs of the mode of a command of an aim-distance try: the sights held for iron sights and,
// once the try acts, the strafe of a moving try, which turns back when the puppet is more than
// MEASURE_AIM_RANGE_STRAFE units to the side of the station it strafes to. The side is measured along
// the right of the view toward the wall.
void MeasureAimRangeMove(int client, int &buttons, float vel[3])
{
    int t = g_measureTry;
    if (g_tryAimLevel[t] >= 0.0)
    {
        SuppressionSetLevel(client, g_tryAimLevel[t]);
    }
    buttons &= ~(MEASURE_AIM_INPUT | INS_WALK_SLOW | INS_SPRINT);
    if (g_tryAimSights[t])
    {
        buttons |= MEASURE_AIM_INPUT;
    }
    if (g_tryAimSpeed[t] == MEASURE_AIM_STILL || g_measureState != MEASURE_ACT)
    {
        g_rangeSide = 1;
        return;
    }
    float origin[3];
    GetClientAbsOrigin(client, origin);
    float yaw = DegToRad(g_rangeView[1]);
    float side = (origin[0] - g_tryStation[t][0]) * Sine(yaw) - (origin[1] - g_tryStation[t][1]) * Cosine(yaw);
    if (side * g_rangeSide > MEASURE_AIM_RANGE_STRAFE)
    {
        g_rangeSide = -g_rangeSide;
    }
    vel[1] = g_rangeSide * MOVE_INPUT;
    buttons |= g_rangeSide > 0 ? INS_RIGHT : INS_LEFT;
    if (g_tryAimSpeed[t] == MEASURE_AIM_WALK)
    {
        buttons |= INS_WALK_SLOW;
    }
}

// The view of a command of an aim-distance try: from the eye toward the centre of the try's wall
// (kept in g_rangeView), turned by the offset of the next shot once the try acts.
void MeasureAimRangeView(int client, float angles[3])
{
    int t = g_measureTry;
    int wall = g_tryView[t];
    float eye[3];
    float toward[3];
    GetClientEyePosition(client, eye);
    SubtractVectors(g_rangeCentre[wall], eye, toward);
    GetVectorAngles(toward, g_rangeView);
    if (g_rangeView[0] > 180.0)
    {
        g_rangeView[0] -= 360.0;
    }
    angles[0] = g_rangeView[0];
    angles[1] = g_rangeView[1];
    if (g_measureState == MEASURE_ACT && !g_tryBurst[t] && g_measureShots < g_rangeCount[wall])
    {
        int shot = g_rangeFirst[wall] + g_measureShots;
        angles[0] += g_rangeOffset[shot][1];
        angles[1] += g_rangeOffset[shot][0];
    }
}

// A bullet of the measuring puppet on the wall of the running aim-distance try: one aim_range line with
// the wall's distance, the offset of the shot (the shot count rises only after the command), the view
// toward the wall's centre that the offset turned from, and the stance, speed and sights of the press.
public void MeasureAimRangeDamage(int victim, int attacker, int inflictor, float damage, int damagetype, int weapon,
    const float damageForce[3], const float damagePosition[3], int damagecustom)
{
    if ((damagetype & MEASURE_BULLET_DAMAGE) == 0 || attacker != g_measureClient || g_measureState != MEASURE_ACT)
    {
        return;
    }
    int t = g_measureTry;
    // A free burst does not aim at the wall after its first round, so its impacts say nothing about spread.
    if (!g_tryRange[t] || ViewKickTry(t))
    {
        return;
    }
    int wall = g_tryView[t];
    if (EntRefToEntIndex(g_rangeWall[wall]) != victim
        || g_measureShots >= (g_tryBurst[t] ? MEASURE_BURST_SHOTS : g_rangeCount[wall]))
    {
        return;
    }
    // A burst fires at the centre of the wall: it has no offset, and its own line has the number of the round.
    int shot = g_rangeFirst[wall] + g_measureShots;
    float drawn[2];
    if (!g_tryBurst[t])
    {
        drawn[0] = g_rangeOffset[shot][0];
        drawn[1] = g_rangeOffset[shot][1];
    }
    float eye[3];
    GetClientEyePosition(attacker, eye);
    // The held level goes on its own line, before the mode line: a reader that does not know it skips it,
    // and the mode line stays right before the shot's line.
    if (g_tryAimLevel[t] >= 0.0)
    {
        LogToGame("mapgen_puppet aim_range_level level=%.1f", g_tryAimLevel[t]);
    }
    // The mode goes on its own line, before the aim_range line it belongs to: a reader that knows only
    // the aim_range line skips it and still reads the shot.
    if (g_tryBurst[t])
    {
        // Before the mode line, like the level line: a reader of the aim_range lines skips it. The round
        // number counts from 1 (g_measureShots rises only after the command).
        LogToGame("mapgen_puppet aim_burst weapon=%s distance=%d shot=%d tick=%d", g_tryWeapon[t], g_rangeDistance[wall],
            g_measureShots + 1, GetGameTickCount());
    }
    LogToGame("mapgen_puppet aim_range_mode stance=%s speed=%.1f sights=%d",
        STANCE_NAMES[g_rangeFireStance], g_rangeFireSpeed, g_rangeFireSights);
    LogToGame("mapgen_puppet aim_range uid=%d weapon=%s distance=%d drawn=%.3f,%.3f pos=%.2f,%.2f,%.2f eye=%.2f,%.2f,%.2f view=%.2f,%.2f t=%.2f",
        GetClientUserId(attacker), g_tryWeapon[t], g_rangeDistance[wall], drawn[0], drawn[1],
        damagePosition[0], damagePosition[1], damagePosition[2], eye[0], eye[1], eye[2], g_rangeView[0], g_rangeView[1],
        RoundTime());
    // The eye at the press, before the command moved the puppet: with the eye at the strike it gives
    // the step a moving puppet took. It has a line of its own, after the shot's line: a reader that
    // does not know it skips it.
    LogToGame("mapgen_puppet aim_range_fire eye=%.2f,%.2f,%.2f", g_rangeFireEye[0], g_rangeFireEye[1], g_rangeFireEye[2]);
    LogToGame("mapgen_puppet aim_range_tick weapon=%s distance=%d fire_tick=%d tick=%d",
        g_tryWeapon[t], g_rangeDistance[wall], g_rangeFireTick, GetGameTickCount());
}
