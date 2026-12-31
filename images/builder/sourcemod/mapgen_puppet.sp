// mapgen_puppet: Security players driven by an external brain.
//
// The plugin adds mapgen_puppet_count fake clients to Security and mapgen_puppet_insurgent_count to
// the Insurgents, and drives them every tick through
// OnPlayerRunCmd. Fake clients made by CreateFakeClient are not NextBots, so the game runs no bot
// behaviour on them and does not overwrite their input. The engine also runs no user command for a
// fake client on its own: no network client sends one, so OnPlayerRunCmd would never run. Each game
// frame the plugin therefore queues one user command for each living puppet with
// CBasePlayer::ProcessUsercmds, the call the game's NextBot players use to feed their own commands.
// The player's PhysicsSimulate runs it through PlayerRunCommand in the same tick, so the game's own
// movement and weapon code acts on it. The command the plugin passes is zero except its command
// number and tick (the first two fields after the vtable pointer, as in every Source engine
// CUserCmd); OnPlayerRunCmd then sets the move input, view angles and buttons from the brain's
// command through SourceMod, which knows the game's CUserCmd layout. Every 0.1 game seconds the plugin POSTs the
// puppets' observations as one JSON document to mapgen_puppet_url (the brain, an HTTP server on
// 127.0.0.1 in the round server's pod) and applies the commands it gets back. HTTP and JSON come
// from the sm-ripext extension, which tug2's Dockerfile installs the same way. The protocol is in
// docs/dev/puppet-protocol.md; mapgen.build.puppet_protocol is its Python side.
//
// A planted charge: mapgen_director in charge-only mode calls the global forward
// MapgenDirector_OnChargePlanted with the cache's position, the blast radius and the fuse. The
// plugin keeps them and sends them as the request's `charge` until the cache is destroyed (the
// object_destroyed event), the round restarts, or CHARGE_GRACE seconds after the fuse, so the brain
// sends the puppets out of the blast. The receiving public function follows tug2's gg2_stats2.sp
// (Stats_OnRevive, the forward of bm2_respawn.sp).
//
// When an answer is late or missing, a puppet keeps its last command; after STALE_SECONDS of game
// time with no good answer it stops and ceases fire, keeping its stance and aim. Only one request
// is in flight at a time; a step that comes while one is in flight is skipped. A command for a
// player that is not a puppet is skipped and does not make the answer bad, so a brain may answer
// for more players than there are puppets.
//
// Once per game second the plugin logs, for each puppet, the command it holds, how many user
// commands it queued, what OnPlayerRunCmd last set (buttons, move input, view angles) and how often
// it ran in that second, and the velocity and view angles read back after the last command ran.
// It logs from a timer, not from OnPlayerRunCmd, so the line also shows a puppet whose user
// commands the engine never runs.
//
// The view turns so that the barrel, not the view, points at the aim target: free aim and sway hold
// the barrel a few degrees off the view, and the bullets follow the barrel (SteerBarrel). It turns at
// most the smaller of mapgen_puppet_turn_rate and the theater's turn limit for the puppet's state
// (mapgen_puppet_turn_limit_<state>: standing, crouching, prone, sprinting or crawling) degrees per game
// second, as the simulator's motor turns (TurnStep), so it never snaps; with no aim target it
// turns toward the wished move. A new target, or one that comes back into sight, is turned to only
// mapgen_puppet_reaction_time game seconds later, and the view aims at where the target was
// mapgen_puppet_tracking_lag game seconds ago, plus the decision steps that mapgen_puppet_decision_noise
// holds the aim back by (DrawDecisionLag), as the simulator holds back its scripted aim. The brain draws the aim error for each target. OnPlayerRunCmd writes the view to the
// player as well as to the user command, and converts the wished move into the command's forward and
// side input in the frame of that view. A puppet fires only at a living enemy whose eyes it sees.
// A wished move that leaves the puppet still for STUCK_SECONDS makes it jump and step aside for
// RECOVER_SECONDS (mapgen_puppet stuck line); mapgen.build.puppet_level0 has the Python form.
//
// With mapgen_puppet_measure 1 the plugin talks to no brain: one puppet runs the engine
// measurements of mapgen_measure.inc instead.
//
// A command may carry a level-0 intent (mapgen.sim.intent). The plugin then runs level 0 itself in
// every tick, between the brain's 10 Hz answers, as mapgen.sim.kinematics does in the simulator:
// walk to a point at the asked speed, cut to the game's speed; the primitives pie_corner, peek and
// strafe_shoot, with the simulator's constants; and smooth aim, which turns to a new aim target only
// mapgen_puppet_reaction_time after the plugin first holds it in sight, then at most the turn rate so that the barrel
// points at the target plus the aim error the brain drew for it, and fires only with the barrel
// within FIRE_CONE degrees of the target. mapgen.build.puppet_level0 is the Python form of this aim. A command without an
// intent runs as before.
//
// The code is split by topic: mapgen_seating.inc makes the puppets and seats them on a team and in a
// squad slot, and mapgen_drive.inc drives them every tick. Each is included where its code stood.
//
// A puppet is a fake client to the engine (IsFakeClient is true), so mapgen_telemetry logs its
// position like any bot's. But CreateFakeClient does not set FL_FAKECLIENT in m_fFlags, which is what
// CBasePlayer::IsBot reads, so the game's rules treat a puppet as a person. The plugin must not set
// that flag: the bullets of a bot follow its aim punch, those of a puppet do not, and the simulator
// trains for the second. LogBotFlag logs the answer, and the engine check fails when it is yes.
//
// Button bits are Insurgency's, not the Source SDK's: they come from tug2's
// plugins/sourcemod/scripting/include/insurgencydy.inc (INS_ATTACK1, INS_DUCK, INS_PRONE,
// INS_FORWARD, INS_BACKWARD, INS_LEFT, INS_RIGHT, INS_JUMP, INS_RELOAD). m_iCurrentStance is 2 when prone, as tug2's
// gg2_burn.sp reads it. ForceRespawn comes from mapgen_director.games.txt, as mapgen_director uses it.

#include <sourcemod>
#include <sdktools>
#include <sdkhooks>
#include <profiler>
#include <dhooks>
#include <ripext>

#pragma semicolon 1
#pragma newdecls required

#define WIRE_SCHEMA_VERSION 2
#define INTENT_SCHEMA_VERSION 1
#define SECURITY_TEAM 2
#define INSURGENT_TEAM 3
#define MAX_PUPPETS 32
#define DECISION_STEP 0.1
// The states whose theater turn limit applies to the view, in the simulator motor's names (TurnStep).
#define TURN_STAND 0
#define TURN_CROUCH 1
#define TURN_PRONE 2
#define TURN_SPRINT 3
#define TURN_CRAWL 4
#define TURN_STATES 5
// A prone puppet faster than this, in units per second, crawls; a player lying still reads a small speed.
#define CRAWL_SPEED 1.0
#define STALE_SECONDS 1.0
#define EVENT_SECONDS 1.0
#define EVENTS_KEPT 8
// Game seconds after a charge's fuse ends that the plugin still reports it, for a blast that is late.
#define CHARGE_GRACE 2.0
#define ARRIVE_DISTANCE 16.0
#define MOVE_INPUT 400.0
#define STANCE_CROUCH 1
#define STANCE_PRONE 2
#define CREATE_RETRY 1.0
// Game seconds a puppet may take to enter the game before the plugin kicks it and makes it again.
#define PUPPET_JOIN_SECONDS 5.0
#define DIAGNOSTIC_SECONDS 1.0
// g_botFlag before the first line, and the answer when the gamedata gives no CBasePlayer::IsBot.
#define BOT_FLAG_UNLOGGED -2
#define BOT_FLAG_UNKNOWN -1
#define FAILURE_LOG_SECONDS 1.0
// Bounds of the search for a free squad slot. A theater has fewer squads and slots; a slot it does
// not have is refused, and the next attempt tries the next one.
#define SQUAD_SEARCH 4
#define SLOT_SEARCH 8
// Bytes of the user command passed to ProcessUsercmds: more than any Source engine CUserCmd, so the
// game's copy reads only zeroes past the fields the plugin sets. The byte offsets of its command
// number and tick count follow the vtable pointer of the 32-bit server.
#define USERCMD_BYTES 1024
#define USERCMD_COMMAND_NUMBER 4
#define USERCMD_TICK_COUNT 8
// Insurgency's CUserCmd carries the unit direction the bullets leave along (aimdirection), right after
// the view angles: the vtable pointer, command_number, tick_count, QAngle viewangles, Vector
// aimdirection (alliedmodders/hl2sdk, branch insurgency, game/shared/usercmd.h). A network client
// fills it; a zero vector fires every bullet along world +x, whatever the view.
#define USERCMD_AIM_DIRECTION 24
// Further on come the free-aim and muzzle fields: after buttons (48), impulse, weaponselect,
// weaponsubtype, random_seed, mousedx and mousedy, hasbeenpredicted (72), headangles (76) and
// headoffset (88): QAngle freeaimangles (100), QAngle muzzleangles (112), Vector muzzleposition (124).
// CINSWeapon::FindMuzzle without eye data gave the eye and +x for a puppet: muzzleposition reads as an
// offset from the eye and muzzleangles as the bullets' angles, both zero in a command the plugin queues.
#define USERCMD_MUZZLE_ANGLES 112
// random_seed (64) seeds the spread draw of the shot (SharedRandomFloat). The server's
// ReadUsercmd (server_srv.so, sha256 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483,
// 0x366709) sets it for each network command to MD5_PseudoRandom(command_number) & 0x7fffffff and
// stores it at this offset; a command of an aim-distance try does the same, so each shot draws its own spread.
#define USERCMD_RANDOM_SEED 64

// The two settings that CServerGameClients::ClientSettingsChanged (0x470960) reads from a client, one byte each
// in the player: whether the client predicts its weapons and whether it wants lag compensation. CINSPlayer::
// UpdateRecoilKick (0x285d10) and IncrementRecoil (0x287d60) leave the view kick of a shot to the client when
// both are set. A puppet has both set and no client, so its view would never move (HoldServerKick).
#define PLAYER_LAG_COMPENSATION 0xf69
#define PLAYER_PREDICT_WEAPONS 0xf6a

#define INS_ATTACK1 (1 << 0)
#define INS_DUCK (1 << 2)
#define INS_PRONE (1 << 3)
#define INS_FORWARD (1 << 4)
#define INS_BACKWARD (1 << 5)
#define INS_LEFT (1 << 9)
#define INS_RIGHT (1 << 10)
#define INS_JUMP (1 << 1)
#define INS_RELOAD (1 << 11)
#define INS_FIREMODE (1 << 12)
#define INS_SPRINT (1 << 15)
// The lean buttons, read from server_srv.so (sha256 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483):
// CINSNextBot::PressLeanLeftButton (0x733b00) ors 0x2000 into the bot's buttons and
// CINSNextBot::PressLeanRightButton (0x733a40) ors 0x4000. They are button bits, not offsets, so the
// plugin does not check the library when it loads.
#define INS_LEAN_LEFT (1 << 13)
#define INS_LEAN_RIGHT (1 << 14)
// CINSWeapon::ItemPostFrame toggles the bipod on this button.
#define INS_BIPOD (1 << 17)

#define MOVE_POINT -1
#define AIM_NONE 0
#define AIM_AGENT 1
#define AIM_POINT 2

// Level 0 of intents, the same values as mapgen.sim.limits and mapgen.sim.kinematics.
// The eye positions kept for each player, one per game frame: enough for a tracking lag of one second
// at 64 ticks per second, as mapgen.build.puppet_level0.TargetHistory keeps them.
#define HISTORY_TICKS 64
#define FIRE_CONE 5.0
// The barrel offset estimate, as mapgen.build.puppet_level0: each tick it moves OFFSET_GAIN of the way
// toward the offset read from the game and stays within MAX_BARREL_OFFSET degrees, the free-aim
// deadzone. A barrel read more than BARREL_TRUST degrees off the view is not free aim, and one more
// than BARREL_TRUST degrees off the aimed point resets the estimate. The view pitch stays within
// PITCH_LIMIT degrees.
#define OFFSET_GAIN 0.25
#define MAX_BARREL_OFFSET 10.0
#define BARREL_TRUST 30.0
#define PITCH_LIMIT 89.0
// The bits of mapgen_puppet_fire_angles: the eye-angle netprops and the view model, which a network
// client's commands keep in step with its view. They do not set the bullets' direction, which is the
// command's aim direction (USERCMD_AIM_DIRECTION).
#define FIRE_ANGLES_EYE_PROP 1
#define FIRE_ANGLES_VIEWMODEL 2
// The puppet fires only when the barrel, read in the same tick, points within FireCone degrees of the
// target: the angle that half a body (TARGET_HALF_WIDTH units) covers at the range, as
// mapgen.build.puppet_level0.fire_cone, never wider than FIRE_CONE and never narrower than
// MIN_FIRE_CONE, which sway alone can reach.
#define TARGET_HALF_WIDTH 16.0
#define MIN_FIRE_CONE 1.5
// After a new aim target the plugin logs one steer line per tick for this many game seconds, so a check
// sees the barrel error shrink from tick to tick while the view turns onto the target.
#define STEER_LOG_SECONDS 0.5
#define MAX_SPEED 170.0
#define MAX_CROUCH_SPEED 108.0
#define SPRINT_INPUT 288.0
#define CORNER_RADIUS 60.0
#define PIE_SWEEP 90.0
#define PEEK_OFFSET 40.0
#define PEEK_HOLD 0.4
#define STRAFE_PERIOD 0.6
#define STRAFE_SPEED_FACTOR 0.5
// Stuck detection and recovery, the same values as mapgen.build.puppet_level0.
#define STUCK_SPEED 20.0
#define STUCK_SECONDS 1.0
#define RECOVER_SECONDS 0.5
// Line of fire, the same values as mapgen.build.puppet_level0: a teammate closer than this many units
// to the line from the eye to the target, before the target, blocks the shot; that of a gun whose round is more
// than one pellet is wider.
#define LINE_OF_FIRE_RADIUS 32.0
#define SHOTGUN_LINE_OF_FIRE_RADIUS 64.0
// A puppet that a teammate blocked holds fire until every teammate is this many units further from the
// shot than the radius, so a teammate at the edge of the radius does not let it fire every other tick.
#define LINE_OF_FIRE_RELEASE_MARGIN 32.0
// The sight check before a shot traces to the target's eyes and to its chest, this share of the way
// from its feet up to its eyes, and runs each trace this many units past the point, so the ray goes
// into the hitbox around it instead of ending at the point.
#define CHEST_HEIGHT_SHARE 0.7
#define SHOT_TRACE_OVERSHOOT 16.0
// How far the line of fire of a puppet that fires along its view goes when no wall and no enemy ends it.
#define VIEW_LINE_LENGTH 8192.0
// The hit logging level the plugin holds: 3 makes the game log an `attacked` line for each hit.
#define LOG_DETAIL 3
// The plugin's own cost per call, summed over COST_SECONDS of game time into a fixed histogram of
// COST_BINS bins COST_BIN_US microseconds wide; a call past the last bin counts in COST_BINS.
#define COST_SECONDS 10.0
#define COST_BINS 2000
#define COST_BIN_US 1
#define COST_RUN_CMD 0
#define COST_GAME_FRAME 1
#define COST_CALLBACKS 2
// A primitive steers to its point of the moment; closer than this it holds still.
#define PRIMITIVE_ARRIVE 1.0
#define PRIMITIVE_NONE -1
#define PRIMITIVE_PIE_CORNER 0
#define PRIMITIVE_PEEK 1
#define PRIMITIVE_STRAFE_SHOOT 2

#define COMMAND_APPLIED 0
#define COMMAND_NOT_PUPPET 1
#define COMMAND_BAD 2

public Plugin myinfo =
{
    name = "mapgen_puppet",
    author = "insurgency-mapgen",
    description = "Security puppet players driven by an external brain over local HTTP",
    version = "1.0.0",
    url = ""
};

char DIRECTION_NAMES[][] = {"stop", "n", "ne", "e", "se", "s", "sw", "w", "nw"};
char STANCE_NAMES[][] = {"stand", "crouch", "prone"};
// In PRIMITIVE_PIE_CORNER, PRIMITIVE_PEEK, PRIMITIVE_STRAFE_SHOOT order.
char PRIMITIVE_NAMES[][] = {"pie_corner", "peek", "strafe_shoot"};
// In AIM_NONE, AIM_AGENT, AIM_POINT order, for the diagnostic line.
char AIM_NAMES[][] = {"none", "agent", "point"};
// Unit vectors on the map plane, in DIRECTION_NAMES order: +x is east, +y is north.
float DIRECTION_X[] = {0.0, 0.0, 0.70710678, 1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678};
float DIRECTION_Y[] = {0.0, 1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678, 0.0, 0.70710678};

// Which of the places the weapon may read its fire direction from the plugin also writes the view to,
// on top of the command's angles and the player's angles (FIRE_ANGLES_EYE_PROP, FIRE_ANGLES_VIEWMODEL).
ConVar g_fireAngles;
#include "mapgen_measure.inc"

ConVar g_count;
ConVar g_insurgentCount;
ConVar g_url;
ConVar g_turnRate;
ConVar g_reactionTime;
ConVar g_trackingLag;
ConVar g_decisionNoise;
ConVar g_turnLimit[TURN_STATES];
ConVar g_sprintSpeed;
ConVar g_movementHelpers;
// The decision steps the aim of each puppet is held back by, drawn at each decision step (DrawDecisionLag).
int g_heldSteps[MAXPLAYERS + 1];
Handle g_forceRespawn = null;
// CINSPlayer::ForceChangeTeam(int): seats an Insurgent puppet, which the co-op join rules refuse.
Handle g_forceChangeTeam = null;
Handle g_processUsercmds = null;
// CINSWeapon::FindMuzzle: where the bullets of a weapon leave from and which way they go.
Handle g_findMuzzle = null;
// What PelletsOf asks the game: the ammunition a weapon fires, the table of all ammunition, one row of it, and
// where the row has its pellets.
Handle g_primaryAmmoType = null;
Handle g_ammoTable = null;
Handle g_ammoRow = null;
int g_ammoPellets = -1;
// MD5_PseudoRandom(unsigned int): the random seed a network client's command gets from its number.
Handle g_md5PseudoRandom = null;
// The user command each puppet gets every frame; the game copies it, so it stays zero except for
// the command number, tick, random seed and aim written before each call.
char g_userCmd[USERCMD_BYTES];
int g_commandNumber = 0;

int g_puppets[MAX_PUPPETS];
// The team each puppet in g_puppets plays on (SECURITY_TEAM or INSURGENT_TEAM), in the same order.
int g_puppetTeam[MAX_PUPPETS];
// The game time each puppet in g_puppets was made, in the same order.
float g_puppetCreated[MAX_PUPPETS];
int g_puppetCount = 0;
// Puppets made on this map, for their names: a puppet made again gets a new name.
int g_puppetsMade = 0;
bool g_roundLive = false;
float g_roundStart = 0.0;
// The planted charge mapgen_director reported: its cache's position, the blast radius, and the game
// time until which it is reported (-1 when there is none).
float g_chargePos[3];
float g_chargeRadius = 0.0;
float g_chargeUntil = -1.0;
bool g_inFlight = false;
int g_failures = 0;
float g_lastFailureLog = -1000.0;
bool g_createFailed = false;
float g_lastAnswer = 0.0;

// The squad slot the game last gave each client (player_pick_squad), -1 when none; the slot each
// puppet asked for with joinsquad, -1 when none; and the next slot, as squad * SLOT_SEARCH + slot,
// that a puppet tries.
int g_pickedSquad[MAXPLAYERS + 1];
int g_pickedSlot[MAXPLAYERS + 1];
int g_chosenSquad[MAXPLAYERS + 1];
int g_chosenSlot[MAXPLAYERS + 1];
int g_squadTry[MAXPLAYERS + 1];
// True once the game spawned the client (player_spawn) on Security since it last died or entered.
bool g_spawned[MAXPLAYERS + 1];
// What LogBotFlag last logged for each puppet, BOT_FLAG_UNLOGGED before its first line of a round.
int g_botFlag[MAXPLAYERS + 1];

// The current command of each client, indexed by client.
int g_move[MAXPLAYERS + 1];  // index into DIRECTION_NAMES, or MOVE_POINT
float g_movePoint[MAXPLAYERS + 1][3];
int g_stance[MAXPLAYERS + 1];
int g_aimKind[MAXPLAYERS + 1];
int g_aimAgent[MAXPLAYERS + 1];
float g_aimPoint[MAXPLAYERS + 1][3];
bool g_fire[MAXPLAYERS + 1];
bool g_pronePressed[MAXPLAYERS + 1];
// Whether the last command pressed the crouch key to get a prone puppet up into the crouch.
bool g_crouchPressed[MAXPLAYERS + 1];

// The intent a puppet holds, when its last command carried one.
bool g_hasIntent[MAXPLAYERS + 1];
bool g_intentMove[MAXPLAYERS + 1];
float g_intentMovePoint[MAXPLAYERS + 1][3];
float g_intentSpeed[MAXPLAYERS + 1];  // negative: as fast as the stance allows
bool g_intentCrouch[MAXPLAYERS + 1];
bool g_intentFire[MAXPLAYERS + 1];
int g_intentAimKind[MAXPLAYERS + 1];
int g_intentAimAgent[MAXPLAYERS + 1];
float g_intentAimPoint[MAXPLAYERS + 1][3];
float g_intentAimError[MAXPLAYERS + 1][2];  // yaw, pitch up, in degrees
int g_intentPrimitive[MAXPLAYERS + 1];
float g_intentPrimitivePoint[MAXPLAYERS + 1][3];
int g_intentPrimitiveSide[MAXPLAYERS + 1];
// Level-0 state across ticks: the aim target held and since when, the primitive running, since
// when and from where.
int g_heldAimKind[MAXPLAYERS + 1];
int g_heldAimAgent[MAXPLAYERS + 1];
float g_heldAimPoint[MAXPLAYERS + 1][3];
float g_aimSince[MAXPLAYERS + 1];
// A held command's aim error (yaw, pitch up, in degrees) and the game time its target was first held
// in sight.
float g_aimError[MAXPLAYERS + 1][2];
float g_commandAimSince[MAXPLAYERS + 1];
// The eye position of every player in each of the last HISTORY_TICKS game frames, and its game time;
// g_historyNext is the slot written next and g_historyCount how many slots hold a sample.
float g_historyEye[MAXPLAYERS + 1][HISTORY_TICKS][3];
float g_historyTime[MAXPLAYERS + 1][HISTORY_TICKS];
int g_historyNext[MAXPLAYERS + 1];
int g_historyCount[MAXPLAYERS + 1];
int g_heldPrimitive[MAXPLAYERS + 1];
float g_heldPrimitivePoint[MAXPLAYERS + 1][3];
int g_heldPrimitiveSide[MAXPLAYERS + 1];
float g_heldPeek[MAXPLAYERS + 1];
float g_primitiveSince[MAXPLAYERS + 1];
float g_primitiveOrigin[MAXPLAYERS + 1][3];
// Stuck state: since when a wished move has not moved the puppet (-1 when it moves), until when it
// recovers and to which side (1 right, -1 left).
float g_blockedSince[MAXPLAYERS + 1];
float g_recoverUntil[MAXPLAYERS + 1];
int g_recoverSide[MAXPLAYERS + 1];

// What OnPlayerRunCmd last set for each client, and how often it ran since the last diagnostic line.
int g_runCmds[MAXPLAYERS + 1];
int g_setButtons[MAXPLAYERS + 1];
float g_setVel[MAXPLAYERS + 1][3];
float g_setAngles[MAXPLAYERS + 1][3];
// The view whose forward vector went into the aim direction of the user command queued for each
// puppet in this tick: the bullets of that command leave along it.
float g_cmdAim[MAXPLAYERS + 1][3];
// User commands queued for each client since the last diagnostic line, and its velocity and view
// angles read back after the last command ran.
int g_userCmds[MAXPLAYERS + 1];
float g_readVel[MAXPLAYERS + 1][3];
float g_readAngles[MAXPLAYERS + 1][3];
// The agent the puppet aims at in its last user command, for the diagnostic line: its user id (0 for
// none), team, eye position and the view angles toward it, and the user id of a teammate that blocked
// the shot (0 for none).
int g_targetUser[MAXPLAYERS + 1];
int g_targetTeam[MAXPLAYERS + 1];
float g_targetPos[MAXPLAYERS + 1][3];
float g_targetAngles[MAXPLAYERS + 1][3];
int g_blockedBy[MAXPLAYERS + 1];
// The user id of the teammate that blocked the last tick's shot (0 for none), so the line_of_fire line
// is written once per new blocker.
int g_lastBlocker[MAXPLAYERS + 1];
// Whether the engine's shot trace reached the aimed agent in the last user command (1, or 0), and the
// angle in degrees between the view the puppet holds and the line from its eye to the target's eyes.
int g_los[MAXPLAYERS + 1];
float g_aimErr[MAXPLAYERS + 1];
// The bullet's path in the last user command (see BulletPath): the user id of the player that a trace
// from the muzzle along its direction hit first (0 for none), the distance from the eye to the muzzle,
// and the angle in degrees between the muzzle direction and the line from the muzzle to the target.
int g_muzzleHit[MAXPLAYERS + 1];
float g_muzzleOffset[MAXPLAYERS + 1];
float g_muzzleErr[MAXPLAYERS + 1];
float g_fireCone[MAXPLAYERS + 1];
// The angle in degrees between the barrel, read before this tick's turn, and the point SteerBarrel
// steers it to (the target plus the aim error); -1.0 when the puppet did not steer in this tick.
float g_steerErr[MAXPLAYERS + 1];
// The estimate of the barrel less the view (pitch downward, yaw) in degrees, see SteerBarrel.
float g_barrelOffset[MAXPLAYERS + 1][2];
// The target of the steer lines and the game time it became the target.
int g_steerTarget[MAXPLAYERS + 1];
float g_steerSince[MAXPLAYERS + 1];
// The distance from the eye of the puppet to the live aim point, or -1 with no target.
float g_range[MAXPLAYERS + 1];
// Where the brain last saw the target (its feet), as text for the diagnostic line, and how far the
// target has moved since: -1 when the answered request did not show the target to the puppet.
char g_targetBrain[MAXPLAYERS + 1][48];
float g_brainShift[MAXPLAYERS + 1];
// The feet of each player that each puppet saw in the request in flight ([puppet][other]), and the
// copy for the request the brain answered last.
float g_seenPos[MAXPLAYERS + 1][MAXPLAYERS + 1][3];
bool g_seen[MAXPLAYERS + 1][MAXPLAYERS + 1];
float g_brainPos[MAXPLAYERS + 1][MAXPLAYERS + 1][3];
bool g_brainSeen[MAXPLAYERS + 1][MAXPLAYERS + 1];

// The shots a puppet fires: the active weapon and its clip read before the user command ran, the
// trigger and reload buttons of the last command, and the shots (clip drops) since the last
// diagnostic line.
int g_clipWeapon[MAXPLAYERS + 1];  // entity reference, or INVALID_ENT_REFERENCE
int g_clipBefore[MAXPLAYERS + 1];
int g_roundsBefore[MAXPLAYERS + 1];
int g_clipAfter[MAXPLAYERS + 1];
bool g_triggerDown[MAXPLAYERS + 1];
bool g_reloadDown[MAXPLAYERS + 1];
// Whether the last answer ordered a reload that no command has pressed yet, and mapgen_puppet_auto_reload.
bool g_reloadOrder[MAXPLAYERS + 1];
ConVar g_autoReload;
int g_shots[MAXPLAYERS + 1];
// Rounds that left the gun since the last trigger press, and the weapon (an entity reference) that
// fired more than one: a burst goes on after its press, so its weapon gets the fire-mode button.
int g_roundsSincePress[MAXPLAYERS + 1];
int g_switchMode[MAXPLAYERS + 1];
bool g_fireModeDown[MAXPLAYERS + 1];
bool g_sprinting[MAXPLAYERS + 1];

// Recent events of each client: kind, game time, position.
char g_eventKind[MAXPLAYERS + 1][EVENTS_KEPT][16];
float g_eventTime[MAXPLAYERS + 1][EVENTS_KEPT];
float g_eventPos[MAXPLAYERS + 1][EVENTS_KEPT][3];
int g_eventNext[MAXPLAYERS + 1];

// The cost of OnPlayerRunCmd (per puppet call) and OnGameFrame since the last timing line. Each
// callback has its own profiler: SourceMod's Profiler reads the high-resolution clock, while
// GetEngineTime() is a 32-bit float of the seconds since the server started, whose step passes
// 60 microseconds after 1000 seconds.
Profiler g_costProfiler[COST_CALLBACKS];
int g_costCalls[COST_CALLBACKS];
float g_costSum[COST_CALLBACKS];
float g_costMax[COST_CALLBACKS];
int g_costBins[COST_CALLBACKS][COST_BINS + 1];
char COST_NAMES[][] = {"run_cmd", "game_frame"};

#include "mapgen_bullet.inc"
#include "mapgen_grenade.inc"
#include "mapgen_flash.inc"
#include "mapgen_light.inc"
#include "mapgen_stock_fire.inc"
#include "mapgen_cache.inc"
#include "mapgen_measure_cache.inc"
#include "mapgen_measure_suppression.inc"
#include "mapgen_door.inc"
#include "mapgen_breakable.inc"
#include "mapgen_damage.inc"
#include "mapgen_magazine.inc"
#include "mapgen_lean.inc"
#include "mapgen_hitgroup.inc"
#include "mapgen_ladder.inc"
#include "mapgen_pickup.inc"
#include "mapgen_bounce.inc"
#include "mapgen_ammo.inc"
#include "mapgen_combat.inc"
#include "mapgen_view_kick.inc"
#include "mapgen_movement.inc"
#include "mapgen_round_rules.inc"
#include "mapgen_counterattack.inc"
#include "mapgen_bot_fire.inc"
#include "mapgen_fire_control.inc"
#include "mapgen_throw.inc"
#include "mapgen_orders.inc"
#include "mapgen_body.inc"
#include "mapgen_sound.inc"
#include "mapgen_door_state.inc"
#include "mapgen_loadout.inc"

public void OnPluginStart()
{
    g_count = CreateConVar("mapgen_puppet_count", "0", "Number of Security puppets", _, true, 0.0, true, float(MAX_PUPPETS));
    g_insurgentCount = CreateConVar("mapgen_puppet_insurgent_count", "0", "Number of Insurgent puppets", _, true, 0.0, true, float(MAX_PUPPETS));
    g_url = CreateConVar("mapgen_puppet_url", "http://127.0.0.1:27080/step", "The brain's step URL");
    g_turnRate = CreateConVar("mapgen_puppet_turn_rate", "580.0", "Largest view turn in degrees per game second", _, true, 1.0);
    g_reactionTime = CreateConVar("mapgen_puppet_reaction_time", "0.3", "Game seconds from a target coming into sight to the first turn toward it", _, true, 0.0, true, 5.0);
    g_trackingLag = CreateConVar("mapgen_puppet_tracking_lag", "0.05", "Game seconds the view trails a moving target by", _, true, 0.0, true, 0.9);
    g_decisionNoise = CreateConVar("mapgen_puppet_decision_noise", "0.0", "Most game seconds decision noise holds the aim back by", _, true, 0.0, true, 1.0);
    g_turnLimit[TURN_STAND] = CreateConVar("mapgen_puppet_turn_limit_stand", "580.0", "The theater's view turn limit standing, degrees per game second", _, true, 1.0);
    g_turnLimit[TURN_CROUCH] = CreateConVar("mapgen_puppet_turn_limit_crouch", "580.0", "The theater's view turn limit crouching, degrees per game second", _, true, 1.0);
    g_turnLimit[TURN_PRONE] = CreateConVar("mapgen_puppet_turn_limit_prone", "580.0", "The theater's view turn limit prone and still, degrees per game second", _, true, 1.0);
    g_turnLimit[TURN_SPRINT] = CreateConVar("mapgen_puppet_turn_limit_sprint", "493.0", "The theater's view turn limit sprinting, degrees per game second", _, true, 1.0);
    g_turnLimit[TURN_CRAWL] = CreateConVar("mapgen_puppet_turn_limit_crawl", "290.0", "The theater's view turn limit crawling, degrees per game second", _, true, 1.0);
    g_sprintSpeed = CreateConVar("mapgen_puppet_sprint_speed", "170.17", "Units per game second above which a standing puppet turns as a sprinting one", _, true, 0.0);
    g_fireAngles = CreateConVar("mapgen_puppet_fire_angles", "3", "Where the puppet's view is written besides the command and the player: 1 the eye-angle netprops, 2 the view model, 3 both, 0 neither", _, true, 0.0, true, 3.0);
    MeasureCreateConVars();
    FireControlCreateConVars();
    RackCreateConVars();
    LoadoutCreateConVars();
    MeasurePrepareSwitch();
    MeasurePrepareMagazines();
    g_movementHelpers = CreateConVar("mapgen_puppet_movement_helpers", "0", "1: a puppet that a teammate blocks steps out of the line of fire, and a stuck puppet jumps and steps aside. For scripted puppets only: a bot that a model plays moves as it decides", _, true, 0.0, true, 1.0);
    AutoExecConfig(true, "mapgen_puppet");
    HookEvent("round_start", Event_RoundStart, EventHookMode_PostNoCopy);
    HookEvent("round_end", Event_RoundEnd, EventHookMode_Post);
    HookEventEx("controlpoint_captured", RoundRulesCapture, EventHookMode_Post);
    CreateTimer(RR_STEP, Timer_RoundRules, _, TIMER_REPEAT);
    RoundRulesCreateConVars();
    CounterattackCreateConVars();
    HookEvent("player_hurt", Event_PlayerHurt, EventHookMode_Post);
    HookEvent("player_death", Event_PlayerDeath, EventHookMode_Post);
    HookEvent("player_pick_squad", Event_PlayerPickSquad, EventHookMode_Post);
    HookEvent("player_spawn", Event_PlayerSpawn, EventHookMode_Post);
    HookEvent("weapon_fire", Event_WeaponFire, EventHookMode_Post);
    HookEvent("grenade_thrown", Event_GrenadeThrown, EventHookMode_Post);
    HookEvent("grenade_detonate", Event_GrenadeDetonate, EventHookMode_Post);
    HookEvent("object_destroyed", Event_ObjectDestroyed, EventHookMode_PostNoCopy);
    ConVar logDetail = FindConVar("mp_logdetail");
    if (logDetail != null)
    {
        logDetail.AddChangeHook(LogDetailChanged);
    }

    GameData conf = new GameData("mapgen_director.games");
    if (conf != null)
    {
        StartPrepSDKCall(SDKCall_Player);
        if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSPlayer::ForceRespawn"))
        {
            g_forceRespawn = EndPrepSDKCall();
        }
        StartPrepSDKCall(SDKCall_Player);
        if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSPlayer::ForceChangeTeam"))
        {
            PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
            g_forceChangeTeam = EndPrepSDKCall();
        }
        StartPrepSDKCall(SDKCall_Static);
        if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "MD5_PseudoRandom"))
        {
            PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
            PrepSDKCall_SetReturnInfo(SDKType_PlainOldData, SDKPass_Plain);
            g_md5PseudoRandom = EndPrepSDKCall();
        }
        StartPrepSDKCall(SDKCall_Player);
        if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CBasePlayer::ProcessUsercmds"))
        {
            // A plugin string is passed as a pointer to the plugin's own bytes: the CUserCmd array.
            PrepSDKCall_AddParameter(SDKType_String, SDKPass_Pointer);
            PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
            PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
            PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
            PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);
            g_processUsercmds = EndPrepSDKCall();
        }
        StartPrepSDKCall(SDKCall_Entity);
        if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSWeapon::FindMuzzle"))
        {
            PrepSDKCall_AddParameter(SDKType_Vector, SDKPass_ByRef, _, VENCODE_FLAG_COPYBACK);
            PrepSDKCall_AddParameter(SDKType_Vector, SDKPass_ByRef, _, VENCODE_FLAG_COPYBACK);
            PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);
            g_findMuzzle = EndPrepSDKCall();
        }
        DamagePrepare(conf);
        CombatPrepare(conf);
        OrdersPrepare(conf);
        PelletsPrepare(conf);
        BodyPrepare(conf);
        SoundPrepare(conf);
        delete conf;
    }
    if (g_md5PseudoRandom == null)
    {
        LogError("Could not prepare MD5_PseudoRandom: each user command takes its command number as its random seed");
    }
    if (g_findMuzzle == null)
    {
        LogError("Could not prepare CINSWeapon::FindMuzzle: the line-of-fire check traces from the eye along the view");
    }
    if (!PelletsKnown())
    {
        LogError("Could not prepare the read of the pellets of a round: a shotgun's line of fire is as narrow as a rifle's");
    }
    CreateTimer(DECISION_STEP, Timer_Step, _, TIMER_REPEAT);
    CreateTimer(DIAGNOSTIC_SECONDS, Timer_Diagnostic, _, TIMER_REPEAT);
    for (int c = 0; c < COST_CALLBACKS; c++)
    {
        g_costProfiler[c] = new Profiler();
    }
    CreateTimer(COST_SECONDS, Timer_Cost, _, TIMER_REPEAT);
}

// Adds one call of `seconds` to the cost of callback `c`.
void RecordCost(int c, float seconds)
{
    float us = seconds * 1000000.0;
    int bin = RoundToFloor(us / float(COST_BIN_US));
    if (bin < 0)
    {
        bin = 0;
    }
    else if (bin > COST_BINS)
    {
        bin = COST_BINS;
    }
    g_costBins[c][bin]++;
    g_costCalls[c]++;
    g_costSum[c] += us;
    if (us > g_costMax[c])
    {
        g_costMax[c] = us;
    }
}

// Stops the profiler of callback `c` and adds the call to its cost.
void StopCost(int c)
{
    g_costProfiler[c].Stop();
    RecordCost(c, g_costProfiler[c].Time);
}

// The upper edge in microseconds of the bin that holds the 99th percentile call of callback `c`,
// or the largest call when that call is past the last bin.
float CostP99(int c)
{
    // The rank of the 99th percentile call, counted from 1: ceil(0.99 * calls).
    int rank = (g_costCalls[c] * 99 + 99) / 100;
    int seen = 0;
    for (int bin = 0; bin < COST_BINS; bin++)
    {
        seen += g_costBins[c][bin];
        if (seen >= rank)
        {
            return float((bin + 1) * COST_BIN_US);
        }
    }
    return g_costMax[c];
}

// Every COST_SECONDS of game time, one door_states line and one line per callback with its calls, mean, p99 and max
// microseconds since the line before; then the histogram starts again.
public Action Timer_Cost(Handle timer)
{
    // The door states too: a round may end with the server stopping, with no round_end event, so the
    // last line of the round must come from the running round.
    if (g_roundLive && !g_watchStatesDue)
    {
        WatchLogStates();
    }
    for (int c = 0; c < COST_CALLBACKS; c++)
    {
        float mean = g_costCalls[c] > 0 ? g_costSum[c] / float(g_costCalls[c]) : 0.0;
        float p99 = g_costCalls[c] > 0 ? CostP99(c) : 0.0;
        if (g_roundLive)
        {
            LogToGame("mapgen_puppet timing callback=%s calls=%d mean_us=%.1f p99_us=%.1f max_us=%.1f t=%.2f",
                COST_NAMES[c], g_costCalls[c], mean, p99, g_costMax[c], RoundTime());
        }
        g_costCalls[c] = 0;
        g_costSum[c] = 0.0;
        g_costMax[c] = 0.0;
        for (int bin = 0; bin <= COST_BINS; bin++)
        {
            g_costBins[c][bin] = 0;
        }
    }
    return Plugin_Continue;
}

public void OnMapStart()
{
    g_puppetCount = 0;
    g_puppetsMade = 0;
    g_createFailed = false;
    g_roundLive = false;
    g_inFlight = false;
    LoadoutMapStart();
    for (int client = 0; client <= MaxClients; client++)
    {
        ForgetSquad(client);
    }
}

void ForgetSquad(int client)
{
    g_pickedSquad[client] = -1;
    g_pickedSlot[client] = -1;
    g_chosenSquad[client] = -1;
    g_chosenSlot[client] = -1;
    g_squadTry[client] = 0;
    g_spawned[client] = false;
    LoadoutForget(client);
}

public void OnClientPutInServer(int client)
{
    ForgetSquad(client);
    TeamForget(client);
    BulletHookClient(client);
}

public void OnClientDisconnect(int client)
{
    ForgetSquad(client);
    SoundForget(client);
    MeasureForget(client);
    CacheForget(client);
    DropForget(client);
    for (int i = 0; i < g_puppetCount; i++)
    {
        if (g_puppets[i] == client)
        {
            ForgetPuppet(i);
            return;
        }
    }
}

// Drops puppet `i` from the list; the last puppet takes its place.
void ForgetPuppet(int i)
{
    g_puppets[i] = g_puppets[g_puppetCount - 1];
    g_puppetCreated[i] = g_puppetCreated[g_puppetCount - 1];
    g_puppetTeam[i] = g_puppetTeam[g_puppetCount - 1];
    g_puppetCount--;
}

// Game seconds since `client` was made as a puppet, 0 when it is not a puppet.
float PuppetAge(int client)
{
    for (int i = 0; i < g_puppetCount; i++)
    {
        if (g_puppets[i] == client)
        {
            return GetGameTime() - g_puppetCreated[i];
        }
    }
    return 0.0;
}

// Spawns `client` again with the game's ForceRespawn; false when the gamedata has no such call.
bool ForceRespawnPuppet(int client)
{
    if (g_forceRespawn == null)
    {
        return false;
    }
    SDKCall(g_forceRespawn, client);
    return true;
}

float RoundTime()
{
    return GetGameTime() - g_roundStart;
}

bool IsPuppet(int client)
{
    return PuppetTeam(client) != 0;
}

// The team puppet `client` plays on, 0 when it is not a puppet.
int PuppetTeam(int client)
{
    for (int i = 0; i < g_puppetCount; i++)
    {
        if (g_puppets[i] == client)
        {
            return g_puppetTeam[i];
        }
    }
    return 0;
}

void ResetCommand(int client)
{
    g_botFlag[client] = BOT_FLAG_UNLOGGED;
    g_move[client] = 0;
    g_stance[client] = 0;
    g_aimKind[client] = AIM_NONE;
    g_fire[client] = false;
    g_pronePressed[client] = false;
    g_crouchPressed[client] = false;
    UseOrder(client, false);
    g_useLeft[client] = 0;
    ThrowReset(client);
    OrdersReset(client);
    g_hasIntent[client] = false;
    g_heldAimKind[client] = AIM_NONE;
    g_aimError[client][0] = 0.0;
    g_aimError[client][1] = 0.0;
    g_heldPrimitive[client] = PRIMITIVE_NONE;
    g_blockedSince[client] = -1.0;
    g_lastBlocker[client] = 0;
    g_recoverUntil[client] = -1000.0;
    g_recoverSide[client] = -1;
    g_runCmds[client] = 0;
    g_setButtons[client] = 0;
    g_setVel[client] = NULL_VECTOR;
    g_setAngles[client] = NULL_VECTOR;
    g_userCmds[client] = 0;
    g_readVel[client] = NULL_VECTOR;
    g_readAngles[client] = NULL_VECTOR;
    g_clipWeapon[client] = INVALID_ENT_REFERENCE;
    g_switchMode[client] = INVALID_ENT_REFERENCE;
    g_roundsSincePress[client] = 0;
    g_fireModeDown[client] = false;
    g_clipBefore[client] = -1;
    g_roundsBefore[client] = -1;
    g_clipAfter[client] = -1;
    g_triggerDown[client] = false;
    g_reloadDown[client] = false;
    g_reloadOrder[client] = false;
    g_shots[client] = 0;
    g_sprinting[client] = false;
    g_heldSteps[client] = 0;
    g_eventNext[client] = 0;
    for (int e = 0; e < EVENTS_KEPT; e++)
    {
        g_eventTime[client][e] = -1000.0;
    }
}

#include "mapgen_seating.inc"

// A co-op round stays in pregame while Security has no players, so with puppets as Security's only
// players the puppets must be on Security before the first round start. The timer starts once the
// config has set mapgen_puppet_count and runs every second until the first round starts: once the
// server is ready it creates the missing puppets and puts any puppet the game has left off Security
// back on it.
public void OnConfigsExecuted()
{
    HoldLogDetail();
    MeasureHoldRoundTime();
    CreateTimer(CREATE_RETRY, Timer_CreatePuppets, _, TIMER_REPEAT | TIMER_FLAG_NO_MAPCHANGE);
}

// Sets mp_logdetail to LOG_DETAIL, so a round's log tells a miss from a shot that was never fired,
// and logs the value it found and the value it holds. A server, map or mode config can lower it
// after the plugin set it, so the plugin sets it again at each round start, and LogDetailChanged
// puts it back whenever anything changes it.
void HoldLogDetail()
{
    ConVar logDetail = FindConVar("mp_logdetail");
    if (logDetail == null)
    {
        SetupLog("mapgen_puppet logdetail value=missing t=%.2f", RoundTime());
        return;
    }
    int before = logDetail.IntValue;
    logDetail.IntValue = LOG_DETAIL;
    SetupLog("mapgen_puppet logdetail value=%d before=%d t=%.2f", logDetail.IntValue, before, RoundTime());
}

public void LogDetailChanged(ConVar convar, const char[] oldValue, const char[] newValue)
{
    if (convar.IntValue != LOG_DETAIL)
    {
        convar.IntValue = LOG_DETAIL;
    }
}

public Action Timer_CreatePuppets(Handle timer)
{
    if (g_roundLive)
    {
        return Plugin_Stop;
    }
    if (PuppetsWanted() == 0 || !ServerReady())
    {
        return Plugin_Continue;
    }
    if (EnsurePuppets())
    {
        SeatPuppets();
    }
    return Plugin_Continue;
}

public void Event_RoundStart(Event event, const char[] name, bool dontBroadcast)
{
    g_roundStart = GetGameTime();
    g_roundLive = true;
    g_chargeUntil = -1.0;
    MeasureReset();
    FireControlReset();
    WatchCollect();
    g_lastAnswer = GetGameTime();
    HoldLogDetail();
    RoundRulesRoundStart();
    int wanted = PuppetsWanted();
    if (wanted > 0)
    {
        SetupLog("mapgen_puppet start count=%d", wanted);
        if (g_processUsercmds == null)
        {
            SetupLog("mapgen_puppet unsupported reason=no_usercmd_gamedata");
        }
    }
    EnsurePuppets();
    SeatPuppets();
    for (int i = 0; i < g_puppetCount; i++)
    {
        int client = g_puppets[i];
        ResetCommand(client);
        if (!IsClientInGame(client))
        {
            // SeatPuppets logged it, and makes it again once it is late to enter the game.
            continue;
        }
        if (!IsPlayerAlive(client))
        {
            if (g_forceRespawn == null)
            {
                SetupLog("mapgen_puppet unsupported reason=no_gamedata");
                continue;
            }
            SDKCall(g_forceRespawn, client);
        }
        SetupLog("mapgen_puppet puppet uid=%d team=%d alive=%d t=%.2f", GetClientUserId(client), GetClientTeam(client), IsPlayerAlive(client), RoundTime());
    }
}

// mapgen_director planted a charge at the cache at (x, y, z); it blasts `radius` units around it in
// `fuse` game seconds.
public void MapgenDirector_OnChargePlanted(float x, float y, float z, float radius, float fuse)
{
    g_chargePos[0] = x;
    g_chargePos[1] = y;
    g_chargePos[2] = z;
    g_chargeRadius = radius;
    g_chargeUntil = GetGameTime() + fuse + CHARGE_GRACE;
}

// A destroyed cache ends its planted charge.
public void Event_ObjectDestroyed(Event event, const char[] name, bool dontBroadcast)
{
    g_chargeUntil = -1.0;
}

// The request's `charge`: the planted charge, or null when there is none.
void AddCharge(JSONObject request)
{
    if (g_chargeUntil < 0.0 || GetGameTime() > g_chargeUntil)
    {
        request.SetNull("charge");
        return;
    }
    JSONObject charge = new JSONObject();
    JSONArray v = Vector(g_chargePos);
    charge.Set("position", v);
    delete v;
    charge.SetFloat("radius", g_chargeRadius);
    request.Set("charge", charge);
    delete charge;
}

public void Event_RoundEnd(Event event, const char[] name, bool dontBroadcast)
{
    g_roundLive = false;
    RoundRulesRoundEnd(event.GetInt("winner"), event.GetInt("reason"));
    WatchLogStates();
}

void AddEvent(int client, const char[] kind, const float position[3])
{
    int e = g_eventNext[client];
    strcopy(g_eventKind[client][e], sizeof(g_eventKind[][]), kind);
    g_eventTime[client][e] = GetGameTime();
    g_eventPos[client][e] = position;
    g_eventNext[client] = (e + 1) % EVENTS_KEPT;
}

public void Event_PlayerHurt(Event event, const char[] name, bool dontBroadcast)
{
    int victim = GetClientOfUserId(event.GetInt("userid"));
    int attacker = GetClientOfUserId(event.GetInt("attacker"));
    GrenadeHurt(victim, event.GetInt("dmg_health"));
    DamageHurt(victim, attacker, event.GetInt("hitgroup"), event.GetInt("dmg_health"));
    LauncherHurt(victim, event.GetInt("dmg_health"));
    CombatHurt(victim, attacker, event.GetInt("hitgroup"), event.GetInt("dmg_health"));
    MoveHurt(victim, attacker, event.GetInt("hitgroup"));
    if (g_roundLive && victim != 0 && attacker != 0 && attacker != victim && IsPuppet(attacker))
    {
        // Every hit a puppet lands, so a check can count hits per shot against the weapon_fire lines.
        // The fields are the ones tug2's gg2_stats2.sp reads from player_hurt. The weapon is the
        // puppet's active weapon, the one whose clip drops give the shot lines.
        char weapon[64];
        GetClientWeapon(attacker, weapon, sizeof(weapon));
        LogToGame("mapgen_puppet hit uid=%d victim=%d victim_team=%d damage=%d hitgroup=%d weapon=%s t=%.2f",
            event.GetInt("attacker"), event.GetInt("userid"), GetClientTeam(victim), event.GetInt("dmg_health"),
            event.GetInt("hitgroup"), weapon, RoundTime());
    }
    if (victim == 0 || !IsPuppet(victim))
    {
        return;
    }
    float position[3];
    if (attacker != 0 && IsClientInGame(attacker))
    {
        GetClientAbsOrigin(attacker, position);
    }
    else
    {
        GetClientAbsOrigin(victim, position);
    }
    AddEvent(victim, "damaged", position);
}

public void Event_PlayerPickSquad(Event event, const char[] name, bool dontBroadcast)
{
    int client = GetClientOfUserId(event.GetInt("userid"));
    if (client == 0)
    {
        return;
    }
    g_pickedSquad[client] = event.GetInt("squad");
    g_pickedSlot[client] = event.GetInt("squad_slot");
}

// A spawn the game made on the puppet's own team: the proof, with alive, that a puppet is really in
// the round.
public void Event_PlayerSpawn(Event event, const char[] name, bool dontBroadcast)
{
    int client = GetClientOfUserId(event.GetInt("userid"));
    if (client == 0 || !IsClientInGame(client))
    {
        return;
    }
    SoundForget(client);
    BodyForget(client);
    int want = PuppetTeam(client);
    g_spawned[client] = want != 0 && GetClientTeam(client) == want;
    if (g_spawned[client])
    {
        ArmRack(client);
        ThrowSpawn(client);
        LoadoutSpawned(client);
    }
    RoundRulesEvent("spawn", client, 0);
}

// A shot the game fired: the measurement times the shot of an interrupt try and a stock bot's first
// shot in a light try from it, an ammunition try counts its shots, and a stock-fire or bot-fire try logs each shot.
public void Event_WeaponFire(Event event, const char[] name, bool dontBroadcast)
{
    MeasureWeaponFire(GetClientOfUserId(event.GetInt("userid")));
    DamageWeaponFire(GetClientOfUserId(event.GetInt("userid")));
    AmmoWeaponFire(GetClientOfUserId(event.GetInt("userid")));
    LightWeaponFire(GetClientOfUserId(event.GetInt("userid")));
    CombatActed(GetClientOfUserId(event.GetInt("userid")), PROTECTION_FIRE);
    StockFireWeaponFire(GetClientOfUserId(event.GetInt("userid")));
    BotFireWeaponFire(GetClientOfUserId(event.GetInt("userid")));
    SoundWeaponFire(GetClientOfUserId(event.GetInt("userid")));
}

// A grenade the game threw or set off: the measurement times its release and its detonation from them.
// The fields are the ones tug2's gg2_stats2.sp reads.
public void Event_GrenadeThrown(Event event, const char[] name, bool dontBroadcast)
{
    GrenadeThrown(GetClientOfUserId(event.GetInt("userid")));
    ThrowReleased(GetClientOfUserId(event.GetInt("userid")));
    CombatActed(GetClientOfUserId(event.GetInt("userid")), PROTECTION_THROW);
}

public void Event_GrenadeDetonate(Event event, const char[] name, bool dontBroadcast)
{
    GrenadeDetonated(GetClientOfUserId(event.GetInt("userid")), event.GetFloat("x"), event.GetFloat("y"), event.GetFloat("z"));
    FlashDetonated();
    CacheDetonated(event.GetInt("entityid"));
    LauncherDetonated(event.GetInt("entityid"), event.GetFloat("x"), event.GetFloat("y"), event.GetFloat("z"));
}

public void Event_PlayerDeath(Event event, const char[] name, bool dontBroadcast)
{
    int victim = GetClientOfUserId(event.GetInt("userid"));
    int attacker = GetClientOfUserId(event.GetInt("attacker"));
    if (victim != 0)
    {
        g_spawned[victim] = false;
        TeamDied(victim);
        RoundRulesEvent("death", victim, 0);
        DisarmRack(victim);
        char cause[64];
        event.GetString("weapon", cause, sizeof(cause));
        MeasurePuppetDied(victim, cause[0] == '\0' ? "none" : cause);
    }
    if (victim == 0 || attacker == 0 || attacker == victim || !IsPuppet(attacker))
    {
        return;
    }
    float position[3];
    GetClientAbsOrigin(victim, position);
    AddEvent(attacker, "kill", position);
}

JSONArray Vector(const float v[3])
{
    JSONArray array = new JSONArray();
    array.PushFloat(v[0]);
    array.PushFloat(v[1]);
    array.PushFloat(v[2]);
    return array;
}

// Only the world: for a trace that asks about the walls alone (mapgen_damage.inc).
public bool TraceWorldOnly(int entity, int mask)
{
    return entity == 0;
}

// CBreakable's m_Material values of glass, the CBaseEntity effect that draws nothing, and the Source
// SDK's collision groups of what lies or flies about and hides nobody.
#define MATERIAL_GLASS 0
#define MATERIAL_UNBREAKABLE_GLASS 7
#define EF_NODRAW 32
#define COLLISION_GROUP_DEBRIS 1
#define COLLISION_GROUP_DEBRIS_TRIGGER 2
#define COLLISION_GROUP_INTERACTIVE_DEBRIS 3
#define COLLISION_GROUP_WEAPON 11
#define COLLISION_GROUP_PROJECTILE 13

// What stops a sight line: the world, and every solid entity that a person can't see through, so a
// closed door or an intact crate hides a player as it does in the simulator. MASK_VISIBLE already
// passes windows and grates by their contents, and the trace only meets solid entities, so no
// trigger. The rest is told by the entity's properties, never by its class or model name: players,
// ragdolls, weapons, debris and projectiles, entities that are not drawn, and panes (a breakable
// surface, or a breakable of glass or unbreakable glass) don't stop it.
public bool TraceSightBlockers(int entity, int mask)
{
    if (entity == 0)
    {
        return true;
    }
    if (entity <= MaxClients || !IsValidEntity(entity))
    {
        return false;
    }
    if (HasEntProp(entity, Prop_Send, "m_ragAngles") || HasEntProp(entity, Prop_Send, "m_flNextPrimaryAttack")
        || HasEntProp(entity, Prop_Send, "m_bIsBroken"))
    {
        return false;
    }
    if (HasEntProp(entity, Prop_Data, "m_Material"))
    {
        int material = GetEntProp(entity, Prop_Data, "m_Material");
        if (material == MATERIAL_GLASS || material == MATERIAL_UNBREAKABLE_GLASS)
        {
            return false;
        }
    }
    if ((GetEntProp(entity, Prop_Send, "m_fEffects") & EF_NODRAW) != 0 || GetEntityRenderMode(entity) == RENDER_NONE)
    {
        return false;
    }
    int group = GetEntProp(entity, Prop_Send, "m_CollisionGroup");
    return group != COLLISION_GROUP_DEBRIS && group != COLLISION_GROUP_DEBRIS_TRIGGER
        && group != COLLISION_GROUP_INTERACTIVE_DEBRIS && group != COLLISION_GROUP_WEAPON
        && group != COLLISION_GROUP_PROJECTILE;
}

bool Sees(int observer, int target)
{
    float from[3];
    float to[3];
    GetClientEyePosition(observer, from);
    GetClientEyePosition(target, to);
    Handle trace = TR_TraceRayFilterEx(from, to, MASK_VISIBLE, RayType_EndPoint, TraceSightBlockers);
    bool hit = TR_DidHit(trace);
    delete trace;
    return !hit && !BodySmoke(from, to);
}

void AddContacts(JSONObject observation, int puppet)
{
    JSONArray enemies = new JSONArray();
    JSONArray allies = new JSONArray();
    for (int other = 1; other <= MaxClients; other++)
    {
        g_seen[puppet][other] = false;
        if (other == puppet || !IsClientInGame(other) || !IsPlayerAlive(other) || !Sees(puppet, other))
        {
            continue;
        }
        int team = GetClientTeam(other);
        if (team != SECURITY_TEAM && team != INSURGENT_TEAM)
        {
            continue;
        }
        float position[3];
        GetClientAbsOrigin(other, position);
        g_seenPos[puppet][other] = position;
        g_seen[puppet][other] = true;
        JSONObject contact = new JSONObject();
        contact.SetInt("id", GetClientUserId(other));
        JSONArray v = Vector(position);
        contact.Set("position", v);
        delete v;
        contact.SetInt("stance", GetEntProp(other, Prop_Send, "m_iCurrentStance"));
        // The eye angles: the aim of the player's model and its gun follow them for the other players, the legs may not.
        float angles[3];
        GetClientEyeAngles(other, angles);
        contact.SetFloat("yaw", angles[1]);
        // The weapon that the game holds as active. A draw or a holster changes it at one moment of the change.
        int weapon = GetEntPropEnt(other, Prop_Send, "m_hActiveWeapon");
        char name[64];
        if (weapon > 0 && IsValidEntity(weapon) && GetEntityClassname(weapon, name, sizeof(name)))
        {
            contact.SetString("weapon", name);
        }
        if (weapon > 0)
        {
            contact.SetBool("melee", weapon == GetPlayerWeaponSlot(other, ORDER_SLOT_MELEE));
        }
        if (team == PuppetTeam(puppet))
        {
            allies.Push(contact);
        }
        else
        {
            enemies.Push(contact);
        }
        delete contact;
    }
    observation.Set("enemies", enemies);
    observation.Set("allies", allies);
    delete enemies;
    delete allies;
}

// The active objective from ins_objective_resource, as mapgen_director reads it. BodyStep found both for this step.
void AddObjective(JSONObject observation)
{
    int resource = g_bodyResource;
    int active = g_bodyActive;
    if (resource == -1 || !HasEntProp(resource, Prop_Send, "m_vCPPositions") || active < 0
        || active >= GetEntPropArraySize(resource, Prop_Send, "m_vCPPositions"))
    {
        observation.SetNull("objective");
        return;
    }
    float position[3];
    GetEntPropVector(resource, Prop_Send, "m_vCPPositions", position, active);
    JSONObject objective = new JSONObject();
    objective.SetInt("index", active);
    JSONArray v = Vector(position);
    objective.Set("position", v);
    delete v;
    objective.SetFloat("captured_fraction", BodyCapture(resource, active));
    bool isCache;
    float cacheHealth = BodyCacheHealth(position, isCache);
    objective.SetBool("is_cache", isCache);
    if (cacheHealth >= 0.0)
    {
        objective.SetFloat("cache_health", cacheHealth);
    }
    objective.SetBool("contested", BodyContested(resource, active));
    bool counterattack = GameRules_GetProp("m_bCounterAttack") != 0;
    objective.SetBool("counterattack", counterattack);
    BodyAddClocks(objective, counterattack);
    observation.Set("objective", objective);
    delete objective;
}

void AddEvents(JSONObject observation, int client)
{
    JSONArray events = new JSONArray();
    float now = GetGameTime();
    for (int e = 0; e < EVENTS_KEPT; e++)
    {
        if (now - g_eventTime[client][e] > EVENT_SECONDS)
        {
            continue;
        }
        JSONObject event = new JSONObject();
        event.SetString("kind", g_eventKind[client][e]);
        event.SetFloat("time", g_eventTime[client][e] - g_roundStart);
        JSONArray v = Vector(g_eventPos[client][e]);
        event.Set("position", v);
        delete v;
        events.Push(event);
        delete event;
    }
    observation.Set("events", events);
    delete events;
}

// The state of the firearm `weapon`, which a reload order depends on: the rounds in the clip, whether one is in the
// chamber, the spares of its ammunition that hold a round (loose rounds for a gun without magazines), the size of a magazine and whether
// it reloads. Null for a weapon that is no firearm, and when a value cannot be read.
JSONObject GunState(int client, int weapon)
{
    int size = MeasureMaxClip(weapon);
    int clip = size <= 0 ? -1 : MeasureClip(weapon);
    int spares = size <= 0 ? -1 : SpareMagazines(client, weapon);
    if (clip < 0 || spares < 0)
    {
        return null;
    }
    JSONObject gun = new JSONObject();
    gun.SetInt("rounds", clip);
    gun.SetBool("chambered", MagazineChambered(weapon) == 1);
    gun.SetInt("magazines", spares);
    gun.SetInt("magazine_size", size);
    gun.SetBool("reloading", InReload(weapon));
    return gun;
}

void AddGun(JSONObject observation, int client)
{
    int clip;
    int held = ActiveWeapon(client, clip);
    JSONObject gun = held == -1 ? null : GunState(client, held);
    if (gun != null)
    {
        observation.Set("gun", gun);
        delete gun;
    }
}

// The firearms that `client` holds at this moment, from the game's own weapon list at every step. So a pickup, a dropped
// gun and a refused pickup need no message of their own. No gun is known by its name: the server may have new ones.
void AddGuns(JSONObject observation, int client)
{
    int clip;
    int held = ActiveWeapon(client, clip);
    JSONArray guns = new JSONArray();
    char name[64];
    int slots = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
    for (int i = 0; i < slots; i++)
    {
        int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", i);
        JSONObject gun = weapon > 0 && IsValidEntity(weapon) ? GunState(client, weapon) : null;
        if (gun == null)
        {
            continue;
        }
        GetEntityClassname(weapon, name, sizeof(name));
        gun.SetString("weapon", name);
        gun.SetInt("place", OrderPlaceOf(client, weapon));
        gun.SetBool("under_barrel", OrderUnderBarrel(weapon));
        gun.SetInt("pellets", PelletsOf(weapon));
        gun.SetBool("held", weapon == held);
        guns.Push(gun);
        delete gun;
    }
    observation.Set("guns", guns);
    delete guns;
}

// The weapon of the melee slot: "none" without one, "held" in the hands, else "carried".
void AddMelee(JSONObject observation, int client)
{
    int weapon = GetPlayerWeaponSlot(client, ORDER_SLOT_MELEE);
    observation.SetString("melee", weapon == -1 ? "none"
        : weapon == GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") ? "held" : "carried");
}

JSONObject Observe(int client, float t)
{
    JSONObject observation = new JSONObject();
    float position[3];
    float angles[3];
    GetClientAbsOrigin(client, position);
    GetClientEyeAngles(client, angles);
    OrderErrorOut(client, angles);
    observation.SetInt("player", GetClientUserId(client));
    observation.SetInt("team", PuppetTeam(client));
    observation.SetFloat("time", t);
    JSONArray v = Vector(position);
    observation.Set("position", v);
    delete v;
    JSONArray view = new JSONArray();
    view.PushFloat(angles[1]);
    view.PushFloat(angles[0]);
    observation.Set("view", view);
    delete view;
    observation.SetInt("health", GetClientHealth(client));
    observation.SetInt("team_alive", g_bodyAlive[PuppetTeam(client)]);
    observation.SetInt("team_size", g_bodySize[PuppetTeam(client)]);
    AddGun(observation, client);
    AddGuns(observation, client);
    AddMelee(observation, client);
    AddBody(observation, client);
    char throwing[16];
    if (ThrowStateName(client, throwing, sizeof(throwing)))
    {
        observation.SetString("throw", throwing);
    }
    ThrowAddHeld(observation, client);
    AddContacts(observation, client);
    AddObjective(observation);
    AddEvents(observation, client);
    return observation;
}

public Action Timer_Step(Handle timer)
{
    if (!g_roundLive || g_puppetCount == 0 || Measuring())
    {
        return Plugin_Continue;
    }
    if (GetGameTime() - g_lastAnswer > STALE_SECONDS)
    {
        for (int i = 0; i < g_puppetCount; i++)
        {
            g_move[g_puppets[i]] = 0;
            g_fire[g_puppets[i]] = false;
            g_intentMove[g_puppets[i]] = false;
            g_intentPrimitive[g_puppets[i]] = PRIMITIVE_NONE;
            g_intentFire[g_puppets[i]] = false;
            g_orderJump[g_puppets[i]] = false;
        }
    }
    for (int i = 0; i < g_puppetCount; i++)
    {
        DrawDecisionLag(g_puppets[i]);
    }
    if (g_inFlight)
    {
        return Plugin_Continue;
    }
    float t = RoundTime();
    BodyStep();
    JSONArray observations = new JSONArray();
    for (int i = 0; i < g_puppetCount; i++)
    {
        int client = g_puppets[i];
        if (IsClientInGame(client) && IsPlayerAlive(client))
        {
            JSONObject observation = Observe(client, t);
            observations.Push(observation);
            delete observation;
        }
    }
    if (observations.Length == 0)
    {
        delete observations;
        return Plugin_Continue;
    }
    JSONObject request = new JSONObject();
    request.SetInt("schema_version", WIRE_SCHEMA_VERSION);
    request.SetInt("team", SECURITY_TEAM);
    request.SetFloat("time", t);
    // False in the freeze before the round, when players can only turn, and after its end.
    request.SetBool("running", GameRules_GetProp("m_iGameState") == RR_GAME_RUNNING);
    request.Set("observations", observations);
    AddSkill(request);
    AddCharge(request);
    AddDoors(request);
    AddSounds(request);
    AddTeamMembers(request);
    delete observations;
    char url[256];
    g_url.GetString(url, sizeof(url));
    HTTPRequest http = new HTTPRequest(url);
    http.Timeout = 2;
    http.Post(request, OnAnswer);
    delete request;
    g_inFlight = true;
    return Plugin_Continue;
}

// The level-0 skill knobs that this plugin plays for every puppet. A level-0 network reads them.
void AddSkill(JSONObject request)
{
    JSONObject skill = new JSONObject();
    skill.SetFloat("reaction_time", g_reactionTime.FloatValue);
    skill.SetFloat("tracking_lag", g_trackingLag.FloatValue);
    skill.SetFloat("turn_rate", g_turnRate.FloatValue);
    request.Set("skill", skill);
    delete skill;
}

// Keeps what each puppet saw in the request the brain has just answered: only one request is in
// flight, so the positions noted while it was built belong to this answer.
void KeepBrainView()
{
    for (int puppet = 1; puppet <= MaxClients; puppet++)
    {
        for (int other = 1; other <= MaxClients; other++)
        {
            g_brainPos[puppet][other] = g_seenPos[puppet][other];
            g_brainSeen[puppet][other] = g_seen[puppet][other];
        }
    }
}

// Logs a failed answer at most once per FAILURE_LOG_SECONDS of game time; `failures` counts the
// failed answers since the line before, this one included, so none goes unseen.
void AnswerFailed(const char[] reason, int status, const char[] detail)
{
    g_failures++;
    if (GetGameTime() - g_lastFailureLog < FAILURE_LOG_SECONDS)
    {
        return;
    }
    LogToGame("mapgen_puppet answer_failed reason=%s status=%d detail=%s failures=%d t=%.2f", reason, status, detail, g_failures, RoundTime());
    g_lastFailureLog = GetGameTime();
    g_failures = 0;
}

int IndexOf(const char[] value, const char[][] names, int count)
{
    for (int i = 0; i < count; i++)
    {
        if (StrEqual(value, names[i]))
        {
            return i;
        }
    }
    return -1;
}

bool ReadVector(JSONObject parent, const char[] key, float out[3])
{
    JSONArray array = view_as<JSONArray>(parent.Get(key));
    if (array == null)
    {
        return false;
    }
    bool ok = array.Length == 3;
    if (ok)
    {
        out[0] = array.GetFloat(0);
        out[1] = array.GetFloat(1);
        out[2] = array.GetFloat(2);
    }
    delete array;
    return ok;
}

// Reads an optional vector: true when `key` is null or absent (`present` false) or a good vector.
bool ReadOptionalVector(JSONObject parent, const char[] key, float out[3], bool &present)
{
    present = parent.HasKey(key) && !parent.IsNull(key);
    return !present || ReadVector(parent, key, out);
}

// Reads a command's intent into the puppet's intent slots; false, with nothing changed that the
// puppet runs on, when the intent is malformed. The plugin reads no nav areas, so a `move_to` is bad.
bool ReadIntent(JSONObject intent, int client)
{
    if (intent.GetInt("schema_version") != INTENT_SCHEMA_VERSION)
    {
        return false;
    }
    if (intent.HasKey("move_to") && !intent.IsNull("move_to"))
    {
        return false;
    }
    bool move;
    float movePoint[3];
    bool aimAtPoint;
    float aimPoint[3];
    if (!ReadOptionalVector(intent, "move_point", movePoint, move)
        || !ReadOptionalVector(intent, "aim_point", aimPoint, aimAtPoint))
    {
        return false;
    }
    float speed = -1.0;
    if (intent.HasKey("speed") && !intent.IsNull("speed"))
    {
        speed = intent.GetFloat("speed");
        if (speed < 0.0)
        {
            speed = 0.0;
        }
    }
    int primitive = PRIMITIVE_NONE;
    float primitivePoint[3];
    int side = 1;
    if (intent.HasKey("primitive") && !intent.IsNull("primitive"))
    {
        JSONObject raw = view_as<JSONObject>(intent.Get("primitive"));
        if (raw == null)
        {
            return false;
        }
        char kind[16];
        bool ok = raw.GetString("kind", kind, sizeof(kind)) && ReadVector(raw, "point", primitivePoint);
        primitive = IndexOf(kind, PRIMITIVE_NAMES, sizeof(PRIMITIVE_NAMES));
        side = raw.GetInt("side");
        delete raw;
        if (!ok || primitive < 0 || (side != 1 && side != -1))
        {
            return false;
        }
    }
    float aimError[2];
    if (!ReadAimError(intent, aimError))
    {
        return false;
    }
    int aimKind = AIM_NONE;
    int aimAgent = 0;
    if (intent.HasKey("aim_at") && !intent.IsNull("aim_at"))
    {
        aimKind = AIM_AGENT;
        aimAgent = intent.GetInt("aim_at");
    }
    else if (aimAtPoint)
    {
        aimKind = AIM_POINT;
    }
    else if (primitive == PRIMITIVE_PEEK || primitive == PRIMITIVE_STRAFE_SHOOT)
    {
        aimKind = AIM_POINT;
        aimPoint = primitivePoint;
    }
    if (!ReadOrders(intent, client))
    {
        return false;
    }
    if (g_orderAlongView[client])
    {
        aimKind = AIM_NONE;
    }
    g_intentMove[client] = move;
    g_intentMovePoint[client] = movePoint;
    g_intentSpeed[client] = speed;
    g_intentCrouch[client] = intent.GetBool("crouch");
    g_intentFire[client] = intent.GetBool("fire");
    g_intentAimKind[client] = aimKind;
    g_intentAimAgent[client] = aimAgent;
    g_intentAimPoint[client] = aimPoint;
    g_intentAimError[client][0] = aimError[0];
    g_intentAimError[client][1] = aimError[1];
    g_intentPrimitive[client] = primitive;
    g_intentPrimitivePoint[client] = primitivePoint;
    g_intentPrimitiveSide[client] = side;
    return true;
}

// Reads the optional `aim_error` of `source` (yaw, pitch up, in degrees) into `error`, 0 when absent;
// false when it is not a list of two numbers.
bool ReadAimError(JSONObject source, float error[2])
{
    error[0] = 0.0;
    error[1] = 0.0;
    if (!source.HasKey("aim_error"))
    {
        return true;
    }
    JSONArray list = view_as<JSONArray>(source.Get("aim_error"));
    if (list == null)
    {
        return false;
    }
    bool ok = list.Length == 2;
    if (ok)
    {
        error[0] = list.GetFloat(0);
        error[1] = list.GetFloat(1);
    }
    delete list;
    return ok;
}

// Whether a command orders a reload: by its intent, or by its own field when it has no intent.
bool OrdersReload(JSONObject command)
{
    if (!command.HasKey("intent") || command.IsNull("intent"))
    {
        return command.HasKey("reload") && command.GetBool("reload");
    }
    JSONObject intent = view_as<JSONObject>(command.Get("intent"));
    bool reload = intent.HasKey("reload") && intent.GetBool("reload");
    delete intent;
    return reload;
}

// Applies one command. COMMAND_NOT_PUPPET when its player is not a puppet and COMMAND_BAD when it
// is malformed, with the field at fault in `field`; nothing of it is applied then.
int ApplyCommand(JSONObject command, char[] field, int fieldSize)
{
    int client = GetClientOfUserId(command.GetInt("player"));
    if (client == 0 || !IsPuppet(client))
    {
        return COMMAND_NOT_PUPPET;
    }
    char text[16];
    int move;
    float point[3];
    if (command.GetString("move", text, sizeof(text)))
    {
        move = IndexOf(text, DIRECTION_NAMES, sizeof(DIRECTION_NAMES));
        if (move < 0)
        {
            strcopy(field, fieldSize, "move");
            return COMMAND_BAD;
        }
    }
    else
    {
        JSONObject target = view_as<JSONObject>(command.Get("move"));
        if (target == null)
        {
            strcopy(field, fieldSize, "move");
            return COMMAND_BAD;
        }
        bool ok = ReadVector(target, "point", point);
        delete target;
        if (!ok)
        {
            strcopy(field, fieldSize, "move");
            return COMMAND_BAD;
        }
        move = MOVE_POINT;
    }
    if (!command.GetString("stance", text, sizeof(text)))
    {
        strcopy(field, fieldSize, "stance");
        return COMMAND_BAD;
    }
    int stance = IndexOf(text, STANCE_NAMES, sizeof(STANCE_NAMES));
    if (stance < 0)
    {
        strcopy(field, fieldSize, "stance");
        return COMMAND_BAD;
    }
    int aimKind = AIM_NONE;
    int aimAgent = 0;
    float aimPoint[3];
    if (!command.IsNull("aim"))
    {
        JSONObject aim = view_as<JSONObject>(command.Get("aim"));
        if (aim == null)
        {
            strcopy(field, fieldSize, "aim");
            return COMMAND_BAD;
        }
        if (aim.HasKey("agent"))
        {
            aimKind = AIM_AGENT;
            aimAgent = aim.GetInt("agent");
        }
        else if (ReadVector(aim, "point", aimPoint))
        {
            aimKind = AIM_POINT;
        }
        delete aim;
        if (aimKind == AIM_NONE)
        {
            strcopy(field, fieldSize, "aim");
            return COMMAND_BAD;
        }
    }
    float aimError[2];
    if (!ReadAimError(command, aimError))
    {
        strcopy(field, fieldSize, "aim_error");
        return COMMAND_BAD;
    }
    bool hasIntent = command.HasKey("intent") && !command.IsNull("intent");
    if (hasIntent)
    {
        JSONObject intent = view_as<JSONObject>(command.Get("intent"));
        bool ok = intent != null && ReadIntent(intent, client);
        delete intent;
        if (!ok)
        {
            strcopy(field, fieldSize, "intent");
            return COMMAND_BAD;
        }
    }
    if (!ReadThrow(command, client))
    {
        strcopy(field, fieldSize, "throw");
        return COMMAND_BAD;
    }
    g_hasIntent[client] = hasIntent;
    g_move[client] = move;
    g_movePoint[client] = point;
    g_stance[client] = stance;
    if (aimKind != g_aimKind[client] || aimAgent != g_aimAgent[client]
        || (aimKind == AIM_POINT && GetVectorDistance(aimPoint, g_aimPoint[client]) > 0.0))
    {
        // A new target of a held command: the offset read for the old one does not hold, and the
        // reaction time starts again.
        g_barrelOffset[client][0] = 0.0;
        g_barrelOffset[client][1] = 0.0;
        g_commandAimSince[client] = GetGameTime();
    }
    g_aimError[client][0] = aimError[0];
    g_aimError[client][1] = aimError[1];
    g_aimKind[client] = aimKind;
    g_aimAgent[client] = aimAgent;
    g_aimPoint[client] = aimPoint;
    g_fire[client] = command.GetBool("fire");
    UseOrder(client, command.HasKey("use") && command.GetBool("use"));
    if (OrdersReload(command))
    {
        g_reloadOrder[client] = true;
    }
    return COMMAND_APPLIED;
}

public void OnAnswer(HTTPResponse response, any value, const char[] error)
{
    g_inFlight = false;
    if (response.Status != HTTPStatus_OK)
    {
        // ripext's error text has spaces; the log line keeps it one token.
        char detail[64];
        strcopy(detail, sizeof(detail), error[0] == '\0' ? "none" : error);
        ReplaceString(detail, sizeof(detail), " ", "_");
        AnswerFailed("status", view_as<int>(response.Status), detail);
        return;
    }
    JSONObject answer = view_as<JSONObject>(response.Data);
    if (answer == null || answer.GetInt("schema_version") != WIRE_SCHEMA_VERSION)
    {
        AnswerFailed("schema_version", 200, "none");
        return;
    }
    JSONArray commands = view_as<JSONArray>(answer.Get("commands"));
    if (commands == null)
    {
        AnswerFailed("no_commands", 200, "none");
        return;
    }
    KeepBrainView();
    WatchReadDoorMap(answer);
    OrderReadLaunchers(answer);
    ThrowReadClasses(answer);
    int bad = -1;
    char badField[16];
    for (int i = 0; i < commands.Length; i++)
    {
        JSONObject command = view_as<JSONObject>(commands.Get(i));
        char field[16];
        if (ApplyCommand(command, field, sizeof(field)) == COMMAND_BAD && bad < 0)
        {
            bad = i;
            badField = field;
        }
        delete command;
    }
    delete commands;
    if (bad >= 0)
    {
        char detail[32];
        Format(detail, sizeof(detail), "command_%d.%s", bad, badField);
        AnswerFailed("bad_command", 200, detail);
        return;
    }
    g_lastAnswer = GetGameTime();
}

// Logs whether the game takes a living puppet for a bot (CBasePlayer::IsBot, which reads FL_FAKECLIENT
// in m_fFlags): once in each round, and again whenever the answer changes.
void LogBotFlag(int client)
{
    int answer = BOT_FLAG_UNKNOWN;
    if (g_isBot != null)
    {
        answer = SDKCall(g_isBot, client) ? 1 : 0;
    }
    if (answer == g_botFlag[client])
    {
        return;
    }
    g_botFlag[client] = answer;
    LogToGame("mapgen_puppet bot_flag uid=%d bot=%d flags=%d t=%.2f", GetClientUserId(client), answer,
        GetEntProp(client, Prop_Data, "m_fFlags"), RoundTime());
}

// One line per living puppet: the command it holds and what OnPlayerRunCmd set since the last line.
public Action Timer_Diagnostic(Handle timer)
{
    if (!g_roundLive)
    {
        return Plugin_Continue;
    }
    for (int i = 0; i < g_puppetCount; i++)
    {
        int client = g_puppets[i];
        if (!IsClientInGame(client) || !IsPlayerAlive(client))
        {
            continue;
        }
        LogBotFlag(client);
        char move[16];
        if (g_move[client] == MOVE_POINT)
        {
            strcopy(move, sizeof(move), "point");
        }
        else
        {
            strcopy(move, sizeof(move), DIRECTION_NAMES[g_move[client]]);
        }
        char aim[256];
        if (g_targetUser[client] != 0)
        {
            Format(aim, sizeof(aim),
                "agent:%d team=%d target_live=%.1f,%.1f,%.1f target_brain=%s brain_shift=%.1f range=%.1f aim_angles=%.1f,%.1f blocked=%d los=%d aim_err=%.1f",
                g_targetUser[client], g_targetTeam[client], g_targetPos[client][0], g_targetPos[client][1],
                g_targetPos[client][2], g_targetBrain[client], g_brainShift[client], g_range[client],
                g_targetAngles[client][0], g_targetAngles[client][1], g_blockedBy[client], g_los[client],
                g_aimErr[client]);
        }
        else
        {
            strcopy(aim, sizeof(aim), AIM_NAMES[g_hasIntent[client] ? g_intentAimKind[client] : g_aimKind[client]]);
        }
        char weapon[64];
        GetClientWeapon(client, weapon, sizeof(weapon));
        if (weapon[0] == '\0')
        {
            strcopy(weapon, sizeof(weapon), "none");
        }
        LogToGame("mapgen_puppet input uid=%d move=%s stance=%s aim=%s fire=%d muzzle_err=%.1f steer_err=%.1f fire_cone=%.1f usercmds=%d runcmds=%d buttons=%d vel=%.1f,%.1f,%.1f angles=%.1f,%.1f read_vel=%.1f,%.1f,%.1f read_angles=%.1f,%.1f weapon=%s clip=%d shots=%d sprint=%d t=%.2f",
            GetClientUserId(client), move, STANCE_NAMES[g_stance[client]], aim, g_fire[client],
            g_muzzleErr[client], g_steerErr[client], g_fireCone[client], g_userCmds[client], g_runCmds[client], g_setButtons[client], g_setVel[client][0], g_setVel[client][1],
            g_setVel[client][2], g_setAngles[client][0], g_setAngles[client][1],
            g_readVel[client][0], g_readVel[client][1], g_readVel[client][2],
            g_readAngles[client][0], g_readAngles[client][1], weapon, g_clipAfter[client], g_shots[client],
            g_sprinting[client], RoundTime());
        g_runCmds[client] = 0;
        g_shots[client] = 0;
        g_userCmds[client] = 0;
    }
    return Plugin_Continue;
}

#include "mapgen_drive.inc"
