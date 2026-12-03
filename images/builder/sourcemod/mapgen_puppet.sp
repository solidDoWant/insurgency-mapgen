// mapgen_puppet: Security players driven by an external brain.
//
// The plugin adds mapgen_puppet_count fake clients to Security and drives them every tick through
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
// most mapgen_puppet_turn_rate degrees per game second, so it never snaps; with no aim target it
// turns toward the wished move. The brain applies the aim
// model (reaction delay, aim error) when it picks the target. OnPlayerRunCmd writes the view to the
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
// REACTION_SECONDS after the plugin first holds it, then at most the turn rate so that the barrel
// points at the target plus the aim error the brain drew for it, and fires only with the barrel
// within FIRE_CONE degrees of the target. mapgen.build.puppet_level0 is the Python form of this aim. A command without an
// intent runs as before.
//
// The puppets keep FL_FAKECLIENT, so mapgen_telemetry logs their positions like any bot's.
//
// Button bits are Insurgency's, not the Source SDK's: they come from tug2's
// plugins/sourcemod/scripting/include/insurgencydy.inc (INS_ATTACK1, INS_DUCK, INS_PRONE,
// INS_FORWARD, INS_BACKWARD, INS_LEFT, INS_RIGHT, INS_JUMP, INS_RELOAD). m_iCurrentStance is 2 when prone, as tug2's
// gg2_burn.sp reads it. ForceRespawn comes from mapgen_director.games.txt, as mapgen_director uses it.

#include <sourcemod>
#include <sdktools>
#include <sdkhooks>
#include <profiler>
#include <ripext>

#pragma semicolon 1
#pragma newdecls required

#define WIRE_SCHEMA_VERSION 1
#define INTENT_SCHEMA_VERSION 1
#define SECURITY_TEAM 2
#define INSURGENT_TEAM 3
#define MAX_PUPPETS 32
#define DECISION_STEP 0.1
#define STALE_SECONDS 1.0
#define EVENT_SECONDS 1.0
#define EVENTS_KEPT 8
#define ARRIVE_DISTANCE 16.0
#define MOVE_INPUT 400.0
#define STANCE_PRONE 2
#define CREATE_RETRY 1.0
// Game seconds a puppet may take to enter the game before the plugin kicks it and makes it again.
#define PUPPET_JOIN_SECONDS 5.0
#define DIAGNOSTIC_SECONDS 1.0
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

#define MOVE_POINT -1
#define AIM_NONE 0
#define AIM_AGENT 1
#define AIM_POINT 2

// Level 0 of intents, the same values as mapgen.sim.limits and mapgen.sim.kinematics.
#define REACTION_SECONDS 0.3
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
// CINSWeapon::FindMuzzle gave the puppets a direction of exactly +x, whatever their view: a direction
// this close to the world x axis is that default, not a barrel.
#define AXIS_TOLERANCE 0.0001
// The bits of mapgen_puppet_fire_angles. Every puppet bullet flew along world +x whatever the view the
// command and TeleportEntity set, so the weapon takes its direction from state that a fake client never
// updates: no network client sends the eye angles, and no client positions the view model, whose muzzle
// attachment then points along +x. One wall test per value tells which of the two the weapon reads.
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
#define MAX_SPEED 220.0
#define MAX_CROUCH_SPEED 70.0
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
// to the line from the eye to the target, before the target, blocks the shot; a shotgun's is wider.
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
// The game's shotguns, by weapon name without the "weapon_" prefix, as mapgen.build.puppet_level0.SHOTGUNS.
char SHOTGUN_NAMES[][] = {"ksg", "m590", "spas12", "toz"};
// Unit vectors on the map plane, in DIRECTION_NAMES order: +x is east, +y is north.
float DIRECTION_X[] = {0.0, 0.0, 0.70710678, 1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678};
float DIRECTION_Y[] = {0.0, 1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678, 0.0, 0.70710678};

// Which of the places the weapon may read its fire direction from the plugin also writes the view to,
// on top of the command's angles and the player's angles (FIRE_ANGLES_EYE_PROP, FIRE_ANGLES_VIEWMODEL).
ConVar g_fireAngles;
#include "mapgen_measure.inc"

ConVar g_count;
ConVar g_url;
ConVar g_turnRate;
Handle g_forceRespawn = null;
Handle g_processUsercmds = null;
// CINSWeapon::FindMuzzle: where the bullets of a weapon leave from and which way they go.
Handle g_findMuzzle = null;
// The user command each puppet gets every frame; the game copies it, so it stays zero except for
// the command number and tick written before each call.
char g_userCmd[USERCMD_BYTES];
int g_commandNumber = 0;

int g_puppets[MAX_PUPPETS];
// The game time each puppet in g_puppets was made, in the same order.
float g_puppetCreated[MAX_PUPPETS];
int g_puppetCount = 0;
// Puppets made on this map, for their names: a puppet made again gets a new name.
int g_puppetsMade = 0;
bool g_roundLive = false;
float g_roundStart = 0.0;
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

// The current command of each client, indexed by client.
int g_move[MAXPLAYERS + 1];  // index into DIRECTION_NAMES, or MOVE_POINT
float g_movePoint[MAXPLAYERS + 1][3];
int g_stance[MAXPLAYERS + 1];
int g_aimKind[MAXPLAYERS + 1];
int g_aimAgent[MAXPLAYERS + 1];
float g_aimPoint[MAXPLAYERS + 1][3];
bool g_fire[MAXPLAYERS + 1];
bool g_pronePressed[MAXPLAYERS + 1];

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
int g_heldPrimitive[MAXPLAYERS + 1];
float g_heldPrimitivePoint[MAXPLAYERS + 1][3];
int g_heldPrimitiveSide[MAXPLAYERS + 1];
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
// The bullet's path in the last user command (see ShotPath): the user id of the player that a trace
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
int g_clipAfter[MAXPLAYERS + 1];
bool g_triggerDown[MAXPLAYERS + 1];
bool g_reloadDown[MAXPLAYERS + 1];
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
#include "mapgen_fire_control.inc"

public void OnPluginStart()
{
    g_count = CreateConVar("mapgen_puppet_count", "0", "Number of Security puppets", _, true, 0.0, true, float(MAX_PUPPETS));
    g_url = CreateConVar("mapgen_puppet_url", "http://127.0.0.1:27080/step", "The brain's step URL");
    g_turnRate = CreateConVar("mapgen_puppet_turn_rate", "360.0", "Largest view turn in degrees per game second", _, true, 1.0);
    g_fireAngles = CreateConVar("mapgen_puppet_fire_angles", "3", "Where the puppet's view is written besides the command and the player: 1 the eye-angle netprops, 2 the view model, 3 both, 0 neither", _, true, 0.0, true, 3.0);
    MeasureCreateConVars();
    FireControlCreateConVars();
    MeasurePrepareSwitch();
    MeasurePrepareMagazines();
    AutoExecConfig(true, "mapgen_puppet");
    HookEvent("round_start", Event_RoundStart, EventHookMode_PostNoCopy);
    HookEvent("round_end", Event_RoundEnd, EventHookMode_PostNoCopy);
    HookEvent("player_hurt", Event_PlayerHurt, EventHookMode_Post);
    HookEvent("player_death", Event_PlayerDeath, EventHookMode_Post);
    HookEvent("player_pick_squad", Event_PlayerPickSquad, EventHookMode_Post);
    HookEvent("player_spawn", Event_PlayerSpawn, EventHookMode_Post);
    HookEvent("weapon_fire", Event_WeaponFire, EventHookMode_Post);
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
        delete conf;
    }
    if (g_findMuzzle == null)
    {
        LogError("Could not prepare CINSWeapon::FindMuzzle: the line-of-fire check traces from the eye along the view");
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

// Every COST_SECONDS of game time, one line per callback with its calls, mean, p99 and max
// microseconds since the line before; then the histogram starts again.
public Action Timer_Cost(Handle timer)
{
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
}

public void OnClientPutInServer(int client)
{
    ForgetSquad(client);
    BulletHookClient(client);
}

public void OnClientDisconnect(int client)
{
    ForgetSquad(client);
    MeasureForget(client);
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
    for (int i = 0; i < g_puppetCount; i++)
    {
        if (g_puppets[i] == client)
        {
            return true;
        }
    }
    return false;
}

void ResetCommand(int client)
{
    g_move[client] = 0;
    g_stance[client] = 0;
    g_aimKind[client] = AIM_NONE;
    g_fire[client] = false;
    g_pronePressed[client] = false;
    g_hasIntent[client] = false;
    g_heldAimKind[client] = AIM_NONE;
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
    g_clipAfter[client] = -1;
    g_triggerDown[client] = false;
    g_reloadDown[client] = false;
    g_shots[client] = 0;
    g_sprinting[client] = false;
    g_eventNext[client] = 0;
    for (int e = 0; e < EVENTS_KEPT; e++)
    {
        g_eventTime[client][e] = -1000.0;
    }
}

// Writes a setup line to the game log and to the server console. The setup timer starts about a
// second after the map config runs, before the server's `log on`, so a line only in the game log
// would be lost.
void SetupLog(const char[] format, any ...)
{
    char line[512];
    VFormat(line, sizeof(line), format, 2);
    LogToGame("%s", line);
    PrintToServer("%s", line);
}

// The raw squad and slot that the player resource networks for a client (m_iSquad, m_iSquadSlot),
// read as tug2's gg2_stats2.sp reads them; -1 when there is no player resource. They are never proof
// of a slot on their own: a client that never joined a squad reads 0 and 0, the same as squad 0
// slot 0 (four puppets that never joined all read squad=0 slot=0 in a round that stayed in pregame).
void NetpropSquad(int client, int &squad, int &slot)
{
    squad = -1;
    slot = -1;
    int resource = GetPlayerResourceEntity();
    if (resource != -1 && HasEntProp(resource, Prop_Send, "m_iSquad"))
    {
        squad = GetEntProp(resource, Prop_Send, "m_iSquad", _, client);
        slot = GetEntProp(resource, Prop_Send, "m_iSquadSlot", _, client);
    }
}

// The slot a client holds or is taking: the slot a puppet asked for, else the slot the game's
// player_pick_squad last gave it, -1 when neither. The game fires player_pick_squad inside
// CINSPlayer::JoinSquad and a refused join fires nothing (tug2.games.txt, CPlayTeam::AddPlayerToSquad).
void HeldSlot(int client, int &squad, int &slot)
{
    squad = g_chosenSquad[client];
    slot = g_chosenSlot[client];
    if (squad < 0 || slot < 0)
    {
        squad = g_pickedSquad[client];
        slot = g_pickedSlot[client];
    }
}

// True when the game proves that the puppet holds the slot it asked for: its player_pick_squad named
// that slot and the player resource's netprops read the same values back.
bool SlotConfirmed(int client)
{
    if (g_chosenSquad[client] < 0 || g_chosenSlot[client] < 0)
    {
        return false;
    }
    if (g_pickedSquad[client] != g_chosenSquad[client] || g_pickedSlot[client] != g_chosenSlot[client])
    {
        return false;
    }
    int squad;
    int slot;
    NetpropSquad(client, squad, slot);
    return squad == g_chosenSquad[client] && slot == g_chosenSlot[client];
}

// True when a puppet on Security is ready for the round: its slot is confirmed, the game spawned it
// (player_spawn) and it is alive. Alive alone is not enough: right after ForceRespawn a puppet the
// game did not spawn can read alive.
bool PuppetSpawned(int client)
{
    return SlotConfirmed(client) && g_spawned[client] && IsPlayerAlive(client);
}

// The puppets, created up to mapgen_puppet_count. It only adds the missing ones, so the puppets of
// a round are the same ones after mp_restartround and every later round start. False when the
// server makes no fake client.
bool EnsurePuppets()
{
    int wanted = g_count.IntValue;
    while (g_puppetCount < wanted)
    {
        char name_[32];
        g_puppetsMade++;
        Format(name_, sizeof(name_), "mapgen_puppet_%d", g_puppetsMade);
        int client = CreateFakeClient(name_);
        if (client == 0)
        {
            if (!g_createFailed)
            {
                SetupLog("mapgen_puppet unsupported reason=puppet_create");
                if (Measuring())
                {
                    SetupLog("mapgen_puppet measure_failed reason=puppet_create");
                }
            }
            g_createFailed = true;
            return false;
        }
        g_puppets[g_puppetCount] = client;
        g_puppetCreated[g_puppetCount] = GetGameTime();
        g_puppetCount++;
        ResetCommand(client);
        SetupLog("mapgen_puppet created uid=%d", GetClientUserId(client));
    }
    return true;
}

// Puts every puppet that is in the game but not on Security on Security, and spawns every puppet
// on Security that is not alive (SpawnPuppet). A Security player counts for the round only once it
// is in a squad slot with a kit and alive, so the team alone does not take a puppets-only round out
// of pregame. Callers run this only before a round and at a round start, so a puppet killed in a
// round stays dead. ChangeClientTeam is the move tug2's
// gg2_spectator.sp and mapgen_director use; when the team is still not Security after it, the
// puppet sends `jointeam`, the command a human client sends. Every attempt on a puppet that is not
// on Security logs one `seat` line: whether the engine has it in game and connected, its team
// before and after, and what the plugin did, so a puppet the plugin skips or the game refuses shows
// in the log. A puppet that is not in game PUPPET_JOIN_SECONDS after it was made never finished
// connecting: it is kicked, and EnsurePuppets makes it again. False while any puppet is not on
// Security or not alive.
bool SeatPuppets()
{
    bool seated = true;
    float now = GetGameTime();
    int i = 0;
    while (i < g_puppetCount)
    {
        int client = g_puppets[i];
        float age = now - g_puppetCreated[i];
        bool connected = IsClientConnected(client);
        int userId = connected ? GetClientUserId(client) : 0;
        if (!IsClientInGame(client))
        {
            seated = false;
            if (age < PUPPET_JOIN_SECONDS)
            {
                SetupLog("mapgen_puppet seat uid=%d in_game=0 connected=%d from=-1 team=-1 result=not_in_game squad=-1 slot=-1 netprop_squad=-1 netprop_slot=-1 alive=0 age=%.2f",
                    userId, connected, age);
                i++;
                continue;
            }
            SetupLog("mapgen_puppet seat uid=%d in_game=0 connected=%d from=-1 team=-1 result=recreate squad=-1 slot=-1 netprop_squad=-1 netprop_slot=-1 alive=0 age=%.2f",
                userId, connected, age);
            ForgetPuppet(i);
            if (connected)
            {
                KickClient(client, "mapgen_puppet did not enter the game");
            }
            continue;
        }
        i++;
        int from = GetClientTeam(client);
        if (from == SECURITY_TEAM)
        {
            if (!PuppetSpawned(client))
            {
                seated = false;
                SpawnPuppet(client, age);
            }
            continue;
        }
        seated = false;
        ChangeClientTeam(client, SECURITY_TEAM);
        char result[16];
        strcopy(result, sizeof(result), "change_team");
        if (GetClientTeam(client) != SECURITY_TEAM)
        {
            FakeClientCommand(client, "jointeam %d", SECURITY_TEAM);
            strcopy(result, sizeof(result), "jointeam");
        }
        int team = GetClientTeam(client);
        int netSquad;
        int netSlot;
        NetpropSquad(client, netSquad, netSlot);
        SetupLog("mapgen_puppet seat uid=%d in_game=1 connected=%d from=%d team=%d result=%s squad=%d slot=%d netprop_squad=%d netprop_slot=%d alive=%d age=%.2f",
            userId, connected, from, team, result, g_pickedSquad[client], g_pickedSlot[client], netSquad, netSlot,
            IsPlayerAlive(client), age);
        if (team == SECURITY_TEAM && !PuppetSpawned(client))
        {
            SpawnPuppet(client, age);
        }
    }
    return seated;
}

// True when a Security player other than `client` holds or is taking squad slot (squad, slot), so
// no two puppets ask for the same slot and none asks for the slot of another Security player.
bool SlotTaken(int client, int squad, int slot)
{
    for (int other = 1; other <= MaxClients; other++)
    {
        if (other == client || !IsClientInGame(other) || GetClientTeam(other) != SECURITY_TEAM)
        {
            continue;
        }
        int otherSquad;
        int otherSlot;
        HeldSlot(other, otherSquad, otherSlot);
        if (otherSquad == squad && otherSlot == slot)
        {
            return true;
        }
    }
    return false;
}

// Asks for the first slot at or after the puppet's next try that no other Security player holds or
// is taking, with `joinsquad S L`, the command that tug2.games.txt traces to
// CINSPlayer::JoinSquad(int, int). A slot that was not confirmed is not tried again until the search
// wraps. Returns false when every slot searched is taken.
bool JoinFreeSlot(int client)
{
    g_chosenSquad[client] = -1;
    g_chosenSlot[client] = -1;
    int total = SQUAD_SEARCH * SLOT_SEARCH;
    for (int n = 0; n < total; n++)
    {
        int candidate = (g_squadTry[client] + n) % total;
        if (SlotTaken(client, candidate / SLOT_SEARCH, candidate % SLOT_SEARCH))
        {
            continue;
        }
        g_chosenSquad[client] = candidate / SLOT_SEARCH;
        g_chosenSlot[client] = candidate % SLOT_SEARCH;
        g_squadTry[client] = (candidate + 1) % total;
        FakeClientCommand(client, "joinsquad %d %d", g_chosenSquad[client], g_chosenSlot[client]);
        return true;
    }
    return false;
}

// Makes a puppet on Security count as a Security player, as a human does it: it takes a squad slot,
// confirms its kit and spawns. A fake client gets none of this from the game. The squad step always
// chooses the puppet's own free slot and sends `joinsquad`, then reads the slot back
// (SlotConfirmed); until the read-back matches, the puppet gets no kit and no spawn, and the next
// tick tries again. When the game's pick already names the chosen slot and only the player resource
// lags, the next tick reads again without a new join. The kit step sends `inventory_confirm`, the
// command a human's loadout screen sends; tug2's LoadoutSaver.sp sends its inventory_* commands to a
// client the same way. A puppet the game has not spawned and made alive is spawned with
// ForceRespawn. Every attempt logs one `squad` line with the values read back.
void SpawnPuppet(int client, float age)
{
    char joined[16];
    strcopy(joined, sizeof(joined), "confirmed");
    if (!SlotConfirmed(client))
    {
        bool picked = g_chosenSquad[client] >= 0 && g_pickedSquad[client] == g_chosenSquad[client]
            && g_pickedSlot[client] == g_chosenSlot[client];
        if (picked)
        {
            strcopy(joined, sizeof(joined), "wait_netprop");
        }
        else if (!JoinFreeSlot(client))
        {
            strcopy(joined, sizeof(joined), "no_free_slot");
        }
        else
        {
            strcopy(joined, sizeof(joined), SlotConfirmed(client) ? "joined" : "mismatch");
        }
    }
    char inventory[16];
    strcopy(inventory, sizeof(inventory), "skipped");
    char spawn[16];
    strcopy(spawn, sizeof(spawn), "skipped");
    if (SlotConfirmed(client))
    {
        FakeClientCommand(client, "inventory_confirm");
        strcopy(inventory, sizeof(inventory), "confirm");
        if (g_spawned[client] && IsPlayerAlive(client))
        {
            strcopy(spawn, sizeof(spawn), "alive");
        }
        else if (g_forceRespawn == null)
        {
            strcopy(spawn, sizeof(spawn), "no_gamedata");
        }
        else
        {
            SDKCall(g_forceRespawn, client);
            strcopy(spawn, sizeof(spawn), "force_respawn");
        }
    }
    int netSquad;
    int netSlot;
    NetpropSquad(client, netSquad, netSlot);
    float position[3];
    GetClientAbsOrigin(client, position);
    SetupLog("mapgen_puppet squad uid=%d team=%d chosen_squad=%d chosen_slot=%d result=%s squad=%d slot=%d netprop_squad=%d netprop_slot=%d inventory=%s spawn=%s alive=%d spawned=%d x=%.1f y=%.1f z=%.1f age=%.2f",
        GetClientUserId(client), GetClientTeam(client), g_chosenSquad[client], g_chosenSlot[client], joined,
        g_pickedSquad[client], g_pickedSlot[client], netSquad, netSlot, inventory, spawn, IsPlayerAlive(client),
        g_spawned[client], position[0], position[1], position[2], age);
}

// True once the server runs frames and an Insurgent player is in game. A fake client made earlier,
// about a second after the map config, never finished connecting: it stayed out of the game and off
// every team. The Insurgent bots that ins_bot_add puts in during pregame are the sign that the
// server takes clients. Each second the server is not ready, the timer logs why.
// A measurement run is the exception: its map has no nav mesh, so no Insurgent bot ever joins, and
// with no client in the game the server never runs frames. There the puppet is made at once and its
// own fake client makes the server run frames; a puppet that does not enter the game in
// PUPPET_JOIN_SECONDS is kicked and made again by SeatPuppets.
bool ServerReady()
{
    if (Measuring())
    {
        return true;
    }
    bool processing = IsServerProcessing();
    int insurgents = 0;
    for (int client = 1; client <= MaxClients; client++)
    {
        if (IsClientInGame(client) && !IsPuppet(client) && GetClientTeam(client) == INSURGENT_TEAM)
        {
            insurgents++;
        }
    }
    if (processing && insurgents > 0)
    {
        return true;
    }
    SetupLog("mapgen_puppet waiting processing=%d insurgents=%d", processing, insurgents);
    return false;
}

// A co-op round stays in pregame while Security has no players, so with puppets as Security's only
// players the puppets must be on Security before the first round start. The timer starts once the
// config has set mapgen_puppet_count and runs every second until the first round starts: once the
// server is ready it creates the missing puppets and puts any puppet the game has left off Security
// back on it.
public void OnConfigsExecuted()
{
    HoldLogDetail();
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
    if (g_count.IntValue == 0 || !ServerReady())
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
    MeasureReset();
    FireControlReset();
    g_lastAnswer = GetGameTime();
    HoldLogDetail();
    int wanted = g_count.IntValue;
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

public void Event_RoundEnd(Event event, const char[] name, bool dontBroadcast)
{
    g_roundLive = false;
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

// A spawn the game made on Security: the proof, with alive, that a puppet is really in the round.
public void Event_PlayerSpawn(Event event, const char[] name, bool dontBroadcast)
{
    int client = GetClientOfUserId(event.GetInt("userid"));
    if (client == 0 || !IsClientInGame(client))
    {
        return;
    }
    g_spawned[client] = GetClientTeam(client) == SECURITY_TEAM;
}

// A shot the game fired: the measurement times the shot of an interrupt try from it.
public void Event_WeaponFire(Event event, const char[] name, bool dontBroadcast)
{
    MeasureWeaponFire(GetClientOfUserId(event.GetInt("userid")));
}

public void Event_PlayerDeath(Event event, const char[] name, bool dontBroadcast)
{
    int victim = GetClientOfUserId(event.GetInt("userid"));
    int attacker = GetClientOfUserId(event.GetInt("attacker"));
    if (victim != 0)
    {
        g_spawned[victim] = false;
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

public bool TraceWorldOnly(int entity, int mask)
{
    return entity == 0;
}

bool Sees(int observer, int target)
{
    float from[3];
    float to[3];
    GetClientEyePosition(observer, from);
    GetClientEyePosition(target, to);
    Handle trace = TR_TraceRayFilterEx(from, to, MASK_VISIBLE, RayType_EndPoint, TraceWorldOnly);
    bool hit = TR_DidHit(trace);
    delete trace;
    return !hit;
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
        if (team == SECURITY_TEAM)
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

// The active objective from ins_objective_resource, as mapgen_director reads it. The plugin
// reads no capture progress, so captured_fraction is 0 and contested is false.
void AddObjective(JSONObject observation)
{
    int resource = FindEntityByClassname(-1, "ins_objective_resource");
    if (resource == -1 || !HasEntProp(resource, Prop_Send, "m_nActivePushPointIndex")
        || !HasEntProp(resource, Prop_Send, "m_vCPPositions"))
    {
        observation.SetNull("objective");
        return;
    }
    int active = GetEntProp(resource, Prop_Send, "m_nActivePushPointIndex");
    if (active < 0 || active >= GetEntPropArraySize(resource, Prop_Send, "m_vCPPositions"))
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
    objective.SetFloat("captured_fraction", 0.0);
    objective.SetBool("contested", false);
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

JSONObject Observe(int client, float t)
{
    JSONObject observation = new JSONObject();
    float position[3];
    float angles[3];
    GetClientAbsOrigin(client, position);
    GetClientEyeAngles(client, angles);
    observation.SetInt("player", GetClientUserId(client));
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
        }
    }
    if (g_inFlight)
    {
        return Plugin_Continue;
    }
    float t = RoundTime();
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
    request.Set("observations", observations);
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
    if (intent.HasKey("aim_error"))
    {
        JSONArray error = view_as<JSONArray>(intent.Get("aim_error"));
        if (error == null)
        {
            return false;
        }
        bool ok = error.Length == 2;
        if (ok)
        {
            aimError[0] = error.GetFloat(0);
            aimError[1] = error.GetFloat(1);
        }
        delete error;
        if (!ok)
        {
            return false;
        }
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
    g_hasIntent[client] = hasIntent;
    g_move[client] = move;
    g_movePoint[client] = point;
    g_stance[client] = stance;
    if (aimKind != g_aimKind[client] || aimAgent != g_aimAgent[client]
        || (aimKind == AIM_POINT && GetVectorDistance(aimPoint, g_aimPoint[client]) > 0.0))
    {
        // A new target of a held command: the offset read for the old one does not hold.
        g_barrelOffset[client][0] = 0.0;
        g_barrelOffset[client][1] = 0.0;
    }
    g_aimKind[client] = aimKind;
    g_aimAgent[client] = aimAgent;
    g_aimPoint[client] = aimPoint;
    g_fire[client] = command.GetBool("fire");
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

// Writes `value` little-endian at byte `offset` of the user command.
void WriteCommandInt(int offset, int value)
{
    for (int b = 0; b < 4; b++)
    {
        g_userCmd[offset + b] = (value >> (8 * b)) & 0xFF;
    }
}

// Queues one user command for each living puppet in a live round. The game runs it through
// PlayerRunCommand, where OnPlayerRunCmd fills it from the puppet's command.
public void OnGameFrame()
{
    g_costProfiler[COST_GAME_FRAME].Start();
    if (!g_roundLive || g_processUsercmds == null)
    {
        StopCost(COST_GAME_FRAME);
        return;
    }
    for (int i = 0; i < g_puppetCount; i++)
    {
        int client = g_puppets[i];
        if (IsClientInGame(client) && IsPlayerAlive(client))
        {
            g_commandNumber++;
            WriteCommandInt(USERCMD_COMMAND_NUMBER, g_commandNumber);
            WriteCommandInt(USERCMD_TICK_COUNT, GetGameTickCount());
            SDKCall(g_processUsercmds, client, g_userCmd, 1, 1, 0, false);
            g_userCmds[client]++;
        }
    }
    StopCost(COST_GAME_FRAME);
}

// The velocity and view the game gave a puppet once a user command ran.
public void OnPlayerRunCmdPost(int client, int buttons)
{
    if (!IsPuppet(client) || !IsPlayerAlive(client))
    {
        return;
    }
    if (Measuring())
    {
        MeasureRunCmdPost(client);
        FireControlRunCmdPost(client);
    }
    else if (g_roundLive)
    {
        NoteShot(client, buttons);
    }
    GetEntPropVector(client, Prop_Data, "m_vecAbsVelocity", g_readVel[client]);
    GetClientEyeAngles(client, g_readAngles[client]);
}

// The active weapon of `client`, or -1, and its clip in `clip`: -1 when the weapon has none.
// The netprops are the ones tug2's gg2_mstats2.sp reads to check its shot counts.
int ActiveWeapon(int client, int &clip)
{
    clip = -1;
    int weapon = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (weapon == -1 || !IsValidEntity(weapon))
    {
        return -1;
    }
    if (HasEntProp(weapon, Prop_Send, "m_iClip1"))
    {
        clip = GetEntProp(weapon, Prop_Send, "m_iClip1");
    }
    return weapon;
}

// True when `weapon` can fire again: its next primary attack time has come.
bool WeaponReady(int weapon)
{
    if (!HasEntProp(weapon, Prop_Send, "m_flNextPrimaryAttack"))
    {
        return true;
    }
    return GetEntPropFloat(weapon, Prop_Send, "m_flNextPrimaryAttack") <= GetGameTime();
}

// True while `weapon` reloads (smlib's Weapon_IsReloading reads the same netprop).
bool InReload(int weapon)
{
    return HasEntProp(weapon, Prop_Data, "m_bInReload") && GetEntProp(weapon, Prop_Data, "m_bInReload") != 0;
}

// The trigger and reload buttons of one user command. A held trigger fires a semi-automatic or pump
// weapon only once, so the trigger goes down only when it was up in the previous command and the
// weapon can fire again: every weapon then fires at its own cycle rate, an automatic one too. An
// empty magazine gets a tap of the reload button. The clip read here is the one NoteShot compares.
int TriggerButtons(int client, bool fire)
{
    int clip;
    int weapon = ActiveWeapon(client, clip);
    g_clipWeapon[client] = weapon == -1 ? INVALID_ENT_REFERENCE : EntIndexToEntRef(weapon);
    g_clipBefore[client] = clip;
    int buttons = 0;
    if (weapon != -1)
    {
        if (clip == 0)
        {
            if (!g_reloadDown[client] && !InReload(weapon))
            {
                buttons |= INS_RELOAD;
            }
        }
        else if (g_switchMode[client] == g_clipWeapon[client])
        {
            // The weapon fired more than one round for a press: a burst. Tap the fire-mode button,
            // in place of the trigger, once the burst is over, until it fires one round per press.
            if (!g_fireModeDown[client] && WeaponReady(weapon) && !InReload(weapon))
            {
                buttons |= INS_FIREMODE;
                g_switchMode[client] = INVALID_ENT_REFERENCE;
                char name[64];
                GetClientWeapon(client, name, sizeof(name));
                LogToGame("mapgen_puppet fire_mode uid=%d weapon=%s t=%.2f", GetClientUserId(client), name, RoundTime());
            }
        }
        else if (fire && !g_triggerDown[client] && WeaponReady(weapon))
        {
            buttons |= INS_ATTACK1;
            g_roundsSincePress[client] = 0;
        }
    }
    g_triggerDown[client] = (buttons & INS_ATTACK1) != 0;
    g_fireModeDown[client] = (buttons & INS_FIREMODE) != 0;
    g_reloadDown[client] = (buttons & INS_RELOAD) != 0;
    return buttons;
}

// A drop of the active weapon's clip over one user command is a shot that left the gun. `buttons` are
// the buttons the command ran with.
void NoteShot(int client, int buttons)
{
    int clip;
    int weapon = ActiveWeapon(client, clip);
    int ref = weapon == -1 ? INVALID_ENT_REFERENCE : EntIndexToEntRef(weapon);
    g_clipAfter[client] = clip;
    g_sprinting[client] = (buttons & INS_SPRINT) != 0;
    if (ref != g_clipWeapon[client] || clip < 0 || clip >= g_clipBefore[client])
    {
        return;
    }
    g_shots[client] += g_clipBefore[client] - clip;
    g_roundsSincePress[client] += g_clipBefore[client] - clip;
    if (g_roundsSincePress[client] > 1)
    {
        g_switchMode[client] = ref;
    }
    char name[64];
    GetClientWeapon(client, name, sizeof(name));
    // Both FindMuzzle results, read once the command fired, so a reader can compare them with where the
    // bullets of the same command struck (the bullet_hit and wall_hit lines).
    char muzzleFalse[96];
    char muzzleTrue[96];
    BulletMuzzles(client, muzzleFalse, muzzleTrue, sizeof(muzzleFalse));
    // `target`, `los`, the muzzle fields and `range` are those of this command's line-of-fire check.
    LogToGame("mapgen_puppet shot uid=%d weapon=%s clip_before=%d clip_after=%d sprint=%d target=%d los=%d muzzle_hit=%d muzzle_offset=%.1f muzzle_err=%.1f range=%.1f find_muzzle_false=%s find_muzzle_true=%s t=%.2f",
        GetClientUserId(client), name, g_clipBefore[client], clip, (buttons & INS_SPRINT) != 0, g_targetUser[client],
        g_los[client], g_muzzleHit[client], g_muzzleOffset[client], g_muzzleErr[client], g_range[client], muzzleFalse,
        muzzleTrue, RoundTime());
}

// Turns `current` toward `wanted` by at most `step` degrees, the short way round.
float TurnToward(float current, float wanted, float step)
{
    float delta = wanted - current;
    while (delta > 180.0)
    {
        delta -= 360.0;
    }
    while (delta < -180.0)
    {
        delta += 360.0;
    }
    if (delta > step)
    {
        delta = step;
    }
    else if (delta < -step)
    {
        delta = -step;
    }
    return current + delta;
}

float Clamp(float value, float low, float high)
{
    return value < low ? low : (value > high ? high : value);
}

// The angle in degrees in (-180, 180].
float WrapAngle(float angle)
{
    while (angle > 180.0)
    {
        angle -= 360.0;
    }
    while (angle <= -180.0)
    {
        angle += 360.0;
    }
    return angle;
}

// Turns the view `view` of `client`, the view the engine holds, so that its barrel points at `target`
// turned by the aim error `errorYaw` and `errorPitch` (degrees, pitch upward). The bullets leave along
// the barrel, which free aim and sway hold a few degrees off the view. The view aims at that point less
// an estimate of the barrel's offset from the view (g_barrelOffset), at most `step` degrees per axis.
// The estimate moves OFFSET_GAIN of the way toward the offset read in this tick and stays within
// MAX_BARREL_OFFSET; a barrel more than BARREL_TRUST degrees off the aimed point resets it. The error is
// never added into the view, so a barrel that lags the view cannot wind the view up to the pitch clamp.
// The same steps, in the same order, are mapgen.build.puppet_level0.TickAim.tick. Records in
// g_steerErr the angle from the barrel to the aimed point before the turn.
void SteerBarrel(int client, const float eye[3], const float target[3], float errorYaw, float errorPitch, float step,
    float view[3])
{
    float muzzle[3];
    float barrel[3];
    float barrelAngles[3];
    float direction[3];
    float wanted[3];
    ShotPath(client, eye, view, muzzle, barrel);
    GetVectorAngles(barrel, barrelAngles);
    SubtractVectors(target, muzzle, direction);
    GetVectorAngles(direction, wanted);
    // Source pitch grows downward; the aim error's pitch is upward, as in the simulator.
    float aimed[3];
    aimed[0] = WrapAngle(wanted[0] - errorPitch);
    aimed[1] = WrapAngle(wanted[1] + errorYaw);
    float aimedDirection[3];
    GetAngleVectors(aimed, aimedDirection, NULL_VECTOR, NULL_VECTOR);
    g_steerErr[client] = AimError(barrelAngles, aimedDirection);
    float readPitch = WrapAngle(barrelAngles[0] - view[0]);
    float readYaw = WrapAngle(barrelAngles[1] - view[1]);
    float missPitch = WrapAngle(aimed[0] - view[0] - readPitch);
    float missYaw = WrapAngle(aimed[1] - view[1] - readYaw);
    if (FloatAbs(missYaw) > BARREL_TRUST || FloatAbs(missPitch) > BARREL_TRUST)
    {
        g_barrelOffset[client][0] = 0.0;
        g_barrelOffset[client][1] = 0.0;
    }
    else
    {
        g_barrelOffset[client][1] = Clamp(g_barrelOffset[client][1] + OFFSET_GAIN * (readYaw - g_barrelOffset[client][1]),
            -MAX_BARREL_OFFSET, MAX_BARREL_OFFSET);
        g_barrelOffset[client][0] = Clamp(g_barrelOffset[client][0] + OFFSET_GAIN * (readPitch - g_barrelOffset[client][0]),
            -MAX_BARREL_OFFSET, MAX_BARREL_OFFSET);
    }
    float goalYaw = aimed[1] - g_barrelOffset[client][1];
    float goalPitch = Clamp(aimed[0] - g_barrelOffset[client][0], -PITCH_LIMIT, PITCH_LIMIT);
    view[1] = WrapAngle(view[1] + Clamp(WrapAngle(goalYaw - view[1]), -step, step));
    view[0] = Clamp(view[0] + Clamp(WrapAngle(goalPitch - view[0]), -step, step), -PITCH_LIMIT, PITCH_LIMIT);
    view[2] = 0.0;
}

// The point a primitive steers to `t` seconds after it started, as mapgen.sim.kinematics places it.
void PrimitivePosition(int client, float speed, float t, float out[3])
{
    float origin[3];
    origin = g_primitiveOrigin[client];
    float point[3];
    point = g_heldPrimitivePoint[client];
    float side = float(g_heldPrimitiveSide[client]);
    out[2] = origin[2];
    if (g_heldPrimitive[client] == PRIMITIVE_PIE_CORNER)
    {
        float start = ArcTangent2(origin[1] - point[1], origin[0] - point[0]);
        float sweep = DegToRad(PIE_SWEEP) * side;
        float angle = start + Clamp(speed * t / (CORNER_RADIUS * FloatAbs(sweep)), -1.0, 1.0) * sweep;
        out[0] = point[0] + CORNER_RADIUS * Cosine(angle);
        out[1] = point[1] + CORNER_RADIUS * Sine(angle);
        return;
    }
    float yaw = ArcTangent2(point[1] - origin[1], point[0] - origin[0]);
    float rightX = Sine(yaw);
    float rightY = -Cosine(yaw);
    float offset;
    if (g_heldPrimitive[client] == PRIMITIVE_PEEK)
    {
        float outTime = PEEK_OFFSET / (speed > 0.000001 ? speed : 0.000001);
        if (t < outTime)
        {
            offset = speed * t;
        }
        else if (t < outTime + PEEK_HOLD)
        {
            offset = PEEK_OFFSET;
        }
        else
        {
            offset = PEEK_OFFSET - speed * (t - outTime - PEEK_HOLD);
            if (offset < 0.0)
            {
                offset = 0.0;
            }
        }
        offset *= side;
    }
    else
    {
        float width = speed * STRAFE_SPEED_FACTOR * STRAFE_PERIOD;
        float phase = t / STRAFE_PERIOD;
        phase -= 2.0 * float(RoundToFloor(phase / 2.0));
        offset = side * width * (phase <= 1.0 ? phase : 2.0 - phase);
    }
    out[0] = origin[0] + rightX * offset;
    out[1] = origin[1] + rightY * offset;
}

// Level 0 of an intent for one tick: sets the view in `view`, the wished move on the map plane in
// `dx`, `dy` (a unit vector or zero) with its speed in `input`, and returns whether to fire.
bool RunIntent(int client, const float origin[3], const float eye[3], float view[3], float &dx, float &dy, float &input)
{
    float now = GetGameTime();
    float tick = GetTickInterval();
    int primitive = g_intentPrimitive[client];
    if (primitive != g_heldPrimitive[client] || g_intentPrimitiveSide[client] != g_heldPrimitiveSide[client]
        || GetVectorDistance(g_intentPrimitivePoint[client], g_heldPrimitivePoint[client]) > 0.0)
    {
        g_heldPrimitive[client] = primitive;
        g_heldPrimitivePoint[client] = g_intentPrimitivePoint[client];
        g_heldPrimitiveSide[client] = g_intentPrimitiveSide[client];
        g_primitiveSince[client] = now;
        g_primitiveOrigin[client] = origin;
    }
    float cap = g_intentCrouch[client] ? MAX_CROUCH_SPEED : MAX_SPEED;
    float speed = g_intentSpeed[client] < 0.0 ? cap : Clamp(g_intentSpeed[client], 0.0, cap);

    dx = 0.0;
    dy = 0.0;
    input = 0.0;
    float goal[3];
    bool moving = false;
    float arrive = ARRIVE_DISTANCE;
    if (primitive != PRIMITIVE_NONE)
    {
        PrimitivePosition(client, speed, now - g_primitiveSince[client] + tick, goal);
        moving = true;
        arrive = PRIMITIVE_ARRIVE;
    }
    else if (g_intentMove[client])
    {
        goal = g_intentMovePoint[client];
        moving = true;
    }
    if (moving)
    {
        float gx = goal[0] - origin[0];
        float gy = goal[1] - origin[1];
        float length = SquareRoot(gx * gx + gy * gy);
        if (length >= arrive)
        {
            dx = gx / length;
            dy = gy / length;
            // A primitive steers to where it is due this tick and no farther.
            input = primitive != PRIMITIVE_NONE && length / tick < speed ? length / tick : speed;
        }
    }

    int kind = g_intentAimKind[client];
    if (kind != g_heldAimKind[client] || (kind == AIM_AGENT && g_intentAimAgent[client] != g_heldAimAgent[client])
        || (kind == AIM_POINT && GetVectorDistance(g_intentAimPoint[client], g_heldAimPoint[client]) > 0.0))
    {
        g_heldAimKind[client] = kind;
        g_heldAimAgent[client] = g_intentAimAgent[client];
        g_heldAimPoint[client] = g_intentAimPoint[client];
        g_aimSince[client] = now;
        g_barrelOffset[client][0] = 0.0;
        g_barrelOffset[client][1] = 0.0;
    }
    float target[3];
    bool aiming = false;
    if (kind == AIM_POINT)
    {
        target = g_intentAimPoint[client];
        aiming = true;
    }
    else if (kind == AIM_AGENT)
    {
        int other = GetClientOfUserId(g_intentAimAgent[client]);
        if (other != 0 && IsClientInGame(other) && IsPlayerAlive(other))
        {
            LiveTarget(other, target);
            aiming = true;
        }
    }
    float step = g_turnRate.FloatValue * tick;
    if (aiming && now >= g_aimSince[client] + REACTION_SECONDS - 0.0001)
    {
        SteerBarrel(client, eye, target, g_intentAimError[client][0], g_intentAimError[client][1], step, view);
        // The fire cone is checked against the barrel the game reads in CheckLineOfFire, not against
        // where this turn should put it: the barrel lags the view inside the free-aim deadzone.
        return g_intentFire[client] && kind == AIM_AGENT && EnemyInSight(client, g_intentAimAgent[client]);
    }
    if (kind == AIM_NONE && input > 0.0)
    {
        // With nothing to aim at, the puppet looks where it goes, so it walks forward at full speed.
        view[1] = TurnToward(view[1], RadToDeg(ArcTangent2(dy, dx)), step);
        view[2] = 0.0;
    }
    return false;
}

public bool TraceSkipShooter(int entity, int mask, any shooter)
{
    return entity != shooter;
}

// The line-of-fire radius of the weapon `client` holds: wider for a shotgun.
float LineOfFireRadius(int client)
{
    char weapon[64];
    GetClientWeapon(client, weapon, sizeof(weapon));
    ReplaceStringEx(weapon, sizeof(weapon), "weapon_", "");
    for (int i = 0; i < sizeof(SHOTGUN_NAMES); i++)
    {
        if (StrEqual(weapon, SHOTGUN_NAMES[i]))
        {
            return SHOTGUN_LINE_OF_FIRE_RADIUS;
        }
    }
    return LINE_OF_FIRE_RADIUS;
}

// The distance from `point` to the segment from `start` to `end`, its ends included, as
// mapgen.build.puppet_level0._segment_miss.
float SegmentMiss(const float point[3], const float start[3], const float end[3])
{
    float line[3];
    float offset[3];
    SubtractVectors(end, start, line);
    SubtractVectors(point, start, offset);
    float length2 = GetVectorDotProduct(line, line);
    float along = length2 > 0.0 ? Clamp(GetVectorDotProduct(offset, line) / length2, 0.0, 1.0) : 0.0;
    ScaleVector(line, along);
    return GetVectorDistance(offset, line);
}

// How close the body of `other` comes to the shot from `start` to `end`: the least distance of its
// feet, its eyes and the point between, so a crouched teammate and a low shot through a chest count.
float BodyMiss(int other, const float start[3], const float end[3])
{
    float feet[3];
    float head[3];
    float middle[3];
    GetClientAbsOrigin(other, feet);
    GetClientEyePosition(other, head);
    AddVectors(feet, head, middle);
    ScaleVector(middle, 0.5);
    float miss = SegmentMiss(feet, start, end);
    float m = SegmentMiss(middle, start, end);
    if (m < miss)
    {
        miss = m;
    }
    m = SegmentMiss(head, start, end);
    return m < miss ? m : miss;
}

// The teammate of `client` in its line of fire, or 0. The shot is checked along two segments from
// `eye`: to the eyes of the target (`target`) and along the view the puppet holds (`aimed`, the same
// length), since the aim error turns the view off the target by up to FIRE_CONE degrees. A teammate
// blocks when the engine trace to the target hits it first, or when its body comes closer than
// `radius` to either segment, the ends included: a teammate pressed against the shooter, even a step
// behind its eyes, stands where the bullets leave the gun. Of the blockers, the one nearest the
// shooter is returned; `miss` gets its distance to the shot and `traced` the entity the trace hit
// (-1 for none). mapgen.build.puppet_level0.line_of_fire_blocker is the Python form.
int TeammateInLineOfFire(int client, const float eye[3], const float target[3], const float aimed[3], float radius,
    float &miss, int &traced)
{
    int team = GetClientTeam(client);
    Handle trace = TR_TraceRayFilterEx(eye, target, MASK_SHOT, RayType_EndPoint, TraceSkipShooter, client);
    int hit = TR_DidHit(trace) ? TR_GetEntityIndex(trace) : -1;
    delete trace;
    traced = hit;
    miss = 0.0;
    if (hit > 0 && hit <= MaxClients && IsClientInGame(hit) && GetClientTeam(hit) == team)
    {
        return hit;
    }
    int nearest = 0;
    float nearestDistance = 0.0;
    for (int other = 1; other <= MaxClients; other++)
    {
        if (other == client || !IsClientInGame(other) || !IsPlayerAlive(other) || GetClientTeam(other) != team)
        {
            continue;
        }
        float m = BodyMiss(other, eye, target);
        float viewMiss = BodyMiss(other, eye, aimed);
        if (viewMiss < m)
        {
            m = viewMiss;
        }
        if (m >= radius)
        {
            continue;
        }
        float feet[3];
        GetClientAbsOrigin(other, feet);
        float distance = GetVectorDistance(feet, eye);
        if (nearest == 0 || distance < nearestDistance)
        {
            nearest = other;
            nearestDistance = distance;
            miss = m;
        }
    }
    return nearest;
}

// The unit move on the map plane across the line from `eye` to `target`, to the side away from
// `blocker`, as mapgen.build.puppet_level0.sidestep.
void Sidestep(const float eye[3], const float target[3], const float blocker[3], float &dx, float &dy)
{
    float lx = target[0] - eye[0];
    float ly = target[1] - eye[1];
    float length = SquareRoot(lx * lx + ly * ly);
    dx = 0.0;
    dy = 0.0;
    if (length <= 0.0)
    {
        return;
    }
    float cross = lx * (blocker[1] - eye[1]) - ly * (blocker[0] - eye[0]);
    // The blocker on the left (or on the line) sends the puppet right.
    float side = cross >= 0.0 ? 1.0 : -1.0;
    dx = side * ly / length;
    dy = -side * lx / length;
}

// Moves `point` on the body of `other` by one tick of its velocity: where it is when the user command
// runs, not where the last tick left it.
void Lead(int other, float point[3])
{
    float velocity[3];
    GetEntPropVector(other, Prop_Data, "m_vecAbsVelocity", velocity);
    ScaleVector(velocity, GetTickInterval());
    AddVectors(point, velocity, point);
}

// The live aim point on `other`: its eyes, led by its velocity (see Lead). The view and the line of
// fire use it in every tick, so a moving target is never aimed at where the brain last saw it.
void LiveTarget(int other, float out[3])
{
    GetClientEyePosition(other, out);
    Lead(other, out);
}

// Whether a shot of `client` from `eye` reaches the player `other`: a MASK_SHOT trace, the shooter
// skipped, to the eyes or to the chest of `other` (each led by its velocity) hits `other` first. The puppet's own sight check
// (`Sees`) counts only the world, so it sees through props, windows and teammates that stop a bullet.
bool ShotReaches(int client, int other, const float eye[3])
{
    float feet[3];
    float points[2][3];
    GetClientAbsOrigin(other, feet);
    GetClientEyePosition(other, points[0]);
    for (int i = 0; i < 3; i++)
    {
        points[1][i] = feet[i] + (points[0][i] - feet[i]) * CHEST_HEIGHT_SHARE;
    }
    for (int p = 0; p < 2; p++)
    {
        float ray[3];
        float end[3];
        Lead(other, points[p]);
        SubtractVectors(points[p], eye, ray);
        NormalizeVector(ray, ray);
        ScaleVector(ray, SHOT_TRACE_OVERSHOOT);
        AddVectors(points[p], ray, end);
        Handle trace = TR_TraceRayFilterEx(eye, end, MASK_SHOT, RayType_EndPoint, TraceSkipShooter, client);
        int hit = TR_DidHit(trace) ? TR_GetEntityIndex(trace) : -1;
        delete trace;
        if (hit == other)
        {
            return true;
        }
    }
    return false;
}

// Where the next bullet of `client` leaves from (`start`) and its unit direction (`direction`). The
// game's CINSWeaponBallistic::FireBullet takes both from CINSWeapon::FindMuzzle, which follows lean,
// sway and free aim, so a bullet can leave far from the eye and off the view. tug2's
// gg2_heavy_ammo.sp (TraceShot) makes the same call. For a puppet the aim check logs showed the call
// give the eye and a fixed direction along +x whatever the view, so that direction is not the barrel.
// Free aim never holds the barrel more than a few degrees off the view, so a direction more than
// BARREL_TRUST degrees off the view the engine holds is not the barrel either. In both cases, without
// the call, or without a weapon, the shot goes from `eye` along `view`.
void ShotPath(int client, const float eye[3], const float view[3], float start[3], float direction[3])
{
    int weapon = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (g_findMuzzle != null && weapon > MaxClients && IsValidEntity(weapon))
    {
        SDKCall(g_findMuzzle, weapon, start, direction, false);
        if (GetVectorLength(direction) > 0.0)
        {
            NormalizeVector(direction, direction);
            bool axis = direction[0] > 1.0 - AXIS_TOLERANCE;
            float barrelAngles[3];
            float held[3];
            GetVectorAngles(direction, barrelAngles);
            GetClientEyeAngles(client, held);
            if (!axis && FloatAbs(WrapAngle(barrelAngles[0] - held[0])) <= BARREL_TRUST
                && FloatAbs(WrapAngle(barrelAngles[1] - held[1])) <= BARREL_TRUST)
            {
                return;
            }
        }
    }
    start = eye;
    GetAngleVectors(view, direction, NULL_VECTOR, NULL_VECTOR);
}

// Writes the view `view` of `client` to the places mapgen_puppet_fire_angles names, so the weapon fires
// along the view: the eye-angle netprops a network client's commands set, and the view model, whose
// muzzle attachment the weapon may take the bullet's direction from.
void HoldFireAngles(int client, const float view[3])
{
    int mode = g_fireAngles.IntValue;
    if ((mode & FIRE_ANGLES_EYE_PROP) != 0 && HasEntProp(client, Prop_Send, "m_angEyeAngles[0]")
        && HasEntProp(client, Prop_Send, "m_angEyeAngles[1]"))
    {
        SetEntPropFloat(client, Prop_Send, "m_angEyeAngles[0]", view[0]);
        SetEntPropFloat(client, Prop_Send, "m_angEyeAngles[1]", view[1]);
    }
    if ((mode & FIRE_ANGLES_VIEWMODEL) != 0 && HasEntProp(client, Prop_Send, "m_hViewModel"))
    {
        int viewModel = GetEntPropEnt(client, Prop_Send, "m_hViewModel", 0);
        if (viewModel > MaxClients && IsValidEntity(viewModel))
        {
            float eye[3];
            GetClientEyePosition(client, eye);
            TeleportEntity(viewModel, eye, view, NULL_VECTOR);
        }
    }
}

// The path the next bullet of `client` takes, for the fire gate: CINSWeapon::FindMuzzle's start and
// direction as the game's FireBullet reads them, whatever way they point, since the bullets follow
// that direction even where it is not the view. Without the call or a weapon, the eye and the view.
void BulletPath(int client, const float eye[3], const float view[3], float start[3], float direction[3])
{
    int weapon = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (g_findMuzzle != null && weapon > MaxClients && IsValidEntity(weapon))
    {
        SDKCall(g_findMuzzle, weapon, start, direction, false);
        if (GetVectorLength(direction) > 0.0)
        {
            NormalizeVector(direction, direction);
            return;
        }
    }
    start = eye;
    GetAngleVectors(view, direction, NULL_VECTOR, NULL_VECTOR);
}

// The largest angle in degrees between the barrel and a target `distance` units away that lets the
// puppet fire: the angle half a body covers there, kept between MIN_FIRE_CONE and FIRE_CONE.
float FireCone(float distance)
{
    if (distance <= 0.0)
    {
        return FIRE_CONE;
    }
    float size = RadToDeg(ArcTangent2(TARGET_HALF_WIDTH, distance));
    return Clamp(size, MIN_FIRE_CONE, FIRE_CONE);
}

// One line per tick for STEER_LOG_SECONDS after `client` starts to aim at the player of user id
// `userid`: the barrel error the game reads in this tick and the fire cone it must reach.
void LogSteer(int client, int userid)
{
    float now = GetGameTime();
    if (g_steerTarget[client] != userid)
    {
        g_steerTarget[client] = userid;
        g_steerSince[client] = now;
    }
    if (now - g_steerSince[client] <= STEER_LOG_SECONDS)
    {
        LogToGame("mapgen_puppet steer uid=%d target=%d muzzle_err=%.1f steer_err=%.1f fire_cone=%.1f range=%.1f since=%.3f t=%.2f",
            GetClientUserId(client), userid, g_muzzleErr[client], g_steerErr[client], g_fireCone[client], g_range[client],
            now - g_steerSince[client], RoundTime());
    }
}

// The angle in degrees between the view `view` and the direction `direction`.
float AimError(const float view[3], const float direction[3])
{
    float heading[3];
    float unit[3];
    GetAngleVectors(view, heading, NULL_VECTOR, NULL_VECTOR);
    NormalizeVector(direction, unit);
    return RadToDeg(ArcCosine(Clamp(GetVectorDotProduct(heading, unit), -1.0, 1.0)));
}

// Whether a shot of `client` from `from` reaches the point `target` on a wall: a MASK_SHOT trace, the
// shooter skipped, toward the point stops in the world within FIRE_CONTROL_TARGET_RADIUS of it.
bool PointReached(int client, const float from[3], const float target[3])
{
    float ray[3];
    float end[3];
    float stop[3];
    SubtractVectors(target, from, ray);
    NormalizeVector(ray, ray);
    ScaleVector(ray, SHOT_TRACE_OVERSHOOT);
    AddVectors(target, ray, end);
    Handle trace = TR_TraceRayFilterEx(from, end, MASK_SHOT, RayType_EndPoint, TraceSkipShooter, client);
    int hit = TR_DidHit(trace) ? TR_GetEntityIndex(trace) : -1;
    TR_GetEndPosition(stop, trace);
    delete trace;
    return hit == 0 && GetVectorDistance(stop, target) <= FIRE_CONTROL_TARGET_RADIUS;
}

// Records the agent `client` aims at for the diagnostic line, and holds the shot while a teammate
// stands in the line of fire: `fire` turns false and the wished move (`dx`, `dy`, `scale`) steps
// sideways out of the line.
void CheckLineOfFire(int client, const float eye[3], const float view[3], bool &fire, float &dx, float &dy, float &scale)
{
    int userid = 0;
    if (g_hasIntent[client] ? g_intentAimKind[client] == AIM_AGENT : g_aimKind[client] == AIM_AGENT)
    {
        userid = g_hasIntent[client] ? g_intentAimAgent[client] : g_aimAgent[client];
    }
    g_targetUser[client] = 0;
    g_targetTeam[client] = 0;
    g_blockedBy[client] = 0;
    g_los[client] = 0;
    g_muzzleHit[client] = 0;
    g_muzzleOffset[client] = -1.0;
    g_muzzleErr[client] = -1.0;
    g_fireCone[client] = -1.0;
    g_range[client] = -1.0;
    int other = userid != 0 ? GetClientOfUserId(userid) : 0;
    float target[3];
    float direction[3];
    // The fire-control test's shooter aims at a point on a wall: the same checks run against it, with
    // the wall in place of the target player.
    bool point = FireControlTarget(client, target);
    if (!point)
    {
        if (other == 0 || !IsClientInGame(other) || !IsPlayerAlive(other))
        {
            g_steerTarget[client] = 0;
            return;
        }
        LiveTarget(other, target);
        if (g_brainSeen[client][other])
        {
            float feet[3];
            GetClientAbsOrigin(other, feet);
            g_brainShift[client] = GetVectorDistance(g_brainPos[client][other], feet);
            Format(g_targetBrain[client], sizeof(g_targetBrain[]), "%.1f,%.1f,%.1f", g_brainPos[client][other][0],
                g_brainPos[client][other][1], g_brainPos[client][other][2]);
        }
        else
        {
            g_brainShift[client] = -1.0;
            strcopy(g_targetBrain[client], sizeof(g_targetBrain[]), "none");
        }
        g_targetUser[client] = userid;
        g_targetTeam[client] = GetClientTeam(other);
    }
    g_range[client] = GetVectorDistance(eye, target);
    g_targetPos[client] = target;
    SubtractVectors(target, eye, direction);
    GetVectorAngles(direction, g_targetAngles[client]);
    g_targetAngles[client][0] = WrapAngle(g_targetAngles[client][0]);
    g_targetAngles[client][1] = WrapAngle(g_targetAngles[client][1]);
    g_aimErr[client] = AimError(view, direction);
    if (point)
    {
        g_los[client] = PointReached(client, eye, target) ? 1 : 0;
    }
    else
    {
        g_los[client] = ShotReaches(client, other, eye) ? 1 : 0;
    }
    // The bullet's own path: from the muzzle along the direction the game fires in, as far as the target
    // and the overshoot past it that ShotReaches uses, and not the barrel the steering trusts.
    float muzzle[3];
    float muzzleDirection[3];
    float muzzleAngles[3];
    float muzzleEnd[3];
    float toTarget[3];
    BulletPath(client, eye, view, muzzle, muzzleDirection);
    SubtractVectors(target, muzzle, toTarget);
    GetVectorAngles(muzzleDirection, muzzleAngles);
    g_muzzleOffset[client] = GetVectorDistance(eye, muzzle);
    g_muzzleErr[client] = AimError(muzzleAngles, toTarget);
    g_fireCone[client] = FireCone(GetVectorLength(toTarget));
    LogSteer(client, userid);
    muzzleEnd = muzzleDirection;
    ScaleVector(muzzleEnd, GetVectorLength(toTarget) + SHOT_TRACE_OVERSHOOT);
    AddVectors(muzzle, muzzleEnd, muzzleEnd);
    Handle trace = TR_TraceRayFilterEx(muzzle, muzzleEnd, MASK_SHOT, RayType_EndPoint, TraceSkipShooter, client);
    int muzzleHit = TR_DidHit(trace) ? TR_GetEntityIndex(trace) : -1;
    float muzzleStop[3];
    TR_GetEndPosition(muzzleStop, trace);
    delete trace;
    if (point && GetVectorDistance(muzzleStop, target) > FIRE_CONTROL_TARGET_RADIUS)
    {
        // A point target leaves `other` at 0, the world's entity index, so the bullet reaches it when it
        // stops in the wall at the point; a stop anywhere else is no hit on the target.
        muzzleHit = -1;
    }
    if (muzzleHit > 0 && muzzleHit <= MaxClients && IsClientInGame(muzzleHit))
    {
        g_muzzleHit[client] = GetClientUserId(muzzleHit);
    }
    if (!fire)
    {
        return;
    }
    if (g_steerErr[client] < 0.0 || g_steerErr[client] > g_fireCone[client])
    {
        // The barrel the game reads in this tick is still off the aimed point: keep turning, hold the shot.
        fire = false;
        return;
    }
    if (g_los[client] == 0)
    {
        // The shot would stop in a wall, a prop or a teammate before the target.
        fire = false;
        return;
    }
    // The shot along the view the puppet holds, as far as the target.
    float heading[3];
    float aimed[3];
    GetAngleVectors(view, heading, NULL_VECTOR, NULL_VECTOR);
    ScaleVector(heading, GetVectorLength(direction));
    AddVectors(eye, heading, aimed);
    float miss;
    int traced;
    float radius = LineOfFireRadius(client);
    if (g_lastBlocker[client] != 0)
    {
        // Blocked in the last tick: hold until the teammates clear the margin too.
        radius += LINE_OF_FIRE_RELEASE_MARGIN;
    }
    int blocker = TeammateInLineOfFire(client, eye, target, aimed, radius, miss, traced);
    if (blocker == 0)
    {
        // The bullet leaves from the muzzle: a teammate between the muzzle and the target, or near
        // that path, blocks it too.
        blocker = TeammateInLineOfFire(client, muzzle, target, muzzleEnd, radius, miss, traced);
    }
    if (blocker == 0 && muzzleHit != other)
    {
        // The bullet from the muzzle would stop in a wall or a prop, or go wide of the target.
        g_lastBlocker[client] = 0;
        fire = false;
        return;
    }
    if (blocker == 0)
    {
        g_lastBlocker[client] = 0;
        return;
    }
    float at[3];
    GetClientEyePosition(blocker, at);
    fire = false;
    g_blockedBy[client] = GetClientUserId(blocker);
    if (g_lastBlocker[client] != g_blockedBy[client])
    {
        // One line each time a new teammate starts to block, not one per tick.
        g_lastBlocker[client] = g_blockedBy[client];
        LogToGame("mapgen_puppet line_of_fire uid=%d blocker=%d team=%d target=%d miss=%.1f trace=%d t=%.2f",
            GetClientUserId(client), g_blockedBy[client], GetClientTeam(blocker), userid, miss, traced, RoundTime());
    }
    Sidestep(eye, target, at, dx, dy);
    scale = 1.0;
}

// Whether `client` may fire at the player of user id `userid`: a living player of the other team
// whose eyes it sees.
bool EnemyInSight(int client, int userid)
{
    int other = GetClientOfUserId(userid);
    return other != 0 && other != client && IsClientInGame(other) && IsPlayerAlive(other)
        && GetClientTeam(other) != GetClientTeam(client) && Sees(client, other);
}

// Stuck detection for one user command: a wished move whose read speed stayed below STUCK_SPEED
// for STUCK_SECONDS starts a recovery of RECOVER_SECONDS, each to the other side. Turns the wished
// move (`dx`, `dy`) half aside while the puppet recovers, and returns whether to jump: on the first
// tick of a recovery only. mapgen.build.puppet_level0.StuckGuard is the Python form.
bool GuardStuck(int client, float wished, float &dx, float &dy)
{
    float now = GetGameTime();
    bool jump = false;
    if (now >= g_recoverUntil[client])
    {
        float read = SquareRoot(g_readVel[client][0] * g_readVel[client][0] + g_readVel[client][1] * g_readVel[client][1]);
        if (wished <= 0.0 || read >= STUCK_SPEED)
        {
            g_blockedSince[client] = -1.0;
            return false;
        }
        if (g_blockedSince[client] < 0.0)
        {
            g_blockedSince[client] = now;
            return false;
        }
        if (now - g_blockedSince[client] < STUCK_SECONDS - 0.000001)
        {
            return false;
        }
        g_blockedSince[client] = -1.0;
        g_recoverSide[client] = -g_recoverSide[client];
        g_recoverUntil[client] = now + RECOVER_SECONDS;
        jump = true;
        float origin[3];
        GetClientAbsOrigin(client, origin);
        LogToGame("mapgen_puppet stuck uid=%d side=%d x=%.1f y=%.1f z=%.1f t=%.2f", GetClientUserId(client),
            g_recoverSide[client], origin[0], origin[1], origin[2], RoundTime());
    }
    float side = float(g_recoverSide[client]);
    float x = dx + dy * side;
    float y = dy - dx * side;
    float length = SquareRoot(x * x + y * y);
    if (length > 0.0)
    {
        dx = x / length;
        dy = y / length;
    }
    return jump;
}

public Action OnPlayerRunCmd(int client, int &buttons, int &impulse, float vel[3], float angles[3], int &weapon)
{
    if (!g_roundLive || !IsPuppet(client) || !IsPlayerAlive(client))
    {
        return Plugin_Continue;
    }
    g_costProfiler[COST_RUN_CMD].Start();
    // The shooter of the fire-control test runs the normal command path, so the real fire gate decides.
    bool fireControl = FireControlShooting(client);
    if (Measuring() && !fireControl)
    {
        Action measured = MeasureRunCmd(client, buttons, vel, angles);
        StopCost(COST_RUN_CMD);
        return measured;
    }
    float eye[3];
    float origin[3];
    float view[3];
    GetClientEyePosition(client, eye);
    GetClientAbsOrigin(client, origin);
    GetClientEyeAngles(client, view);

    float dx = 0.0;
    float dy = 0.0;
    // The move input as a share of MOVE_INPUT; an intent asks for its own speed.
    float scale = 1.0;
    bool fire = g_fire[client];
    g_steerErr[client] = -1.0;
    if (g_hasIntent[client])
    {
        float input;
        fire = RunIntent(client, origin, eye, view, dx, dy, input);
        scale = input / MOVE_INPUT;
    }
    else
    {
        HeldCommandMove(client, origin, dx, dy);
        HeldCommandView(client, eye, dx, dy, view);
        fire = fire && g_aimKind[client] == AIM_AGENT && EnemyInSight(client, g_aimAgent[client]);
        if (fireControl)
        {
            // The fire-control test's shooter aims at a point, not at an enemy: the line of fire alone decides.
            fire = g_fire[client];
        }
    }
    CheckLineOfFire(client, eye, view, fire, dx, dy, scale);
    if (fireControl)
    {
        // The test's shooter keeps its station: a sidestep would clear the line it tests.
        dx = 0.0;
        dy = 0.0;
    }
    bool jump = GuardStuck(client, (dx != 0.0 || dy != 0.0) ? scale * MOVE_INPUT : 0.0, dx, dy);
    // A fake client's view is the engine's own: after a spawn its fix-angle flag stays set, as no
    // network client confirms it, and PlayerRunCommand then copies the player's old view over the
    // command's angles, so the puppet would keep walking and shooting along its spawn view. Writing
    // the view to the player too makes the command's angles hold.
    TeleportEntity(client, NULL_VECTOR, view, NULL_VECTOR);
    HoldFireAngles(client, view);
    angles = view;

    // World direction to the view's frame: ahead along the yaw, side positive to the right.
    float yaw = DegToRad(view[1]);
    float ahead = dx * Cosine(yaw) + dy * Sine(yaw);
    float side = dx * Sine(yaw) - dy * Cosine(yaw);
    vel[0] = ahead * MOVE_INPUT;
    vel[1] = side * MOVE_INPUT;
    vel[2] = 0.0;
    ScaleVector(vel, scale);
    if (scale <= 0.0)
    {
        ahead = 0.0;
        side = 0.0;
    }
    // A puppet never sprints: a sprinting player cannot fire.
    buttons &= ~(INS_FORWARD | INS_BACKWARD | INS_LEFT | INS_RIGHT | INS_DUCK | INS_PRONE | INS_ATTACK1 | INS_JUMP
        | INS_RELOAD | INS_SPRINT | INS_FIREMODE);
    if (jump)
    {
        buttons |= INS_JUMP;
    }
    if (ahead > 0.1)
    {
        buttons |= INS_FORWARD;
    }
    else if (ahead < -0.1)
    {
        buttons |= INS_BACKWARD;
    }
    if (side > 0.1)
    {
        buttons |= INS_RIGHT;
    }
    else if (side < -0.1)
    {
        buttons |= INS_LEFT;
    }

    // Prone is a toggle: press it for one tick, then release, while the stance is wrong.
    bool prone = GetEntProp(client, Prop_Send, "m_iCurrentStance") == STANCE_PRONE;
    bool wantProne = g_stance[client] == STANCE_PRONE;
    if (prone != wantProne && !g_pronePressed[client])
    {
        buttons |= INS_PRONE;
        g_pronePressed[client] = true;
    }
    else
    {
        g_pronePressed[client] = false;
    }
    if (g_stance[client] == 1 && !prone)
    {
        buttons |= INS_DUCK;
    }
    buttons |= TriggerButtons(client, fire);
    g_runCmds[client]++;
    g_setButtons[client] = buttons;
    g_setVel[client] = vel;
    g_setAngles[client] = angles;
    StopCost(COST_RUN_CMD);
    return Plugin_Changed;
}

// The view of a held command without an intent: turned at the turn rate so that the barrel points at
// its aim target, or with no aim target toward its wished move (`dx`, `dy`).
void HeldCommandView(int client, const float eye[3], float dx, float dy, float view[3])
{
    float target[3];
    bool aiming = false;
    if (g_aimKind[client] == AIM_POINT)
    {
        target = g_aimPoint[client];
        aiming = true;
    }
    else if (g_aimKind[client] == AIM_AGENT)
    {
        int other = GetClientOfUserId(g_aimAgent[client]);
        if (other != 0 && IsClientInGame(other) && IsPlayerAlive(other))
        {
            LiveTarget(other, target);
            aiming = true;
        }
    }
    if (aiming)
    {
        SteerBarrel(client, eye, target, 0.0, 0.0, g_turnRate.FloatValue * GetTickInterval(), view);
    }
    else if (g_aimKind[client] == AIM_NONE && (dx != 0.0 || dy != 0.0))
    {
        view[1] = TurnToward(view[1], RadToDeg(ArcTangent2(dy, dx)), g_turnRate.FloatValue * GetTickInterval());
        view[2] = 0.0;
    }
}

// The wished move on the map plane of a held command without an intent: a unit vector or zero.
void HeldCommandMove(int client, const float origin[3], float &dx, float &dy)
{
    if (g_move[client] == MOVE_POINT)
    {
        dx = g_movePoint[client][0] - origin[0];
        dy = g_movePoint[client][1] - origin[1];
        float length = SquareRoot(dx * dx + dy * dy);
        if (length < ARRIVE_DISTANCE)
        {
            dx = 0.0;
            dy = 0.0;
        }
        else
        {
            dx /= length;
            dy /= length;
        }
    }
    else
    {
        dx = DIRECTION_X[g_move[client]];
        dy = DIRECTION_Y[g_move[client]];
    }
}
