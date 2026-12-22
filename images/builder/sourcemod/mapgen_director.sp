// mapgen_director: gives Security bots in co-op Checkpoint a leader to escort to the objective.
//
// Why Security bots hang back without humans: CINSBotActionCheckpoint::Update builds
// CINSBotEscort for every bot that is not on CINSRules::GetBotTeam(), which in co-op is every
// Security bot. CINSBotEscort::SetEscortTarget takes its leader from UTIL_INSGetHumanTeammate,
// the first player 1..50 that is a player, on the same team, not a bot (CBasePlayer::IsBot tests
// only FL_FAKECLIENT in m_fFlags) and alive. With no humans there is no leader, so they wait.
//
// Lever `escort_leader`: after the round starts the plugin adds one puppet client, LEADER_NAME,
// to Security and spawns it. It clears FL_FAKECLIENT on the puppet, so the escort accepts it as
// a human teammate, and makes it take no damage, collide with nothing and draw nothing. The
// puppet is this plugin's own entity: it is teleported to the floor at the active objective at
// the round start and after each objective. The objective is ins_objective_resource's
// m_nActivePushPointIndex; its m_vCPPositions entry picks the target: the centre of the smallest
// trigger_capture_zone around it for a capture point, the obj_weapon_cache near it for a cache,
// else the position itself (as tug2's gg2_stats2.sp SetObjective tells caches and zones apart).
// The target is moved down onto the world floor by a trace. Measured bots are never teleported;
// Security bots path to the puppet themselves.
//
// Reinforcement waves: Security never respawns in a bots-only co-op round, so the plugin respawns
// dead Security bots (never the puppet) with CINSPlayer::ForceRespawn every
// mapgen_director_wave_seconds, or as soon as all of them are dead. ForceRespawn spawns a player
// through the game's own spawn selection, which takes the team's spawns of the active stage (the
// way tug2's bm2_respawn.sp respawns players in checkpoint). The worker writes the ConVar into
// cfg/sourcemod/mapgen_director.cfg, which AutoExecConfig runs.
//
// Planted charge: only the bot team builds CINSBotDestroyCache, so escorting Security bots reach a
// cache and stall beside it. The plugin models a player's planted explosive instead: a living
// Security bot (never the puppet) that stays within mapgen_director_cache_range units of the active
// stage's cache, with line of sight to it, for mapgen_director_cache_seconds game seconds destroys
// it with the blast of mapgen_cache.inc (the one mapgen_damage_cache uses), as the attacker.
//
// Leader on the nav: when the build worker wrote a nav area for the stage (see LoadSpots), the puppet
// stands at its centre, the area nearest the objective that the Security spawn can walk to. That
// replaces the cache and capture placement below, which cannot tell if the escort slots around the
// puppet are reachable. A stage without an area keeps the placement below.
//
// Leader at a cache: the puppet stands beside the cache, not in it, so the formation slots around
// it are reachable. The plugin searches rings around the cache for the nearest point where a
// player hull stands on the world floor, clear of the cache, with sight of it. SourceMod has no
// native for the game's nav mesh, and calling CNavMesh::GetNearestNavArea would need layouts the
// project's disassembly does not confirm, so the walkable test is made with traces instead.
//
// Charge-only mode (mapgen_director_charge_only 1), for puppet rounds: the plugin makes no leader,
// sends no waves and logs no escort, action or timeline lines; only the planted charge runs. Every living Security fake client may plant it,
// the mapgen_puppet clients included, with the same range, seconds and sight of the cache. The
// puppets are fake clients to the engine (IsFakeClient is true), though FL_FAKECLIENT is not set in
// their m_fFlags, and nothing else in the game plants a charge for them.
// In this mode a planted charge does not go off at once: like a player's explosive it has a fuse of
// mapgen_director_cache_fuse game seconds, so the puppets can leave the blast first. The plugin logs
// `cache_planted` and calls the global forward MapgenDirector_OnChargePlanted with the cache's
// position, mapgen_director_cache_blast_radius and the fuse; mapgen_puppet passes them on to the
// brain. When the fuse ends the cache is blasted whoever still stands near it, so a puppet that
// cannot leave never holds the stage up. The forward follows tug2's GlobalForward pattern
// (gg2_teamkill.sp TeamKill_OnForgiven, received in gg2_stats2.sp as a public function).
//
// After contact: an escort that ends into another action (combat) is noted, and when the game
// builds a new escort for that bot the plugin logs `escort_rearm` with the seconds in between.
//
// The puppet is hidden from bot vision with a detour on CINSBotVision::IsIgnored, which answers
// true for the puppet only (tug2, gg2_bot_smoke_suppress.sp, Detour_IsIgnored and its
// tug2.games.txt entry). Insurgent bots then do not shoot at it.
//
// From the disassembly of server_srv.so: CINSBotEscort picks its leader in SetEscortTarget, which
// Update calls; SetEscortTarget asks UTIL_INSGetHumanTeammate when the bot has no formation yet.
// The escort keeps the leader's client index at offset 0x38 (-1 for none) and, like every
// Action, its bot at offset 0x1c (m_actor, zeroed by the constructor and set when the action
// starts). When SetEscortTarget leaves the index at -1, Update ends the escort (Done).
// HasEscortTarget is not on that path, so a detour on it says nothing about the escort.
//
// Measurement: the constructor detours of CINSBotCaptureCP, CINSBotGuardCP,
// CINSBotGuardDefensive and CINSBotEscort log each action that is actually built, and keep its
// address so an escort's end can name the action that follows it.
// CINSNextBotManager::GetDesiredPushTypeObjective is called with the bot just before the first
// three are built, so it marks which bot they are for. CINSBotEscort is built before that call, so
// its `constructed` line waits until its bot is known: the escort timer reads the escort's bot
// and target once a second and writes the line then, with the construction time. The same timer
// writes an `escort` line whenever a bot's escort target changes within a stage. A detour on
// CINSBotEscort::OnEnd writes `escort_end` with the bot, the target left and the next action.
//
// Crash rules (from the tug2 bot plugins, gg2_bot_smoke_suppress notes): no detour returns a
// float, and the hot detours (GetDesiredPushTypeObjective, IsIgnored) only compare and store
// integers: no game memory is read and nothing is logged in them. The puppet's entity address is
// cached as an integer outside them. The escort's fields are read only in the escort timer and in
// OnEnd, which run once a second and once per escort, from escorts the plugin saw built and not
// yet ended; the table is cleared at each round start.
// The detour setup follows tug2's DynamicDetour.FromConf pattern (gg2_bot_smoke_suppress.sp), and
// the `this` address callbacks follow its Detour_IsBlinded and tug2.games.txt; the ForceRespawn
// call uses the symbol of tug2's insurgency.games.txt (bm2_respawn.sp).

#pragma semicolon 1
#pragma newdecls required

#include <sourcemod>
#include <sdktools>
#include <dhooks>
#include "mapgen_cache.inc"

#define SECURITY_TEAM 2
#define LEADER_NAME "mapgen_leader"
#define FAKECLIENT_FLAG (1 << 9)
#define COLLISION_GROUP_DEBRIS 2
#define EF_NODRAW 32
// The puppet is placed this high above the floor found under the objective.
#define FLOOR_CLEARANCE 8.0
// How far up and down from the objective's position the floor is searched.
#define FLOOR_SEARCH 256.0
// The game moves the active objective after the capture event; the puppet follows this much later.
#define MOVE_DELAY 1.0
#define ESCORT_POLL 1.0
// Offsets in a CINSBotEscort (server_srv.so disassembly): the bot (Action::m_actor) and the
// leader's client index, -1 for none.
#define ESCORT_ACTOR_OFFSET 0x1c
#define ESCORT_TARGET_OFFSET 0x38
// How far from a control point's position a cache counts as its cache (tug2 gg2_stats2.sp).
#define CACHE_XY 160.0
#define CACHE_Z 200.0
// A capture zone counts as around the point within these margins (tug2 gg2_stats2.sp).
#define ZONE_XY_MARGIN 32.0
#define ZONE_Z_MARGIN 256.0
#define WAVE_POLL 1.0
// How many built escorts and other actions are remembered at once.
#define ESCORT_SLOTS 64
#define ACTION_SLOTS 64
#define CHARGE_POLL 1.0
// Game seconds between the timeline lines of the Security bots.
#define TIMELINE_POLL 5.0
// How many built combat and investigate actions are followed at once.
#define LIVE_SLOTS 64
// Sight lines to a cache aim this high above its origin, which is on the floor.
#define CACHE_AIM 16.0
// The rings searched around a cache for the puppet's spot: first radius, step, count, and points
// per ring.
#define SIDE_RADIUS 64.0
#define SIDE_STEP 32.0
#define SIDE_RINGS 6
#define SIDE_POINTS 16
// A spot beside a cache is on the cache's floor when it is at most this much higher or lower.
#define STEP_HEIGHT 18.0
// A standing player's hull.
#define HULL_HALF 16.0
#define HULL_HEIGHT 72.0
// No escort target was logged for the bot in this stage yet.
#define TARGET_UNLOGGED -2

public Plugin myinfo =
{
    name = "mapgen_director",
    author = "insurgency-mapgen",
    description = "Gives Security bots in co-op Checkpoint a leader near the active objective",
    version = "2.5.0",
    url = ""
};

float g_roundStart = 0.0;
int g_stage = 0;
int g_markBot = 0;
int g_markTick = -1;
bool g_leverOn = false;
Handle g_forceRespawn = null;
ConVar g_waveSeconds = null;
ConVar g_cacheRange = null;
ConVar g_cacheSeconds = null;
ConVar g_chargeOnly = null;
ConVar g_cacheFuse = null;
ConVar g_blastRadius = null;
GlobalForward g_chargePlanted = null;
// The charge-only fuse: the game round time its charge goes off (-1 when none is planted), the
// planter's user id and the cache's entity reference.
float g_fuseEnd = -1.0;
int g_fusePlanter = 0;
int g_fuseCache = INVALID_ENT_REFERENCE;
// Combat and investigate actions built and not yet ended, for the bot timeline: address, game
// time built, and name.
int g_liveAddress[LIVE_SLOTS];
float g_liveBuilt[LIVE_SLOTS];
char g_liveName[LIVE_SLOTS][32];
int g_liveNext = 0;
// The game time since which each bot has been near the active cache with sight of it; -1 when not.
float g_nearCache[MAXPLAYERS + 1];
// Reinforcement waves in this game round, and the time of the last one (or of the round start).
int g_waves = 0;
float g_lastWave = 0.0;
// Waves run only between a round's start and its end.
bool g_roundLive = false;
// The time each bot's escort ended into another action; -1 when it has none pending.
float g_escortLeft[MAXPLAYERS + 1];

// The puppet's client index (0 for none) and its entity address as an integer, for the hot detours.
int g_leader = 0;
int g_leaderAddress = 0;

// Escorts built and not yet ended: address, construction time and stage, and the bot's client
// once it is known (0 before).
int g_escortAddress[ESCORT_SLOTS];
float g_escortBuilt[ESCORT_SLOTS];
int g_escortStage[ESCORT_SLOTS];
int g_escortBot[ESCORT_SLOTS];
int g_escortNext = 0;
// The last escort target logged for each bot in this stage: a client index, 0 for none, or
// TARGET_UNLOGGED.
int g_loggedTarget[MAXPLAYERS + 1];

// Recently built objective actions, so an escort's end can name the one that follows it.
int g_actionAddress[ACTION_SLOTS];
char g_actionName[ACTION_SLOTS][32];
int g_actionNext = 0;

// The leader's nav area per stage, from the file the build worker writes (one line per stage:
// stage area x y z length). SourceMod cannot read the nav mesh, so the build side picks, from the
// map's nav file, the area nearest the objective that the Security spawn can walk to.
#define MAX_SPOTS 64
int g_spotCount = 0;
int g_spotStage[MAX_SPOTS];
int g_spotArea[MAX_SPOTS];
float g_spotPosition[MAX_SPOTS][3];
float g_spotLength[MAX_SPOTS];
bool g_spotFileFound = false;

void LoadSpots()
{
    g_spotCount = 0;
    g_spotFileFound = false;
    char path[PLATFORM_MAX_PATH];
    BuildPath(Path_SM, path, sizeof(path), "data/mapgen_leader_spots.txt");
    File file = OpenFile(path, "r");
    if (file == null)
    {
        return;
    }
    g_spotFileFound = true;
    char line[160];
    char parts[6][32];
    while (g_spotCount < MAX_SPOTS && file.ReadLine(line, sizeof(line)))
    {
        if (ExplodeString(line, " ", parts, 6, 32) != 6)
        {
            continue;
        }
        g_spotStage[g_spotCount] = StringToInt(parts[0]);
        g_spotArea[g_spotCount] = StringToInt(parts[1]);
        g_spotPosition[g_spotCount][0] = StringToFloat(parts[2]);
        g_spotPosition[g_spotCount][1] = StringToFloat(parts[3]);
        g_spotPosition[g_spotCount][2] = StringToFloat(parts[4]);
        g_spotLength[g_spotCount] = StringToFloat(parts[5]);
        g_spotCount++;
    }
    delete file;
}

// Why the plugin has no spot for the stage: no_file, empty_file or no_stage_entry.
void SpotMissingReason(char[] reason, int size)
{
    if (!g_spotFileFound)
    {
        strcopy(reason, size, "no_file");
    }
    else if (g_spotCount == 0)
    {
        strcopy(reason, size, "empty_file");
    }
    else
    {
        strcopy(reason, size, "no_stage_entry");
    }
}

// The index of this stage's spot, or -1.
int SpotOfStage(int stage)
{
    for (int i = 0; i < g_spotCount; i++)
    {
        if (g_spotStage[i] == stage)
        {
            return i;
        }
    }
    return -1;
}

float RoundTime()
{
    return GetGameTime() - g_roundStart;
}

void Unsupported(const char[] reason)
{
    LogToGame("mapgen_director unsupported reason=%s", reason);
    LogError("mapgen_director unsupported reason=%s", reason);
}

bool Detour(GameData conf, const char[] name, DHookCallback callback)
{
    DynamicDetour detour = DynamicDetour.FromConf(conf, name);
    if (detour == null || !detour.Enable(Hook_Pre, callback))
    {
        Unsupported(name);
        return false;
    }
    return true;
}

public void OnPluginStart()
{
    GameData conf = new GameData("mapgen_director.games");
    if (conf == null)
    {
        Unsupported("no_gamedata");
        return;
    }
    // The constructor and OnEnd detours only measure.
    Detour(conf, "CINSNextBotManager::GetDesiredPushTypeObjective", Detour_MarkBot);
    Detour(conf, "CINSBotCaptureCP::ctor", Detour_CaptureCP);
    Detour(conf, "CINSBotGuardCP::ctor", Detour_GuardCP);
    Detour(conf, "CINSBotGuardDefensive::ctor", Detour_GuardDefensive);
    Detour(conf, "CINSBotEscort::ctor", Detour_Escort);
    Detour(conf, "CINSBotEscort::OnEnd", Detour_EscortEnd);
    // The bot timeline follows these two actions, which take a bot away from its escort.
    Detour(conf, "CINSBotCombat::ctor", Detour_Combat);
    Detour(conf, "CINSBotCombat::OnEnd", Detour_LiveEnd);
    Detour(conf, "CINSBotInvestigate::ctor", Detour_Investigate);
    Detour(conf, "CINSBotInvestigate::ctor_vector", Detour_Investigate);
    Detour(conf, "CINSBotInvestigate::ctor_area", Detour_Investigate);
    Detour(conf, "CINSBotInvestigate::OnEnd", Detour_LiveEnd);
    Detour(conf, "CINSBotVision::IsIgnored", Detour_IsIgnored);

    StartPrepSDKCall(SDKCall_Player);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSPlayer::ForceRespawn"))
    {
        g_forceRespawn = EndPrepSDKCall();
    }
    if (g_forceRespawn == null)
    {
        Unsupported("CINSPlayer::ForceRespawn");
    }
    g_leverOn = g_forceRespawn != null;
    delete conf;
    g_waveSeconds = CreateConVar("mapgen_director_wave_seconds", "30",
        "Game seconds between reinforcement waves of Security bots", _, true, 5.0, true, 300.0);
    g_cacheRange = CreateConVar("mapgen_director_cache_range", "300",
        "Units from the active cache within which a Security bot plants a charge", _, true, 50.0, true, 2000.0);
    g_cacheSeconds = CreateConVar("mapgen_director_cache_seconds", "10",
        "Game seconds a Security bot stays near the active cache before its charge destroys it", _, true, 1.0, true, 120.0);
    g_chargeOnly = CreateConVar("mapgen_director_charge_only", "0",
        "1 runs only the planted charge, which every Security fake client may plant: no leader, no waves", _, true, 0.0, true, 1.0);
    g_cacheFuse = CreateConVar("mapgen_director_cache_fuse", "10",
        "Charge-only mode: game seconds from a planted charge to its blast", _, true, 1.0, true, 60.0);
    g_blastRadius = CreateConVar("mapgen_director_cache_blast_radius", "600",
        "Charge-only mode: units from the cache that the puppets clear before the blast", _, true, 100.0, true, 3000.0);
    g_chargePlanted = new GlobalForward("MapgenDirector_OnChargePlanted", ET_Ignore,
        Param_Float, Param_Float, Param_Float, Param_Float, Param_Float);
    AutoExecConfig(false, "mapgen_director");
    ForgetEscorts();
    HookEvent("round_start", Event_RoundStart, EventHookMode_PostNoCopy);
    HookEvent("round_end", Event_RoundEnd, EventHookMode_PostNoCopy);
    HookEvent("controlpoint_captured", Event_StageDone, EventHookMode_PostNoCopy);
    HookEvent("object_destroyed", Event_StageDone, EventHookMode_PostNoCopy);
}

public void OnMapStart()
{
    LoadSpots();
    CreateTimer(ESCORT_POLL, Timer_Escort, _, TIMER_REPEAT | TIMER_FLAG_NO_MAPCHANGE);
    CreateTimer(WAVE_POLL, Timer_Wave, _, TIMER_REPEAT | TIMER_FLAG_NO_MAPCHANGE);
    CreateTimer(CHARGE_POLL, Timer_Charge, _, TIMER_REPEAT | TIMER_FLAG_NO_MAPCHANGE);
    CreateTimer(TIMELINE_POLL, Timer_Timeline, _, TIMER_REPEAT | TIMER_FLAG_NO_MAPCHANGE);
}

public void OnMapEnd()
{
    g_roundLive = false;
    ForgetLeader();
    ForgetEscorts();
}

public void OnClientDisconnect(int client)
{
    if (client == g_leader)
    {
        ForgetLeader();
    }
    // A kicked bot's actions are deleted by the engine, and the escort and live slots hold
    // their addresses for later reads, so no address is kept across a disconnect.
    ForgetActions();
    g_loggedTarget[client] = TARGET_UNLOGGED;
    g_escortLeft[client] = -1.0;
    g_nearCache[client] = -1.0;
}

void ForgetLeader()
{
    g_leaderAddress = 0;
    g_leader = 0;
}

// Hot: once per objective decision per bot. Stores the bot's address as an integer. The function
// returns an int, so DHooks passes the return handle first and the parameters second (as in
// tug2's gg2_bot_smoke_suppress detours with a return value).
public MRESReturn Detour_MarkBot(DHookReturn ret, DHookParam params)
{
    g_markBot = params.Get(1);
    g_markTick = GetGameTickCount();
    return MRES_Ignored;
}

// Hot: every bot's vision check of every entity. Answers "ignored" for the puppet only.
public MRESReturn Detour_IsIgnored(DHookReturn ret, DHookParam params)
{
    if (g_leaderAddress == 0 || params.Get(1) != g_leaderAddress)
    {
        return MRES_Ignored;
    }
    ret.Value = true;
    return MRES_Supercede;
}

// The client whose entity address is `address`; 0 for none.
int ClientAt(int address)
{
    if (address == 0)
    {
        return 0;
    }
    for (int client = 1; client <= MaxClients; client++)
    {
        if (IsClientInGame(client) && view_as<int>(GetEntityAddress(client)) == address)
        {
            return client;
        }
    }
    return 0;
}

// The client whose entity is the marked bot, when it was marked in this tick; 0 otherwise.
int MarkedClient()
{
    if (g_markTick != GetGameTickCount())
    {
        return 0;
    }
    return ClientAt(g_markBot);
}

int UserId(int client)
{
    return client > 0 ? GetClientUserId(client) : 0;
}

int Team(int client)
{
    return client > 0 ? GetClientTeam(client) : 0;
}

void LogConstructed(const char[] action, int client, int stage, float built)
{
    LogToGame("mapgen_director constructed action=%s team=%d i=%d uid=%d t=%.2f",
        action, Team(client), stage, UserId(client), built);
}

void RememberAction(Address action, const char[] name)
{
    g_actionAddress[g_actionNext] = view_as<int>(action);
    strcopy(g_actionName[g_actionNext], sizeof(g_actionName[]), name);
    g_actionNext = (g_actionNext + 1) % ACTION_SLOTS;
}

void Constructed(Address action, const char[] name)
{
    if (ChargeOnly())
    {
        return;
    }
    RememberAction(action, name);
    LogConstructed(name, MarkedClient(), g_stage, RoundTime());
}

public MRESReturn Detour_CaptureCP(Address action, DHookParam params)
{
    Constructed(action, "CINSBotCaptureCP");
    return MRES_Ignored;
}

public MRESReturn Detour_GuardCP(Address action, DHookParam params)
{
    Constructed(action, "CINSBotGuardCP");
    return MRES_Ignored;
}

public MRESReturn Detour_GuardDefensive(Address action, DHookParam params)
{
    Constructed(action, "CINSBotGuardDefensive");
    return MRES_Ignored;
}

// The escort's bot is not known yet: the escort is remembered, and its `constructed` line is
// written once the timer or OnEnd finds its bot.
public MRESReturn Detour_Escort(Address action)
{
    RememberAction(action, "CINSBotEscort");
    int slot = EscortSlot(view_as<int>(action));
    if (slot == -1)
    {
        slot = g_escortNext;
        g_escortNext = (g_escortNext + 1) % ESCORT_SLOTS;
    }
    FlushEscort(slot);
    g_escortAddress[slot] = view_as<int>(action);
    g_escortBuilt[slot] = RoundTime();
    g_escortStage[slot] = g_stage;
    g_escortBot[slot] = 0;
    return MRES_Ignored;
}

void RememberLive(Address action, const char[] name)
{
    g_liveAddress[g_liveNext] = view_as<int>(action);
    g_liveBuilt[g_liveNext] = RoundTime();
    strcopy(g_liveName[g_liveNext], sizeof(g_liveName[]), name);
    g_liveNext = (g_liveNext + 1) % LIVE_SLOTS;
}

public MRESReturn Detour_Combat(Address action)
{
    RememberLive(action, "CINSBotCombat");
    return MRES_Ignored;
}

public MRESReturn Detour_Investigate(Address action)
{
    RememberLive(action, "CINSBotInvestigate");
    return MRES_Ignored;
}

// A combat or investigate action ended: it is no longer read.
public MRESReturn Detour_LiveEnd(Address action)
{
    for (int slot = 0; slot < LIVE_SLOTS; slot++)
    {
        if (g_liveAddress[slot] == view_as<int>(action))
        {
            g_liveAddress[slot] = 0;
        }
    }
    return MRES_Ignored;
}

int EscortSlot(int address)
{
    for (int slot = 0; slot < ESCORT_SLOTS; slot++)
    {
        if (g_escortAddress[slot] == address)
        {
            return slot;
        }
    }
    return -1;
}

// Writes the `constructed` line of an escort whose bot was never found, and frees its slot.
void FlushEscort(int slot)
{
    if (g_escortAddress[slot] != 0 && g_escortBot[slot] == 0)
    {
        LogConstructed("CINSBotEscort", 0, g_escortStage[slot], g_escortBuilt[slot]);
    }
    g_escortAddress[slot] = 0;
    g_escortBot[slot] = 0;
}

// Writes the escort's `constructed` line the first time its bot is known.
void ResolveEscort(int slot, int client)
{
    if (client == 0 || g_escortBot[slot] != 0)
    {
        return;
    }
    g_escortBot[slot] = client;
    LogConstructed("CINSBotEscort", client, g_escortStage[slot], g_escortBuilt[slot]);
    if (g_escortLeft[client] >= 0.0)
    {
        LogToGame("mapgen_director escort_rearm bot=%d after=%.2f t=%.2f",
            GetClientUserId(client), g_escortBuilt[slot] - g_escortLeft[client], g_escortBuilt[slot]);
        g_escortLeft[client] = -1.0;
    }
}

// The client an escort follows, from its stored client index; 0 for none.
int EscortTarget(int escort)
{
    int index = LoadFromAddress(view_as<Address>(escort + ESCORT_TARGET_OFFSET), NumberType_Int32);
    if (index < 1 || index > MaxClients || !IsClientInGame(index))
    {
        return 0;
    }
    return index;
}

void FormatTarget(int target, char[] text, int size)
{
    if (target == 0)
    {
        strcopy(text, size, "none");
    }
    else
    {
        IntToString(GetClientUserId(target), text, size);
    }
}

void FormatAction(int action, char[] text, int size)
{
    if (action == 0)
    {
        strcopy(text, size, "none");
        return;
    }
    // Newest first: an address can be reused by a later action.
    for (int i = 1; i <= ACTION_SLOTS; i++)
    {
        int slot = (g_actionNext - i + ACTION_SLOTS) % ACTION_SLOTS;
        if (g_actionAddress[slot] == action)
        {
            strcopy(text, size, g_actionName[slot]);
            return;
        }
    }
    strcopy(text, size, "other");
}

// Once per escort that ends: the bot, the leader it still had, and the action that follows.
public MRESReturn Detour_EscortEnd(Address escort, DHookParam params)
{
    int client = ClientAt(params.Get(1));
    int slot = EscortSlot(view_as<int>(escort));
    float built = -1.0;
    if (slot != -1)
    {
        ResolveEscort(slot, client);
        built = g_escortBuilt[slot];
        g_escortAddress[slot] = 0;
        g_escortBot[slot] = 0;
    }
    char target[16];
    char next[32];
    FormatTarget(EscortTarget(view_as<int>(escort)), target, sizeof(target));
    FormatAction(params.Get(2), next, sizeof(next));
    if (client > 0 && !StrEqual(next, "CINSBotEscort"))
    {
        g_escortLeft[client] = RoundTime();
    }
    LogToGame("mapgen_director escort_end bot=%d team=%d target=%s next=%s built=%.2f t=%.2f",
        UserId(client), Team(client), target, next, built, RoundTime());
    return MRES_Ignored;
}

// Finds the bot of each remembered escort, then logs each bot whose escort target changed.
public Action Timer_Escort(Handle timer)
{
    if (ChargeOnly())
    {
        return Plugin_Continue;
    }
    for (int slot = 0; slot < ESCORT_SLOTS; slot++)
    {
        int escort = g_escortAddress[slot];
        if (escort == 0)
        {
            continue;
        }
        int bot = LoadFromAddress(view_as<Address>(escort + ESCORT_ACTOR_OFFSET), NumberType_Int32);
        int client = ClientAt(bot);
        if (client == 0)
        {
            continue;
        }
        ResolveEscort(slot, client);
        int target = EscortTarget(escort);
        if (g_loggedTarget[client] == target)
        {
            continue;
        }
        g_loggedTarget[client] = target;
        char text[16];
        FormatTarget(target, text, sizeof(text));
        LogToGame("mapgen_director escort target=%s bot=%d t=%.2f", text, GetClientUserId(client), RoundTime());
    }
    return Plugin_Continue;
}

void ResetEscortLog()
{
    for (int client = 0; client <= MaxClients; client++)
    {
        g_loggedTarget[client] = TARGET_UNLOGGED;
        g_escortLeft[client] = -1.0;
    }
}

// The game deletes every bot's actions when a round restarts, so remembered escorts are dropped.
void ForgetEscorts()
{
    ForgetActions();
    ResetEscortLog();
}

// Drops every kept action address (escort, remembered and live) so none is read after the engine
// frees the action.
void ForgetActions()
{
    for (int slot = 0; slot < ESCORT_SLOTS; slot++)
    {
        FlushEscort(slot);
    }
    for (int slot = 0; slot < ACTION_SLOTS; slot++)
    {
        g_actionAddress[slot] = 0;
    }
    for (int slot = 0; slot < LIVE_SLOTS; slot++)
    {
        g_liveAddress[slot] = 0;
    }
}

// The game log is not open while plugins load or at the first map start, so the lever line is
// written at every round start.
public void Event_RoundStart(Event event, const char[] name, bool dontBroadcast)
{
    if (g_leverOn && !ChargeOnly())
    {
        LogToGame("mapgen_director lever=escort_leader");
    }
    ForgetEscorts();
    g_roundStart = GetGameTime();
    g_stage = 0;
    g_waves = 0;
    g_lastWave = 0.0;
    g_roundLive = true;
    ForgetCharges();
    if (!ChargeOnly())
    {
        CreateTimer(MOVE_DELAY, Timer_PlaceLeader, _, TIMER_FLAG_NO_MAPCHANGE);
    }
}

public void Event_RoundEnd(Event event, const char[] name, bool dontBroadcast)
{
    g_roundLive = false;
    ForgetActions();
}

public void Event_StageDone(Event event, const char[] name, bool dontBroadcast)
{
    g_stage++;
    ResetEscortLog();
    ForgetCharges();
    if (!ChargeOnly())
    {
        CreateTimer(MOVE_DELAY, Timer_PlaceLeader, _, TIMER_FLAG_NO_MAPCHANGE);
    }
}

public Action Timer_PlaceLeader(Handle timer)
{
    if (ChargeOnly() || g_forceRespawn == null)
    {
        return Plugin_Stop;
    }
    int leader = EnsureLeader();
    if (leader == 0)
    {
        return Plugin_Stop;
    }
    float target[3];
    int point = ActiveObjective(target);
    if (point == -1)
    {
        Unsupported("no_active_objective");
        return Plugin_Stop;
    }
    char source[16];
    int spot = SpotOfStage(g_stage);
    if (spot != -1)
    {
        // The centre of a nav area that the Security spawn reaches: the puppet's escort slots are on the
        // mesh the bots walk. The game drops the puppet onto the floor, which it ignores for collision.
        target[0] = g_spotPosition[spot][0];
        target[1] = g_spotPosition[spot][1];
        target[2] = g_spotPosition[spot][2];
        strcopy(source, sizeof(source), "nav_area");
    }
    else
    {
        ObjectiveTarget(target, source, sizeof(source));
        FloorUnder(target);
        if (StrEqual(source, "cache"))
        {
            int cache = NearEntity("obj_weapon_cache", target, CACHE_XY, CACHE_Z);
            if (cache != -1 && CacheSide(cache, target))
            {
                strcopy(source, sizeof(source), "cache_side");
            }
        }
    }
    TeleportEntity(leader, target, NULL_VECTOR, NULL_VECTOR);
    // How the game sees the puppet: CBasePlayer::IsBot reads FL_FAKECLIENT in m_fFlags, while
    // IsFakeClient asks the engine.
    int flags = GetEntityFlags(leader);
    LogToGame("mapgen_director leader uid=%d x=%.1f y=%.1f z=%.1f stage=%d point=%d source=%s alive=%d team=%d fake=%d bot=%d flags=%d t=%.2f",
        GetClientUserId(leader), target[0], target[1], target[2], g_stage, point, source, IsPlayerAlive(leader),
        GetClientTeam(leader), IsFakeClient(leader), (flags & FAKECLIENT_FLAG) != 0, flags, RoundTime());
    if (spot != -1)
    {
        LogToGame("mapgen_director leader_area stage=%d area=%d length=%.1f t=%.2f",
            g_stage, g_spotArea[spot], g_spotLength[spot], RoundTime());
    }
    else
    {
        char reason[16];
        SpotMissingReason(reason, sizeof(reason));
        LogToGame("mapgen_director leader_fallback stage=%d reason=%s t=%.2f", g_stage, reason, RoundTime());
    }
    int stageCache = ActiveCache();
    if (stageCache != -1)
    {
        float aim[3];
        float eye[3];
        CacheAim(stageCache, aim);
        eye = target;
        eye[2] += HULL_HEIGHT - 8.0;
        LogToGame("mapgen_director leader_cache stage=%d dist=%.1f sees=%d t=%.2f",
            g_stage, GetVectorDistance(eye, aim), WorldClear(eye, aim), RoundTime());
    }
    return Plugin_Stop;
}

// The puppet, alive on Security with its flags and properties set; 0 when it cannot be made.
int EnsureLeader()
{
    if (g_leader == 0 || !IsClientInGame(g_leader))
    {
        g_leader = CreateFakeClient(LEADER_NAME);
        if (g_leader == 0)
        {
            ForgetLeader();
            Unsupported("leader_create");
            return 0;
        }
    }
    if (GetClientTeam(g_leader) != SECURITY_TEAM)
    {
        ChangeClientTeam(g_leader, SECURITY_TEAM);
    }
    if (!IsPlayerAlive(g_leader))
    {
        SDKCall(g_forceRespawn, g_leader);
    }
    if (!IsPlayerAlive(g_leader))
    {
        g_leaderAddress = 0;
        Unsupported("leader_spawn");
        return 0;
    }
    // Spawning can set the flags again, so they are cleared after every spawn.
    SetEntityFlags(g_leader, GetEntityFlags(g_leader) & ~FAKECLIENT_FLAG);
    SetEntProp(g_leader, Prop_Data, "m_takedamage", 0);
    SetEntProp(g_leader, Prop_Send, "m_CollisionGroup", COLLISION_GROUP_DEBRIS);
    SetEntityRenderMode(g_leader, RENDER_NONE);
    SetEntProp(g_leader, Prop_Send, "m_fEffects", GetEntProp(g_leader, Prop_Send, "m_fEffects") | EF_NODRAW);
    g_leaderAddress = view_as<int>(GetEntityAddress(g_leader));
    return g_leader;
}

// The index and position of the active objective, from ins_objective_resource's
// m_nActivePushPointIndex and m_vCPPositions (as tug2's gg2_stats2.sp and bm2_respawn.sp read
// them); -1 when there is none.
int ActiveObjective(float position[3])
{
    int resource = FindEntityByClassname(-1, "ins_objective_resource");
    if (resource == -1 || !HasEntProp(resource, Prop_Send, "m_nActivePushPointIndex")
        || !HasEntProp(resource, Prop_Send, "m_vCPPositions"))
    {
        return -1;
    }
    int active = GetEntProp(resource, Prop_Send, "m_nActivePushPointIndex");
    int count = GetEntPropArraySize(resource, Prop_Send, "m_vCPPositions");
    if (active < 0 || active >= count)
    {
        return -1;
    }
    GetEntPropVector(resource, Prop_Send, "m_vCPPositions", position, active);
    return active;
}

public bool TraceWorldOnly(int entity, int mask)
{
    return entity == 0;
}

// Moves `position` onto the world floor under it, plus FLOOR_CLEARANCE. The search starts just
// above the objective, so a ceiling over it is not taken for the floor, and ends FLOOR_SEARCH
// below. Leaves the position as it is when no floor is found.
void FloorUnder(float position[3])
{
    float top[3];
    float bottom[3];
    top = position;
    bottom = position;
    top[2] += FLOOR_CLEARANCE * 4.0;
    bottom[2] -= FLOOR_SEARCH;
    Handle trace = TR_TraceRayFilterEx(top, bottom, MASK_PLAYERSOLID, RayType_EndPoint, TraceWorldOnly);
    if (TR_DidHit(trace))
    {
        TR_GetEndPosition(position, trace);
        position[2] += FLOOR_CLEARANCE;
    }
    delete trace;
}

// Moves `position`, the control point's position, to where the puppet should stand, and names how
// it was chosen: `cache` at the obj_weapon_cache near the point (the puppet collides with nothing,
// and the floor trace sees only the world, so it stands on the floor under the cache), `capture_zone` the centre of
// the smallest trigger_capture_zone around the point, or `cp_position` the point itself.
void ObjectiveTarget(float position[3], char[] source, int size)
{
    int cache = NearEntity("obj_weapon_cache", position, CACHE_XY, CACHE_Z);
    if (cache != -1)
    {
        GetEntPropVector(cache, Prop_Data, "m_vecAbsOrigin", position);
        strcopy(source, size, "cache");
        return;
    }
    float best = -1.0;
    float box[6];
    float centre[3];
    int zone = -1;
    while ((zone = FindEntityByClassname(zone, "trigger_capture_zone")) != -1)
    {
        if (!EntityBox(zone, box)
            || position[0] < box[0] - ZONE_XY_MARGIN || position[0] > box[3] + ZONE_XY_MARGIN
            || position[1] < box[1] - ZONE_XY_MARGIN || position[1] > box[4] + ZONE_XY_MARGIN
            || position[2] < box[2] - ZONE_Z_MARGIN || position[2] > box[5] + ZONE_Z_MARGIN)
        {
            continue;
        }
        float area = (box[3] - box[0]) * (box[4] - box[1]);
        if (best >= 0.0 && area >= best)
        {
            continue;
        }
        best = area;
        for (int i = 0; i < 3; i++)
        {
            centre[i] = (box[i] + box[i + 3]) / 2.0;
        }
    }
    if (best >= 0.0)
    {
        position = centre;
        strcopy(source, size, "capture_zone");
        return;
    }
    strcopy(source, size, "cp_position");
}

// The entity of a class nearest `position` within the given horizontal and vertical distances, or
// -1 (tug2's gg2_stats2.sp NearEntity).
int NearEntity(const char[] classname, const float position[3], float maxXY, float maxZ)
{
    int best = -1;
    int entity = -1;
    float bestDistance = maxXY;
    float origin[3];
    while ((entity = FindEntityByClassname(entity, classname)) != -1)
    {
        if (!HasEntProp(entity, Prop_Data, "m_vecAbsOrigin"))
        {
            continue;
        }
        GetEntPropVector(entity, Prop_Data, "m_vecAbsOrigin", origin);
        float dx = origin[0] - position[0];
        float dy = origin[1] - position[1];
        float distance = SquareRoot(dx * dx + dy * dy);
        if (distance <= bestDistance && FloatAbs(origin[2] - position[2]) <= maxZ)
        {
            best = entity;
            bestDistance = distance;
        }
    }
    return best;
}

// A brush entity's world bounds as {min x, y, z, max x, y, z}: its origin plus its collision
// bounds (tug2's gg2_stats2.sp EntityBox).
bool EntityBox(int entity, float box[6])
{
    if (!HasEntProp(entity, Prop_Send, "m_vecMins") || !HasEntProp(entity, Prop_Send, "m_vecMaxs")
        || !HasEntProp(entity, Prop_Data, "m_vecAbsOrigin"))
    {
        return false;
    }
    float origin[3];
    float mins[3];
    float maxs[3];
    GetEntPropVector(entity, Prop_Send, "m_vecMins", mins);
    GetEntPropVector(entity, Prop_Send, "m_vecMaxs", maxs);
    if (maxs[0] <= mins[0] || maxs[1] <= mins[1])
    {
        return false;
    }
    GetEntPropVector(entity, Prop_Data, "m_vecAbsOrigin", origin);
    for (int i = 0; i < 3; i++)
    {
        box[i] = origin[i] + mins[i];
        box[i + 3] = origin[i] + maxs[i];
    }
    return true;
}

// A Security bot that waves respawn: in the game, on Security, a bot, and not the puppet.
bool IsReinforcement(int client)
{
    return client != g_leader && IsClientInGame(client) && IsFakeClient(client)
        && GetClientTeam(client) == SECURITY_TEAM;
}

// Whether the plugin runs only the planted charge (see Charge-only mode above).
bool ChargeOnly()
{
    return g_chargeOnly != null && g_chargeOnly.BoolValue;
}

// A Security client that may plant the charge: a reinforcement bot, or in charge-only mode any
// Security fake client, puppets included (there is no leader then).
bool CanPlantCharge(int client)
{
    if (ChargeOnly())
    {
        return IsClientInGame(client) && IsFakeClient(client) && GetClientTeam(client) == SECURITY_TEAM;
    }
    return IsReinforcement(client);
}

// Once a second: respawns the dead Security bots when a wave is due. A wave is due when
// mapgen_director_wave_seconds passed since the last one (or the round start), or at once when
// every Security bot is dead.
public Action Timer_Wave(Handle timer)
{
    if (ChargeOnly() || g_forceRespawn == null || g_leader == 0 || !g_roundLive)
    {
        return Plugin_Continue;
    }
    int alive = 0;
    int dead = 0;
    for (int client = 1; client <= MaxClients; client++)
    {
        if (!IsReinforcement(client))
        {
            continue;
        }
        if (IsPlayerAlive(client))
        {
            alive++;
        }
        else
        {
            dead++;
        }
    }
    float now = RoundTime();
    if (dead == 0 || (alive > 0 && now - g_lastWave < g_waveSeconds.FloatValue))
    {
        return Plugin_Continue;
    }
    int respawned = 0;
    for (int client = 1; client <= MaxClients; client++)
    {
        if (!IsReinforcement(client) || IsPlayerAlive(client))
        {
            continue;
        }
        SDKCall(g_forceRespawn, client);
        if (IsPlayerAlive(client))
        {
            respawned++;
        }
    }
    g_waves++;
    g_lastWave = now;
    LogToGame("mapgen_director wave n=%d respawned=%d stage=%d t=%.2f", g_waves, respawned, g_stage, now);
    LogClosestToCache(now);
    return Plugin_Continue;
}

void ForgetCharges()
{
    for (int client = 0; client <= MaxClients; client++)
    {
        g_nearCache[client] = -1.0;
    }
    g_fuseEnd = -1.0;
    g_fusePlanter = 0;
    g_fuseCache = INVALID_ENT_REFERENCE;
}

// Charge-only mode: plants the charge of `client` at `cache`. It goes off when the fuse ends
// (Timer_Charge); the forward tells mapgen_puppet where the blast will be.
void PlantCharge(int cache, int client, float now)
{
    float fuse = g_cacheFuse.FloatValue;
    float radius = g_blastRadius.FloatValue;
    g_fuseEnd = now + fuse;
    g_fusePlanter = GetClientUserId(client);
    g_fuseCache = EntIndexToEntRef(cache);
    LogToGame("mapgen_director cache_planted stage=%d bot=%d fuse=%.1f radius=%.1f t=%.2f",
        g_stage, g_fusePlanter, fuse, radius, now);
    float position[3];
    GetEntPropVector(cache, Prop_Data, "m_vecAbsOrigin", position);
    Call_StartForward(g_chargePlanted);
    Call_PushFloat(position[0]);
    Call_PushFloat(position[1]);
    Call_PushFloat(position[2]);
    Call_PushFloat(radius);
    Call_PushFloat(fuse);
    Call_Finish();
}

// Charge-only mode: once the fuse ends, blasts the planted cache with its planter as the attacker
// (the world when the planter left the game), wherever the puppets stand.
void BlowFuse(int cache, float now)
{
    if (now < g_fuseEnd)
    {
        return;
    }
    int planter = GetClientOfUserId(g_fusePlanter);
    LogToGame("mapgen_director cache_charge stage=%d bot=%d t=%.2f", g_stage, g_fusePlanter, now);
    g_fuseEnd = -1.0;
    g_fusePlanter = 0;
    g_fuseCache = INVALID_ENT_REFERENCE;
    BlastCache(cache, planter);
}

public bool TraceWorldOrEntity(int entity, int mask, any data)
{
    return entity == 0 || entity == data;
}

// The point a sight line to the cache aims at: CACHE_AIM above its origin.
void CacheAim(int cache, float aim[3])
{
    GetEntPropVector(cache, Prop_Data, "m_vecAbsOrigin", aim);
    aim[2] += CACHE_AIM;
}

// True when nothing of the world lies between `from` and `to`.
bool WorldClear(const float from[3], const float to[3])
{
    Handle trace = TR_TraceRayFilterEx(from, to, MASK_SOLID_BRUSHONLY, RayType_EndPoint, TraceWorldOnly);
    bool clear = !TR_DidHit(trace);
    delete trace;
    return clear;
}

// True when the client's eyes are within mapgen_director_cache_range of the cache and see it.
bool NearCache(int client, int cache)
{
    float eye[3];
    float aim[3];
    GetClientEyePosition(client, eye);
    CacheAim(cache, aim);
    return GetVectorDistance(eye, aim) <= g_cacheRange.FloatValue && WorldClear(eye, aim);
}

// Moves `position` to the nearest spot beside the cache where a standing player fits on the world
// floor, clear of the cache, within one step of the cache's floor and with sight of it, plus
// FLOOR_CLEARANCE. Rings are searched from the inside out, each from angle 0 counter-clockwise, so
// the same map gives the same spot. Returns false, leaving `position` as it is, when none fits.
bool CacheSide(int cache, float position[3])
{
    float origin[3];
    float aim[3];
    float top[3];
    float bottom[3];
    float ground[3];
    float eye[3];
    float mins[3] = {-HULL_HALF, -HULL_HALF, 0.0};
    float maxs[3] = {HULL_HALF, HULL_HALF, HULL_HEIGHT};
    GetEntPropVector(cache, Prop_Data, "m_vecAbsOrigin", origin);
    CacheAim(cache, aim);
    for (int ring = 0; ring < SIDE_RINGS; ring++)
    {
        float radius = SIDE_RADIUS + SIDE_STEP * float(ring);
        for (int i = 0; i < SIDE_POINTS; i++)
        {
            float angle = 2.0 * FLOAT_PI * float(i) / float(SIDE_POINTS);
            top[0] = origin[0] + radius * Cosine(angle);
            top[1] = origin[1] + radius * Sine(angle);
            top[2] = origin[2] + HULL_HEIGHT / 2.0;
            bottom = top;
            bottom[2] = origin[2] - FLOOR_SEARCH;
            Handle down = TR_TraceRayFilterEx(top, bottom, MASK_PLAYERSOLID, RayType_EndPoint, TraceWorldOnly);
            bool hit = TR_DidHit(down);
            if (hit)
            {
                TR_GetEndPosition(ground, down);
            }
            delete down;
            if (!hit || FloatAbs(ground[2] - origin[2]) > STEP_HEIGHT)
            {
                continue;
            }
            ground[2] += 2.0;
            Handle hull = TR_TraceHullFilterEx(ground, ground, mins, maxs, MASK_PLAYERSOLID, TraceWorldOrEntity, cache);
            bool blocked = TR_DidHit(hull);
            delete hull;
            eye = ground;
            eye[2] += HULL_HEIGHT - 8.0;
            if (blocked || !WorldClear(eye, aim))
            {
                continue;
            }
            position = ground;
            position[2] += FLOOR_CLEARANCE - 2.0;
            return true;
        }
    }
    return false;
}

// The obj_weapon_cache of the active stage; -1 when the stage has none.
int ActiveCache()
{
    float objective[3];
    if (ActiveObjective(objective) == -1)
    {
        return -1;
    }
    return NearEntity("obj_weapon_cache", objective, CACHE_XY, CACHE_Z);
}

// On a cache stage, logs the smallest distance from a living Security bot's eyes to the cache and
// whether that bot sees it, so a round shows how close the escort gets. Nothing when no bot lives.
void LogClosestToCache(float now)
{
    int cache = ActiveCache();
    if (cache == -1)
    {
        return;
    }
    float aim[3];
    float eye[3];
    CacheAim(cache, aim);
    float closest = -1.0;
    int sees = 0;
    for (int client = 1; client <= MaxClients; client++)
    {
        if (!IsReinforcement(client) || !IsPlayerAlive(client))
        {
            continue;
        }
        GetClientEyePosition(client, eye);
        float distance = GetVectorDistance(eye, aim);
        if (closest < 0.0 || distance < closest)
        {
            closest = distance;
            sees = WorldClear(eye, aim) ? 1 : 0;
        }
    }
    if (closest >= 0.0)
    {
        LogToGame("mapgen_director closest_to_cache stage=%d dist=%.1f sees=%d t=%.2f", g_stage, closest, sees, now);
    }
}

// Every TIMELINE_POLL game seconds, one line per living Security bot (never the puppet): the
// newest action it is running among escort, combat and investigate (`other` when none is known),
// its distance to the puppet (-1 without one), and whether its escort still has a target. The
// escort's target is the client index that the escort ends on when it is -1, the field
// SetEscortTarget fills. Only actions the plugin saw built and not yet ended are read.
public Action Timer_Timeline(Handle timer)
{
    if (ChargeOnly() || !g_roundLive)
    {
        return Plugin_Continue;
    }
    float now = RoundTime();
    bool haveLeader = g_leader > 0 && IsClientInGame(g_leader);
    float leaderAt[3];
    if (haveLeader)
    {
        GetClientAbsOrigin(g_leader, leaderAt);
    }
    for (int client = 1; client <= MaxClients; client++)
    {
        if (!IsReinforcement(client) || !IsPlayerAlive(client))
        {
            continue;
        }
        char action[32] = "other";
        float newest = -1.0;
        int hasTarget = 0;
        for (int slot = 0; slot < ESCORT_SLOTS; slot++)
        {
            if (g_escortAddress[slot] != 0 && g_escortBot[slot] == client && g_escortBuilt[slot] > newest)
            {
                newest = g_escortBuilt[slot];
                strcopy(action, sizeof(action), "CINSBotEscort");
                hasTarget = EscortTarget(g_escortAddress[slot]) != 0 ? 1 : 0;
            }
        }
        for (int slot = 0; slot < LIVE_SLOTS; slot++)
        {
            if (g_liveAddress[slot] == 0 || g_liveBuilt[slot] <= newest)
            {
                continue;
            }
            int bot = LoadFromAddress(view_as<Address>(g_liveAddress[slot] + ESCORT_ACTOR_OFFSET), NumberType_Int32);
            if (ClientAt(bot) == client)
            {
                newest = g_liveBuilt[slot];
                strcopy(action, sizeof(action), g_liveName[slot]);
            }
        }
        float distance = -1.0;
        if (haveLeader)
        {
            float at[3];
            GetClientAbsOrigin(client, at);
            distance = GetVectorDistance(at, leaderAt);
        }
        LogToGame("mapgen_director bot_timeline bot=%d action=%s dist=%.1f has_target=%d t=%.2f",
            GetClientUserId(client), action, distance, hasTarget, now);
    }
    return Plugin_Continue;
}

// Once a second on a cache stage: a living Security bot (never the leader; in charge-only mode any
// Security fake client, puppets included) that has stayed near the active cache with sight of it for
// mapgen_director_cache_seconds plants a charge, which blasts the cache with that bot as the attacker. One charge per poll, because the cache may then be gone.
public Action Timer_Charge(Handle timer)
{
    if (!g_roundLive)
    {
        return Plugin_Continue;
    }
    float objective[3];
    int cache = -1;
    if (ActiveObjective(objective) != -1)
    {
        cache = NearEntity("obj_weapon_cache", objective, CACHE_XY, CACHE_Z);
    }
    if (cache == -1)
    {
        ForgetCharges();
        return Plugin_Continue;
    }
    float now = RoundTime();
    if (g_fuseEnd >= 0.0)
    {
        // A planted charge of another cache (the stage moved on) is dropped; ForgetCharges also
        // drops it at each stage's end.
        if (EntRefToEntIndex(g_fuseCache) == cache)
        {
            BlowFuse(cache, now);
            return Plugin_Continue;
        }
        ForgetCharges();
    }
    for (int client = 1; client <= MaxClients; client++)
    {
        if (!CanPlantCharge(client) || !IsPlayerAlive(client) || !NearCache(client, cache))
        {
            g_nearCache[client] = -1.0;
            continue;
        }
        if (g_nearCache[client] < 0.0)
        {
            g_nearCache[client] = now;
            continue;
        }
        if (now - g_nearCache[client] < g_cacheSeconds.FloatValue)
        {
            continue;
        }
        g_nearCache[client] = -1.0;
        if (ChargeOnly())
        {
            PlantCharge(cache, client, now);
            return Plugin_Continue;
        }
        LogToGame("mapgen_director cache_charge stage=%d bot=%d t=%.2f", g_stage, GetClientUserId(client), now);
        BlastCache(cache, client);
        return Plugin_Continue;
    }
    return Plugin_Continue;
}
