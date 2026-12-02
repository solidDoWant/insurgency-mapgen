// mapgen_director: gives Security bots in co-op Checkpoint a leader to escort to the objective.
//
// Why Security bots hang back without humans: CINSBotActionCheckpoint::Update builds
// CINSBotEscort for every bot that is not on CINSRules::GetBotTeam(), which in co-op is every
// Security bot. CINSBotEscort::HasEscortTarget takes its leader from UTIL_INSGetHumanTeammate,
// the first player 1..50 that is a player, on the same team, not a bot (CBasePlayer::IsBot tests
// only FL_FAKECLIENT in m_fFlags) and alive. With no humans there is no leader, so they wait.
//
// Lever `escort_leader`: after the round starts the plugin adds one puppet client, LEADER_NAME,
// to Security and spawns it. It clears FL_FAKECLIENT on the puppet, so the escort accepts it as
// a human teammate, and makes it take no damage, collide with nothing and draw nothing. The
// puppet is this plugin's own entity: it is teleported to the floor under the active objective
// at the round start and after each objective. Measured bots are never teleported; Security
// bots path to the puppet themselves.
//
// The puppet is hidden from bot vision with a detour on CINSBotVision::IsIgnored, which answers
// true for the puppet only (tug2, gg2_bot_smoke_suppress.sp, Detour_IsIgnored and its
// tug2.games.txt entry). Insurgent bots then do not shoot at it.
//
// From the disassembly of server_srv.so: HasEscortTarget reads the bot from its first stack
// argument and has no `this`, so its detour is cdecl with one argument. It returns a bool. It
// first checks the bot's team against CINSRules::GetHumanTeam, then UTIL_INSGetHumanTeammate,
// then the leader's escort formation size.
//
// Measurement: the constructor detours of CINSBotCaptureCP, CINSBotGuardCP,
// CINSBotGuardDefensive and CINSBotEscort log each action that is actually built.
// CINSNextBotManager::GetDesiredPushTypeObjective is called with the bot just before the first
// three are built, so it marks which bot they are for. CINSBotEscort is built before that call,
// so its bot is not known (uid=0 team=0). A HasEscortTarget post detour marks each bot that the
// escort accepted; a timer writes one `escort` line per bot and stage.
//
// Crash rules (from the tug2 bot plugins, gg2_bot_smoke_suppress notes): no detour returns a
// float, and the hot detours (GetDesiredPushTypeObjective, IsIgnored, HasEscortTarget) only
// compare and store integers: no game memory is read and nothing is logged in them. The puppet's
// entity address and every client's address are cached as integers outside them.
// The detour setup follows tug2's DynamicDetour.FromConf pattern (gg2_bot_smoke_suppress.sp); the
// ForceRespawn call uses the symbol of tug2's insurgency.games.txt (bm2_respawn.sp).

#pragma semicolon 1
#pragma newdecls required

#include <sourcemod>
#include <sdktools>
#include <dhooks>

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

public Plugin myinfo =
{
    name = "mapgen_director",
    author = "insurgency-mapgen",
    description = "Gives Security bots in co-op Checkpoint a leader near the active objective",
    version = "2.0.0",
    url = ""
};

float g_roundStart = 0.0;
int g_stage = 0;
int g_markBot = 0;
int g_markTick = -1;
bool g_leverOn = false;
bool g_leverLogged = false;
Handle g_forceRespawn = null;

// The puppet's client index (0 for none) and its entity address as an integer, for the hot detours.
int g_leader = 0;
int g_leaderAddress = 0;
// Every client's entity address as an integer, refreshed by the escort timer.
int g_clientAddress[MAXPLAYERS + 1];
// Set by the HasEscortTarget detour; read and logged by the escort timer.
bool g_escorting[MAXPLAYERS + 1];
bool g_escortLogged[MAXPLAYERS + 1];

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

bool DetourPost(GameData conf, const char[] name, DHookCallback callback)
{
    DynamicDetour detour = DynamicDetour.FromConf(conf, name);
    if (detour == null || !detour.Enable(Hook_Post, callback))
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
    // The constructor detours and the escort detour only measure.
    Detour(conf, "CINSNextBotManager::GetDesiredPushTypeObjective", Detour_MarkBot);
    Detour(conf, "CINSBotCaptureCP::ctor", Detour_CaptureCP);
    Detour(conf, "CINSBotGuardCP::ctor", Detour_GuardCP);
    Detour(conf, "CINSBotGuardDefensive::ctor", Detour_GuardDefensive);
    Detour(conf, "CINSBotEscort::ctor", Detour_Escort);
    DetourPost(conf, "CINSBotEscort::HasEscortTarget", Detour_HasEscortTarget);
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
    HookEvent("round_start", Event_RoundStart, EventHookMode_PostNoCopy);
    HookEvent("controlpoint_captured", Event_StageDone, EventHookMode_PostNoCopy);
    HookEvent("object_destroyed", Event_StageDone, EventHookMode_PostNoCopy);
}

// The game log is not open while plugins load, so the lever line is written once, on the first
// map start.
public void OnMapStart()
{
    if (g_leverOn && !g_leverLogged)
    {
        g_leverLogged = true;
        LogToGame("mapgen_director lever=escort_leader");
    }
    CreateTimer(ESCORT_POLL, Timer_Escort, _, TIMER_REPEAT | TIMER_FLAG_NO_MAPCHANGE);
}

public void OnMapEnd()
{
    ForgetLeader();
}

public void OnClientDisconnect(int client)
{
    if (client == g_leader)
    {
        ForgetLeader();
    }
    g_clientAddress[client] = 0;
    g_escorting[client] = false;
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

// Hot: every escorting bot's update. When the escort found its target, marks the bot by
// comparing its address with the cached client addresses.
public MRESReturn Detour_HasEscortTarget(DHookReturn ret, DHookParam params)
{
    if (g_leaderAddress == 0 || !ret.Value)
    {
        return MRES_Ignored;
    }
    int bot = params.Get(1);
    for (int client = 1; client <= MaxClients; client++)
    {
        if (g_clientAddress[client] == bot)
        {
            g_escorting[client] = true;
            break;
        }
    }
    return MRES_Ignored;
}

// The client whose entity is the marked bot, when it was marked in this tick; 0 otherwise.
int MarkedClient()
{
    if (g_markBot == 0 || g_markTick != GetGameTickCount())
    {
        return 0;
    }
    for (int client = 1; client <= MaxClients; client++)
    {
        if (IsClientInGame(client) && view_as<int>(GetEntityAddress(client)) == g_markBot)
        {
            return client;
        }
    }
    return 0;
}

void Constructed(const char[] action, int client)
{
    int uid = 0;
    int team = 0;
    if (client > 0)
    {
        uid = GetClientUserId(client);
        team = GetClientTeam(client);
    }
    LogToGame("mapgen_director constructed action=%s team=%d i=%d uid=%d t=%.2f",
        action, team, g_stage, uid, RoundTime());
}

public MRESReturn Detour_CaptureCP(DHookParam params)
{
    Constructed("CINSBotCaptureCP", MarkedClient());
    return MRES_Ignored;
}

public MRESReturn Detour_GuardCP(DHookParam params)
{
    Constructed("CINSBotGuardCP", MarkedClient());
    return MRES_Ignored;
}

public MRESReturn Detour_GuardDefensive(DHookParam params)
{
    Constructed("CINSBotGuardDefensive", MarkedClient());
    return MRES_Ignored;
}

public MRESReturn Detour_Escort()
{
    Constructed("CINSBotEscort", 0);
    return MRES_Ignored;
}

// Refreshes the cached client addresses, then logs each bot the escort newly accepted.
public Action Timer_Escort(Handle timer)
{
    for (int client = 1; client <= MaxClients; client++)
    {
        if (!IsClientInGame(client))
        {
            g_clientAddress[client] = 0;
            continue;
        }
        g_clientAddress[client] = view_as<int>(GetEntityAddress(client));
        if (!g_escorting[client])
        {
            continue;
        }
        g_escorting[client] = false;
        if (g_escortLogged[client] || g_leader == 0 || client == g_leader)
        {
            continue;
        }
        g_escortLogged[client] = true;
        LogToGame("mapgen_director escort target=%d bot=%d t=%.2f",
            GetClientUserId(g_leader), GetClientUserId(client), RoundTime());
    }
    return Plugin_Continue;
}

void ResetEscortLog()
{
    for (int client = 1; client <= MaxClients; client++)
    {
        g_escortLogged[client] = false;
        g_escorting[client] = false;
    }
}

public void Event_RoundStart(Event event, const char[] name, bool dontBroadcast)
{
    g_roundStart = GetGameTime();
    g_stage = 0;
    ResetEscortLog();
    CreateTimer(MOVE_DELAY, Timer_PlaceLeader, _, TIMER_FLAG_NO_MAPCHANGE);
}

public void Event_StageDone(Event event, const char[] name, bool dontBroadcast)
{
    g_stage++;
    ResetEscortLog();
    CreateTimer(MOVE_DELAY, Timer_PlaceLeader, _, TIMER_FLAG_NO_MAPCHANGE);
}

public Action Timer_PlaceLeader(Handle timer)
{
    if (g_forceRespawn == null)
    {
        return Plugin_Stop;
    }
    int leader = EnsureLeader();
    if (leader == 0)
    {
        return Plugin_Stop;
    }
    float target[3];
    if (!ActiveObjective(target))
    {
        Unsupported("no_active_objective");
        return Plugin_Stop;
    }
    FloorUnder(target);
    TeleportEntity(leader, target, NULL_VECTOR, NULL_VECTOR);
    LogToGame("mapgen_director leader uid=%d x=%.1f y=%.1f z=%.1f stage=%d t=%.2f",
        GetClientUserId(leader), target[0], target[1], target[2], g_stage, RoundTime());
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

// The position of the active objective, from ins_objective_resource (as tug2's gg2_stats2.sp and
// bm2_respawn.sp read it).
bool ActiveObjective(float position[3])
{
    int resource = FindEntityByClassname(-1, "ins_objective_resource");
    if (resource == -1 || !HasEntProp(resource, Prop_Send, "m_nActivePushPointIndex")
        || !HasEntProp(resource, Prop_Send, "m_vCPPositions"))
    {
        return false;
    }
    int active = GetEntProp(resource, Prop_Send, "m_nActivePushPointIndex");
    int count = GetEntPropArraySize(resource, Prop_Send, "m_vCPPositions");
    if (active < 0 || active >= count)
    {
        return false;
    }
    GetEntPropVector(resource, Prop_Send, "m_vCPPositions", position, active);
    return true;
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
