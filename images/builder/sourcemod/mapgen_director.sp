// mapgen_director: lets Security bots in co-op Checkpoint reach the stock objective actions.
//
// Why Security bots hang back without humans: CINSBotActionCheckpoint::Update first fights any
// threat. Then it compares the bot's team with CINSRules::GetBotTeam(). A bot whose team differs
// always gets CINSBotEscort, the co-op action that follows a human; with no humans it follows
// nobody. In co-op the bot team is the Insurgents, so no Security bot reaches the objective
// logic (CINSBotGuardDefensive, CINSBotGuardCP, CINSBotCaptureCP) behind that gate.
//
// Lever `bot_team_flip`: a detour on CINSRules::GetBotTeam answers Security (2) for every caller
// while this plugin is loaded. Security bots then run the stock objective logic with their own
// movement, aim and combat. The flip is global: Insurgent bots now fail the gate and escort
// nobody, and anything else that reads the bot team (co-op spawns, waves) sees Security too.
// A round with this plugin shows whether Security bots move; it has no normal defence.
//
// Levers checked and not used: CINSBotTacticalMonitor::OnCommandApproach is a stub and nothing
// constructs CINSBotApproach; steering CINSBotEscort needs an invented escort target; arousal is
// at the stock caps, which cannot reach the retreat threshold.
//
// Measurement, by construction: detours on the constructors of CINSBotCaptureCP,
// CINSBotGuardCP, CINSBotGuardDefensive and CINSBotEscort log each action that is actually
// built. CINSNextBotManager::GetDesiredPushTypeObjective is called with the bot just before the
// first three are built, so it marks which bot they are for. CINSBotEscort is built before that
// call, so its bot is not known (uid=0 team=0).
//
// Crash rules (from the tug2 bot plugins, gg2_bot_smoke_suppress notes): no detour returns a
// float, and the hot detours (GetBotTeam, GetDesiredPushTypeObjective) only store integers.
// Logging happens in the constructor detours, which run once per action, and on stage ends.
// The detour setup follows tug2's DynamicDetour.FromConf pattern (gg2_bot_smoke_suppress.sp).

#pragma semicolon 1
#pragma newdecls required

#include <sourcemod>
#include <sdktools>
#include <dhooks>

#define SECURITY_TEAM 2

public Plugin myinfo =
{
    name = "mapgen_director",
    author = "insurgency-mapgen",
    description = "Lets Security bots reach the stock objective actions in co-op Checkpoint",
    version = "1.0.0",
    url = ""
};

float g_roundStart = 0.0;
int g_stage = 0;
int g_answered = 0;
int g_markBot = 0;
int g_markTick = -1;
bool g_leverOn = false;
bool g_leverLogged = false;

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
    // The constructor detours only measure; the lever is the GetBotTeam detour.
    Detour(conf, "CINSNextBotManager::GetDesiredPushTypeObjective", Detour_MarkBot);
    Detour(conf, "CINSBotCaptureCP::ctor", Detour_CaptureCP);
    Detour(conf, "CINSBotGuardCP::ctor", Detour_GuardCP);
    Detour(conf, "CINSBotGuardDefensive::ctor", Detour_GuardDefensive);
    Detour(conf, "CINSBotEscort::ctor", Detour_Escort);
    g_leverOn = Detour(conf, "CINSRules::GetBotTeam", Detour_GetBotTeam);
    delete conf;
    HookEvent("round_start", Event_RoundStart, EventHookMode_PostNoCopy);
    HookEvent("round_end", Event_RoundEnd, EventHookMode_PostNoCopy);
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
        LogToGame("mapgen_director lever=bot_team_flip");
    }
}

// Hot: every caller of GetBotTeam. Count and answer; nothing else.
public MRESReturn Detour_GetBotTeam(DHookReturn ret)
{
    g_answered++;
    ret.Value = SECURITY_TEAM;
    return MRES_Supercede;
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

void FlushGate()
{
    LogToGame("mapgen_director gate answered=%d i=%d t=%.2f", g_answered, g_stage, RoundTime());
    g_answered = 0;
}

public void Event_RoundStart(Event event, const char[] name, bool dontBroadcast)
{
    g_roundStart = GetGameTime();
    g_stage = 0;
    g_answered = 0;
}

public void Event_StageDone(Event event, const char[] name, bool dontBroadcast)
{
    FlushGate();
    g_stage++;
}

public void Event_RoundEnd(Event event, const char[] name, bool dontBroadcast)
{
    FlushGate();
}
