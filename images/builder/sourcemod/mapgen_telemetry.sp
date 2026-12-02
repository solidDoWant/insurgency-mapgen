// mapgen_telemetry: writes the facts of a bot round to the game log, one line per fact.
//
// Every line is `mapgen_telemetry <event> key=value ...`. See README.md for the format.
// `t` is game time since the round start, in seconds with 2 decimals. The sampling timer
// runs in game time, so it keeps its 5 second spacing under host_timescale.

#pragma semicolon 1
#pragma newdecls required

#include <sourcemod>
#include <sdktools>
#include <sdkhooks>

#define SAMPLE_SECONDS 5.0
// The puppet leader that mapgen_director adds is not a measured bot; it has no pos lines.
#define LEADER_NAME "mapgen_leader"

public Plugin myinfo =
{
    name = "mapgen_telemetry",
    author = "insurgency-mapgen",
    description = "Logs stages, objectives and bot positions of a round",
    version = "1.0.0",
    url = ""
};

float g_roundStart = 0.0;
int g_stage = 0;
bool g_running = false;
Handle g_timer = null;

float RoundTime()
{
    return GetGameTime() - g_roundStart;
}

void StageStart()
{
    LogToGame("mapgen_telemetry stage_start i=%d", g_stage);
}

void StageEnd(const char[] reason)
{
    LogToGame("mapgen_telemetry stage_end i=%d reason=%s", g_stage, reason);
}

public void OnPluginStart()
{
    HookEvent("round_start", Event_RoundStart, EventHookMode_PostNoCopy);
    HookEvent("round_end", Event_RoundEnd, EventHookMode_PostNoCopy);
    HookEvent("controlpoint_captured", Event_Captured, EventHookMode_Post);
    HookEvent("object_destroyed", Event_Destroyed, EventHookMode_Post);
    RegServerCmd("mapgen_teleport", Command_Teleport, "mapgen_teleport <client index> <x> <y> <z>");
    RegServerCmd("mapgen_damage_cache", Command_DamageCache, "mapgen_damage_cache <stage id>");
}

// The control point's targetname is the stage id; the cache's ControlPoint key names it.
int FindByName(const char[] classname, const char[] name)
{
    char found[64];
    int entity = -1;
    while ((entity = FindEntityByClassname(entity, classname)) != -1)
    {
        GetEntPropString(entity, Prop_Data, "m_iName", found, sizeof(found));
        if (StrEqual(found, name))
        {
            return entity;
        }
    }
    return -1;
}

int FirstLiveSecurity()
{
    for (int client = 1; client <= MaxClients; client++)
    {
        if (IsClientInGame(client) && IsPlayerAlive(client) && GetClientTeam(client) == 2)
        {
            return client;
        }
    }
    return 0;
}

// Writes "m_iHealth=I m_flHealth=F m_iMaxHealth=M" for the fields the entity has; a missing field reads "na".
void DescribeHealth(int entity, char[] buffer, int size)
{
    char ihealth[16] = "na";
    char flhealth[24] = "na";
    char maxhealth[16] = "na";
    if (HasEntProp(entity, Prop_Data, "m_iHealth"))
    {
        IntToString(GetEntProp(entity, Prop_Data, "m_iHealth"), ihealth, sizeof(ihealth));
    }
    if (HasEntProp(entity, Prop_Data, "m_flHealth"))
    {
        Format(flhealth, sizeof(flhealth), "%.1f", GetEntPropFloat(entity, Prop_Data, "m_flHealth"));
    }
    else if (HasEntProp(entity, Prop_Send, "m_flHealth"))
    {
        Format(flhealth, sizeof(flhealth), "%.1f", GetEntPropFloat(entity, Prop_Send, "m_flHealth"));
    }
    if (HasEntProp(entity, Prop_Data, "m_iMaxHealth"))
    {
        IntToString(GetEntProp(entity, Prop_Data, "m_iMaxHealth"), maxhealth, sizeof(maxhealth));
    }
    Format(buffer, size, "m_iHealth=%s m_flHealth=%s m_iMaxHealth=%s", ihealth, flhealth, maxhealth);
}

// Damages the stage's obj_weapon_cache with blast damage, the one type its OnTakeDamage always accepts.
// env_explosion and inputs do not destroy it. The attacker is a live Security player (the cache refuses
// a player whose team is locked out of its control point), or the world when none is alive.
public Action Command_DamageCache(int args)
{
    char stage[64];
    char name[80];
    if (args != 1)
    {
        LogToGame("mapgen_telemetry damage_cache_failed stage= reason=bad_arguments");
        return Plugin_Handled;
    }
    GetCmdArg(1, stage, sizeof(stage));
    Format(name, sizeof(name), "cache_%s", stage);
    int cache = FindByName("obj_weapon_cache", name);
    if (cache == -1)
    {
        LogToGame("mapgen_telemetry damage_cache_failed stage=%s reason=no_cache", stage);
        return Plugin_Handled;
    }
    int point = FindByName("ins_controlpoint", stage);
    if (point == -1)
    {
        point = FindByName("point_controlpoint", stage);
    }
    int attacker = FirstLiveSecurity();
    // A cache's health is the float ins_cache_health, not m_iHealth (which stays 0).
    ConVar cvar = FindConVar("ins_cache_health");
    float cacheHealth = cvar == null ? 0.0 : cvar.FloatValue;
    float damage = cacheHealth * 2.0;
    if (damage < 10000.0)
    {
        damage = 10000.0;
    }
    char fields[160];
    DescribeHealth(cache, fields, sizeof(fields));
    LogToGame("mapgen_telemetry damage_cache stage=%s phase=before ins_cache_health=%.1f damage=%.1f %s takedamage=%d point=%s attacker=%d",
        stage, cacheHealth, damage, fields, GetEntProp(cache, Prop_Data, "m_takedamage"), point == -1 ? "none" : "found", attacker);
    SDKHooks_TakeDamage(cache, attacker, attacker, damage, DMG_BLAST);
    // The cache may be gone after the damage.
    if (IsValidEntity(cache))
    {
        DescribeHealth(cache, fields, sizeof(fields));
        LogToGame("mapgen_telemetry damage_cache stage=%s phase=after %s", stage, fields);
    }
    else
    {
        LogToGame("mapgen_telemetry damage_cache stage=%s phase=after removed=1", stage);
    }
    return Plugin_Handled;
}

// A dedicated server's console has no command client, so setpos_player does nothing there.
// TeleportEntity moves a bot from the server side, as the tug2 respawn plugin (bm2_respawn.sp) does.
public Action Command_Teleport(int args)
{
    char buffer[32];
    int index = 0;
    float pos[3];
    if (args == 4)
    {
        GetCmdArg(1, buffer, sizeof(buffer));
        index = StringToInt(buffer);
        for (int axis = 0; axis < 3; axis++)
        {
            GetCmdArg(2 + axis, buffer, sizeof(buffer));
            pos[axis] = StringToFloat(buffer);
        }
    }
    if (args != 4 || index < 1 || index > MaxClients || !IsClientInGame(index) || !IsPlayerAlive(index))
    {
        LogToGame("mapgen_telemetry teleport_failed i=%d reason=not_a_live_client", index);
        return Plugin_Handled;
    }
    TeleportEntity(index, pos, NULL_VECTOR, NULL_VECTOR);
    LogToGame("mapgen_telemetry teleported i=%d x=%.1f y=%.1f z=%.1f", index, pos[0], pos[1], pos[2]);
    return Plugin_Handled;
}

public void OnMapEnd()
{
    g_running = false;
    g_timer = null;
}

public void Event_RoundStart(Event event, const char[] name, bool dontBroadcast)
{
    if (g_timer != null)
    {
        KillTimer(g_timer);
    }
    g_roundStart = GetGameTime();
    g_stage = 0;
    g_running = true;
    LogToGame("mapgen_telemetry tick_interval s=%.6f", GetTickInterval());
    StageStart();
    g_timer = CreateTimer(SAMPLE_SECONDS, Timer_Sample, _, TIMER_REPEAT | TIMER_FLAG_NO_MAPCHANGE);
}

public void Event_RoundEnd(Event event, const char[] name, bool dontBroadcast)
{
    if (!g_running)
    {
        return;
    }
    StageEnd("round_end");
    g_running = false;
    if (g_timer != null)
    {
        KillTimer(g_timer);
        g_timer = null;
    }
}

void ObjectiveDone(const char[] kind, const char[] reason, int team)
{
    if (!g_running)
    {
        return;
    }
    LogToGame("mapgen_telemetry %s i=%d team=%d t=%.2f", kind, g_stage, team, RoundTime());
    StageEnd(reason);
    g_stage++;
    StageStart();
}

public void Event_Captured(Event event, const char[] name, bool dontBroadcast)
{
    ObjectiveDone("captured", "captured", event.GetInt("team"));
}

public void Event_Destroyed(Event event, const char[] name, bool dontBroadcast)
{
    ObjectiveDone("destroyed", "destroyed", event.GetInt("team"));
}

bool IsLeader(int client)
{
    char name[MAX_NAME_LENGTH];
    GetClientName(client, name, sizeof(name));
    return StrEqual(name, LEADER_NAME);
}

public Action Timer_Sample(Handle timer)
{
    if (!g_running)
    {
        g_timer = null;
        return Plugin_Stop;
    }
    float t = RoundTime();
    for (int client = 1; client <= MaxClients; client++)
    {
        if (!IsClientInGame(client) || !IsFakeClient(client) || !IsPlayerAlive(client))
        {
            continue;
        }
        if (IsLeader(client))
        {
            continue;
        }
        float origin[3];
        GetClientAbsOrigin(client, origin);
        LogToGame("mapgen_telemetry pos uid=%d team=%d x=%.1f y=%.1f z=%.1f t=%.2f",
            GetClientUserId(client), GetClientTeam(client), origin[0], origin[1], origin[2], t);
    }
    return Plugin_Continue;
}
