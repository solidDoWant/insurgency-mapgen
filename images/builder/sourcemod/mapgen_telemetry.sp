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
#include "mapgen_cache.inc"

#define SAMPLE_SECONDS 5.0
// The puppet leader that mapgen_director adds is not a measured bot; it has no pos lines.
#define LEADER_NAME "mapgen_leader"
#define TEAM_SECURITY 2
#define TEAM_INSURGENTS 3
// Bots sent to a point stand this far apart on a ring, never farther than RING_MAX_RADIUS from its centre.
#define RING_SPACING 48.0
#define RING_MAX_RADIUS 56.0

public Plugin myinfo =
{
    name = "mapgen_telemetry",
    author = "insurgency-mapgen",
    description = "Logs stages, objectives, bot positions, shots and deaths of a round",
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
    // Both events carry the player's "userid", as tug2's gg2_mstats2.sp reads them.
    HookEvent("weapon_fire", Event_WeaponFire, EventHookMode_Post);
    HookEvent("player_death", Event_PlayerDeath, EventHookMode_Post);
    RegServerCmd("mapgen_teleport", Command_Teleport, "mapgen_teleport <x> <y> <z> [max_radius]");
    RegServerCmd("mapgen_objective_state", Command_ObjectiveState, "mapgen_objective_state");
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

// Damages the stage's obj_weapon_cache with the blast of mapgen_cache.inc. The attacker is a live
// Security player (the cache refuses a player whose team is locked out of its control point), or the
// world when none is alive.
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
    float cacheHealth = CacheHealth();
    float damage = CacheBlastDamage();
    char fields[160];
    DescribeHealth(cache, fields, sizeof(fields));
    LogToGame("mapgen_telemetry damage_cache stage=%s phase=before ins_cache_health=%.1f damage=%.1f %s takedamage=%d point=%s attacker=%d",
        stage, cacheHealth, damage, fields, GetEntProp(cache, Prop_Data, "m_takedamage"), point == -1 ? "none" : "found", attacker);
    BlastCache(cache, attacker);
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

// Whether the point is inside the world-space box of the trigger_capture_zone that holds `centre`; used to find
// the zone of the stage and the players standing in it. A brush entity's bounds are its origin plus its mins and maxs.
bool InsideBrush(int entity, const float point[3])
{
    float origin[3];
    float mins[3];
    float maxs[3];
    GetEntPropVector(entity, Prop_Data, "m_vecAbsOrigin", origin);
    GetEntPropVector(entity, Prop_Send, "m_vecMins", mins);
    GetEntPropVector(entity, Prop_Send, "m_vecMaxs", maxs);
    for (int axis = 0; axis < 3; axis++)
    {
        if (point[axis] < origin[axis] + mins[axis] || point[axis] > origin[axis] + maxs[axis])
        {
            return false;
        }
    }
    return true;
}

// An Insurgent standing in a capture zone holds the capture, so each live Insurgent bot inside the zone that holds
// `centre` is killed before the Security bots are moved in; the stock respawn puts it back outside the zone.
void ClearInsurgentsFromZone(const float centre[3])
{
    int zone = -1;
    while ((zone = FindEntityByClassname(zone, "trigger_capture_zone")) != -1)
    {
        if (!InsideBrush(zone, centre))
        {
            continue;
        }
        for (int client = 1; client <= MaxClients; client++)
        {
            float where[3];
            if (!IsClientInGame(client) || !IsPlayerAlive(client) || GetClientTeam(client) != TEAM_INSURGENTS)
            {
                continue;
            }
            GetClientAbsOrigin(client, where);
            if (InsideBrush(zone, where))
            {
                ForcePlayerSuicide(client);
                LogToGame("mapgen_telemetry cleared uid=%d team=%d x=%.1f y=%.1f z=%.1f",
                    GetClientUserId(client), GetClientTeam(client), where[0], where[1], where[2]);
            }
        }
    }
}

// A dedicated server's console has no command client, so setpos_player does nothing there.
// mapgen_teleport <x> <y> <z> [max_radius]: moves every live Security bot to a ring around the point, in one command,
// one log line each. The bots are picked here, when the command runs, so a changed player index cannot
// move the wrong player. The director's puppet leader is a team 2 fake client with FL_FAKECLIENT cleared,
// so IsFakeClient is false for it and it is never moved; Insurgents are on team 3 and are skipped.
// TeleportEntity moves a bot from the server side, as the tug2 respawn plugin (bm2_respawn.sp) does.
public Action Command_Teleport(int args)
{
    char buffer[32];
    float centre[3];
    if (args < 3)
    {
        LogToGame("mapgen_telemetry teleport_failed reason=bad_arguments");
        return Plugin_Handled;
    }
    for (int axis = 0; axis < 3; axis++)
    {
        GetCmdArg(1 + axis, buffer, sizeof(buffer));
        centre[axis] = StringToFloat(buffer);
    }
    ClearInsurgentsFromZone(centre);
    int bots[MAXPLAYERS + 1];
    int count = 0;
    for (int client = 1; client <= MaxClients; client++)
    {
        if (IsClientInGame(client) && IsFakeClient(client) && !IsLeader(client) && IsPlayerAlive(client) && GetClientTeam(client) == TEAM_SECURITY)
        {
            bots[count++] = client;
        }
    }
    // Neighbours on the ring are RING_SPACING apart; the ring stays inside the capture zone, and inside
    // max_radius when given, so a small zone keeps every bot well within its walls.
    float limit = RING_MAX_RADIUS;
    if (args >= 4)
    {
        GetCmdArg(4, buffer, sizeof(buffer));
        float asked = StringToFloat(buffer);
        if (asked > 0.0 && asked < limit)
        {
            limit = asked;
        }
    }
    float radius = 0.0;
    if (count > 1)
    {
        radius = RING_SPACING / (2.0 * Sine(FLOAT_PI / float(count)));
        if (radius > limit)
        {
            radius = limit;
        }
    }
    for (int n = 0; n < count; n++)
    {
        float angle = 2.0 * FLOAT_PI * float(n) / float(count);
        float pos[3];
        pos[0] = centre[0] + radius * Cosine(angle);
        pos[1] = centre[1] + radius * Sine(angle);
        pos[2] = centre[2];
        TeleportEntity(bots[n], pos, NULL_VECTOR, NULL_VECTOR);
        LogToGame("mapgen_telemetry teleported uid=%d team=%d x=%.1f y=%.1f z=%.1f",
            GetClientUserId(bots[n]), GetClientTeam(bots[n]), pos[0], pos[1], pos[2]);
    }
    return Plugin_Handled;
}

// Logs what the game's objective resource holds, to say why a capture did not complete: the active push
// point, and for each control point its type (-1 is a capture point, 0 and 1 a cache), owner and position;
// then every point_controlpoint and trigger_capture_zone entity with the names that link them.
public Action Command_ObjectiveState(int args)
{
    int resource = FindEntityByClassname(-1, "ins_objective_resource");
    if (resource == -1)
    {
        LogToGame("mapgen_telemetry objective_state resource=none");
    }
    else
    {
        int count = GetEntProp(resource, Prop_Send, "m_iNumControlPoints");
        LogToGame("mapgen_telemetry objective_state active=%d num=%d",
            GetEntProp(resource, Prop_Send, "m_nActivePushPointIndex"), count);
        for (int cp = 0; cp < count; cp++)
        {
            float pos[3];
            GetEntPropVector(resource, Prop_Send, "m_vCPPositions", pos, cp);
            LogToGame("mapgen_telemetry objective_state cp=%d type=%d owner=%d pos=%.1f %.1f %.1f", cp,
                GetEntProp(resource, Prop_Send, "m_iObjectType", _, cp),
                GetEntProp(resource, Prop_Send, "m_iOwningTeam", _, cp), pos[0], pos[1], pos[2]);
        }
    }
    char name[64];
    char target[64];
    float origin[3];
    int entity = -1;
    while ((entity = FindEntityByClassname(entity, "point_controlpoint")) != -1)
    {
        GetEntPropString(entity, Prop_Data, "m_iName", name, sizeof(name));
        GetEntPropVector(entity, Prop_Data, "m_vecAbsOrigin", origin);
        LogToGame("mapgen_telemetry objective_state point=%s pos=%.1f %.1f %.1f", name, origin[0], origin[1], origin[2]);
    }
    entity = -1;
    while ((entity = FindEntityByClassname(entity, "trigger_capture_zone")) != -1)
    {
        GetEntPropString(entity, Prop_Data, "m_iName", name, sizeof(name));
        target[0] = '\0';
        if (HasEntProp(entity, Prop_Data, "m_iszCapPointName"))
        {
            GetEntPropString(entity, Prop_Data, "m_iszCapPointName", target, sizeof(target));
        }
        int inside[4];
        for (int client = 1; client <= MaxClients; client++)
        {
            float where[3];
            if (IsClientInGame(client) && IsPlayerAlive(client) && GetClientTeam(client) < 4)
            {
                GetClientAbsOrigin(client, where);
                if (InsideBrush(entity, where))
                {
                    inside[GetClientTeam(client)]++;
                }
            }
        }
        LogToGame("mapgen_telemetry objective_state zone=%s controlpoint=%s disabled=%d security_inside=%d insurgents_inside=%d",
            name, target, HasEntProp(entity, Prop_Data, "m_bDisabled") ? GetEntProp(entity, Prop_Data, "m_bDisabled") : -1,
            inside[TEAM_SECURITY], inside[TEAM_INSURGENTS]);
    }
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

// One line per weapon_fire or player_death event of a round, for every player but the director's puppet.
void PlayerEventLine(const char[] kind, Event event)
{
    if (!g_running)
    {
        return;
    }
    int uid = event.GetInt("userid");
    int client = GetClientOfUserId(uid);
    if (client <= 0 || !IsClientInGame(client) || IsLeader(client))
    {
        return;
    }
    LogToGame("mapgen_telemetry %s uid=%d team=%d t=%.2f", kind, uid, GetClientTeam(client), RoundTime());
}

public void Event_WeaponFire(Event event, const char[] name, bool dontBroadcast)
{
    PlayerEventLine("weapon_fire", event);
}

public void Event_PlayerDeath(Event event, const char[] name, bool dontBroadcast)
{
    PlayerEventLine("death", event);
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
        float angles[3];
        GetClientAbsOrigin(client, origin);
        GetClientEyeAngles(client, angles);
        LogToGame("mapgen_telemetry pos uid=%d team=%d x=%.1f y=%.1f z=%.1f pitch=%.1f yaw=%.1f t=%.2f",
            GetClientUserId(client), GetClientTeam(client), origin[0], origin[1], origin[2], angles[0], angles[1], t);
    }
    return Plugin_Continue;
}
