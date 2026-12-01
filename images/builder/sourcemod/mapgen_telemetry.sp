// mapgen_telemetry: writes the facts of a bot round to the game log, one line per fact.
//
// Every line is `mapgen_telemetry <event> key=value ...`. See README.md for the format.
// `t` is game time since the round start, in seconds with 2 decimals. The sampling timer
// runs in game time, so it keeps its 5 second spacing under host_timescale.

#pragma semicolon 1
#pragma newdecls required

#include <sourcemod>

#define SAMPLE_SECONDS 5.0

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
        float origin[3];
        GetClientAbsOrigin(client, origin);
        LogToGame("mapgen_telemetry pos uid=%d team=%d x=%.1f y=%.1f z=%.1f t=%.2f",
            GetClientUserId(client), GetClientTeam(client), origin[0], origin[1], origin[2], t);
    }
    return Plugin_Continue;
}
