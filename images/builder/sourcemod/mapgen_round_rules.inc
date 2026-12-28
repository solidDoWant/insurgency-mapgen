// The round-rules tries of the measurement mode (mapgen_measure.inc): capture, respawn and counterattack in
// checkpoint, with puppets on both teams. The line formats are the contract with
// mapgen.build.round_rules (docs/dev/puppet-protocol.md, "Round rules lines").
//
// mapgen_puppet_measure_round_rules 1 plays them, and nothing else, on the two-point map fixture_checkpoint
// (which the build service plays under the name fixture_measure): a capture of the only point would end the round.
// The plugin makes RR_ATTACKERS Security and RR_DEFENDERS Insurgent
// puppets and kicks every stock bot. One case is one row of RR_CASES; each round of tries plays every case, each
// after mp_restartround.
//
// - A player is either at its own place in the first capture zone or at its own place away from both zones. The
//   plugin puts it back when it strays, and no player presses a key.
// - Every rule cvar the game has (mp_cp_, mp_checkpoint_, mp_wave) is logged once with its value. The plugin sets
//   the stock checkpoint values of the two times (RR_CAPTURE_TIME, RR_DETERIORATE_TIME) and switches the
//   counterattack on or off for each case.
// - Every RR_STEP seconds one round_state line: the progress of the active point, the living players of each team,
//   the game's own count of players in the zone, the counterattack flag, the waves left and the health of the
//   first attacker. One round_event line for each spawn, death, capture and round end.

#define RR_ATTACKERS 6
#define RR_DEFENDERS 2
#define RR_PLAYERS 8
#define RR_ROUNDS 2
#define RR_STEP 0.1
#define RR_DRIFT 12.0
#define RR_SETTLE 3.0
#define RR_START_WAIT 40.0
#define RR_CAPTURE_TIME 30.0
#define RR_DETERIORATE_TIME 0.0
#define RR_GAME_RUNNING 4

enum
{
    RR_SOLO,
    RR_SIX,
    RR_CONTESTED,
    RR_BALANCED,
    RR_FALL_DEFENDER,
    RR_FALL_OUTNUMBERED,
    RR_RESPAWN,
    RR_HEAL,
    RR_COUNTER_HELD,
    RR_COUNTER_KILLED,
    RR_CASES
};

enum
{
    RR_IDLE,
    RR_RESTARTING,
    RR_SETTLING,
    RR_RUNNING,
    RR_FINISHED
};

char RR_NAMES[RR_CASES][] = {"solo", "six", "contested", "balanced", "fall_defender", "fall_outnumbered", "respawn",
    "heal", "counter_held", "counter_killed"};
// The longest a try runs, and how long it goes on after the capture (after the counterattack's end in its cases).
float RR_LONGEST[RR_CASES] = {50.0, 40.0, 60.0, 40.0, 45.0, 50.0, 110.0, 50.0, 160.0, 90.0};
float RR_TAIL = 6.0;

ConVar g_roundRules;
int g_rrState = RR_IDLE;
int g_rrTry = 0;
float g_rrSince = 0.0;
float g_rrCaptured = -1.0;
float g_rrCounterEnd = -1.0;
bool g_rrCounter = false;
bool g_rrEnded = false;
int g_rrPhase = 0;
int g_rrClient[RR_PLAYERS];

void RoundRulesCreateConVars()
{
    g_roundRules = CreateConVar("mapgen_puppet_measure_round_rules", "0",
        "1: play the round-rules tries on fixture_checkpoint and no other measurement", _, true, 0.0, true, 1.0);
}

bool RoundRulesOn()
{
    return Measuring() && g_roundRules != null && g_roundRules.BoolValue;
}

int RoundRulesCase()
{
    return g_rrTry % RR_CASES;
}

// The team's puppets, by the order in which they were made. Slots 0 to RR_ATTACKERS-1 are Security.
bool RoundRulesPlayers()
{
    int security = 0, insurgent = RR_ATTACKERS;
    for (int i = 0; i < RR_PLAYERS; i++)
    {
        g_rrClient[i] = 0;
    }
    for (int i = 0; i < g_puppetCount; i++)
    {
        int client = g_puppets[i];
        if (!IsClientInGame(client) || GetClientTeam(client) != g_puppetTeam[i])
        {
            continue;
        }
        if (g_puppetTeam[i] == SECURITY_TEAM && security < RR_ATTACKERS)
        {
            g_rrClient[security++] = client;
        }
        else if (g_puppetTeam[i] == INSURGENT_TEAM && insurgent < RR_PLAYERS)
        {
            g_rrClient[insurgent++] = client;
        }
    }
    return security == RR_ATTACKERS && insurgent == RR_PLAYERS;
}

// Where player `i` stands: its place in the first zone (64 units each way from the origin), or away.
void RoundRulesPlace(int i, bool inside, float point[3])
{
    point[2] = 1.0;
    if (inside)
    {
        point[0] = -40.0 + 40.0 * float(i % 3);
        point[1] = -40.0 + 40.0 * float(i / 3);
        return;
    }
    point[0] = i < RR_ATTACKERS ? -480.0 : 300.0;
    point[1] = i < RR_ATTACKERS ? -100.0 + 40.0 * float(i) : -100.0 + 200.0 * float(i - RR_ATTACKERS);
}

void RoundRulesHold(int i, bool inside)
{
    int client = g_rrClient[i];
    if (client == 0 || !IsClientInGame(client) || !IsPlayerAlive(client))
    {
        return;
    }
    float point[3], origin[3], still[3] = {0.0, 0.0, 0.0};
    RoundRulesPlace(i, inside, point);
    GetClientAbsOrigin(client, origin);
    float dx = origin[0] - point[0], dy = origin[1] - point[1];
    if (SquareRoot(dx * dx + dy * dy) > RR_DRIFT)
    {
        TeleportEntity(client, point, NULL_VECTOR, still);
    }
}

void RoundRulesKill(int i)
{
    int client = g_rrClient[i];
    if (client != 0 && IsClientInGame(client) && IsPlayerAlive(client))
    {
        ForcePlayerSuicide(client);
    }
}

float RoundRulesCap(int resource, const char[] prop, int element)
{
    if (!HasEntProp(resource, Prop_Send, prop) || element < 0
        || element >= GetEntPropArraySize(resource, Prop_Send, prop))
    {
        return -1.0;
    }
    return GetEntPropFloat(resource, Prop_Send, prop, element);
}

int RoundRulesInt(int resource, const char[] prop, int element)
{
    if (!HasEntProp(resource, Prop_Send, prop) || element < 0
        || element >= GetEntPropArraySize(resource, Prop_Send, prop))
    {
        return -1;
    }
    return GetEntProp(resource, Prop_Send, prop, _, element);
}

void RoundRulesSet(const char[] name, float value)
{
    ConVar convar = FindConVar(name);
    if (convar != null)
    {
        convar.FloatValue = value;
    }
}

// Logs every rule cvar of the game with the value the tries play with.
void RoundRulesLogSettings()
{
    char name[128], value[64];
    bool command;
    int flags;
    Handle search = FindFirstConCommand(name, sizeof(name), command, flags);
    if (search == null)
    {
        return;
    }
    do
    {
        if (command || (StrContains(name, "mp_cp_") != 0 && StrContains(name, "mp_checkpoint_") != 0
            && StrContains(name, "mp_wave") != 0 && StrContains(name, "mp_respawnwave") != 0))
        {
            continue;
        }
        ConVar convar = FindConVar(name);
        if (convar != null)
        {
            convar.GetString(value, sizeof(value));
            LogToGame("mapgen_puppet round_setting name=%s value=%s", name, value[0] == '\0' ? "empty" : value);
        }
    }
    while (FindNextConCommand(search, name, sizeof(name), command, flags));
    delete search;
}

void RoundRulesEvent(const char[] name, int client, int number)
{
    if (!RoundRulesOn() || g_rrState != RR_RUNNING)
    {
        return;
    }
    int slot = -1;
    for (int i = 0; i < RR_PLAYERS; i++)
    {
        if (client != 0 && g_rrClient[i] == client)
        {
            slot = i;
        }
    }
    LogToGame("mapgen_puppet round_event case=%s round=%d t=%.3f since=%.3f name=%s slot=%d team=%d number=%d",
        RR_NAMES[RoundRulesCase()], g_rrTry / RR_CASES + 1, GetGameTime() - g_rrSince,
        g_rrCaptured < 0.0 ? -1.0 : GetGameTime() - g_rrCaptured, name, slot,
        client != 0 && IsClientInGame(client) ? GetClientTeam(client) : 0, number);
}

public void RoundRulesCapture(Event event, const char[] name, bool dontBroadcast)
{
    CounterattackCapture();
    if (g_rrState == RR_RUNNING && g_rrCaptured < 0.0)
    {
        g_rrCaptured = GetGameTime();
        g_rrPhase = 0;
    }
    RoundRulesEvent("captured", 0, event.GetInt("cp"));
}

void RoundRulesNext(const char[] status)
{
    LogToGame("mapgen_puppet measure step map=fixture_measure uid=0 name=round_rules weapon=none status=%s reason=%s tries=%d failed=%d",
        StrEqual(status, "ok") ? "ok" : "failed", StrEqual(status, "ok") ? "none" : status, 1, StrEqual(status, "ok") ? 0 : 1);
    g_rrTry++;
    if (g_rrTry >= RR_CASES * RR_ROUNDS)
    {
        g_rrState = RR_FINISHED;
        LogToGame("mapgen_puppet measure_done uid=0 tries=%d", g_rrTry);
        return;
    }
    g_rrState = RR_IDLE;
}

// A round started: the try's players settle for RR_SETTLE seconds first.
void RoundRulesRoundStart()
{
    if (RoundRulesOn() && CounterattackOn())
    {
        CounterattackRoundStart();
        return;
    }
    if (RoundRulesOn() && g_rrState == RR_RESTARTING)
    {
        g_rrState = RR_SETTLING;
        g_rrSince = GetGameTime();
    }
}

void RoundRulesRoundEnd(int winner, int reason)
{
    RoundRulesEvent("round_end", 0, winner * 100 + reason);
    if (g_rrState == RR_RUNNING)
    {
        g_rrEnded = true;
    }
}

public Action Timer_RoundRules(Handle timer)
{
    if (!RoundRulesOn() || g_rrState == RR_FINISHED)
    {
        return Plugin_Continue;
    }
    float now = GetGameTime();
    for (int client = 1; client <= MaxClients; client++)
    {
        if (IsClientInGame(client) && IsFakeClient(client) && !IsPuppet(client) && !IsClientInKickQueue(client)
            && !IsClientSourceTV(client))
        {
            KickClient(client);
        }
    }
    if (CounterattackOn())
    {
        CounterattackStep();
        return Plugin_Continue;
    }
    if (g_rrState == RR_IDLE)
    {
        if (!g_roundLive)
        {
            return Plugin_Continue;
        }
        if (!RoundRulesPlayers())
        {
            return Plugin_Continue;
        }
        RoundRulesSet("ins_bot_count_checkpoint", 0.0);
        RoundRulesSet("mp_cp_capture_time", RR_CAPTURE_TIME);
        RoundRulesSet("mp_cp_deteriorate_time", RR_DETERIORATE_TIME);
        bool counter = RoundRulesCase() == RR_COUNTER_HELD || RoundRulesCase() == RR_COUNTER_KILLED;
        RoundRulesSet("mp_checkpoint_counterattack_always", counter ? 1.0 : 0.0);
        RoundRulesSet("mp_checkpoint_counterattack_disable", counter ? 0.0 : 1.0);
        if (g_rrTry == 0)
        {
            RoundRulesLogSettings();
        }
        g_rrState = RR_RESTARTING;
        g_rrSince = now;
        ServerCommand("mp_restartround 1");
        return Plugin_Continue;
    }
    if (g_rrState == RR_RESTARTING)
    {
        if (now - g_rrSince > RR_START_WAIT)
        {
            RoundRulesNext("no_round_start");
        }
        return Plugin_Continue;
    }
    if (g_rrState == RR_SETTLING)
    {
        bool ready = RoundRulesPlayers() && GameRules_GetProp("m_iGameState") == RR_GAME_RUNNING;
        for (int i = 0; i < RR_PLAYERS; i++)
        {
            RoundRulesHold(i, false);
            ready = ready && g_rrClient[i] != 0 && IsPlayerAlive(g_rrClient[i]);
        }
        if (now - g_rrSince > RR_START_WAIT)
        {
            LogToGame("mapgen_puppet round_wait case=%s puppets=%d state=%d", RR_NAMES[RoundRulesCase()],
                g_puppetCount, GameRules_GetProp("m_iGameState"));
            RoundRulesNext("not_ready");
        }
        else if (ready && now - g_rrSince >= RR_SETTLE)
        {
            g_rrState = RR_RUNNING;
            g_rrSince = now;
            g_rrCaptured = -1.0;
            g_rrCounterEnd = -1.0;
            g_rrCounter = false;
            g_rrEnded = false;
            g_rrPhase = 0;
            RoundRulesEvent("begin", 0, 0);
        }
        return Plugin_Continue;
    }
    RoundRulesAct(now);
    return Plugin_Continue;
}

// One step of the running try: who stands where, the deaths of the case, one state line, and the try's end.
void RoundRulesAct(float now)
{
    int kind = RoundRulesCase();
    float t = now - g_rrSince;
    float after = g_rrCaptured < 0.0 ? -1.0 : now - g_rrCaptured;
    int attackers = 1, defenders = 0;
    switch (kind)
    {
        case RR_SIX: attackers = 6;
        case RR_CONTESTED:
        {
            attackers = 3;
            defenders = t < 40.0 ? 1 : 0;
        }
        case RR_BALANCED:
        {
            attackers = 2;
            defenders = 2;
        }
        case RR_FALL_DEFENDER:
        {
            attackers = t < 15.0 ? 1 : 0;
            defenders = t < 15.0 ? 0 : 1;
        }
        case RR_FALL_OUTNUMBERED: defenders = t < 15.0 ? 0 : 2;
        case RR_RESPAWN: attackers = t < 60.0 ? 0 : 5;
        case RR_COUNTER_HELD, RR_COUNTER_KILLED: attackers = 5;
    }
    if (kind == RR_RESPAWN && g_rrPhase == 0 && t >= 1.0 && after < 0.0)
    {
        RoundRulesKill(5);
        RoundRulesKill(7);
        g_rrPhase = 1;
    }
    if (kind == RR_HEAL && g_rrPhase == 0 && t >= 1.0 && after < 0.0)
    {
        SetEntityHealth(g_rrClient[0], 40);
        g_rrPhase = 1;
    }
    if ((kind == RR_COUNTER_HELD || kind == RR_COUNTER_KILLED) && after >= 3.0 && g_rrPhase == 0)
    {
        RoundRulesKill(7);
        g_rrPhase = 1;
    }
    if (kind == RR_COUNTER_KILLED && after >= 15.0 && g_rrPhase == 1)
    {
        RoundRulesKill(6);
        RoundRulesKill(7);
        g_rrPhase = 2;
    }
    for (int i = 0; i < RR_PLAYERS; i++)
    {
        RoundRulesHold(i, i < RR_ATTACKERS ? i < attackers : i - RR_ATTACKERS < defenders);
    }
    int security = 0, insurgent = 0;
    for (int client = 1; client <= MaxClients; client++)
    {
        if (IsClientInGame(client) && IsPlayerAlive(client))
        {
            security += GetClientTeam(client) == SECURITY_TEAM ? 1 : 0;
            insurgent += GetClientTeam(client) == INSURGENT_TEAM ? 1 : 0;
        }
    }
    bool counter = GameRules_GetProp("m_bCounterAttack") != 0;
    if (g_rrCounter && !counter)
    {
        g_rrCounterEnd = now;
    }
    g_rrCounter = counter;
    int resource = FindEntityByClassname(-1, "ins_objective_resource");
    if (resource != -1)
    {
        int first = g_rrClient[0];
        // Each of the game's two counts holds the other team's players, so each key reads the other netprop.
        LogToGame("mapgen_puppet round_state case=%s round=%d t=%.3f since=%.3f active=%d captime=%.3f percent=%.4f lazy=%.4f deteriorate=%.3f capping=%d owner=%d zone_security=%d zone_insurgent=%d alive_security=%d alive_insurgent=%d counter=%d waves_security=%d waves_insurgent=%d health=%d game_state=%d",
            RR_NAMES[kind], g_rrTry / RR_CASES + 1, t, after, GetEntProp(resource, Prop_Send, "m_nActivePushPointIndex"),
            RoundRulesCap(resource, "m_flCaptureTime", 0), RoundRulesCap(resource, "m_flCapPercentages", 0),
            RoundRulesCap(resource, "m_flLazyCapPerc", 0), RoundRulesCap(resource, "m_flDeteriorateTime", 0),
            RoundRulesInt(resource, "m_iCappingTeam", 0), RoundRulesInt(resource, "m_iOwningTeam", 0),
            RoundRulesInt(resource, "m_nInsurgentCount", 0), RoundRulesInt(resource, "m_nSecurityCount", 0), security,
            insurgent, counter, RoundRulesInt(resource, "m_nReinforcementWavesRemaining", SECURITY_TEAM),
            RoundRulesInt(resource, "m_nReinforcementWavesRemaining", INSURGENT_TEAM),
            first != 0 && IsClientInGame(first) ? GetClientHealth(first) : -1, GameRules_GetProp("m_iGameState"));
    }
    bool countered = kind == RR_COUNTER_HELD || kind == RR_COUNTER_KILLED;
    bool over = countered ? g_rrCounterEnd >= 0.0 && now - g_rrCounterEnd >= RR_TAIL : after >= RR_TAIL;
    if (g_rrEnded)
    {
        RoundRulesNext(over ? "ok" : "round_ended");
    }
    else if (over || t >= RR_LONGEST[kind])
    {
        RoundRulesNext("ok");
    }
}
