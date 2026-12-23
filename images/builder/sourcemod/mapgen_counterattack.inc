// The counterattack-start tries of the round-rules run (mapgen_round_rules.inc): puppets take an objective with a
// set number of attackers alive, many times, and the game's own draw says whether a counterattack starts. The line
// format is the contract with mapgen.build.counterattack (docs/dev/puppet-protocol.md, "Counterattack lines").
//
// mapgen_puppet_measure_counterattack 1 plays these tries instead of the round-rules cases.
//
// - The plugin sets the capture time to CA_CAPTURE_TIME, so one capture takes a second. It leaves both
//   counterattack switches off (mp_checkpoint_counterattack_always and _disable 0): no cvar forces or forbids one.
// - Each try restarts the round, kills all attackers but the asked number, puts the living ones on the objective
//   and logs one line: the attackers in the team and alive just before the capture, and whether the
//   counterattack flag is up CA_WATCH seconds after it.
// - "last" takes the first point with one attacker alive (which never starts a counterattack with a team of
//   several), then the last point with the asked number.
// - On a map with a weapon cache, only the cache cases are played: the objective is taken by damaging the cache.
// - In these tries every puppet command carries the random seed that a network client's command of its number
//   carries (mapgen_drive.inc). The game's shared random draws (SharedRandomFloat and the like) seed the one
//   random stream of the server from it, and the counterattack's draw takes its number from that stream. With the
//   seed 0 of a puppet's command the draws repeated in a fixed pattern.
// - The team of one is played last: the plugin kicks the other Security puppets.

#define CA_CAPTURE_TIME 1.0
#define CA_WATCH 2.0
#define CA_SETTLE 0.5
#define CA_WAIT 40.0
#define CA_CAPTURE_WAIT 15.0
#define CA_FAILURES 10
#define CA_CASES 6

enum
{
    CA_IDLE,
    CA_RESTARTING,
    CA_SETTLING,
    CA_FIRST,
    CA_TAKING,
    CA_WATCHING,
    CA_FINISHED
};

char CA_NAMES[CA_CASES][] = {"alive1", "alive2", "alive6", "last6", "cache6", "team1"};
int CA_TEAM[CA_CASES] = {6, 6, 6, 6, 6, 1};
int CA_ALIVE[CA_CASES] = {1, 2, 6, 6, 6, 1};
// One run of the engine check may take 600 wall seconds, and one try takes about 5 of them. For a series with more
// tries, send this file with other numbers in an upload of its own.
int CA_TRIES[CA_CASES] = {16, 20, 20, 10, 20, 16};

ConVar g_counterattack;
int g_caState = CA_IDLE;
int g_caCase = 0;
int g_caDone = 0;
int g_caFailed = 0;
float g_caSince = 0.0;
float g_caCaptured = -1.0;
int g_caTeam = 0;
int g_caLiving = 0;
int g_caDefenders = 0;
int g_caPoint = -1;
int g_caType = -99;
int g_caBefore = 0;

void CounterattackCreateConVars()
{
    g_counterattack = CreateConVar("mapgen_puppet_measure_counterattack", "0",
        "1: the round-rules run plays the counterattack-start tries instead of its cases", _, true, 0.0, true, 1.0);
}

bool CounterattackOn()
{
    return g_counterattack != null && g_counterattack.BoolValue;
}

bool CounterattackHasCache()
{
    return FindEntityByClassname(-1, "obj_weapon_cache") != -1;
}

bool CounterattackPlays(int kind)
{
    return StrEqual(CA_NAMES[kind], "cache6") == CounterattackHasCache();
}

// Puppet slots 0 to RR_ATTACKERS-1 are Security; `team` of them are asked for.
bool CounterattackPlayers(int team)
{
    int security = 0, insurgent = RR_ATTACKERS;
    for (int i = 0; i < RR_PLAYERS; i++)
    {
        g_rrClient[i] = 0;
    }
    for (int i = 0; i < g_puppetCount; i++)
    {
        int client = g_puppets[i];
        if (!IsClientInGame(client) || IsClientInKickQueue(client) || GetClientTeam(client) != g_puppetTeam[i])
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
    return security == team && insurgent == RR_PLAYERS;
}

// Every client on a team that the game counts: a player (CINSRules_Checkpoint::OnPointChangeTeam counts the
// players of the capturing team that are not bots).
int CounterattackCount(int team, bool living)
{
    int count = 0;
    for (int client = 1; client <= MaxClients; client++)
    {
        if (IsClientInGame(client) && GetClientTeam(client) == team && (!living || IsPlayerAlive(client)))
        {
            count++;
        }
    }
    return count;
}

int CounterattackPointData(const char[] prop, int element)
{
    int resource = FindEntityByClassname(-1, "ins_objective_resource");
    return resource == -1 ? -99 : RoundRulesInt(resource, prop, element);
}

int CounterattackActive()
{
    int resource = FindEntityByClassname(-1, "ins_objective_resource");
    return resource == -1 ? -1 : GetEntProp(resource, Prop_Send, "m_nActivePushPointIndex");
}

// Living attackers stand on the active point (`point`: 0 at the origin, 1 at 512 east), the rest and the
// defenders away.
void CounterattackStand(bool take, int point)
{
    for (int i = 0; i < RR_PLAYERS; i++)
    {
        if (i < RR_ATTACKERS && take && !CounterattackHasCache() && g_rrClient[i] != 0
            && IsClientInGame(g_rrClient[i]) && IsPlayerAlive(g_rrClient[i]))
        {
            float place[3], origin[3], still[3] = {0.0, 0.0, 0.0};
            RoundRulesPlace(i, true, place);
            place[0] += 512.0 * float(point);
            GetClientAbsOrigin(g_rrClient[i], origin);
            if (GetVectorDistance(origin, place) > RR_DRIFT)
            {
                TeleportEntity(g_rrClient[i], place, NULL_VECTOR, still);
            }
        }
        else
        {
            RoundRulesHold(i, false);
        }
    }
}

void CounterattackKill(int alive)
{
    for (int i = alive; i < RR_ATTACKERS; i++)
    {
        RoundRulesKill(i);
    }
}

void CounterattackLog(const char[] status, int counter)
{
    LogToGame("mapgen_puppet counter case=%s try=%d status=%s team=%d alive=%d defenders=%d point=%d type=%d before=%d counter=%d",
        CA_NAMES[g_caCase], g_caDone + 1, status, g_caTeam, g_caLiving, g_caDefenders, g_caPoint, g_caType, g_caBefore,
        counter);
    LogToGame("mapgen_puppet measure step map=fixture_measure uid=0 name=round_rules weapon=none status=ok reason=none tries=1 failed=0");
}

void CounterattackNext(const char[] status, int counter)
{
    CounterattackLog(status, counter);
    if (StrEqual(status, "ok"))
    {
        g_caDone++;
    }
    else
    {
        g_caFailed++;
    }
    g_caState = CA_IDLE;
}

// The state just before the capture, as the game counts it.
void CounterattackRemember()
{
    g_caTeam = CounterattackCount(SECURITY_TEAM, false);
    g_caLiving = CounterattackCount(SECURITY_TEAM, true);
    g_caDefenders = CounterattackCount(INSURGENT_TEAM, true);
    g_caPoint = CounterattackActive();
    g_caType = CounterattackPointData("m_iObjectType", g_caPoint);
    g_caBefore = GameRules_GetProp("m_bCounterAttack");
}

void CounterattackCapture()
{
    if (CounterattackOn() && (g_caState == CA_TAKING || g_caState == CA_FIRST) && g_caCaptured < 0.0)
    {
        g_caCaptured = GetGameTime();
    }
}

void CounterattackRoundStart()
{
    if (CounterattackOn() && g_caState == CA_RESTARTING)
    {
        g_caState = CA_SETTLING;
        g_caSince = GetGameTime();
    }
}

void CounterattackBegin(float now)
{
    while (g_caCase < CA_CASES && (!CounterattackPlays(g_caCase) || g_caDone >= CA_TRIES[g_caCase]))
    {
        g_caCase++;
        g_caDone = 0;
    }
    if (g_caCase >= CA_CASES || g_caFailed >= CA_FAILURES)
    {
        g_caState = CA_FINISHED;
        LogToGame("mapgen_puppet measure_done uid=0 tries=%d", g_caCase);
        return;
    }
    if (CA_TEAM[g_caCase] == 1 && g_count.IntValue != 1)
    {
        g_count.IntValue = 1;
        for (int i = 1; i < RR_ATTACKERS; i++)
        {
            if (g_rrClient[i] != 0 && IsClientInGame(g_rrClient[i]))
            {
                KickClient(g_rrClient[i]);
            }
        }
        return;
    }
    if (!CounterattackPlayers(CA_TEAM[g_caCase]))
    {
        return;
    }
    RoundRulesSet("ins_bot_count_checkpoint", 0.0);
    RoundRulesSet("mp_cp_capture_time", CA_CAPTURE_TIME);
    RoundRulesSet("mp_cp_deteriorate_time", RR_DETERIORATE_TIME);
    RoundRulesSet("mp_checkpoint_counterattack_always", 0.0);
    RoundRulesSet("mp_checkpoint_counterattack_disable", 0.0);
    // A capture of the last point without a counterattack wins the round. With a limit of wins or rounds the game is
    // then over, and no restart brings a round back.
    RoundRulesSet("mp_winlimit_coop", 0.0);
    RoundRulesSet("mp_winlimit", 0.0);
    RoundRulesSet("mp_maxrounds", 0.0);
    static bool logged = false;
    if (!logged)
    {
        logged = true;
        CounterattackLogSettings();
    }
    g_caState = CA_RESTARTING;
    g_caSince = now;
    ServerCommand("mp_restartround 1");
}

void CounterattackLogSettings()
{
    RoundRulesLogSettings();
    ConVar lobby = FindConVar("mp_coop_lobbysize");
    if (lobby != null)
    {
        LogToGame("mapgen_puppet round_setting name=mp_coop_lobbysize value=%d", lobby.IntValue);
    }
    char file[128];
    Handle plugins = GetPluginIterator();
    int n = 0;
    while (MorePlugins(plugins))
    {
        GetPluginFilename(ReadPlugin(plugins), file, sizeof(file));
        LogToGame("mapgen_puppet round_setting name=plugin_%d value=%s", n++, file);
    }
    delete plugins;
}

void CounterattackStep()
{
    float now = GetGameTime();
    if (g_caState == CA_FINISHED)
    {
        return;
    }
    if (g_caState == CA_IDLE)
    {
        if (CounterattackPlayers(g_count.IntValue))
        {
            CounterattackBegin(now);
        }
        return;
    }
    bool last = StrEqual(CA_NAMES[g_caCase], "last6");
    if (g_caState == CA_RESTARTING)
    {
        if (now - g_caSince > CA_WAIT)
        {
            CounterattackNext("no_round_start", -1);
        }
        return;
    }
    if (g_caState == CA_SETTLING)
    {
        bool ready = CounterattackPlayers(CA_TEAM[g_caCase]) && GameRules_GetProp("m_iGameState") == RR_GAME_RUNNING;
        CounterattackStand(false, 0);
        for (int i = 0; i < RR_PLAYERS; i++)
        {
            if (i < CA_TEAM[g_caCase] || i >= RR_ATTACKERS)
            {
                ready = ready && g_rrClient[i] != 0 && IsPlayerAlive(g_rrClient[i]);
            }
        }
        if (now - g_caSince > CA_WAIT)
        {
            CounterattackNext("not_ready", -1);
        }
        else if (ready && now - g_caSince >= CA_SETTLE)
        {
            g_caState = last ? CA_FIRST : CA_TAKING;
            g_caSince = now;
            g_caCaptured = -1.0;
            CounterattackKill(last ? 1 : CA_ALIVE[g_caCase]);
        }
        return;
    }
    if (g_caState == CA_FIRST)
    {
        // The second point is taken once the capture of the first has brought the dead back.
        if (g_caCaptured < 0.0)
        {
            CounterattackStand(true, 0);
        }
        else
        {
            CounterattackStand(false, 0);
            if (CounterattackActive() == 1 && CounterattackCount(SECURITY_TEAM, true) == CA_TEAM[g_caCase]
                && now - g_caCaptured >= CA_SETTLE && GameRules_GetProp("m_bCounterAttack") == 0)
            {
                g_caState = CA_TAKING;
                g_caSince = now;
                g_caCaptured = -1.0;
                CounterattackKill(CA_ALIVE[g_caCase]);
                return;
            }
        }
        if (now - g_caSince > CA_CAPTURE_WAIT)
        {
            CounterattackNext("no_first_capture", -1);
        }
        return;
    }
    if (g_caState == CA_TAKING)
    {
        if (g_caCaptured < 0.0)
        {
            CounterattackRemember();
            CounterattackStand(true, last ? 1 : 0);
            int cache = FindEntityByClassname(-1, "obj_weapon_cache");
            if (cache != -1 && g_caLiving == CA_ALIVE[g_caCase] && now - g_caSince >= CA_SETTLE)
            {
                // The capture event of a cache may not be a controlpoint_captured: its end is the capture.
                SDKHooks_TakeDamage(cache, g_rrClient[0], g_rrClient[0], 100000.0, DMG_BLAST);
                if (!IsValidEntity(cache) || CounterattackActive() != g_caPoint)
                {
                    g_caCaptured = now;
                }
            }
            if (g_caCaptured < 0.0 && now - g_caSince > CA_CAPTURE_WAIT)
            {
                CounterattackNext("no_capture", -1);
            }
            return;
        }
        g_caState = CA_WATCHING;
    }
    if (g_caState == CA_WATCHING && now - g_caCaptured >= CA_WATCH)
    {
        CounterattackNext("ok", GameRules_GetProp("m_bCounterAttack"));
    }
}
