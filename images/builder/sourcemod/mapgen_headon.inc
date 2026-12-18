// The head-on step of the engine check: what two opposing puppets do when each walks at the other along
// one straight lane.
//
// It runs in measurement mode with mapgen_puppet_measure_steps set to headon and one Security and one
// Insurgent puppet (mapgen_puppet_insurgent_count 1). Once both are ready, the plugin puts them at the two
// ends of the lane, HEADON_LANE units apart on the flat drop lane of fixture_measure (it starts at the
// station measure_drop_flat and runs along +x), facing each other. Each puppet then walks at run speed
// toward the other's start point through the same held-command path that a scripted level-0 walk to a
// move_point uses (HeldCommandMove, then CheckLineOfFire and GuardStuck, which logs the `stuck` lines of
// the stuck rule). Neither fires: the held command has no fire, so the trigger buttons stay off and the
// puppets do no damage to each other.
//
// Every game tick the Security puppet's command logs one headon_tick line with the time since the walk
// began, both origins and the horizontal distance between them (the origins stand under the hull
// centres). The step ends when both puppets are within ARRIVE_DISTANCE of their goal, or after
// HEADON_SECONDS. Its step line has status ok whatever the puppets did; mapgen.build.measure_headon turns
// the lines into the result.
//
// Collision: the plugin sets no collision group for a puppet (the director's leader is the only puppet that
// gets one). The step still reads each puppet's m_CollisionGroup and fails with reason no_collision when
// one is a group that players do not collide with, because then the walk would say nothing about
// player-to-player collision.

#define HEADON_LANE 1000.0
#define HEADON_SECONDS 15.0
// The longest the step waits for its puppets, in game seconds from the round start.
#define HEADON_WAIT_SECONDS 60.0
// The groups of the Source SDK's Collision_Group_t that a player passes through: debris, debris trigger
// and interactive debris.
#define HEADON_GROUP_DEBRIS 1
#define HEADON_GROUP_INTERACTIVE_DEBRIS 3

#define HEADON_WAIT 0
#define HEADON_WALK 1
#define HEADON_DONE 2

int g_headonState = HEADON_WAIT;
float g_headonSince = 0.0;
float g_headonStart = 0.0;
// The lane's two ends: index 0 is the Security puppet's start, index 1 the Insurgent puppet's.
float g_headonEnds[2][3];
int g_headonSecurity = 0;
int g_headonInsurgent = 0;

// True when the run's step list is exactly headon: the step needs two puppets and no measuring puppet.
bool HeadonOn()
{
    if (!Measuring())
    {
        return false;
    }
    char steps[32];
    g_measureSteps.GetString(steps, sizeof(steps));
    return StrEqual(steps, "headon");
}

void HeadonReset()
{
    g_headonState = HEADON_WAIT;
    g_headonSince = GetGameTime();
    g_headonSecurity = 0;
    g_headonInsurgent = 0;
}

// True while `client` is one of the walking puppets: OnPlayerRunCmd then runs the normal held-command path
// for it, with the move this sets.
bool HeadonWalking(int client)
{
    if (!HeadonOn() || g_headonState != HEADON_WALK || (client != g_headonSecurity && client != g_headonInsurgent))
    {
        return false;
    }
    bool security = client == g_headonSecurity;
    g_hasIntent[client] = false;
    g_move[client] = MOVE_POINT;
    g_movePoint[client] = g_headonEnds[security ? 1 : 0];
    g_stance[client] = 0;
    g_aimKind[client] = AIM_NONE;
    g_aimAgent[client] = 0;
    g_fire[client] = false;
    return true;
}

void HeadonEnd(int client, const char[] status, const char[] reason, int failed)
{
    char map[64];
    GetCurrentMap(map, sizeof(map));
    int uid = GetClientUserId(client);
    if (failed > 0)
    {
        LogToGame("mapgen_puppet measure_failed uid=%d reason=%s", uid, reason);
    }
    LogToGame("mapgen_puppet measure step map=%s uid=%d name=headon weapon=none status=%s reason=%s tries=1 failed=%d",
        map, uid, status, reason, failed);
    LogToGame("mapgen_puppet measure_done uid=%d tries=1", uid);
    g_headonState = HEADON_DONE;
}

// Whether a puppet's collision group lets a player walk through it.
bool HeadonPassable(int client)
{
    int group = GetEntProp(client, Prop_Send, "m_CollisionGroup");
    return group >= HEADON_GROUP_DEBRIS && group <= HEADON_GROUP_INTERACTIVE_DEBRIS;
}

void HeadonPlace(int client, const float origin[3], float yaw)
{
    float still[3] = {0.0, 0.0, 0.0};
    float angles[3];
    angles[1] = yaw;
    TeleportEntity(client, origin, angles, still);
}

// The first living puppet of `team`, 0 when there is none.
int HeadonPuppetOf(int team)
{
    for (int i = 0; i < g_puppetCount; i++)
    {
        if (g_puppetTeam[i] == team)
        {
            return g_puppets[i];
        }
    }
    return 0;
}

// One command of a puppet outside the walk: it stands still. Any puppet's command checks the time limit;
// the Security puppet's command starts the walk.
Action HeadonRunCmd(int client, int &buttons, float vel[3])
{
    buttons &= ~(INS_FORWARD | INS_BACKWARD | INS_LEFT | INS_RIGHT | INS_DUCK | INS_PRONE | INS_ATTACK1 | INS_JUMP | INS_RELOAD);
    vel[0] = 0.0;
    vel[1] = 0.0;
    vel[2] = 0.0;
    if (g_headonState != HEADON_WAIT)
    {
        return Plugin_Changed;
    }
    float now = GetGameTime();
    if (now - g_headonSince >= HEADON_WAIT_SECONDS)
    {
        HeadonEnd(client, "failed", "headon_wait", 1);
        return Plugin_Changed;
    }
    int security = HeadonPuppetOf(SECURITY_TEAM);
    int insurgent = HeadonPuppetOf(INSURGENT_TEAM);
    if (client != security)
    {
        return Plugin_Changed;
    }
    if (insurgent == 0)
    {
        MeasureWait(client, "headon_puppets");
        return Plugin_Changed;
    }
    int both[2];
    both[0] = security;
    both[1] = insurgent;
    for (int i = 0; i < 2; i++)
    {
        char reason[32];
        if (!IsClientInGame(both[i]) || !IsPlayerAlive(both[i]))
        {
            MeasureWait(client, "headon_alive");
            return Plugin_Changed;
        }
        if (!MeasureReady(both[i], reason, sizeof(reason)))
        {
            MeasureWait(both[i], reason);
            return Plugin_Changed;
        }
    }
    float station[3];
    if (!MeasureStation("measure_drop_flat", station))
    {
        HeadonEnd(client, "failed", "headon_stations", 1);
        return Plugin_Changed;
    }
    if (HeadonPassable(security) || HeadonPassable(insurgent))
    {
        HeadonEnd(client, "failed", "no_collision", 1);
        return Plugin_Changed;
    }
    g_headonEnds[0] = station;
    g_headonEnds[1] = station;
    g_headonEnds[1][0] += HEADON_LANE;
    g_headonSecurity = security;
    g_headonInsurgent = insurgent;
    HeadonPlace(security, g_headonEnds[0], 0.0);
    HeadonPlace(insurgent, g_headonEnds[1], 180.0);
    g_headonStart = now;
    g_headonState = HEADON_WALK;
    return Plugin_Changed;
}

// Whether `client` is within ARRIVE_DISTANCE of the point, on the map plane.
bool HeadonArrived(int client, const float goal[3])
{
    float origin[3];
    GetClientAbsOrigin(client, origin);
    return SquareRoot(Pow(origin[0] - goal[0], 2.0) + Pow(origin[1] - goal[1], 2.0)) < ARRIVE_DISTANCE;
}

// After a command of the Security puppet during the walk: logs the tick and ends the step.
void HeadonRunCmdPost(int client)
{
    if (!HeadonOn() || g_headonState != HEADON_WALK || client != g_headonSecurity)
    {
        return;
    }
    float a[3];
    float b[3];
    GetClientAbsOrigin(g_headonSecurity, a);
    GetClientAbsOrigin(g_headonInsurgent, b);
    float now = GetGameTime() - g_headonStart;
    float distance = SquareRoot(Pow(a[0] - b[0], 2.0) + Pow(a[1] - b[1], 2.0));
    LogToGame("mapgen_puppet headon_tick uid=%d other=%d t=%.3f ax=%.1f ay=%.1f bx=%.1f by=%.1f distance=%.1f",
        GetClientUserId(g_headonSecurity), GetClientUserId(g_headonInsurgent), now, a[0], a[1], b[0], b[1], distance);
    bool arrived = HeadonArrived(g_headonSecurity, g_headonEnds[1]) && HeadonArrived(g_headonInsurgent, g_headonEnds[0]);
    if (arrived || now >= HEADON_SECONDS)
    {
        ResetCommand(g_headonSecurity);
        ResetCommand(g_headonInsurgent);
        HeadonEnd(client, "ok", "none", 0);
    }
}
