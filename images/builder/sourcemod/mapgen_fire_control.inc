// The fire-control test of the engine check: does the fire gate hold a shot while a teammate stands
// in the line of fire, and let it go once the line is clear?
//
// It runs in measurement mode with mapgen_puppet_measure_fire_control 1 and two puppets, both on
// Security: puppet 0 shoots and puppet 1 is its teammate. The target is no player (coop keeps every
// puppet on Security) but the point measure_fire_target on the face of a wall of fixture_measure.
// Once both puppets are ready, the plugin puts the shooter at measure_fire_shooter and the teammate
// at measure_fire_teammate, on the line to the target. For FIRE_CONTROL_COMMANDS commands the shooter
// holds fire at the point, through the same held-command path, CheckLineOfFire included, that a brain
// answer drives; there the wall takes the place of the target player (FireControlTarget). Its move is
// held at zero, so the gate's sidestep cannot clear the line. Then the
// teammate moves to measure_fire_aside, off the line, and the shooter holds fire for as many
// commands again. One measure line gives the shots of each phase, the bullet hits on the teammate and
// the blocked-phase commands in which the teammate stood in the line: the gate passes when the blocked
// phase fires nothing and hits no one, and the clear phase fires, which shows that the blocked phase
// held fire because of the teammate and not for another reason. A blocked phase in which the teammate
// never stood in the line tested nothing, so the step then fails with teammate_never_in_line.
// Every wait of the test is bounded: a test that cannot start within FIRE_CONTROL_WAIT_SECONDS, or
// whose stations are missing, ends failed with its reason. The test closes with a step line (name
// fire_control) and the measure_done line that ends the run, whether it passed or failed.

#define FIRE_CONTROL_PUPPETS 2
#define FIRE_CONTROL_SHOOTER 0
#define FIRE_CONTROL_TEAMMATE 1
// The target's index in g_fcStations; the shooter and the teammate use their roles.
#define FIRE_CONTROL_TARGET 2
// How far from the target point a shot may stop in the wall and still count as reaching it.
#define FIRE_CONTROL_TARGET_RADIUS 24.0
// The longest the test waits for its puppets, in game seconds from the round start.
#define FIRE_CONTROL_WAIT_SECONDS 60.0
// 3 game seconds at 64 ticks per second, per phase.
#define FIRE_CONTROL_COMMANDS 192
#define FIRE_CONTROL_SETTLE_SECONDS 1.0

#define FIRE_CONTROL_WAIT 0
#define FIRE_CONTROL_SETTLE_BLOCKED 1
#define FIRE_CONTROL_BLOCKED 2
#define FIRE_CONTROL_SETTLE_CLEAR 3
#define FIRE_CONTROL_CLEAR 4
#define FIRE_CONTROL_DONE 5

ConVar g_fireControl;
int g_fcState = FIRE_CONTROL_WAIT;
float g_fcSince = 0.0;
int g_fcCommands = 0;
// The shots and the teammate hits of the blocked phase, then the shots of the clear phase.
int g_fcBlockedShots = 0;
int g_fcTeammateHits = 0;
int g_fcClearShots = 0;
// The blocked-phase commands in which the teammate stood closer to the line than the gate's radius.
int g_fcInLine = 0;
// The shooter's magazine before its last command, -1 when unknown.
int g_fcClip = -1;
float g_fcStations[4][3];

void FireControlCreateConVars()
{
    g_fireControl = CreateConVar("mapgen_puppet_measure_fire_control", "0", "1: the measurement runs only the fire-control test, with 2 puppets", _, true, 0.0, true, 1.0);
}

bool FireControlOn()
{
    return Measuring() && g_fireControl.BoolValue;
}

void FireControlReset()
{
    g_fcState = FIRE_CONTROL_WAIT;
    g_fcSince = GetGameTime();
    g_fcCommands = 0;
    g_fcBlockedShots = 0;
    g_fcTeammateHits = 0;
    g_fcClearShots = 0;
    g_fcInLine = 0;
    g_fcClip = -1;
}

int FireControlPuppet(int role)
{
    return role < g_puppetCount ? g_puppets[role] : 0;
}

// True while `client` is the shooter of a phase that holds fire: OnPlayerRunCmd then runs the normal
// held-command path for it, with the command this sets.
bool FireControlShooting(int client)
{
    if (!FireControlOn() || client != FireControlPuppet(FIRE_CONTROL_SHOOTER)
        || (g_fcState != FIRE_CONTROL_BLOCKED && g_fcState != FIRE_CONTROL_CLEAR))
    {
        return false;
    }
    g_hasIntent[client] = false;
    g_move[client] = 0;
    g_stance[client] = 0;
    g_aimKind[client] = AIM_POINT;
    g_aimAgent[client] = 0;
    g_aimPoint[client] = g_fcStations[FIRE_CONTROL_TARGET];
    g_fire[client] = true;
    return true;
}

// True when `client` is the shooter of a shooting phase; `target` is then the point on the wall it
// shoots at, which CheckLineOfFire checks in place of a target player.
bool FireControlTarget(int client, float target[3])
{
    if (!FireControlShooting(client))
    {
        return false;
    }
    target = g_fcStations[FIRE_CONTROL_TARGET];
    return true;
}

// Ends the test as failed with `reason`: the step line and the end of the run.
void FireControlFail(int client, const char[] reason)
{
    char map[64];
    GetCurrentMap(map, sizeof(map));
    int uid = GetClientUserId(client);
    LogToGame("mapgen_puppet measure_failed uid=%d reason=%s", uid, reason);
    LogToGame("mapgen_puppet measure step map=%s uid=%d name=fire_control weapon=none status=failed reason=%s tries=1 failed=1",
        map, uid, reason);
    LogToGame("mapgen_puppet measure_done uid=%d tries=1", uid);
    g_fcState = FIRE_CONTROL_DONE;
}

void FireControlTeleport(int client, int station, const float facing[3])
{
    float still[3] = {0.0, 0.0, 0.0};
    float angles[3];
    float direction[3];
    SubtractVectors(facing, g_fcStations[station], direction);
    GetVectorAngles(direction, angles);
    angles[0] = 0.0;
    TeleportEntity(client, g_fcStations[station], angles, still);
}

// The aside station's index in g_fcStations; the shooter, teammate and target use their roles.
#define FIRE_CONTROL_ASIDE 3

bool FireControlStations()
{
    return MeasureStation("measure_fire_shooter", g_fcStations[FIRE_CONTROL_SHOOTER])
        && MeasureStation("measure_fire_teammate", g_fcStations[FIRE_CONTROL_TEAMMATE])
        && MeasureStation("measure_fire_target", g_fcStations[FIRE_CONTROL_TARGET])
        && MeasureStation("measure_fire_aside", g_fcStations[FIRE_CONTROL_ASIDE]);
}

// One command of a puppet in the fire-control test outside a shooting phase: every puppet stands
// still. The shooter's command advances the test.
Action FireControlRunCmd(int client, int &buttons, float vel[3], float angles[3])
{
    buttons &= ~(INS_FORWARD | INS_BACKWARD | INS_LEFT | INS_RIGHT | INS_DUCK | INS_PRONE | INS_ATTACK1 | INS_JUMP | INS_RELOAD);
    vel[0] = 0.0;
    vel[1] = 0.0;
    vel[2] = 0.0;
    if (g_fcState == FIRE_CONTROL_DONE)
    {
        return Plugin_Changed;
    }
    float now = GetGameTime();
    // Any puppet's command checks the time limit, so a test whose shooter never comes still ends.
    if (g_fcState == FIRE_CONTROL_WAIT && now - g_fcSince >= FIRE_CONTROL_WAIT_SECONDS)
    {
        FireControlFail(client, "fire_control_wait");
        return Plugin_Changed;
    }
    if (client != FireControlPuppet(FIRE_CONTROL_SHOOTER))
    {
        return Plugin_Changed;
    }
    if (g_fcState == FIRE_CONTROL_WAIT)
    {
        if (g_puppetCount < FIRE_CONTROL_PUPPETS)
        {
            MeasureWait(client, "fire_control_puppets");
            return Plugin_Changed;
        }
        for (int role = 0; role < FIRE_CONTROL_PUPPETS; role++)
        {
            int puppet = FireControlPuppet(role);
            char reason[32];
            if (!IsClientInGame(puppet) || !IsPlayerAlive(puppet))
            {
                MeasureWait(client, "fire_control_alive");
                return Plugin_Changed;
            }
            if (!MeasureReady(puppet, reason, sizeof(reason)))
            {
                MeasureWait(puppet, reason);
                return Plugin_Changed;
            }
        }
        if (!FireControlStations())
        {
            FireControlFail(client, "fire_control_stations");
            return Plugin_Changed;
        }
        FireControlTeleport(client, FIRE_CONTROL_SHOOTER, g_fcStations[FIRE_CONTROL_TARGET]);
        FireControlTeleport(FireControlPuppet(FIRE_CONTROL_TEAMMATE), FIRE_CONTROL_TEAMMATE, g_fcStations[FIRE_CONTROL_TARGET]);
        g_fcSince = now;
        g_fcState = FIRE_CONTROL_SETTLE_BLOCKED;
        return Plugin_Changed;
    }
    if (g_fcState == FIRE_CONTROL_SETTLE_BLOCKED || g_fcState == FIRE_CONTROL_SETTLE_CLEAR)
    {
        if (now - g_fcSince >= FIRE_CONTROL_SETTLE_SECONDS)
        {
            g_fcCommands = 0;
            g_fcClip = -1;
            g_fcState = g_fcState == FIRE_CONTROL_SETTLE_BLOCKED ? FIRE_CONTROL_BLOCKED : FIRE_CONTROL_CLEAR;
        }
        return Plugin_Changed;
    }
    return Plugin_Changed;
}

// After a command of the shooter in a shooting phase: counts each drop of its magazine as a shot and
// ends the phase after FIRE_CONTROL_COMMANDS commands.
void FireControlRunCmdPost(int client)
{
    if (!FireControlOn() || client != FireControlPuppet(FIRE_CONTROL_SHOOTER)
        || (g_fcState != FIRE_CONTROL_BLOCKED && g_fcState != FIRE_CONTROL_CLEAR))
    {
        return;
    }
    int clip;
    ActiveWeapon(client, clip);
    if (g_fcClip >= 0 && clip >= 0 && clip < g_fcClip)
    {
        if (g_fcState == FIRE_CONTROL_BLOCKED)
        {
            g_fcBlockedShots += g_fcClip - clip;
        }
        else
        {
            g_fcClearShots += g_fcClip - clip;
        }
    }
    g_fcClip = clip;
    g_fcCommands++;
    // How far the teammate's body is from the line from the shooter's eye to the target, against the
    // gate's radius: a blocked phase that fires nothing means something only while this stays inside it.
    float eye[3];
    GetClientEyePosition(client, eye);
    float miss = BodyMiss(FireControlPuppet(FIRE_CONTROL_TEAMMATE), eye, g_fcStations[FIRE_CONTROL_TARGET]);
    float radius = LineOfFireRadius(client);
    if (g_fcState == FIRE_CONTROL_BLOCKED && miss < radius)
    {
        g_fcInLine++;
    }
    LogToGame("mapgen_puppet fire_control_command uid=%d phase=%s command=%d teammate_miss=%.1f radius=%.1f clip=%d",
        GetClientUserId(client), g_fcState == FIRE_CONTROL_BLOCKED ? "blocked" : "clear", g_fcCommands, miss,
        radius, clip);
    if (g_fcCommands < FIRE_CONTROL_COMMANDS)
    {
        return;
    }
    ResetCommand(client);
    if (g_fcState == FIRE_CONTROL_BLOCKED)
    {
        FireControlTeleport(FireControlPuppet(FIRE_CONTROL_TEAMMATE), FIRE_CONTROL_ASIDE, g_fcStations[FIRE_CONTROL_TARGET]);
        g_fcSince = GetGameTime();
        g_fcState = FIRE_CONTROL_SETTLE_CLEAR;
        return;
    }
    char map[64];
    GetCurrentMap(map, sizeof(map));
    int uid = GetClientUserId(client);
    LogToGame("mapgen_puppet measure fire_control map=%s uid=%d teammate=%d commands=%d blocked_shots=%d teammate_hits=%d clear_shots=%d in_line=%d",
        map, uid, GetClientUserId(FireControlPuppet(FIRE_CONTROL_TEAMMATE)), FIRE_CONTROL_COMMANDS,
        g_fcBlockedShots, g_fcTeammateHits, g_fcClearShots, g_fcInLine);
    if (g_fcInLine == 0)
    {
        LogToGame("mapgen_puppet measure step map=%s uid=%d name=fire_control weapon=none status=failed reason=teammate_never_in_line tries=1 failed=1",
            map, uid);
    }
    else
    {
        LogToGame("mapgen_puppet measure step map=%s uid=%d name=fire_control weapon=none status=ok reason=none tries=1 failed=0",
            map, uid);
    }
    LogToGame("mapgen_puppet measure_done uid=%d tries=1", uid);
    g_fcState = FIRE_CONTROL_DONE;
}

// A bullet hit of a puppet: counts the shooter's hits on its teammate during the blocked phase.
void FireControlHit(int victim, int attacker)
{
    if (FireControlOn() && g_fcState == FIRE_CONTROL_BLOCKED && attacker == FireControlPuppet(FIRE_CONTROL_SHOOTER)
        && victim == FireControlPuppet(FIRE_CONTROL_TEAMMATE))
    {
        g_fcTeammateHits++;
    }
}
