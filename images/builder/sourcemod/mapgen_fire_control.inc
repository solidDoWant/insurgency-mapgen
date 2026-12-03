// The fire-control test of the engine check: does the fire gate hold a shot while a teammate stands
// in the line of fire, and let it go once the line is clear?
//
// It runs in measurement mode with mapgen_puppet_measure_fire_control 1 and three puppets. Puppet 0
// shoots and puppet 1 is its teammate, both on Security; puppet 2 is the target, on Insurgents
// (FireControlTeam). Once all three are ready, the plugin puts them at the stations of fixture_measure:
// the shooter at measure_fire_shooter, the teammate at measure_fire_teammate, on the line to the
// target at measure_fire_target. For FIRE_CONTROL_COMMANDS commands the shooter holds fire with the
// target as its aim agent, through the same held-command path, CheckLineOfFire included, that a brain
// answer drives; its move is held at zero, so the gate's sidestep cannot clear the line. Then the
// teammate moves to measure_fire_aside, off the line, and the shooter holds fire for as many
// commands again. One measure line gives the shots of each phase and the bullet hits on the teammate:
// the gate passes when the blocked phase fires nothing and hits no one, and the clear phase fires,
// which shows that the blocked phase held fire because of the teammate and not for another reason.

#define FIRE_CONTROL_PUPPETS 3
#define FIRE_CONTROL_SHOOTER 0
#define FIRE_CONTROL_TEAMMATE 1
#define FIRE_CONTROL_TARGET 2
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
// The shooter's magazine before its last command, -1 when unknown.
int g_fcClip = -1;
float g_fcStations[4][3];

void FireControlCreateConVars()
{
    g_fireControl = CreateConVar("mapgen_puppet_measure_fire_control", "0", "1: the measurement runs only the fire-control test, with 3 puppets", _, true, 0.0, true, 1.0);
}

bool FireControlOn()
{
    return Measuring() && g_fireControl.BoolValue;
}

void FireControlReset()
{
    g_fcState = FIRE_CONTROL_WAIT;
    g_fcCommands = 0;
    g_fcBlockedShots = 0;
    g_fcTeammateHits = 0;
    g_fcClearShots = 0;
    g_fcClip = -1;
}

// The team the puppet at index `index` of g_puppets joins: the target of the fire-control test is on
// Insurgents, every other puppet on Security.
int FireControlTeam(int index)
{
    return FireControlOn() && index == FIRE_CONTROL_TARGET ? INSURGENT_TEAM : SECURITY_TEAM;
}

// The team `client` joins as a puppet; Security for a client that is not a puppet.
int PuppetTeam(int client)
{
    for (int i = 0; i < g_puppetCount; i++)
    {
        if (g_puppets[i] == client)
        {
            return FireControlTeam(i);
        }
    }
    return SECURITY_TEAM;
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
    int target = FireControlPuppet(FIRE_CONTROL_TARGET);
    g_hasIntent[client] = false;
    g_move[client] = 0;
    g_stance[client] = 0;
    g_aimKind[client] = AIM_AGENT;
    g_aimAgent[client] = GetClientUserId(target);
    g_fire[client] = true;
    return true;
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
    if (client != FireControlPuppet(FIRE_CONTROL_SHOOTER) || g_fcState == FIRE_CONTROL_DONE)
    {
        return Plugin_Changed;
    }
    float now = GetGameTime();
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
            if (GetClientTeam(puppet) != FireControlTeam(role))
            {
                MeasureWait(client, "fire_control_team");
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
            LogToGame("mapgen_puppet measure_fail uid=%d reason=fire_control_stations", GetClientUserId(client));
            g_fcState = FIRE_CONTROL_DONE;
            return Plugin_Changed;
        }
        int target = FireControlPuppet(FIRE_CONTROL_TARGET);
        FireControlTeleport(client, FIRE_CONTROL_SHOOTER, g_fcStations[FIRE_CONTROL_TARGET]);
        FireControlTeleport(FireControlPuppet(FIRE_CONTROL_TEAMMATE), FIRE_CONTROL_TEAMMATE, g_fcStations[FIRE_CONTROL_TARGET]);
        FireControlTeleport(target, FIRE_CONTROL_TARGET, g_fcStations[FIRE_CONTROL_SHOOTER]);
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
    LogToGame("mapgen_puppet measure fire_control map=%s uid=%d teammate=%d target=%d commands=%d blocked_shots=%d teammate_hits=%d clear_shots=%d",
        map, GetClientUserId(client), GetClientUserId(FireControlPuppet(FIRE_CONTROL_TEAMMATE)),
        GetClientUserId(FireControlPuppet(FIRE_CONTROL_TARGET)), FIRE_CONTROL_COMMANDS, g_fcBlockedShots,
        g_fcTeammateHits, g_fcClearShots);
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
