// The movement tries of the measurement mode (mapgen_measure.inc): how the speed of a player follows its
// inputs. The line formats are the contract with mapgen.build.measure_movement (docs/dev/puppet-protocol.md,
// "Measurement lines").
//
// mapgen_puppet_measure_movement names the weapons. The first plays every case of MOVE_CASES, the others only
// the stop case, so a run compares the stop with a light and a heavy gun. A case is one or two phases, each a
// set of held keys. Every command of a phase gives one `move` line with the position and the velocity after the
// game ran it, and a try that played all its phases ends with a `move_end` line.
//
// - sights, sprint_side, sprint_back: one phase from a stand.
// - reload: the puppet leaves the gun one round short first. The phase presses reload once and runs.
// - stop, reversal, sprint_release: the second phase changes the keys at full speed.
// - prone: the second phase presses prone once with forward still held.
// - crawl_fire: the puppet lies down and waits first, then crawls, then holds fire as well.
// - hit: the measuring puppet stands and shoots, with its sights up, a second puppet of its team that runs
//   toward it, so the target never moves sideways out of the aim. The phase is named by the hit group that the
//   game gave the last bullet: the run, then a leg, then the chest. A bullet that hit another group than the
//   planned one gives the phase stray, and the puppet shoots again once the target had time to recover. The
//   `move` lines are those of the runner.
//
// A try that leaves the puppet prone gets it up before the next try, as a stance try does.

#define MOVE_TRIES 3
// The cases, by the g_tryVariant of a try; g_tryHeight is the number of the try in its case, from 0.
#define MOVE_RELOAD 1
#define MOVE_STOP 2
#define MOVE_PRONE 7
#define MOVE_CRAWL_FIRE 8
#define MOVE_HIT 9
#define MOVE_COUNT 10
char MOVE_CASES[MOVE_COUNT][] = {"sights", "reload", "stop", "reversal", "sprint_release", "sprint_side", "sprint_back", "prone", "crawl_fire", "hit"};
// The name of each phase, the keys it holds and its game seconds; the second name is empty for a case of one
// phase. The hit case ends its phases itself.
char MOVE_PHASES[MOVE_COUNT][2][] = {
    {"sights", ""}, {"reload", ""}, {"run", "release"}, {"left", "right"}, {"sprint", "run"},
    {"sprint_side", ""}, {"sprint_back", ""}, {"run", "prone"}, {"crawl", "fire"}, {"run", ""}
};
int MOVE_KEYS[MOVE_COUNT][2] = {
    {INS_FORWARD | INS_AIM, 0},
    {INS_FORWARD, 0},
    {INS_FORWARD, 0},
    {INS_LEFT, INS_RIGHT},
    {INS_FORWARD | INS_SPRINT, INS_FORWARD},
    {INS_LEFT | INS_SPRINT, 0},
    {INS_BACKWARD | INS_SPRINT, 0},
    {INS_FORWARD, INS_FORWARD},
    {INS_FORWARD, INS_FORWARD | INS_ATTACK1},
    {INS_FORWARD, 0}
};
float MOVE_SECONDS[MOVE_COUNT][2] = {
    {3.0, 0.0}, {2.0, 0.0}, {1.5, 1.0}, {1.5, 1.0}, {1.5, 1.5}, {2.0, 0.0}, {2.0, 0.0}, {1.5, 3.0}, {2.0, 3.0}, {1.0, 0.0}
};
// The station is this far north of measure_damage_3000, on the damage lane: clear for the longest case ahead,
// and behind and to the side for the back and side cases. The view is north.
#define MOVE_STATION_AHEAD 400.0
#define MOVE_YAW 90.0
// The longest wait for the puppet to lie down or to leave its gun a round short, and the rest after lying down.
#define MOVE_PREPARE_SECONDS 5.0
#define MOVE_REST_SECONDS 1.0
// The hit case: how far ahead the runner starts, the closest it may come, the seconds the sights take, the
// seconds from a hit to the next bullet (a slow-down is over by then), from a miss to the next bullet, and from a
// new planned group to the next bullet. The view of a command is set before the try acts in it, and its bullet
// leaves along the view of the command before, so a bullet in the command that changes the group goes to the old one.
#define MOVE_HIT_DISTANCE 1500.0
#define MOVE_HIT_CLOSEST 150.0
#define MOVE_HIT_SIGHTS 1.0
#define MOVE_HIT_RECOVER 3.0
#define MOVE_HIT_GAP 0.5
#define MOVE_HIT_AIM 0.5
// The planned groups of the hit case, as indexes of MEASURE_DAMAGE_GROUP_NAMES: the right leg, then the chest.
int MOVE_HIT_GROUPS[] = {6, 1};

// The steps of a movement try (g_measureStep).
#define MOVE_STEP_BEGIN 0
#define MOVE_STEP_GET_UP 1
#define MOVE_STEP_PREPARE 2
#define MOVE_STEP_ACT 3

ConVar g_measureMovement;
// The running phase as the move line names it, empty when no phase runs; its number and when it began.
char g_movePhase[16];
int g_movePhaseIndex = 0;
float g_movePhaseAt = 0.0;
// When the first move line of the try came, -1 before it.
float g_moveAt = -1.0;
// When the preparation began, and when the puppet was first seen prone in it (-1 before).
float g_movePrepareAt = 0.0;
float g_moveProneAt = -1.0;
// Whether the try is over and only the get-up is left.
bool g_moveOver = false;
// The hit case: the planned group (an index of MOVE_HIT_GROUPS) and the time of the last bullet (-1 before).
int g_moveHitNext = 0;
float g_moveShotAt = -1.0;
// Where the runner stood before the hit try, out of the way of the other cases.
float g_moveRunnerHome[3];

void MoveCreateConVars()
{
    g_measureMovement = CreateConVar("mapgen_puppet_measure_movement", "", "Comma-separated weapon classnames the movement step holds: the first plays every case, the others only the stop; empty runs no movement try");
}

// Whether `kind` is a movement try.
bool MoveKind(int kind)
{
    return kind == MEASURE_MOVEMENT;
}

// Whether the measuring puppet acts in a movement try.
bool MoveActing()
{
    return Measuring() && g_measureClient != 0 && g_measureState == MEASURE_ACT && MoveKind(g_tryKind[g_measureTry]);
}

void MoveAddTries()
{
    float station[3];
    char list[512];
    g_measureMovement.GetString(list, sizeof(list));
    TrimString(list);
    if (list[0] == '\0' || !MeasureStation("measure_damage_3000", station))
    {
        return;
    }
    station[1] += MOVE_STATION_AHEAD;
    char weapons[MEASURE_MAX_WEAPONS][64];
    int count = ExplodeString(list, ",", weapons, sizeof(weapons), sizeof(weapons[]));
    for (int w = 0; w < count; w++)
    {
        TrimString(weapons[w]);
        for (int c = 0; c < MOVE_COUNT; c++)
        {
            if (weapons[w][0] == '\0' || (w > 0 && c != MOVE_STOP))
            {
                continue;
            }
            for (int i = 0; i < MOVE_TRIES; i++)
            {
                MeasureAdd(MEASURE_MOVEMENT, station, i, c, weapons[w]);
            }
        }
    }
}

// The view of the measuring puppet in a movement try: north, or at the planned hit group of the runner.
void MoveView(int client, float angles[3])
{
    angles[1] = MOVE_YAW;
    if (g_tryVariant[g_measureTry] == MOVE_HIT && MoveActing() && g_measureStep >= MOVE_STEP_PREPARE)
    {
        DamageView(client, angles);
    }
}

// The command of the runner of a hit try: it faces the shooter and, once the first phase began, runs.
void MoveRunnerCmd(int client, int &buttons, float vel[3], float angles[3])
{
    if (!MoveActing() || g_tryVariant[g_measureTry] != MOVE_HIT || client != g_damageVictim)
    {
        return;
    }
    angles[1] = MOVE_YAW + 180.0;
    buttons &= ~INS_SPRINT;
    if (g_movePhase[0] != '\0')
    {
        MoveHold(buttons, vel, INS_FORWARD);
    }
}

// Holds `keys` for one command, with the move input that a client sends for them.
void MoveHold(int &buttons, float vel[3], int keys)
{
    buttons |= keys;
    if (keys & INS_FORWARD)
    {
        vel[0] = MOVE_INPUT;
    }
    if (keys & INS_BACKWARD)
    {
        vel[0] = -MOVE_INPUT;
    }
    if (keys & INS_RIGHT)
    {
        vel[1] = MOVE_INPUT;
    }
    if (keys & INS_LEFT)
    {
        vel[1] = -MOVE_INPUT;
    }
}

void MoveBeginPhase(const char[] name, float now)
{
    strcopy(g_movePhase, sizeof(g_movePhase), name);
    g_movePhaseAt = now;
}

// After the game ran a command of the moving puppet: its move line.
void MoveRunCmdPost(int client)
{
    if (!MoveActing() || g_movePhase[0] == '\0')
    {
        return;
    }
    int t = g_measureTry;
    if (client != (g_tryVariant[t] == MOVE_HIT ? g_damageVictim : g_measureClient))
    {
        return;
    }
    float now = GetGameTime();
    if (g_moveAt < 0.0)
    {
        g_moveAt = now;
    }
    char map[64];
    GetCurrentMap(map, sizeof(map));
    float origin[3];
    float velocity[3];
    GetClientAbsOrigin(client, origin);
    GetEntPropVector(client, Prop_Data, "m_vecAbsVelocity", velocity);
    int weapon = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    LogToGame("mapgen_puppet measure move map=%s uid=%d weapon=%s case=%s try=%d phase=%s t=%.4f x=%.3f y=%.3f z=%.3f vx=%.2f vy=%.2f vz=%.2f stance=%d sights=%d reload=%d clip=%d",
        map, GetClientUserId(client), g_tryWeapon[t], MOVE_CASES[g_tryVariant[t]], g_tryHeight[t], g_movePhase, now - g_moveAt,
        origin[0], origin[1], origin[2], velocity[0], velocity[1], velocity[2],
        GetEntProp(client, Prop_Send, "m_iCurrentStance"), MeasureAimRangeSights(client) ? 1 : 0,
        weapon > 0 && InReload(weapon) ? 1 : 0, weapon > 0 ? MeasureClip(weapon) : -1);
}

// A player_hurt event: a bullet of the measuring puppet hit the runner of a hit try. The hit begins the phase
// of its group, or the phase stray when the group is not the planned one.
void MoveHurt(int victim, int attacker, int hitgroup)
{
    if (!MoveActing() || g_tryVariant[g_measureTry] != MOVE_HIT || g_movePhase[0] == '\0' || victim == 0
        || victim != g_damageVictim || attacker != g_measureClient || g_moveHitNext >= sizeof(MOVE_HIT_GROUPS))
    {
        return;
    }
    g_moveShotAt = -1.0;
    int planned = MEASURE_DAMAGE_GROUP_IDS[MOVE_HIT_GROUPS[g_moveHitNext]];
    // Either leg counts for the leg: the ids of the left and the right leg are 6 and 7.
    bool leg = planned >= 6;
    if (leg ? hitgroup < 6 || hitgroup > 7 : hitgroup != planned)
    {
        MoveBeginPhase("stray", GetGameTime());
        return;
    }
    MoveBeginPhase(leg ? "leg" : "chest", GetGameTime());
    g_moveHitNext++;
}

// Puts back what a hit try changed: the place and the health of the runner, and the friendly fire of the server.
void MoveCleanup()
{
    g_movePhase[0] = '\0';
    if (g_tryVariant[g_measureTry] != MOVE_HIT)
    {
        return;
    }
    if (g_damageVictim != 0 && IsClientInGame(g_damageVictim) && IsPlayerAlive(g_damageVictim))
    {
        if (HasEntProp(g_damageVictim, Prop_Data, "m_iMaxHealth"))
        {
            SetEntProp(g_damageVictim, Prop_Data, "m_iMaxHealth", MEASURE_DAMAGE_SPAWN_HEALTH);
        }
        SetEntityHealth(g_damageVictim, MEASURE_DAMAGE_SPAWN_HEALTH);
        float still[3] = {0.0, 0.0, 0.0};
        TeleportEntity(g_damageVictim, g_moveRunnerHome, NULL_VECTOR, still);
    }
    DamageReset();
    DamageRestore();
}

// Ends a try that played all its phases.
void MoveFinish(int client, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    LogToGame("mapgen_puppet measure move_end map=%s uid=%d weapon=%s case=%s try=%d",
        map, uid, g_tryWeapon[t], MOVE_CASES[g_tryVariant[t]], g_tryHeight[t]);
    MoveCleanup();
    if (GetEntProp(client, Prop_Send, "m_iCurrentStance") == 0)
    {
        MeasureNext(client);
        return;
    }
    g_moveOver = true;
    g_measureSince = now;
    g_stanceTapDown = false;
    g_measureStep = MOVE_STEP_GET_UP;
}

// One command that gets the puppet up; true once it stands. A try fails when no input gets it up, except one
// that already has its result.
bool MoveGetUp(int client, int &buttons, float now)
{
    if (GetEntProp(client, Prop_Send, "m_iCurrentStance") == 0)
    {
        return true;
    }
    char name[8];
    int input = StanceGetUpInput(now - g_measureSince, name, sizeof(name));
    if (input == 0)
    {
        if (g_moveOver)
        {
            return true;
        }
        MeasureFail(client, "stance");
        return false;
    }
    // Taps, and none once the game took one: prone is a toggle.
    g_stanceTapDown = !StanceLeavingProne(client) && !g_stanceTapDown;
    if (g_stanceTapDown)
    {
        buttons |= input;
    }
    return false;
}

// One command of the preparation of a case; true once its first phase may begin.
bool MovePrepare(int client, int &buttons, float now, int weapon)
{
    int t = g_measureTry;
    float elapsed = now - g_movePrepareAt;
    if (g_tryVariant[t] == MOVE_RELOAD)
    {
        // A full magazine takes no reload: one tap leaves it short.
        int clip = MeasureClip(weapon);
        if (clip >= 0 && clip < g_measureMagazine && WeaponReady(weapon) && !InReload(weapon))
        {
            return true;
        }
        if (elapsed >= MOVE_PREPARE_SECONDS)
        {
            MeasureFail(client, "not_short");
            return false;
        }
        bool tap = clip >= g_measureMagazine && !g_measureTriggerDown && WeaponReady(weapon);
        g_measureTriggerDown = tap;
        if (tap)
        {
            buttons |= INS_ATTACK1;
        }
        return false;
    }
    if (g_tryVariant[t] == MOVE_CRAWL_FIRE)
    {
        if (elapsed <= 0.0)
        {
            buttons |= INS_PRONE;
            return false;
        }
        if (g_moveProneAt < 0.0 && GetEntProp(client, Prop_Send, "m_iCurrentStance") == STANCE_PRONE)
        {
            g_moveProneAt = now;
        }
        if (g_moveProneAt < 0.0 && elapsed >= MOVE_PREPARE_SECONDS)
        {
            MeasureFail(client, "stance");
            return false;
        }
        return g_moveProneAt >= 0.0 && now - g_moveProneAt >= MOVE_REST_SECONDS;
    }
    if (g_tryVariant[t] == MOVE_HIT)
    {
        // The runner stands at its start until the sights are up.
        DamagePlaceTarget();
        buttons |= INS_AIM;
        return elapsed >= MOVE_HIT_SIGHTS;
    }
    return true;
}

// Sets up what a case needs before its preparation; false when the try failed.
bool MoveStartPrepare(int client, float now, int weapon)
{
    int t = g_measureTry;
    g_movePrepareAt = now;
    g_moveProneAt = -1.0;
    g_measureTriggerDown = false;
    if (g_tryVariant[t] == MOVE_RELOAD)
    {
        g_measureMagazine = MeasureMaxClip(weapon);
        if (g_measureMagazine <= 0)
        {
            MeasureFail(client, "no_max_clip");
            return false;
        }
        MeasureFillReserve(client, weapon);
        MeasureAddMagazines(client, weapon, false);
    }
    if (g_tryVariant[t] == MOVE_HIT)
    {
        DamageReset();
        g_damageVictim = GrenadeTeammate(client);
        if (g_damageVictim == 0)
        {
            MeasureFail(client, "no_teammate");
            return false;
        }
        GetClientAbsOrigin(g_damageVictim, g_moveRunnerHome);
        g_damageTarget = g_tryStation[t];
        g_damageTarget[1] += MOVE_HIT_DISTANCE;
        g_moveHitNext = 0;
        g_moveShotAt = -1.0;
        g_damageGroup = MOVE_HIT_GROUPS[0];
        g_damageGroupAt = now;
        DamageFriendlyFireOn(client);
        DamageRaiseHealth();
    }
    return true;
}

// One command of the shooter of a hit try once the runner runs.
void MoveHitAct(int client, int &buttons, float now, int weapon, const char[] map, int uid)
{
    if (!IsClientInGame(g_damageVictim) || !IsPlayerAlive(g_damageVictim))
    {
        MeasureFail(client, "target_gone");
        return;
    }
    buttons |= INS_AIM;
    // The aim goes to the next group at once after a hit, so it is there long before the next bullet.
    if (g_moveHitNext < sizeof(MOVE_HIT_GROUPS) && g_damageGroup != MOVE_HIT_GROUPS[g_moveHitNext])
    {
        g_damageGroup = MOVE_HIT_GROUPS[g_moveHitNext];
        g_damageGroupAt = now;
    }
    // The first phase is the run-up; the later ones each follow a hit.
    bool hit = !StrEqual(g_movePhase, MOVE_PHASES[MOVE_HIT][0]);
    if (now - g_movePhaseAt < (hit ? MOVE_HIT_RECOVER : MOVE_SECONDS[MOVE_HIT][0]))
    {
        return;
    }
    if (g_moveHitNext >= sizeof(MOVE_HIT_GROUPS))
    {
        MoveFinish(client, now, map, uid);
        return;
    }
    float shooter[3];
    float runner[3];
    GetClientAbsOrigin(client, shooter);
    GetClientAbsOrigin(g_damageVictim, runner);
    if (GetVectorDistance(shooter, runner) < MOVE_HIT_CLOSEST)
    {
        MeasureFail(client, "no_hit");
        return;
    }
    if (now - g_damageGroupAt < MOVE_HIT_AIM)
    {
        return;
    }
    if ((g_moveShotAt >= 0.0 && now - g_moveShotAt < MOVE_HIT_GAP) || !WeaponReady(weapon) || InReload(weapon))
    {
        return;
    }
    DamageRaiseHealth();
    g_moveShotAt = now;
    buttons |= INS_ATTACK1;
}

// One command of a movement try.
void MoveAct(int client, int &buttons, float vel[3], float now, const char[] map, int uid)
{
    int t = g_measureTry;
    int input = g_tryVariant[t];
    buttons &= ~(INS_AIM | INS_SPRINT | INS_WALK_SLOW);
    if (g_measureStep == MOVE_STEP_BEGIN)
    {
        g_movePhase[0] = '\0';
        g_moveAt = -1.0;
        g_moveOver = false;
        g_stanceTapDown = false;
        g_measureSince = now;
        g_measureStep = MOVE_STEP_GET_UP;
    }
    if (g_measureStep == MOVE_STEP_GET_UP)
    {
        if (!MoveGetUp(client, buttons, now))
        {
            return;
        }
        if (g_moveOver)
        {
            MeasureNext(client);
            return;
        }
    }
    int weapon = EntRefToEntIndex(g_measureWeapon);
    if (weapon == INVALID_ENT_REFERENCE)
    {
        MeasureFail(client, "weapon_gone");
        return;
    }
    if (g_measureStep == MOVE_STEP_GET_UP)
    {
        if (!MoveStartPrepare(client, now, weapon))
        {
            return;
        }
        g_measureStep = MOVE_STEP_PREPARE;
    }
    bool pressed = false;
    if (g_measureStep == MOVE_STEP_PREPARE)
    {
        if (!MovePrepare(client, buttons, now, weapon))
        {
            return;
        }
        g_measureStep = MOVE_STEP_ACT;
        g_movePhaseIndex = 0;
        MoveBeginPhase(MOVE_PHASES[input][0], now);
        pressed = true;
    }
    if (input == MOVE_HIT)
    {
        MoveHitAct(client, buttons, now, weapon, map, uid);
        return;
    }
    if (now - g_movePhaseAt >= MOVE_SECONDS[input][g_movePhaseIndex])
    {
        if (g_movePhaseIndex == 1 || MOVE_PHASES[input][1][0] == '\0')
        {
            MoveFinish(client, now, map, uid);
            return;
        }
        g_movePhaseIndex = 1;
        MoveBeginPhase(MOVE_PHASES[input][1], now);
        pressed = true;
    }
    MoveHold(buttons, vel, MOVE_KEYS[input][g_movePhaseIndex]);
    // A key pressed once, in the first command of its phase.
    if (pressed && input == MOVE_RELOAD)
    {
        buttons |= INS_RELOAD;
    }
    if (pressed && input == MOVE_PRONE && g_movePhaseIndex == 1)
    {
        buttons |= INS_PRONE;
    }
}
