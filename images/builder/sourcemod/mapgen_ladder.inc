// The ladder and crouch tries of the measurement mode (mapgen_measure.inc). The line format is the
// contract with mapgen.build.measure (docs/dev/puppet-protocol.md, "Measurement lines").
//
// The ladder of fixture_measure (tests/fixtures/src) has a station measure_ladder_foot on the floor in
// front of it and a station measure_ladder_top on the platform behind its top. The player is on the
// ladder while its move type is MOVETYPE_LADDER.
//
// - ladder: an up try walks from the foot toward the top station with the view MEASURE_LADDER_PITCH
//   degrees up and climbs until it stands on the platform; a down try walks from the top toward the foot
//   with the view as far down and climbs down. A down try that stops moving on the ladder (its feet are
//   on the floor) steps back off it. The mount is the time from the start of the walk until the player
//   is on the ladder, the climb from then until it leaves the ladder (a down try: until its last move
//   down) and the dismount from leaving the ladder until it stands on the floor. The last try of each
//   direction also tests fire and aim halfway up: it stops, holds the aim input for
//   MEASURE_LADDER_AIM_SECONDS, then taps fire once and counts the rounds the clip lost. It is in iron
//   sights when bit 0x1 of m_iPlayerFlags is set: CINSWeapon::InIronsights reads that bit of
//   CINSPlayer::GetPlayerFlags. The pause is taken out of the climb time.
// - ladder_exit: from the foot, the puppet climbs MEASURE_LADDER_EXIT_RISE units, stops, and presses
//   jump for one command or holds crouch. It watches MEASURE_LADDER_EXIT_WATCH seconds whether the player
//   leaves the ladder and the fastest fall after the input.
// - crouch: the puppet holds crouch at measure_ladder_foot and reads its eye height once it has stood
//   crouched for MEASURE_CROUCH_STILL seconds.
// - crouch_gap: each lane of the low gaps has a station measure_gap_<height> west of the block, facing
//   it, and measure_gap_<height>_far east of it. For each stance (STANCE_NAMES), from the highest gap
//   down, the puppet settles in the stance and moves forward. It passed when it reaches
//   MEASURE_GAP_ARRIVE units short of the far point, and the gap blocked it when it made no headway for
//   MEASURE_GAP_STALL seconds. The first blocked gap ends the stance's tries: every lower gap blocks too.
//
// tug2's only ladder code is smlib's Client_IsOnLadder, which compares the move type with
// MOVETYPE_LADDER as these tries do; it has no crouch or hull code.

#define MEASURE_LADDER_UP 0
#define MEASURE_LADDER_DOWN 1
#define MEASURE_LADDER_TRIES 3
#define MEASURE_LADDER_EXIT_JUMP 0
#define MEASURE_LADDER_EXIT_CROUCH 1
#define MEASURE_LADDER_EXIT_TRIES 2
#define MEASURE_CROUCH_TRIES 3
// The view pitch while climbing: up for an up try, down for a down try.
#define MEASURE_LADDER_PITCH 45.0
// A try that is not on the ladder this long after the start of its walk does not reach it.
#define MEASURE_LADDER_MOUNT_WAIT 5.0
// A climb that has not moved this long has come to the end of the ladder.
#define MEASURE_LADDER_STALL 0.5
// The longest a ladder try watches after the mount.
#define MEASURE_LADDER_WATCH 20.0
// How far up a test try stops for its fire and aim, and an exit try for its input.
#define MEASURE_LADDER_TEST_RISE 64.0
#define MEASURE_LADDER_EXIT_RISE 64.0
#define MEASURE_LADDER_AIM_SECONDS 1.0
// The time from the tap of fire until the clip shows the shot.
#define MEASURE_LADDER_FIRE_SECONDS 0.5
#define MEASURE_LADDER_EXIT_WATCH 2.0
// The reader's highest speed.
#define MEASURE_LADDER_MAX_SPEED 999.0
// The iron-sights bit of m_iPlayerFlags (CINSPlayer::GetPlayerFlags, read by CINSWeapon::InIronsights).
#define MEASURE_IRONSIGHTS_FLAG 0x1
#define MEASURE_CROUCH_STILL 1.0
#define MEASURE_CROUCH_WAIT 5.0
// The highest gap height the tries look for a station of.
#define MEASURE_GAP_MAX 128
#define MEASURE_GAP_ARRIVE 16.0
#define MEASURE_GAP_STALL 1.5
#define MEASURE_GAP_WATCH 15.0
// Headway smaller than this, in units, is no headway.
#define MEASURE_GAP_HEADWAY 1.0

char MEASURE_LADDER_DIRECTIONS[][] = {"up", "down"};
char MEASURE_LADDER_EXITS[][] = {"jump", "crouch"};

// The other station of each ladder try (the top for an up try) and the far point of each gap try.
float g_tryFar[MEASURE_MAX_TRIES][3];
// Whether a ladder try tests fire and aim.
bool g_tryLadderTest[MEASURE_MAX_TRIES];
// The stances whose gap tries met a gap that blocked them.
bool g_gapBlocked[3];

// The running ladder try: the game times of the mount, of the leaving and of the last move along the
// ladder (-1 before each), the height at the mount, the lowest and highest height and eye height on the
// ladder, and the pause of a test.
float g_ladderMountAt = -1.0;
float g_ladderLeftAt = -1.0;
float g_ladderMovedAt = -1.0;
float g_ladderMountZ = 0.0;
float g_ladderLeftZ = 0.0;
float g_ladderLowZ = 0.0;
float g_ladderHighZ = 0.0;
float g_ladderEyeLow = 0.0;
float g_ladderEyeHigh = 0.0;
float g_ladderPauseAt = -1.0;
float g_ladderPaused = 0.0;
int g_ladderShots = -1;
int g_ladderAim = -1;
int g_ladderClip = -1;
float g_ladderFireAt = -1.0;
bool g_ladderBack = false;
// The running exit try: the time of the input (-1 before it), whether the player left the ladder and the
// fastest fall after the input.
float g_exitInputAt = -1.0;
bool g_exitLeft = false;
float g_exitSpeed = 0.0;
// The running gap try: the farthest x and when the try last made headway.
float g_gapBestX = 0.0;
float g_gapHeadwayAt = 0.0;

// Whether `kind` is a ladder, crouch, lean (mapgen_lean.inc) or hit-group (mapgen_hitgroup.inc) try.
bool LadderKind(int kind)
{
    return kind == MEASURE_LADDER || kind == MEASURE_LADDER_EXIT || kind == MEASURE_CROUCH || kind == MEASURE_CROUCH_GAP
        || kind == MEASURE_LEAN || kind == MEASURE_HITGROUP;
}

// The stance a crouch, gap, lean or hit-group try settles in, -1 for a try of another kind.
int LadderStance(int t)
{
    if (g_tryKind[t] == MEASURE_CROUCH)
    {
        return 1;
    }
    if (g_tryKind[t] == MEASURE_CROUCH_GAP)
    {
        return g_tryVariant[t];
    }
    if (g_tryKind[t] == MEASURE_LEAN || g_tryKind[t] == MEASURE_HITGROUP)
    {
        return g_tryHeight[t];
    }
    return -1;
}

void LadderAddOne(int kind, const float station[3], const float far[3], int height, int input, bool test)
{
    int before = g_measureTries;
    MeasureAdd(kind, station, height, input, "");
    if (g_measureTries > before)
    {
        g_tryFar[before] = far;
        g_tryLadderTest[before] = test;
    }
}

// The ladder tries, the exit tries and the crouch tries at the ladder's stations, then the gap tries of
// every lane with both stations, from the highest gap down, for each stance.
void LadderAddTries()
{
    float foot[3];
    float top[3];
    if (MeasureStation("measure_ladder_foot", foot) && MeasureStation("measure_ladder_top", top))
    {
        for (int i = 0; i < MEASURE_LADDER_TRIES; i++)
        {
            LadderAddOne(MEASURE_LADDER, foot, top, 0, MEASURE_LADDER_UP, i == MEASURE_LADDER_TRIES - 1);
        }
        for (int i = 0; i < MEASURE_LADDER_TRIES; i++)
        {
            LadderAddOne(MEASURE_LADDER, top, foot, 0, MEASURE_LADDER_DOWN, i == MEASURE_LADDER_TRIES - 1);
        }
        for (int input = MEASURE_LADDER_EXIT_JUMP; input <= MEASURE_LADDER_EXIT_CROUCH; input++)
        {
            for (int i = 0; i < MEASURE_LADDER_EXIT_TRIES; i++)
            {
                LadderAddOne(MEASURE_LADDER_EXIT, foot, top, 0, input, false);
            }
        }
        for (int i = 0; i < MEASURE_CROUCH_TRIES; i++)
        {
            LadderAddOne(MEASURE_CROUCH, foot, top, 0, 1, false);
        }
    }
    char name[64];
    float station[3];
    float far[3];
    for (int stance = 0; stance < sizeof(STANCE_NAMES); stance++)
    {
        g_gapBlocked[stance] = false;
        for (int height = MEASURE_GAP_MAX; height > 0; height--)
        {
            Format(name, sizeof(name), "measure_gap_%d", height);
            if (!MeasureStation(name, station))
            {
                continue;
            }
            Format(name, sizeof(name), "measure_gap_%d_far", height);
            if (MeasureStation(name, far))
            {
                LadderAddOne(MEASURE_CROUCH_GAP, station, far, height, stance, false);
            }
        }
    }
}

// Whether try `t` is a gap try of a stance that a higher gap already blocked, so it need not run.
bool LadderGapSkipped(int t)
{
    return g_tryKind[t] == MEASURE_CROUCH_GAP && g_gapBlocked[g_tryVariant[t]];
}

// The stance buttons of a crouch or gap try.
int LadderStanceButtons(int client, int t)
{
    int stance = LadderStance(t);
    return stance < 0 ? 0 : MeasureWallStance(client, stance);
}

// The view of a ladder try: toward its other station, pitched up or down for the climb.
void LadderView(float angles[3])
{
    int t = g_measureTry;
    if (g_tryKind[t] != MEASURE_LADDER && g_tryKind[t] != MEASURE_LADDER_EXIT)
    {
        return;
    }
    float toward[3];
    float view[3];
    SubtractVectors(g_tryFar[t], g_tryStation[t], toward);
    toward[2] = 0.0;
    GetVectorAngles(toward, view);
    angles[1] = view[1];
    bool down = g_tryKind[t] == MEASURE_LADDER && g_tryVariant[t] == MEASURE_LADDER_DOWN;
    angles[0] = down ? MEASURE_LADDER_PITCH : -MEASURE_LADDER_PITCH;
}

// Clears the running try's state; a try starts off any ladder.
void LadderPrepare(int client)
{
    if (GetEntityMoveType(client) == MOVETYPE_LADDER)
    {
        SetEntityMoveType(client, MOVETYPE_WALK);
    }
    g_ladderMountAt = -1.0;
    g_ladderLeftAt = -1.0;
    g_ladderMovedAt = -1.0;
    g_ladderPauseAt = -1.0;
    g_ladderPaused = 0.0;
    g_ladderShots = -1;
    g_ladderAim = -1;
    g_ladderClip = -1;
    g_ladderFireAt = -1.0;
    g_ladderBack = false;
    g_exitInputAt = -1.0;
    g_exitLeft = false;
    g_exitSpeed = 0.0;
}

// One command of a ladder, exit, crouch or gap try that acts.
void LadderAct(int client, int &buttons, float vel[3], float now, const float origin[3], const char[] map, int uid)
{
    int kind = g_tryKind[g_measureTry];
    if (kind == MEASURE_CROUCH)
    {
        CrouchAct(client, buttons, now, map, uid);
    }
    else if (kind == MEASURE_CROUCH_GAP)
    {
        GapAct(client, buttons, vel, now, origin, map, uid);
    }
    else if (kind == MEASURE_LEAN)
    {
        LeanAct(client, buttons, now, map, uid);
    }
    else if (kind == MEASURE_HITGROUP)
    {
        HitGroupAct(client, buttons, now, map, uid);
    }
    else
    {
        ClimbAct(client, buttons, vel, now, origin, map, uid);
    }
}

// The clip of the active weapon, -1 without one.
int LadderClip(int client)
{
    int weapon = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    return weapon <= 0 ? -1 : MeasureClip(weapon);
}

// The climb of a ladder or exit try: the walk to the ladder, the climb, the test or the input, and the
// step off the ladder.
void ClimbAct(int client, int &buttons, float vel[3], float now, const float origin[3], const char[] map, int uid)
{
    int t = g_measureTry;
    bool exitTry = g_tryKind[t] == MEASURE_LADDER_EXIT;
    bool down = !exitTry && g_tryVariant[t] == MEASURE_LADDER_DOWN;
    bool onLadder = GetEntityMoveType(client) == MOVETYPE_LADDER;
    bool onGround = (GetEntityFlags(client) & FL_ONGROUND) != 0;
    if (g_ladderMountAt < 0.0)
    {
        if (!onLadder)
        {
            if (now - g_measureSince >= MEASURE_LADDER_MOUNT_WAIT)
            {
                MeasureFail(client, "ladder_unmounted");
                return;
            }
            vel[0] = MOVE_INPUT;
            buttons |= INS_FORWARD;
            return;
        }
        g_ladderMountAt = now;
        g_ladderMovedAt = now;
        g_ladderMountZ = origin[2];
        g_ladderLowZ = origin[2];
        g_ladderHighZ = origin[2];
        g_ladderEyeLow = MeasureEyeHeight(client);
        g_ladderEyeHigh = g_ladderEyeLow;
    }
    if (now - g_ladderMountAt >= MEASURE_LADDER_WATCH)
    {
        MeasureFail(client, "ladder_timeout");
        return;
    }
    if (exitTry)
    {
        ExitAct(client, buttons, vel, now, origin, onLadder, onGround, map, uid);
        return;
    }
    if (onLadder && g_ladderLeftAt < 0.0)
    {
        float eye = MeasureEyeHeight(client);
        g_ladderEyeLow = eye < g_ladderEyeLow ? eye : g_ladderEyeLow;
        g_ladderEyeHigh = eye > g_ladderEyeHigh ? eye : g_ladderEyeHigh;
        if (origin[2] < g_ladderLowZ - 0.5 || origin[2] > g_ladderHighZ + 0.5)
        {
            g_ladderMovedAt = now;
        }
        g_ladderLowZ = origin[2] < g_ladderLowZ ? origin[2] : g_ladderLowZ;
        g_ladderHighZ = origin[2] > g_ladderHighZ ? origin[2] : g_ladderHighZ;
        float risen = down ? g_ladderMountZ - origin[2] : origin[2] - g_ladderMountZ;
        if (g_tryLadderTest[t] && g_ladderShots < 0 && risen >= MEASURE_LADDER_TEST_RISE)
        {
            // The test pause: stop, aim, then tap fire once and count the rounds.
            if (g_ladderPauseAt < 0.0)
            {
                g_ladderPauseAt = now;
                g_ladderAim = 0;
            }
            if (now - g_ladderPauseAt < MEASURE_LADDER_AIM_SECONDS)
            {
                buttons |= INS_AIM;
                if ((GetEntProp(client, Prop_Send, "m_iPlayerFlags") & MEASURE_IRONSIGHTS_FLAG) != 0)
                {
                    g_ladderAim = 1;
                }
                return;
            }
            if (g_ladderFireAt < 0.0)
            {
                g_ladderClip = LadderClip(client);
                g_ladderFireAt = now;
                buttons |= INS_ATTACK1;
                return;
            }
            if (now - g_ladderFireAt < MEASURE_LADDER_FIRE_SECONDS)
            {
                return;
            }
            int clip = LadderClip(client);
            g_ladderShots = g_ladderClip < 0 || clip < 0 ? 0 : g_ladderClip - clip;
            g_ladderPaused = now - g_ladderPauseAt;
            g_ladderMovedAt = now;
            return;
        }
        if (down && now - g_ladderMovedAt >= MEASURE_LADDER_STALL)
        {
            // The feet are on the floor: step back off the ladder.
            g_ladderBack = true;
        }
        else if (!down && now - g_ladderMovedAt >= MEASURE_LADDER_STALL * 3.0)
        {
            MeasureFail(client, "ladder_stuck");
            return;
        }
        if (g_ladderBack)
        {
            vel[0] = -MOVE_INPUT;
            buttons |= INS_BACKWARD;
        }
        else
        {
            vel[0] = MOVE_INPUT;
            buttons |= INS_FORWARD;
        }
        return;
    }
    if (g_ladderLeftAt < 0.0)
    {
        g_ladderLeftAt = now;
        g_ladderLeftZ = origin[2];
        if (!down)
        {
            g_ladderMovedAt = now;
        }
    }
    if (!onGround)
    {
        // Up: forward carries the player onto the platform.
        if (!down)
        {
            vel[0] = MOVE_INPUT;
            buttons |= INS_FORWARD;
        }
        return;
    }
    float height = down ? g_ladderMountZ - g_ladderLowZ : g_ladderLeftZ - g_ladderMountZ;
    float seconds = g_ladderMovedAt - g_ladderMountAt - g_ladderPaused;
    if (height <= 0.0 || seconds <= 0.0)
    {
        MeasureFail(client, "ladder_no_climb");
        return;
    }
    LogToGame("mapgen_puppet measure ladder map=%s uid=%d direction=%s height=%.1f seconds=%.3f mount=%.3f dismount=%.3f eye_low=%.2f eye_high=%.2f shots=%d aim=%d",
        map, uid, MEASURE_LADDER_DIRECTIONS[g_tryVariant[t]], height, seconds, g_ladderMountAt - g_measureSince,
        now - g_ladderLeftAt, g_ladderEyeLow, g_ladderEyeHigh, g_ladderShots, g_ladderAim);
    MeasureNext(client);
}

// An exit try once on the ladder: the climb to the input's height, the input and the watch after it.
void ExitAct(int client, int &buttons, float vel[3], float now, const float origin[3], bool onLadder, bool onGround,
    const char[] map, int uid)
{
    int t = g_measureTry;
    if (g_exitInputAt < 0.0)
    {
        if (!onLadder)
        {
            MeasureFail(client, "ladder_left");
            return;
        }
        if (origin[2] - g_ladderMountZ < MEASURE_LADDER_EXIT_RISE)
        {
            vel[0] = MOVE_INPUT;
            buttons |= INS_FORWARD;
            return;
        }
        // Stopped on the ladder: the input comes in the next command, so jump is a rising edge.
        g_exitInputAt = now;
        return;
    }
    if (g_tryVariant[t] == MEASURE_LADDER_EXIT_CROUCH || g_measureStep == 0)
    {
        buttons |= g_tryVariant[t] == MEASURE_LADDER_EXIT_CROUCH ? INS_DUCK : INS_JUMP;
        g_measureStep = 1;
    }
    g_exitLeft = g_exitLeft || !onLadder;
    float velocity[3];
    GetEntPropVector(client, Prop_Data, "m_vecAbsVelocity", velocity);
    float fall = -velocity[2];
    if (fall > g_exitSpeed)
    {
        g_exitSpeed = fall > MEASURE_LADDER_MAX_SPEED ? MEASURE_LADDER_MAX_SPEED : fall;
    }
    if (now - g_exitInputAt < MEASURE_LADDER_EXIT_WATCH && !(g_exitLeft && onGround))
    {
        return;
    }
    LogToGame("mapgen_puppet measure ladder_exit map=%s uid=%d input=%s left=%d speed=%.1f",
        map, uid, MEASURE_LADDER_EXITS[g_tryVariant[t]], g_exitLeft ? 1 : 0, g_exitSpeed);
    MeasureNext(client);
}

// A crouch try: holds crouch (the stance buttons) and reads the eye height once still.
void CrouchAct(int client, int &buttons, float now, const char[] map, int uid)
{
    buttons |= LadderStanceButtons(client, g_measureTry);
    if (now - g_measureSince < MEASURE_CROUCH_STILL)
    {
        return;
    }
    if (GetEntProp(client, Prop_Send, "m_iCurrentStance") != 1)
    {
        MeasureFail(client, "stance");
        return;
    }
    LogToGame("mapgen_puppet measure crouch map=%s uid=%d eye=%.2f", map, uid, MeasureEyeHeight(client));
    MeasureNext(client);
}

// A gap try: moves forward in its stance until it reaches the far point or makes no headway.
void GapAct(int client, int &buttons, float vel[3], float now, const float origin[3], const char[] map, int uid)
{
    int t = g_measureTry;
    int stance = g_tryVariant[t];
    buttons |= LadderStanceButtons(client, t);
    if (GetEntProp(client, Prop_Send, "m_iCurrentStance") != stance)
    {
        MeasureFail(client, "stance");
        return;
    }
    if (g_measureStep == 0)
    {
        // The settle is over: headway counts from here.
        g_gapBestX = origin[0];
        g_gapHeadwayAt = now;
        g_measureStep = 1;
    }
    if (origin[0] > g_gapBestX + MEASURE_GAP_HEADWAY)
    {
        g_gapBestX = origin[0];
        g_gapHeadwayAt = now;
    }
    bool passed = origin[0] >= g_tryFar[t][0] - MEASURE_GAP_ARRIVE;
    bool blocked = now - g_gapHeadwayAt >= MEASURE_GAP_STALL || now - g_measureSince >= MEASURE_GAP_WATCH;
    if (passed || blocked)
    {
        LogToGame("mapgen_puppet measure crouch_gap map=%s uid=%d stance=%d gap=%d passed=%d",
            map, uid, stance, g_tryHeight[t], passed ? 1 : 0);
        if (!passed)
        {
            g_gapBlocked[stance] = true;
        }
        MeasureNext(client);
        return;
    }
    vel[0] = MOVE_INPUT;
    buttons |= INS_FORWARD;
}

// The stance tries of the measurement mode: how long a stance change takes. They live in this file
// because the build service takes a plugin upload of a fixed number of files. The line format is the
// contract with mapgen.build.measure_stance (docs/dev/puppet-protocol.md, "Measurement lines").
//
// For each weapon of mapgen_puppet_measure_weapons, MEASURE_STANCE_TRIES tries at measure_jump, each with
// the weapon given and drawn as the reload tries get theirs. A try settles standing with crouch released,
// then presses crouch and holds it until the eye height (the eye's z above the origin, the player's view
// offset) has not changed for MEASURE_STANCE_QUIET seconds after its first change, then lets go of crouch and waits the same way.
// Each command of a change logs a stance_eye line (the ticks since the press and the eye height). Each change
// logs a stance_ticks line: the game ticks from the press (or the release) until the last
// command that saw the eye height change, and the eye height at the press and at the end. A change that
// does not settle within MEASURE_STANCE_HOLD seconds is logged with settled=0. A try whose puppet is not
// standing when it starts fails with "stance". The prone tries (MEASURE_STANCE_TRIES each, from standing
// and from crouched) log stand to prone or crouch to prone, then prone to stand.
//
// The line is its own kind, not a "measure" line, so a reader that does not know it skips it.

#define MEASURE_STANCE_TRIES 5
// The variants of a stance try: 0 is the crouch try, the others go to prone and get up.
#define MEASURE_STANCE_PRONE_FROM_STAND 1
#define MEASURE_STANCE_PRONE_FROM_CROUCH 2
// Seconds standing still with crouch released before the press.
#define MEASURE_STANCE_STILL 0.5
// Seconds with no change of the eye height that end a change.
#define MEASURE_STANCE_QUIET 0.5
// The most seconds a change may take.
#define MEASURE_STANCE_HOLD 3.0
// Getting up from prone taps one input (one command down, one up) until the game takes it. The game acts
// only on a press edge, and it refuses to stand a player up until 1.35 s after the player went prone from
// standing, 0.85 s from crouched (CINSPlayer::CanChangeStance and UTIL_ProneThreshold, server_srv.so
// 0x2843e0 and 0x2a6d50, sha256 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483), so a
// single held press that comes sooner does nothing. Prone is tapped for this many seconds, which is past
// that wait; then crouch and then jump are tapped, so one run shows which input the game takes.
#define MEASURE_STANCE_GET_UP_PRONE 2.0
#define MEASURE_STANCE_GET_UP_OTHER 1.0

// The eye height at the press or release, the last eye height seen, the game tick of the press or release,
// the tick of the last command that saw the eye height change and the game time of that change.
float g_stanceStartZ = 0.0;
float g_stanceLastZ = 0.0;
int g_stancePressTick = 0;
int g_stanceChangeTick = 0;
float g_stanceChangeAt = 0.0;
// Whether the eye height changed since the press or release: the quiet timer starts at the first change,
// because the game can take longer than the quiet time to start moving the eye.
bool g_stanceMoved = false;
// The change the stance_eye lines belong to, and the input that started it.
char g_stanceFrom[16];
char g_stanceTo[16];
char g_stanceInput[8];
// The get-up from prone: when it began, whether the last command pressed its input, and whether the game
// took a press.
float g_stanceGetUpAt = 0.0;
bool g_stanceTapDown = false;
bool g_stanceTaken = false;

bool StanceKind(int kind)
{
    return kind == MEASURE_STANCE;
}

// The stance tries of one weapon, at measure_jump.
void StanceAddTries(const char[] weapon)
{
    float station[3];
    if (!MeasureStation("measure_jump", station))
    {
        return;
    }
    for (int i = 0; i < MEASURE_STANCE_TRIES; i++)
    {
        MeasureAdd(MEASURE_STANCE, station, 0, 0, weapon);
    }
    for (int i = 0; i < MEASURE_STANCE_TRIES; i++)
    {
        MeasureAdd(MEASURE_STANCE, station, 0, MEASURE_STANCE_PRONE_FROM_STAND, weapon);
    }
    for (int i = 0; i < MEASURE_STANCE_TRIES; i++)
    {
        MeasureAdd(MEASURE_STANCE, station, 0, MEASURE_STANCE_PRONE_FROM_CROUCH, weapon);
    }
}

// The eye height above the origin: the player's view offset.
float StanceEyeHeight(int client)
{
    float eye[3];
    float origin[3];
    GetClientEyePosition(client, eye);
    GetClientAbsOrigin(client, origin);
    return eye[2] - origin[2];
}

// Logs the eye height of one command of the running change, with the ticks since its press.
void StanceLogEye(const char[] map, int uid, float z)
{
    LogToGame("mapgen_puppet stance_eye map=%s uid=%d weapon=%s from=%s to=%s tick=%d z=%.2f input=%s",
        map, uid, g_tryWeapon[g_measureTry], g_stanceFrom, g_stanceTo, GetGameTickCount() - g_stancePressTick, z,
        g_stanceInput);
}

void StanceStart(int client, float now, const char[] from, const char[] to, const char[] input)
{
    strcopy(g_stanceInput, sizeof(g_stanceInput), input);
    strcopy(g_stanceFrom, sizeof(g_stanceFrom), from);
    strcopy(g_stanceTo, sizeof(g_stanceTo), to);
    g_stanceStartZ = StanceEyeHeight(client);
    g_stanceLastZ = g_stanceStartZ;
    g_stancePressTick = GetGameTickCount();
    g_stanceChangeTick = g_stancePressTick;
    g_stanceChangeAt = now;
    g_stanceMoved = false;
    g_measureSince = now;
}

// Follows the eye height of the running change; true once it settled or ran out of time.
bool StanceWatch(int client, float now, const char[] map, int uid)
{
    float z = StanceEyeHeight(client);
    StanceLogEye(map, uid, z);
    // A command sees the state the commands before it left, so the change seen here happened by this tick.
    if (z != g_stanceLastZ)
    {
        g_stanceLastZ = z;
        g_stanceChangeTick = GetGameTickCount();
        g_stanceChangeAt = now;
        g_stanceMoved = true;
    }
    return (g_stanceMoved && now - g_stanceChangeAt >= MEASURE_STANCE_QUIET) || now - g_measureSince >= MEASURE_STANCE_HOLD;
}

void StanceLog(const char[] map, int uid, const char[] from, const char[] to, float now)
{
    LogToGame("mapgen_puppet stance_ticks map=%s uid=%d weapon=%s from=%s to=%s ticks=%d z_start=%.2f z_end=%.2f settled=%d",
        map, uid, g_tryWeapon[g_measureTry], from, to, g_stanceChangeTick - g_stancePressTick, g_stanceStartZ,
        g_stanceLastZ, g_stanceMoved && now - g_stanceChangeAt >= MEASURE_STANCE_QUIET ? 1 : 0);
}

// The input a get-up from prone taps `elapsed` seconds after it began, and its name; 0 when every input
// had its turn.
int StanceGetUpInput(float elapsed, char[] name, int size)
{
    if (elapsed < MEASURE_STANCE_GET_UP_PRONE)
    {
        strcopy(name, size, "prone");
        return INS_PRONE;
    }
    if (elapsed < MEASURE_STANCE_GET_UP_PRONE + MEASURE_STANCE_GET_UP_OTHER)
    {
        strcopy(name, size, "duck");
        return INS_DUCK;
    }
    if (elapsed < MEASURE_STANCE_GET_UP_PRONE + MEASURE_STANCE_GET_UP_OTHER * 2.0)
    {
        strcopy(name, size, "jump");
        return INS_JUMP;
    }
    return 0;
}

// Whether the game took a press to get up: the player left prone, or the game is taking them up.
bool StanceLeavingProne(int client)
{
    int desired = MeasureDesiredStance(client);
    return GetEntProp(client, Prop_Send, "m_iCurrentStance") != STANCE_PRONE || desired == 0 || desired == 1;
}

// A stance try: stands still, presses crouch until the eye settles, lets go until it settles again.
// A prone try (variant MEASURE_STANCE_PRONE_FROM_STAND or _FROM_CROUCH) goes to prone and then gets up:
// prone is a toggle: going down is one press of prone for one command, getting up taps (StanceGetUpInput)
// until the game takes a tap, then nothing until the eye height settles. The change is timed from that tap.
// Only a get-up by prone logs a stance_ticks row: after crouch or jump it fails with "stance", and its
// stance_eye lines show what the input did. A try from crouch first holds crouch until that settles (not logged: the crouch try logs
// it), then presses prone with crouch still held for that one command.
void StanceAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int proneVariant = g_tryVariant[g_measureTry];
    if (g_measureStep == 0)
    {
        g_measureSince = now;
        g_measureShots = 0;
        g_stanceTapDown = false;
        // A puppet a try before left prone gets up first (step 6), so one failed try does not spoil the next.
        g_measureStep = GetEntProp(client, Prop_Send, "m_iCurrentStance") != 0 ? 6 : 1;
    }
    if (g_measureStep == 6)
    {
        if (GetEntProp(client, Prop_Send, "m_iCurrentStance") == 0)
        {
            g_measureSince = now;
            g_measureStep = 1;
            return;
        }
        char name[8];
        int input = StanceGetUpInput(now - g_measureSince, name, sizeof(name));
        if (input == 0)
        {
            MeasureFail(client, "stance");
            return;
        }
        // No tap once the game took one: the current stance still reads prone during the rise, and prone is
        // a toggle. A puppet the game has already crouched stands up by itself with the input released.
        if (!StanceLeavingProne(client) && !g_stanceTapDown)
        {
            buttons |= input;
            g_stanceTapDown = true;
        }
        else
        {
            g_stanceTapDown = false;
        }
        return;
    }
    if (g_measureStep == 1)
    {
        if (now - g_measureSince < MEASURE_STANCE_STILL)
        {
            return;
        }
        bool toProne = proneVariant == MEASURE_STANCE_PRONE_FROM_STAND;
        StanceStart(client, now, "stand", toProne ? "prone" : "crouch", toProne ? "prone" : "duck");
        if (proneVariant == MEASURE_STANCE_PRONE_FROM_STAND)
        {
            g_measureStep = 4;
            buttons |= INS_PRONE;
            return;
        }
        g_measureStep = 2;
        buttons |= INS_DUCK;
        return;
    }
    if (g_measureStep == 2)
    {
        // The command that ends the crouch is the first with crouch released.
        if (!StanceWatch(client, now, map, uid))
        {
            buttons |= INS_DUCK;
            return;
        }
        if (proneVariant == MEASURE_STANCE_PRONE_FROM_CROUCH)
        {
            StanceStart(client, now, "crouch", "prone", "prone");
            g_measureStep = 4;
            buttons |= INS_DUCK | INS_PRONE;
            return;
        }
        StanceLog(map, uid, "stand", "crouch", now);
        StanceStart(client, now, "crouch", "stand", "release");
        g_measureStep = 3;
        return;
    }
    if (g_measureStep == 3)
    {
        if (!StanceWatch(client, now, map, uid))
        {
            return;
        }
        StanceLog(map, uid, "crouch", "stand", now);
        MeasureNext(client);
        return;
    }
    if (g_measureStep == 4)
    {
        if (!StanceWatch(client, now, map, uid))
        {
            return;
        }
        // A prone change that did not end prone is no result: the press did not take.
        if (GetEntProp(client, Prop_Send, "m_iCurrentStance") != STANCE_PRONE)
        {
            MeasureFail(client, "stance");
            return;
        }
        StanceLog(map, uid, proneVariant == MEASURE_STANCE_PRONE_FROM_STAND ? "stand" : "crouch", "prone", now);
        g_measureStep = 5;
        g_stanceGetUpAt = now;
        g_stanceTapDown = false;
        g_stanceTaken = false;
        return;
    }
    if (!g_stanceTaken)
    {
        // The command after a tap shows whether the game took it.
        g_stanceTaken = StanceLeavingProne(client);
        if (!g_stanceTaken)
        {
            if (g_stanceTapDown)
            {
                g_stanceTapDown = false;
                StanceWatch(client, now, map, uid);
                return;
            }
            char name[8];
            int input = StanceGetUpInput(now - g_stanceGetUpAt, name, sizeof(name));
            if (input == 0)
            {
                MeasureFail(client, "stance");
                return;
            }
            StanceStart(client, now, "prone", "stand", name);
            buttons |= input;
            g_stanceTapDown = true;
            return;
        }
    }
    if (!StanceWatch(client, now, map, uid))
    {
        return;
    }
    if (GetEntProp(client, Prop_Send, "m_iCurrentStance") != 0 || !StrEqual(g_stanceInput, "prone"))
    {
        MeasureFail(client, "stance");
        return;
    }
    StanceLog(map, uid, "prone", "stand", now);
    MeasureNext(client);
}
