// The door tries of the measurement mode (mapgen_measure.inc). The line format is the contract with
// mapgen.build.measure (docs/dev/puppet-protocol.md, "Measurement lines").
//
// The doors are the func_door and func_door_rotating entities of the map that have a station
// measure_door_<name> in front of the door, facing it along +x, and a point measure_door_<name>_far as
// far behind it (fixture_measure, tests/fixtures/src). The doorway is halfway between the two. Each
// door is tried with each input, MEASURE_DOOR_TRIES times, in map order. A try sends the door the
// "Close" input and settles only once the door stands closed, so every try starts at a closed door.
// The door's state is the m_toggle_state of the Source SDK's CBaseToggle, which both door classes
// are: 0 (TS_AT_TOP) is fully open and 1 (TS_AT_BOTTOM) is closed. The plugin reads it on every
// command of the try.
//
// - near: the puppet settles MEASURE_DOOR_BACK units behind its station, out of reach of any trigger
//   in front of the door, then the input moves it to the station, where it stands still. Once the
//   door is fully open it walks forward through the doorway.
// - bump: the puppet walks forward from the station into the door and keeps walking.
// - use: the puppet walks forward until it is MEASURE_DOOR_REACH units short of the doorway, stops and
//   presses use (INS_USE, the bit of tug2's insurgencydy.inc) for one command, looking at the door.
//   The input starts at that press. Once the door is fully open it walks forward through the doorway.
//
// After the door opened the puppet walks on to the far point and stands there. It has passed the
// door when its origin is MEASURE_DOOR_PAST units beyond the doorway. The try ends when the door
// closed again after it stood fully open, when it did not open MEASURE_DOOR_OPEN_WAIT seconds after
// the input, or MEASURE_DOOR_WATCH seconds after the input.
//
// The shot tries (door_shot) test whether bullets pass a closed door. A door with a station also has a
// func_breakable measure_door_<name>_target behind its far point, too strong to break. Each such door is
// shot at MEASURE_DOOR_SHOT_TRIES times with the run's first weapon. The puppet stands
// MEASURE_DOOR_BACK units behind the station, out of reach of any trigger, at the closed door, aims at
// the centre of the target through the doorway and taps the trigger MEASURE_DOOR_SHOT_ROUNDS times. A
// shot went through when the target took its bullet damage; a shotgun's pellets count once per shot.
// A try in which the door opened fails.
//
// tug2 has no plugin that measures doors: its only door code (gg2_kill_entities.sp) removes doors of
// named maps, and nothing here is taken from it but the INS_USE bit.

#define MEASURE_DOOR_NEAR 0
#define MEASURE_DOOR_BUMP 1
#define MEASURE_DOOR_USE 2
#define MEASURE_DOOR_TRIES 2
#define MEASURE_DOOR_SHOT_TRIES 2
#define MEASURE_DOOR_SHOT_ROUNDS 5
// The longest a shot try fires: a slow bolt-action weapon works its bolt between the taps.
#define MEASURE_DOOR_SHOT_SECONDS 20.0
// INS_USE in tug2's insurgencydy.inc.
#define INS_USE (1 << 6)
// m_toggle_state of a CBaseToggle (Source SDK basetoggle.h, TOGGLE_STATE).
#define MEASURE_DOOR_AT_TOP 0
#define MEASURE_DOOR_AT_BOTTOM 1
// Where a near try settles, behind its station: past the reach of a proximity door's trigger, which in
// fixture_measure reaches 160 units in front of the doorway (the station stands 96 units in front).
#define MEASURE_DOOR_BACK 128.0
// How far short of the doorway a use try stops and presses use: within the game's use reach.
#define MEASURE_DOOR_REACH 48.0
// How far beyond the doorway the origin is once the player passed the door: half a player's width,
// half the door's thickness and a margin.
#define MEASURE_DOOR_PAST 24.0
// How far short of the far point the puppet stops.
#define MEASURE_DOOR_STOP 8.0
// A door that has not opened this long after the input does not open to it.
#define MEASURE_DOOR_OPEN_WAIT 6.0
// The longest a try watches after the input: the open, a pass, the door's wait and the close.
#define MEASURE_DOOR_WATCH 15.0

// In MEASURE_DOOR_NEAR, MEASURE_DOOR_BUMP, MEASURE_DOOR_USE order.
char MEASURE_DOOR_INPUTS[][] = {"near", "bump", "use"};
// The door classes, in the order the tries take them.
char MEASURE_DOOR_CLASSES[][] = {"func_door", "func_door_rotating"};

// The door of each door try, its class and its far point.
char g_tryDoor[MEASURE_MAX_TRIES][64];
char g_tryDoorClass[MEASURE_MAX_TRIES][32];
float g_tryDoorFar[MEASURE_MAX_TRIES][3];
// The target of each shot try and the centre the puppet aims at.
int g_tryDoorTarget[MEASURE_MAX_TRIES];
float g_tryDoorAim[MEASURE_MAX_TRIES][3];
// The running door try: the door, the game time of the input, of fully open, of the close after it and
// of the pass (-1 before each), and whether the use input was pressed.
int g_door = INVALID_ENT_REFERENCE;
float g_doorInputAt = -1.0;
float g_doorOpenAt = -1.0;
float g_doorClosedAt = -1.0;
float g_doorPassAt = -1.0;
bool g_doorUsed = false;
// The running shot try: the shots that hit the target, and the shot count when the last hit came, so
// the pellets of one shot count once.
int g_doorThrough = 0;
int g_doorHitShot = -1;

// Whether `kind` is a door try.
bool DoorKind(int kind)
{
    return kind == MEASURE_DOOR || kind == MEASURE_DOOR_SHOT;
}

// The entity of class `classname` named `name`; -1 when the map has none.
int DoorFind(const char[] classname, const char[] name)
{
    int entity = -1;
    char found[64];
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

// The door tries of every door with a station and a far point: one step for all doors, then its shot
// tries with `weapon` (none when it is empty).
void DoorAddTries(const char[] weapon)
{
    char name[64];
    char station[96];
    char far[96];
    float origin[3];
    float farOrigin[3];
    for (int c = 0; c < sizeof(MEASURE_DOOR_CLASSES); c++)
    {
        int entity = -1;
        while ((entity = FindEntityByClassname(entity, MEASURE_DOOR_CLASSES[c])) != -1)
        {
            GetEntPropString(entity, Prop_Data, "m_iName", name, sizeof(name));
            Format(station, sizeof(station), "measure_door_%s", name);
            Format(far, sizeof(far), "measure_door_%s_far", name);
            if (name[0] == '\0' || !MeasureStation(station, origin) || !MeasureStation(far, farOrigin))
            {
                continue;
            }
            for (int input = MEASURE_DOOR_NEAR; input <= MEASURE_DOOR_USE; input++)
            {
                for (int i = 0; i < MEASURE_DOOR_TRIES; i++)
                {
                    int before = g_measureTries;
                    MeasureAdd(MEASURE_DOOR, origin, 0, input, "");
                    if (g_measureTries > before)
                    {
                        strcopy(g_tryDoor[before], sizeof(g_tryDoor[]), name);
                        strcopy(g_tryDoorClass[before], sizeof(g_tryDoorClass[]), MEASURE_DOOR_CLASSES[c]);
                        g_tryDoorFar[before] = farOrigin;
                    }
                }
            }
            DoorAddShotTries(entity, name, MEASURE_DOOR_CLASSES[c], origin, farOrigin, weapon);
        }
    }
}

// The shot tries of the door `name` when it has a target, fired with `weapon`.
void DoorAddShotTries(int door, const char[] name, const char[] classname, const float station[3], const float far[3],
    const char[] weapon)
{
    char wanted[96];
    Format(wanted, sizeof(wanted), "measure_door_%s_target", name);
    int target = DoorFind("func_breakable", wanted);
    if (weapon[0] == '\0' || target == -1 || door == -1)
    {
        return;
    }
    float origin[3];
    float mins[3];
    float maxs[3];
    float aim[3];
    GetEntPropVector(target, Prop_Data, "m_vecAbsOrigin", origin);
    GetEntPropVector(target, Prop_Send, "m_vecMins", mins);
    GetEntPropVector(target, Prop_Send, "m_vecMaxs", maxs);
    for (int i = 0; i < 3; i++)
    {
        aim[i] = origin[i] + (mins[i] + maxs[i]) / 2.0;
    }
    SDKUnhook(target, SDKHook_OnTakeDamagePost, DoorShotDamage);
    SDKHook(target, SDKHook_OnTakeDamagePost, DoorShotDamage);
    float back[3];
    back = station;
    back[0] -= MEASURE_DOOR_BACK;
    for (int i = 0; i < MEASURE_DOOR_SHOT_TRIES; i++)
    {
        int before = g_measureTries;
        MeasureAdd(MEASURE_DOOR_SHOT, back, 0, 0, weapon);
        if (g_measureTries > before)
        {
            strcopy(g_tryDoor[before], sizeof(g_tryDoor[]), name);
            strcopy(g_tryDoorClass[before], sizeof(g_tryDoorClass[]), classname);
            g_tryDoorFar[before] = far;
            g_tryDoorTarget[before] = EntIndexToEntRef(target);
            g_tryDoorAim[before] = aim;
        }
    }
}

// The door of try `t`, closing; false (and the try failed) without the door or its state.
bool DoorPrepare(int client, int t)
{
    int door = DoorFind(g_tryDoorClass[t], g_tryDoor[t]);
    if (door == -1)
    {
        MeasureFail(client, "no_door");
        return false;
    }
    if (!HasEntProp(door, Prop_Data, "m_toggle_state"))
    {
        MeasureFail(client, "no_door_state");
        return false;
    }
    g_door = EntIndexToEntRef(door);
    AcceptEntityInput(door, "Close");
    if (g_tryKind[t] == MEASURE_DOOR && g_tryVariant[t] == MEASURE_DOOR_NEAR)
    {
        float back[3];
        back = g_tryStation[t];
        back[0] -= MEASURE_DOOR_BACK;
        float still[3] = {0.0, 0.0, 0.0};
        TeleportEntity(client, back, NULL_VECTOR, still);
    }
    g_doorInputAt = -1.0;
    g_doorOpenAt = -1.0;
    g_doorClosedAt = -1.0;
    g_doorPassAt = -1.0;
    g_doorUsed = false;
    g_doorThrough = 0;
    g_doorHitShot = -1;
    return true;
}

// m_toggle_state of the running try's door, -1 when the door is gone.
int DoorState()
{
    int door = EntRefToEntIndex(g_door);
    if (door == INVALID_ENT_REFERENCE)
    {
        return -1;
    }
    return GetEntProp(door, Prop_Data, "m_toggle_state");
}

// Whether the running try's door stands closed, so the try can begin.
bool DoorClosed()
{
    return DoorState() == MEASURE_DOOR_AT_BOTTOM;
}

// One command of a door try that acts.
void DoorAct(int client, int &buttons, float vel[3], float now, const float origin[3], const char[] map, int uid)
{
    int t = g_measureTry;
    int state = DoorState();
    if (state == -1)
    {
        MeasureFail(client, "door_gone");
        return;
    }
    float doorway = (g_tryStation[t][0] + g_tryDoorFar[t][0]) / 2.0;
    int input = g_tryVariant[t];
    if (g_doorInputAt < 0.0 && input == MEASURE_DOOR_NEAR)
    {
        float still[3] = {0.0, 0.0, 0.0};
        TeleportEntity(client, g_tryStation[t], NULL_VECTOR, still);
        g_doorInputAt = now;
    }
    else if (g_doorInputAt < 0.0 && input == MEASURE_DOOR_BUMP)
    {
        g_doorInputAt = now;
    }
    if (g_doorInputAt >= 0.0 && g_doorOpenAt < 0.0 && state == MEASURE_DOOR_AT_TOP)
    {
        g_doorOpenAt = now;
    }
    if (g_doorOpenAt >= 0.0 && g_doorClosedAt < 0.0 && state == MEASURE_DOOR_AT_BOTTOM)
    {
        g_doorClosedAt = now;
    }
    if (g_doorInputAt >= 0.0 && g_doorPassAt < 0.0 && origin[0] >= doorway + MEASURE_DOOR_PAST)
    {
        g_doorPassAt = now;
    }

    if (g_doorInputAt < 0.0 && now - g_measureSince >= MEASURE_DOOR_WATCH)
    {
        // A use try that never came within reach of the door.
        MeasureFail(client, "door_unreached");
        return;
    }
    bool timedOut = g_doorInputAt >= 0.0
        && ((g_doorOpenAt < 0.0 && now - g_doorInputAt >= MEASURE_DOOR_OPEN_WAIT) || now - g_doorInputAt >= MEASURE_DOOR_WATCH);
    if (g_doorClosedAt >= 0.0 || timedOut)
    {
        DoorLog(map, uid);
        MeasureNext(client);
        return;
    }

    // A use try walks up to the door first; with the door open, every try walks to the far point.
    bool walk = false;
    if (g_doorOpenAt >= 0.0 || input == MEASURE_DOOR_BUMP)
    {
        walk = origin[0] < g_tryDoorFar[t][0] - MEASURE_DOOR_STOP;
    }
    else if (input == MEASURE_DOOR_USE && !g_doorUsed)
    {
        if (origin[0] < doorway - MEASURE_DOOR_REACH)
        {
            walk = true;
        }
        else
        {
            buttons |= INS_USE;
            g_doorUsed = true;
            g_doorInputAt = now;
        }
    }
    if (walk)
    {
        vel[0] = MOVE_INPUT;
        buttons |= INS_FORWARD;
    }
}

void DoorLog(const char[] map, int uid)
{
    int t = g_measureTry;
    char open[16];
    char passed[16];
    char close[16];
    GrenadeSeconds(g_doorOpenAt < 0.0 ? -1.0 : g_doorOpenAt - g_doorInputAt, open, sizeof(open));
    GrenadeSeconds(g_doorPassAt < 0.0 ? -1.0 : g_doorPassAt - g_doorInputAt, passed, sizeof(passed));
    GrenadeSeconds(g_doorClosedAt < 0.0 ? -1.0 : g_doorClosedAt - g_doorOpenAt, close, sizeof(close));
    LogToGame("mapgen_puppet measure door map=%s uid=%d door=%s class=%s input=%s opened=%d open=%s pass=%s closed=%d close=%s",
        map, uid, g_tryDoor[t], g_tryDoorClass[t], MEASURE_DOOR_INPUTS[g_tryVariant[t]], g_doorOpenAt >= 0.0 ? 1 : 0,
        open, passed, g_doorClosedAt >= 0.0 ? 1 : 0, close);
}

// The view of a command of a shot try: from the eye toward the centre of the try's target.
void DoorShotView(int client, float angles[3])
{
    float eye[3];
    float toward[3];
    float view[3];
    GetClientEyePosition(client, eye);
    SubtractVectors(g_tryDoorAim[g_measureTry], eye, toward);
    GetVectorAngles(toward, view);
    if (view[0] > 180.0)
    {
        view[0] -= 360.0;
    }
    angles[0] = view[0];
    angles[1] = view[1];
}

// One command of a shot try: counts each drop of the clip as a shot and taps the trigger each time the
// weapon can fire, until MEASURE_DOOR_SHOT_ROUNDS shots, then logs the try.
void DoorShotAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    int weapon = EntRefToEntIndex(g_measureWeapon);
    if (weapon == INVALID_ENT_REFERENCE)
    {
        MeasureFail(client, "weapon_gone");
        return;
    }
    if (!DoorClosed())
    {
        MeasureFail(client, "door_opened");
        return;
    }
    int clip = MeasureClip(weapon);
    if (clip >= 0 && clip < g_measureLastClip)
    {
        g_measureShots += g_measureLastClip - clip;
    }
    g_measureLastClip = clip;
    if (g_measureShots >= MEASURE_DOOR_SHOT_ROUNDS)
    {
        LogToGame("mapgen_puppet measure door_shot map=%s uid=%d door=%s class=%s weapon=%s shots=%d through=%d",
            map, uid, g_tryDoor[t], g_tryDoorClass[t], g_tryWeapon[t], g_measureShots, g_doorThrough);
        MeasureNext(client);
        return;
    }
    if (now - g_measureSince >= MEASURE_DOOR_SHOT_SECONDS)
    {
        MeasureFail(client, "door_shot_timeout");
        return;
    }
    if (clip == 0)
    {
        MeasureFail(client, "empty");
        return;
    }
    // Each press is a rising edge: the trigger is let go for a command after each tap.
    bool triggerDown = g_measureTriggerDown;
    g_measureTriggerDown = false;
    if (!triggerDown && WeaponReady(weapon) && !InReload(weapon))
    {
        buttons |= INS_ATTACK1;
        g_measureTriggerDown = true;
    }
}

// A bullet of the measuring puppet on the target of the running shot try: one shot through, once per shot.
public void DoorShotDamage(int victim, int attacker, int inflictor, float damage, int damagetype, int weapon,
    const float damageForce[3], const float damagePosition[3], int damagecustom)
{
    if ((damagetype & MEASURE_BULLET_DAMAGE) == 0 || attacker != g_measureClient || g_measureState != MEASURE_ACT)
    {
        return;
    }
    int t = g_measureTry;
    if (g_tryKind[t] != MEASURE_DOOR_SHOT || EntRefToEntIndex(g_tryDoorTarget[t]) != victim
        || g_doorHitShot == g_measureShots)
    {
        return;
    }
    g_doorHitShot = g_measureShots;
    g_doorThrough++;
}
