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
// tug2 has no plugin that measures doors: its only door code (gg2_kill_entities.sp) removes doors of
// named maps, and nothing here is taken from it but the INS_USE bit.

#define MEASURE_DOOR_NEAR 0
#define MEASURE_DOOR_BUMP 1
#define MEASURE_DOOR_USE 2
#define MEASURE_DOOR_TRIES 2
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
// The running door try: the door, the game time of the input, of fully open, of the close after it and
// of the pass (-1 before each), and whether the use input was pressed.
int g_door = INVALID_ENT_REFERENCE;
float g_doorInputAt = -1.0;
float g_doorOpenAt = -1.0;
float g_doorClosedAt = -1.0;
float g_doorPassAt = -1.0;
bool g_doorUsed = false;

// Whether `kind` is a door try.
bool DoorKind(int kind)
{
    return kind == MEASURE_DOOR;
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

// The door tries of every door with a station and a far point: one step for all doors.
void DoorAddTries()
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
    if (g_tryVariant[t] == MEASURE_DOOR_NEAR)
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
