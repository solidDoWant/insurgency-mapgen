// The doors and windows the puppets meet in a round (docs/dev/puppet-protocol.md, "Request",
// "Answer" and "Door line"). Included by mapgen_puppet.sp after mapgen_door.inc, whose INS_USE it uses.
//
// At each round start the plugin collects every entity of WATCH_CLASSES: the door and window classes of
// the map's inventory that the brain keeps (mapgen.sim.map.read_doors). Each is named by its hammerid
// key, read from m_iHammerID as smlib's Entity_GetHammerId does (tug2,
// plugins/sourcemod/scripting/include/smlib/entities.inc). A stock entity without one is named by its
// index in the BSP entity lump: the brain's first answer of the round lists those (`door_map`, lump index
// and the middle of the box), and the plugin gives each lump index to the nearest unnamed entity of its
// own, once, by the middle of the entity's box. An answer without `door_map` (a late answer to a request
// of the round before) leaves the mapping for the next one. An entity left unnamed is not reported.
//
// Each request carries the state of every named entity (`doors`). A door's state comes from
// m_toggle_state for func_door and func_door_rotating (Source SDK basetoggle.h: 0 at top is open, 1 at
// bottom is closed, 2 going up, 3 going down) and from m_eDoorState for prop_door_rotating (Source SDK
// props.h: closed, opening, open, closing, ajar; an ajar door stands still part open, so it is open).
// A window is closed until it is broken: a func_breakable is removed when it breaks, a
// func_breakable_surf sets m_bIsBroken. An entity that is gone is broken.
//
// A command's `use` presses INS_USE in the puppet's next user command. The brain decides when to press;
// the plugin only presses. A press within WATCH_USE_REACH of a closed or closing door, or a puppet's
// first touch of a closed door, starts the door's open time. When the door stands fully open the plugin
// logs one door line and the time ends. A door that is still closed WATCH_START_EXPIRE seconds after the
// start did not open to it, and the time is dropped.

#define WATCH_MAX 512
#define WATCH_TOGGLE 0
#define WATCH_PROP_DOOR 1
#define WATCH_BREAKABLE 2
#define WATCH_CLOSED 0
#define WATCH_OPENING 1
#define WATCH_OPEN 2
#define WATCH_CLOSING 3
#define WATCH_BROKEN 4
#define WATCH_BY_USE 0
#define WATCH_BY_TOUCH 1
// prop_door_rotating's DOOR_STATE_AJAR (Source SDK props.h).
#define WATCH_PROP_AJAR 4
// The farthest a lump entry's box middle may be from the entity it names, in units.
#define WATCH_MAP_REACH 64.0
// A use press starts the open time of the nearest closed door whose box middle is this near on the floor
// plan: the brain presses within 64 units of the box, and half a door's width lies beyond that.
#define WATCH_USE_REACH 128.0
#define WATCH_START_EXPIRE 2.0

char WATCH_CLASSES[][] = {"prop_door_rotating", "func_door", "func_door_rotating", "func_breakable", "func_breakable_surf"};
char WATCH_STATE_NAMES[][] = {"closed", "opening", "open", "closing", "broken"};
char WATCH_MODE_NAMES[][] = {"use", "touch"};

int g_watchCount = 0;
int g_watchRef[WATCH_MAX];
int g_watchKind[WATCH_MAX];
int g_watchHammer[WATCH_MAX];  // 0: no hammerid
int g_watchLump[WATCH_MAX];  // -1: not named by the door map
float g_watchCentre[WATCH_MAX][3];
float g_watchStartAt[WATCH_MAX];  // -1: no open time runs
int g_watchStartUser[WATCH_MAX];
int g_watchStartMode[WATCH_MAX];
bool g_watchMapPending = false;
// The round's `door_states` line is due; `g_watchRequests` counts the requests that built a `doors` list.
bool g_watchStatesDue = false;
int g_watchRequests = 0;
bool g_usePress[MAXPLAYERS + 1];
// How long one press of use lasts in user commands. The game takes an item no sooner than the second command of a
// press, and a press with the view beside the item takes nothing. It is shorter than a decision step, so a door gets one press for each answer.
#define USE_PRESS_COMMANDS 5
int g_useLeft[MAXPLAYERS + 1];
// The weapons at the start of the press, and whether the order that stands has taken an item: a further press would
// give the old gun back.
int g_useWeapons[MAXPLAYERS + 1];
bool g_useTaken[MAXPLAYERS + 1];

// The kind of state an entity of class `classIndex` (into WATCH_CLASSES) reports.
int WatchKindOf(int classIndex)
{
    if (classIndex == 0)
    {
        return WATCH_PROP_DOOR;
    }
    return classIndex <= 2 ? WATCH_TOGGLE : WATCH_BREAKABLE;
}

// The middle of the entity's collision box in the world: its origin plus the box's middle turned by
// its angles (Source's right vector is -y).
void WatchBoxCentre(int entity, float centre[3])
{
    float origin[3];
    float mins[3];
    float maxs[3];
    float angles[3];
    GetEntPropVector(entity, Prop_Data, "m_vecAbsOrigin", origin);
    GetEntPropVector(entity, Prop_Send, "m_vecMins", mins);
    GetEntPropVector(entity, Prop_Send, "m_vecMaxs", maxs);
    GetEntPropVector(entity, Prop_Data, "m_angRotation", angles);
    float local[3];
    for (int k = 0; k < 3; k++)
    {
        local[k] = (mins[k] + maxs[k]) * 0.5;
    }
    float front[3];
    float right[3];
    float up[3];
    GetAngleVectors(angles, front, right, up);
    for (int k = 0; k < 3; k++)
    {
        centre[k] = origin[k] + front[k] * local[0] - right[k] * local[1] + up[k] * local[2];
    }
}

// Collects the round's doors and windows; called at each round start, when the map's entities are new.
void WatchCollect()
{
    g_watchCount = 0;
    g_watchMapPending = true;
    g_watchStatesDue = true;
    g_watchRequests = 0;
    for (int c = 0; c < sizeof(WATCH_CLASSES); c++)
    {
        int entity = -1;
        while ((entity = FindEntityByClassname(entity, WATCH_CLASSES[c])) != -1)
        {
            if (g_watchCount >= WATCH_MAX)
            {
                SetupLog("mapgen_puppet doors_full max=%d", WATCH_MAX);
                return;
            }
            int w = g_watchCount++;
            g_watchRef[w] = EntIndexToEntRef(entity);
            g_watchKind[w] = WatchKindOf(c);
            g_watchHammer[w] = GetEntProp(entity, Prop_Data, "m_iHammerID");
            g_watchLump[w] = -1;
            g_watchStartAt[w] = -1.0;
            WatchBoxCentre(entity, g_watchCentre[w]);
            if (g_watchKind[w] != WATCH_BREAKABLE)
            {
                SDKUnhook(entity, SDKHook_Touch, WatchTouch);
                SDKHook(entity, SDKHook_Touch, WatchTouch);
            }
        }
    }
    for (int client = 1; client <= MaxClients; client++)
    {
        UseOrder(client, false);
        g_useLeft[client] = 0;
    }
}

// Names the entities without a hammerid from the brain's `door_map`, once per round: each lump index
// goes to the nearest unnamed entity whose box middle is within WATCH_MAP_REACH of the entry's origin.
void WatchReadDoorMap(JSONObject answer)
{
    if (!g_watchMapPending || !answer.HasKey("door_map"))
    {
        return;
    }
    g_watchMapPending = false;
    JSONArray entries = view_as<JSONArray>(answer.Get("door_map"));
    if (entries == null)
    {
        return;
    }
    int unmatched = 0;
    for (int i = 0; i < entries.Length; i++)
    {
        JSONObject entry = view_as<JSONObject>(entries.Get(i));
        float origin[3];
        if (entry == null || !entry.HasKey("lump") || !ReadVector(entry, "origin", origin))
        {
            unmatched++;
            delete entry;
            continue;
        }
        int lump = entry.GetInt("lump");
        delete entry;
        int best = -1;
        float bestDistance = WATCH_MAP_REACH;
        for (int w = 0; w < g_watchCount; w++)
        {
            if (g_watchHammer[w] != 0 || g_watchLump[w] >= 0)
            {
                continue;
            }
            float distance = GetVectorDistance(origin, g_watchCentre[w]);
            if (distance <= bestDistance)
            {
                best = w;
                bestDistance = distance;
            }
        }
        if (best < 0)
        {
            unmatched++;
            continue;
        }
        g_watchLump[best] = lump;
    }
    SetupLog("mapgen_puppet door_map entries=%d unmatched=%d", entries.Length, unmatched);
    delete entries;
}

// The state of watched entity `w`, one of WATCH_STATE_NAMES.
int WatchState(int w)
{
    int entity = EntRefToEntIndex(g_watchRef[w]);
    if (entity == INVALID_ENT_REFERENCE)
    {
        return WATCH_BROKEN;
    }
    if (g_watchKind[w] == WATCH_TOGGLE)
    {
        switch (GetEntProp(entity, Prop_Data, "m_toggle_state"))
        {
            case MEASURE_DOOR_AT_TOP:
                return WATCH_OPEN;
            case MEASURE_DOOR_AT_BOTTOM:
                return WATCH_CLOSED;
            case 2:
                return WATCH_OPENING;
        }
        return WATCH_CLOSING;
    }
    if (g_watchKind[w] == WATCH_PROP_DOOR)
    {
        int state = GetEntProp(entity, Prop_Data, "m_eDoorState");
        // The enum of props.h is the order of WATCH_STATE_NAMES up to closing.
        return state == WATCH_PROP_AJAR ? WATCH_OPEN : state;
    }
    if (HasEntProp(entity, Prop_Send, "m_bIsBroken") && GetEntProp(entity, Prop_Send, "m_bIsBroken") != 0)
    {
        return WATCH_BROKEN;
    }
    return WATCH_CLOSED;
}

// The round's one `door_states` line: how many doors and windows the plugin watches, how many are
// named by hammerid or by the door map, and how many are in each state. It proves the plugin reads the
// state of the map's doors even when no door opens to a puppet. Written once the door map has been
// applied, or at the third request when no answer brought one.
void WatchLogStates()
{
    int named[2] = {0, 0};
    int unnamed = 0;
    int counts[5] = {0, 0, 0, 0, 0};
    for (int w = 0; w < g_watchCount; w++)
    {
        if (g_watchHammer[w] != 0)
        {
            named[0]++;
        }
        else if (g_watchLump[w] >= 0)
        {
            named[1]++;
        }
        else
        {
            unnamed++;
        }
        counts[WatchState(w)]++;
    }
    SetupLog("mapgen_puppet door_states watched=%d hammerid=%d bsp=%d unnamed=%d closed=%d opening=%d open=%d closing=%d broken=%d t=%.2f",
        g_watchCount, named[0], named[1], unnamed, counts[WATCH_CLOSED], counts[WATCH_OPENING], counts[WATCH_OPEN],
        counts[WATCH_CLOSING], counts[WATCH_BROKEN], RoundTime());
}

// The request's `doors`: the state of each named entity; no key when none is named.
void AddDoors(JSONObject request)
{
    g_watchRequests++;
    if (g_watchStatesDue && (!g_watchMapPending || g_watchRequests >= 3))
    {
        g_watchStatesDue = false;
        WatchLogStates();
    }
    JSONArray doors = new JSONArray();
    for (int w = 0; w < g_watchCount; w++)
    {
        if (g_watchHammer[w] == 0 && g_watchLump[w] < 0)
        {
            continue;
        }
        JSONObject door = new JSONObject();
        if (g_watchHammer[w] != 0)
        {
            door.SetInt("hammerid", g_watchHammer[w]);
        }
        else
        {
            door.SetInt("lump", g_watchLump[w]);
        }
        door.SetString("state", WATCH_STATE_NAMES[WatchState(w)]);
        doors.Push(door);
        delete door;
    }
    if (doors.Length > 0)
    {
        request.Set("doors", doors);
    }
    delete doors;
}

// Starts the open time of door `w` by puppet `client`, unless one runs. A use press replaces a running
// touch time: a door that opens only on use does not open to the touch.
void WatchStart(int w, int client, int mode)
{
    bool running = g_watchStartAt[w] >= 0.0 && !(mode == WATCH_BY_USE && g_watchStartMode[w] == WATCH_BY_TOUCH);
    if (running || (g_watchHammer[w] == 0 && g_watchLump[w] < 0))
    {
        return;
    }
    int state = WatchState(w);
    if (state != WATCH_CLOSED && state != WATCH_CLOSING)
    {
        return;
    }
    g_watchStartAt[w] = GetGameTime();
    g_watchStartUser[w] = GetClientUserId(client);
    g_watchStartMode[w] = mode;
}

// A puppet's first touch of a closed door starts the door's open time.
public void WatchTouch(int entity, int other)
{
    if (other < 1 || other > MaxClients || !IsPuppet(other) || Measuring())
    {
        return;
    }
    int ref = EntIndexToEntRef(entity);
    for (int w = 0; w < g_watchCount; w++)
    {
        if (g_watchRef[w] == ref)
        {
            WatchStart(w, other, WATCH_BY_TOUCH);
            return;
        }
    }
}

// A number that changes with the weapons that `client` holds.
int UseWeapons(int client)
{
    int sum = 0;
    int slots = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
    for (int i = 0; i < slots; i++)
    {
        int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", i);
        if (weapon > 0)
        {
            sum += weapon * weapon;
        }
    }
    return sum;
}

// Reads the `use` of an answer. An order that stands takes one item; the next one needs an answer without it.
void UseOrder(int client, bool press)
{
    g_useTaken[client] = press && g_useTaken[client];
    g_usePress[client] = press && !g_useTaken[client];
}

// The buttons of a `use` the brain asked for: INS_USE for USE_PRESS_COMMANDS user commands, or until the puppet
// has an item. The press starts the
// open time of the nearest closed door within WATCH_USE_REACH on the floor plan.
int UseButtons(int client, const float origin[3])
{
    if (!g_usePress[client])
    {
        if (g_useLeft[client] <= 0)
        {
            return 0;
        }
        g_useLeft[client]--;
        if (UseWeapons(client) != g_useWeapons[client])
        {
            g_useTaken[client] = true;
            g_useLeft[client] = 0;
            return 0;
        }
        return INS_USE;
    }
    g_useLeft[client] = USE_PRESS_COMMANDS - 1;
    g_useWeapons[client] = UseWeapons(client);
    g_usePress[client] = false;
    int best = -1;
    float bestDistance = WATCH_USE_REACH;
    for (int w = 0; w < g_watchCount; w++)
    {
        if (g_watchKind[w] == WATCH_BREAKABLE)
        {
            continue;
        }
        float dx = g_watchCentre[w][0] - origin[0];
        float dy = g_watchCentre[w][1] - origin[1];
        float distance = SquareRoot(dx * dx + dy * dy);
        if (distance <= bestDistance)
        {
            best = w;
            bestDistance = distance;
        }
    }
    if (best >= 0)
    {
        WatchStart(best, client, WATCH_BY_USE);
    }
    return INS_USE;
}

// Every game frame: a door whose open time runs and that stands fully open logs its door line.
void WatchFrame()
{
    float now = GetGameTime();
    for (int w = 0; w < g_watchCount; w++)
    {
        if (g_watchStartAt[w] < 0.0)
        {
            continue;
        }
        int state = WatchState(w);
        if (state == WATCH_OPEN)
        {
            float seconds = now - g_watchStartAt[w];
            if (g_watchHammer[w] != 0)
            {
                LogToGame("mapgen_puppet door uid=%d hammerid=%d mode=%s open=%.2f", g_watchStartUser[w],
                    g_watchHammer[w], WATCH_MODE_NAMES[g_watchStartMode[w]], seconds);
            }
            else
            {
                LogToGame("mapgen_puppet door uid=%d bsp=%d mode=%s open=%.2f", g_watchStartUser[w],
                    g_watchLump[w], WATCH_MODE_NAMES[g_watchStartMode[w]], seconds);
            }
            g_watchStartAt[w] = -1.0;
        }
        else if (state == WATCH_BROKEN || (state == WATCH_CLOSED && now - g_watchStartAt[w] > WATCH_START_EXPIRE))
        {
            g_watchStartAt[w] = -1.0;
        }
    }
}
