// The throw a puppet is ordered to make: included by mapgen_puppet.sp.
//
// A command's `throw` names a kind and up to THROW_ARCS arcs (view yaw and pitch, cook, flight) with the speed and the
// gravity of the flight, all from the simulator's thrower (mapgen.build.puppet_throw). The puppet stands still and
// upright, draws a throwable of the kind, turns its view to the first arc that nothing blocks, holds the attack button
// for the cook and lets go. It keeps its view until the grenade leaves the hand and then draws its old weapon again.
//
// The brain sends new arcs until the pin is out, because the puppet still slides when the order comes. The arc is
// chosen in the tick of the press. A kind the puppet does not hold, or no clear arc, ends the order with a log line.

#define THROW_ARCS 2
// As the simulator's check of an arc (`mapgen.sim.explosives`): the grenade starts THROW_FORWARD along the view, and
// the arc is tested along THROW_SEGMENTS straight pieces.
#define THROW_FORWARD 18.0
#define THROW_SEGMENTS 24
// The puppet presses when it is slower than this (units a second) and its view is this close to the arc (degrees).
#define THROW_STILL_SPEED 5.0
#define THROW_AIM_DEGREES 0.05
// The longest each part may take (seconds): the draw with the turn and the stop, and the release after letting go.
#define THROW_DRAW_SECONDS 4.0
#define THROW_RELEASE_SECONDS 3.0
// A rocket leaves the tube this long after the shot (measured: 0.31 s); the view stays on the line until then.
#define THROW_ROCKET_SECONDS 0.5
// A charge (C4 or IED) goes off for its owner's trigger, which is the weapon that threw it. The weapon turns into the
// trigger in the hands, ready this long after the release (`grenadeenv.TRIGGER_READY`). Put away before, it does that
// after its next draw, which then takes 1.9 s instead of 1.2.
#define CHARGE_READY_SECONDS 1.24
// A press that the game takes puts the next one 0.93 s (IED) or 1.0 s (C4) away, a draw at most 0.74 s. Right after the
// release it is up to 0.91 s away, so a press counts only this long after it. The trigger comes out within the longest
// time.
#define CHARGE_PRESSED_SECONDS 0.85
#define CHARGE_SETTLED_SECONDS 0.7
#define CHARGE_TRIGGER_SECONDS 4.0
// The damage radius of a charge (theater: `detonatedamageradius`), within which its owner does not set it off.
#define CHARGE_RADIUS 1200.0
// Planting a C4 on a surface (static read of `CINSRemoteBase`): the aim key has to stay down with a surface in view
// until the charge is out, 0.57 s by the simulator (`grenadeenv.PLANT_SECONDS`), so the press waits until the C4 is
// drawn: the first PLANT_DRAW_SECONDS at most. After a failed press the game wants the key up first, so it comes up for
// a moment after each PLANT_PRESS_SECONDS.
#define PLANT_DRAW_SECONDS 2.0
#define PLANT_PRESS_SECONDS 1.5
#define PLANT_UP_SECONDS 0.1
// An order stands for this long after the answer that gave it. The whole plant, with the draw, may take the second.
#define CHARGE_ORDER_SECONDS 0.4
#define PLANT_SECONDS 6.0
// The owner of a charge takes it back with use from this far (`level0order.TAKE_BACK_REACH`).
#define TAKE_BACK_REACH 88.0

enum { THROW_NONE, THROW_DRAW, THROW_HOLD, THROW_LET_GO };

char THROW_KINDS[][] = {"frag", "smoke", "flash", "fire", "incendiary", "c4", "launcher"};
#define THROW_CHARGE 5
#define THROW_LAUNCHER 6
// The classnames of the theater's throwables of each kind, each between two spaces, in the order of THROW_KINDS. The
// brain's answers name them (`throwables`), so that a new grenade needs no other plugin. A launcher has none here: the
// order names it.
char g_throwClasses[sizeof(THROW_KINDS)][512];
// The classnames of the charges out of the hand, in the same form (`charges`).
char g_throwCharges[256];
// Whether a charge sticks to a surface: the theater's `AllowPlant`, which the C4 has and the IED has not.
Handle g_throwAllowsPlant = null;
bool g_throwNamed;
bool g_throwNamesAsked;

int g_throwState[MAXPLAYERS + 1];
int g_throwKind[MAXPLAYERS + 1];
int g_throwArcs[MAXPLAYERS + 1];
// Each arc: the view's pitch as the engine counts it (down is positive), its yaw, the cook and the flight.
float g_throwArc[MAXPLAYERS + 1][THROW_ARCS][4];
float g_throwSpeed[MAXPLAYERS + 1];
float g_throwGravity[MAXPLAYERS + 1];
float g_throwSince[MAXPLAYERS + 1];
float g_throwView[MAXPLAYERS + 1][3];
float g_throwCook[MAXPLAYERS + 1];
int g_throwWeapon[MAXPLAYERS + 1];
int g_throwOld[MAXPLAYERS + 1];
bool g_throwReleased[MAXPLAYERS + 1];
bool g_throwPin[MAXPLAYERS + 1];
int g_throwUsed[MAXPLAYERS + 1];
// The time from which the puppet has the trigger of its charge in the hands, or -1, whether it is to press it, the time
// of the release, and the weapon it had in the hands before.
float g_chargeSince[MAXPLAYERS + 1] = {-1.0, ...};
bool g_chargePull[MAXPLAYERS + 1];
float g_chargeThrown[MAXPLAYERS + 1];
int g_chargeOld[MAXPLAYERS + 1];
// The time at which the puppet took its charge out to plant it, or -1, and that of the first press, or -1. How long the
// orders to plant and to take the charge back stand.
float g_plantSince[MAXPLAYERS + 1] = {-1.0, ...};
float g_plantPress[MAXPLAYERS + 1] = {-1.0, ...};
// Whether the draw of the C4 has begun: until then its next attack is an old time.
bool g_plantDraws[MAXPLAYERS + 1];
float g_plantUntil[MAXPLAYERS + 1];
float g_takeUntil[MAXPLAYERS + 1];

void ThrowReset(int client)
{
    g_throwState[client] = THROW_NONE;
    g_throwReleased[client] = false;
    g_chargeSince[client] = -1.0;
    g_plantSince[client] = -1.0;
    g_plantUntil[client] = 0.0;
    g_takeUntil[client] = 0.0;
}

// Keeps the throwables that the brain's answer names. The first answer with them counts until the plugin loads again.
void ThrowReadClasses(JSONObject answer)
{
    if (g_throwNamed || !answer.HasKey("throwables"))
    {
        return;
    }
    JSONObject kinds = view_as<JSONObject>(answer.Get("throwables"));
    if (kinds == null)
    {
        return;
    }
    g_throwNamed = true;
    for (int kind = 0; kind < sizeof(THROW_KINDS); kind++)
    {
        JSONArray names = kinds.HasKey(THROW_KINDS[kind]) ? view_as<JSONArray>(kinds.Get(THROW_KINDS[kind])) : null;
        if (names != null)
        {
            OrderKeepNames(names, g_throwClasses[kind], sizeof(g_throwClasses[]));
            delete names;
        }
    }
    delete kinds;
    JSONArray charges = answer.HasKey("charges") ? view_as<JSONArray>(answer.Get("charges")) : null;
    if (charges != null)
    {
        OrderKeepNames(charges, g_throwCharges, sizeof(g_throwCharges));
        delete charges;
    }
}

// Whether `name` is among the names that OrderKeepNames wrote to `list`.
bool ThrowNamed(const char[] list, const char[] name)
{
    // The search for a charge asks this of every entity, and nearly all end here.
    if (StrContains(list, name) == -1)
    {
        return false;
    }
    char spaced[66];
    Format(spaced, sizeof(spaced), " %s ", name);
    return StrContains(list, spaced) != -1;
}

// Whether the weapon of the class `name` is a throwable of `kind`.
bool ThrowIsKind(const char[] name, int kind)
{
    if (!g_throwNamed && !g_throwNamesAsked)
    {
        g_throwNamesAsked = true;
        LogError("mapgen_puppet throwables: the brain has named none, so no puppet throws");
    }
    return ThrowNamed(g_throwClasses[kind], name);
}

// Whether a charge or its trigger has the hands of the puppet.
bool ChargeBusy(int client)
{
    return g_chargeSince[client] >= 0.0 || g_plantSince[client] >= 0.0;
}

// What an observation says of the puppet's throw; false when it makes none.
bool ThrowStateName(int client, char[] name, int size)
{
    strcopy(name, size, g_throwState[client] == THROW_DRAW ? "drawing" : "armed");
    return g_throwState[client] != THROW_NONE;
}

// The first throwable of `kind` that `client` holds with one left to throw, or -1. A launcher goes by its class name
// `launcher`. It counts with a spare round too, which it loads before the shot.
int ThrowFind(int client, int kind, const char[] launcher = "")
{
    int slots = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
    for (int i = 0; i < slots; i++)
    {
        int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", i);
        if (weapon <= 0 || !IsValidEntity(weapon))
        {
            continue;
        }
        char name[64];
        GetEntityClassname(weapon, name, sizeof(name));
        if (kind == THROW_LAUNCHER)
        {
            if (StrEqual(name, launcher) && (MeasureClip(weapon) > 0 || SpareMagazines(client, weapon) > 0))
            {
                return weapon;
            }
            continue;
        }
        if (ThrowIsKind(name, kind) && MeasureReserve(client, weapon) > 0)
        {
            return weapon;
        }
    }
    return -1;
}

// The charge of `client` that is out of the hand, or -1.
int ChargeOwned(int client)
{
    char name[64];
    for (int entity = MaxClients + 1; entity < GetMaxEntities(); entity++)
    {
        if (IsValidEntity(entity) && GetEntityClassname(entity, name, sizeof(name))
            && ThrowNamed(g_throwCharges, name)
            && GetEntPropEnt(entity, Prop_Send, "m_hOwnerEntity") == client)
        {
            return entity;
        }
    }
    return -1;
}

// Whether the blast of `charge` would reach `client`: within its radius with nothing of the world between.
bool ChargeReaches(int client, int charge)
{
    float at[3];
    float eye[3];
    GetEntPropVector(charge, Prop_Data, "m_vecAbsOrigin", at);
    GetClientEyePosition(client, eye);
    if (GetVectorDistance(at, eye) >= CHARGE_RADIUS)
    {
        return false;
    }
    at[2] += 8.0;
    Handle trace = TR_TraceRayFilterEx(at, eye, MASK_SOLID, RayType_EndPoint, TraceSkipAll);
    bool clear = !TR_DidHit(trace);
    delete trace;
    return clear;
}

public bool TraceSkipAll(int entity, int mask)
{
    return entity == 0;
}

// The order to set the charge off. As in the simulator it does nothing without a charge, and nothing while the blast
// would reach the puppet (`Level1Config.charge_hold`). The puppet keeps walking, but its hands are busy.
void ChargeOrder(int client)
{
    if ((g_chargeSince[client] >= 0.0 && g_chargePull[client]) || g_plantSince[client] >= 0.0
        || g_throwState[client] != THROW_NONE)
    {
        return;
    }
    int charge = ChargeOwned(client);
    if (charge == -1 || ChargeReaches(client, charge))
    {
        return;
    }
    g_chargePull[client] = true;
    if (g_chargeSince[client] >= 0.0)
    {
        // It still has the trigger from the throw.
        g_chargeSince[client] = GetGameTime();
        return;
    }
    int trigger = -1;
    int slots = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
    for (int i = 0; i < slots && trigger == -1; i++)
    {
        int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", i);
        char name[64];
        if (weapon > 0 && IsValidEntity(weapon) && GetEntityClassname(weapon, name, sizeof(name)))
        {
            trigger = ThrowIsKind(name, THROW_CHARGE) ? weapon : -1;
        }
    }
    int held = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (trigger == -1 || (held != trigger && MeasureSwitch(client, trigger) == -1))
    {
        LogToGame("mapgen_puppet charge uid=%d result=no_trigger t=%.2f", GetClientUserId(client), RoundTime());
        return;
    }
    g_chargeOld[client] = held > 0 && held != trigger ? EntIndexToEntRef(held) : INVALID_ENT_REFERENCE;
    g_chargeSince[client] = GetGameTime();
    LogToGame("mapgen_puppet charge uid=%d result=draw t=%.2f", GetClientUserId(client), RoundTime());
}

// The order to plant a charge that sticks to surfaces (a C4, not an IED). The order's view and stand are those of the
// command: the simulator turns the bot to the surface. Without one in the kit, or with a charge out, it does nothing.
void PlantOrder(int client)
{
    g_plantUntil[client] = GetGameTime() + CHARGE_ORDER_SECONDS;
    if (ChargeBusy(client) || g_throwState[client] != THROW_NONE)
    {
        return;
    }
    int charge = ThrowFind(client, THROW_CHARGE);
    if (charge == -1 || g_throwAllowsPlant == null || !SDKCall(g_throwAllowsPlant, charge) || ChargeOwned(client) != -1)
    {
        return;
    }
    int held = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (held != charge && MeasureSwitch(client, charge) == -1)
    {
        return;
    }
    g_chargeOld[client] = held > 0 && held != charge ? EntIndexToEntRef(held) : INVALID_ENT_REFERENCE;
    g_plantSince[client] = GetGameTime();
    g_plantPress[client] = -1.0;
    g_plantDraws[client] = held == charge;
    LogToGame("mapgen_puppet plant uid=%d result=draw t=%.2f", GetClientUserId(client), RoundTime());
}

// The order to take the lying charge back: the puppet presses use while it is in reach.
void TakeBackOrder(int client)
{
    int charge = ChargeOwned(client);
    if (charge == -1 || ChargeBusy(client))
    {
        return;
    }
    float at[3];
    float eye[3];
    GetEntPropVector(charge, Prop_Data, "m_vecAbsOrigin", at);
    GetClientEyePosition(client, eye);
    if (GetVectorDistance(at, eye) <= TAKE_BACK_REACH)
    {
        g_takeUntil[client] = GetGameTime() + CHARGE_ORDER_SECONDS;
    }
}

// One user command of an order to plant or to take back. True while the hands are busy.
bool PlantStep(int client, int &buttons)
{
    float now = GetGameTime();
    if (g_plantSince[client] < 0.0)
    {
        if (now < g_takeUntil[client] && GetGameTickCount() % 4 < 2)
        {
            buttons |= INS_USE;
        }
        return false;
    }
    int held = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    bool out = g_plantPress[client] >= 0.0 && ChargeOwned(client) != -1;
    if (!out && now < g_plantUntil[client] && now - g_plantSince[client] < PLANT_SECONDS)
    {
        bool ready = held > 0 && GetEntPropFloat(held, Prop_Send, "m_flNextPrimaryAttack") <= now;
        g_plantDraws[client] = g_plantDraws[client] || (held > 0 && !ready);
        if (g_plantPress[client] < 0.0
            && ((ready && g_plantDraws[client]) || now - g_plantSince[client] > PLANT_DRAW_SECONDS))
        {
            g_plantPress[client] = now;
        }
        else if (g_plantPress[client] >= 0.0 && now - g_plantPress[client] > PLANT_PRESS_SECONDS + PLANT_UP_SECONDS)
        {
            g_plantPress[client] = now;
        }
        if (g_plantPress[client] >= 0.0 && now - g_plantPress[client] <= PLANT_PRESS_SECONDS)
        {
            buttons |= INS_AIM;
        }
        return true;
    }
    LogToGame("mapgen_puppet plant uid=%d result=%s t=%.2f", GetClientUserId(client),
        out ? "planted" : now < g_plantUntil[client] ? "no_plant" : "dropped", RoundTime());
    g_plantSince[client] = -1.0;
    // As after a throw the gun comes back when the trigger is ready; with no charge out it comes back at once.
    g_chargeSince[client] = now;
    g_chargeThrown[client] = out ? now : now - CHARGE_READY_SECONDS;
    g_chargePull[client] = false;
    return true;
}

// One user command with the trigger in the hands: after a throw until it is ready, and for an order with taps until the
// game takes the press. True while the hands are busy.
bool ChargeStep(int client, int &buttons)
{
    if (g_chargeSince[client] < 0.0)
    {
        return false;
    }
    float now = GetGameTime();
    int held = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (!g_chargePull[client] && now - g_chargeThrown[client] < CHARGE_READY_SECONDS)
    {
        return true;
    }
    bool pressed = held > 0 && now - g_chargeThrown[client] > CHARGE_SETTLED_SECONDS
        && GetEntPropFloat(held, Prop_Send, "m_flNextPrimaryAttack") - now > CHARGE_PRESSED_SECONDS;
    if (g_chargePull[client] && !pressed && now - g_chargeSince[client] <= CHARGE_TRIGGER_SECONDS)
    {
        if (GetGameTickCount() % 4 < 2)
        {
            buttons |= INS_ATTACK1;
        }
        return true;
    }
    LogToGame("mapgen_puppet charge uid=%d result=%s t=%.2f", GetClientUserId(client),
        !g_chargePull[client] ? "ready" : pressed ? "pressed" : "no_press", RoundTime());
    g_chargeSince[client] = -1.0;
    int old = EntRefToEntIndex(g_chargeOld[client]);
    if (old == INVALID_ENT_REFERENCE || GetEntPropEnt(old, Prop_Send, "m_hOwnerEntity") != client)
    {
        old = GetPlayerWeaponSlot(client, 0);
    }
    if (old > 0)
    {
        MeasureSwitch(client, old);
    }
    return true;
}

void ThrowEnd(int client, const char[] result)
{
    LogToGame("mapgen_puppet throw uid=%d kind=%s result=%s t=%.2f", GetClientUserId(client),
        THROW_KINDS[g_throwKind[client]], result, RoundTime());
    int old = EntRefToEntIndex(g_throwOld[client]);
    if (old != INVALID_ENT_REFERENCE && GetEntPropEnt(old, Prop_Send, "m_hOwnerEntity") == client)
    {
        MeasureSwitch(client, old);
    }
    ThrowReset(client);
}

// Reads the optional `throw` of a command; false when it is malformed. A running throw takes new arcs until its press.
bool ReadThrow(JSONObject command, int client)
{
    if (!command.HasKey("throw") || command.IsNull("throw"))
    {
        return true;
    }
    JSONObject order = view_as<JSONObject>(command.Get("throw"));
    if (order == null)
    {
        return false;
    }
    char name[16];
    bool ok = order.GetString("kind", name, sizeof(name));
    int kind = IndexOf(name, THROW_KINDS, sizeof(THROW_KINDS));
    float speed = order.GetFloat("speed");
    float gravity = order.GetFloat("gravity");
    float arcs[THROW_ARCS][4];
    int count = 0;
    char launcher[64];
    if (kind == THROW_LAUNCHER)
    {
        ok = ok && order.GetString("weapon", launcher, sizeof(launcher));
    }
    JSONArray list = view_as<JSONArray>(order.Get("arcs"));
    delete order;
    if (list != null)
    {
        for (; count < list.Length && count < THROW_ARCS; count++)
        {
            JSONObject arc = view_as<JSONObject>(list.Get(count));
            arcs[count][0] = -arc.GetFloat("pitch");
            arcs[count][1] = arc.GetFloat("yaw");
            arcs[count][2] = arc.GetFloat("cook");
            arcs[count][3] = arc.GetFloat("flight");
            delete arc;
        }
        delete list;
    }
    if (!ok || kind < 0 || count == 0 || speed <= 0.0)
    {
        return false;
    }
    if (g_chargeSince[client] >= 0.0)
    {
        // The trigger has the hands; the brain drops an order that does not start.
        return true;
    }
    if (g_throwState[client] == THROW_NONE)
    {
        int weapon = kind == THROW_CHARGE && ChargeOwned(client) != -1 ? -1 : ThrowFind(client, kind, launcher);
        g_throwKind[client] = kind;
        int held = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
        g_throwOld[client] = held > 0 && IsValidEntity(held) ? EntIndexToEntRef(held) : INVALID_ENT_REFERENCE;
        if (weapon != -1 && held == weapon && OrderUnderBarrel(weapon))
        {
            // The launcher is out already: after the shot its gun comes back.
            g_throwOld[client] = EntIndexToEntRef(OrderGunOver(weapon));
        }
        // The game refuses a change to the weapon in the hands.
        if (weapon == -1 || (held != weapon && MeasureSwitch(client, weapon) == -1))
        {
            ThrowEnd(client, weapon == -1 ? "none_held" : "no_switch");
            return true;
        }
        g_throwWeapon[client] = EntIndexToEntRef(weapon);
        g_throwSince[client] = GetGameTime();
        g_throwReleased[client] = false;
        g_throwState[client] = THROW_DRAW;
    }
    if (g_throwState[client] == THROW_DRAW)
    {
        g_throwArcs[client] = count;
        for (int i = 0; i < count; i++)
        {
            for (int k = 0; k < 4; k++)
            {
                g_throwArc[client][i][k] = arcs[i][k];
            }
        }
        g_throwSpeed[client] = speed;
        g_throwGravity[client] = gravity;
    }
    return true;
}

// Whether nothing of the world stands in the way of arc `index` from `eye` to its target.
bool ThrowClear(int client, int index, const float eye[3])
{
    float view[3];
    float forth[3];
    view[0] = g_throwArc[client][index][0];
    view[1] = g_throwArc[client][index][1];
    GetAngleVectors(view, forth, NULL_VECTOR, NULL_VECTOR);
    float from[3];
    from = eye;
    for (int i = 0; i <= THROW_SEGMENTS; i++)
    {
        float t = g_throwArc[client][index][3] * float(i) / float(THROW_SEGMENTS);
        float to[3];
        for (int k = 0; k < 3; k++)
        {
            to[k] = eye[k] + forth[k] * (THROW_FORWARD + g_throwSpeed[client] * t);
        }
        to[2] -= 0.5 * g_throwGravity[client] * t * t;
        Handle trace = TR_TraceRayFilterEx(from, to, MASK_SOLID, RayType_EndPoint, TraceSkipPlayers);
        bool hit = TR_DidHit(trace);
        delete trace;
        if (hit)
        {
            return false;
        }
        from = to;
    }
    return true;
}

public bool TraceSkipPlayers(int entity, int mask)
{
    return entity == 0 || entity > MaxClients;
}

// The game's grenade_thrown event of `client`.
void ThrowReleased(int client)
{
    if (client > 0 && g_throwState[client] >= THROW_HOLD)
    {
        g_throwReleased[client] = true;
    }
}

// One user command of a launcher shot with the view on its line: presses until the round leaves the tube.
bool LauncherStep(int client, int weapon, float now, const float view[3], const float eye[3], int &buttons)
{
    if (g_throwPin[client])
    {
        if (now - g_throwSince[client] >= THROW_ROCKET_SECONDS)
        {
            ThrowEnd(client, "fired");
        }
        return true;
    }
    if (weapon != INVALID_ENT_REFERENCE && MeasureClip(weapon) > 0)
    {
        if (now - g_throwSince[client] > THROW_DRAW_SECONDS)
        {
            ThrowEnd(client, "no_shot");
            return true;
        }
        // Taps: the launcher takes a new press only, and none before its draw is over.
        if (GetGameTickCount() % 4 < 2)
        {
            buttons |= INS_ATTACK1;
        }
        return true;
    }
    g_throwPin[client] = true;
    g_throwSince[client] = now;
    LogToGame("mapgen_puppet throw uid=%d kind=launcher result=shot pitch=%.2f yaw=%.2f eye=%.1f,%.1f,%.1f t=%.2f",
        GetClientUserId(client), view[0], view[1], eye[0], eye[1], eye[2], RoundTime());
    return true;
}

// One user command of a throw: turns `view` and sets `buttons`. True while the puppet throws; it then stands still and
// upright and does nothing else with its hands.
bool ThrowStep(int client, const float eye[3], float view[3], int &buttons)
{
    if (g_throwState[client] == THROW_NONE)
    {
        return false;
    }
    float now = GetGameTime();
    int weapon = EntRefToEntIndex(g_throwWeapon[client]);
    if (g_throwState[client] == THROW_DRAW)
    {
        if (weapon == INVALID_ENT_REFERENCE || now - g_throwSince[client] > THROW_DRAW_SECONDS)
        {
            ThrowEnd(client, weapon == INVALID_ENT_REFERENCE ? "grenade_gone" : "not_drawn");
            return true;
        }
        if (g_throwKind[client] == THROW_LAUNCHER && GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") == weapon)
        {
            if (!MeasureRackReady(client, weapon))
            {
                // Its draw and its reload take as long as the game says: the limit counts from their end.
                g_throwSince[client] = now;
            }
            else if (MeasureClip(weapon) == 0)
            {
                // Taps: the game takes the key only when the player's hands are free too.
                buttons |= GetGameTickCount() % 4 < 2 ? INS_RELOAD : 0;
            }
        }
        int arc = 0;
        while (arc < g_throwArcs[client] && !ThrowClear(client, arc, eye))
        {
            arc++;
        }
        // While it still slides, an arc may be blocked that is clear from where it stops.
        bool blocked = arc == g_throwArcs[client];
        arc = blocked ? 0 : arc;
        float step = TurnStep(client, GetTickInterval());
        view[0] = TurnToward(view[0], g_throwArc[client][arc][0], step);
        view[1] = TurnToward(view[1], g_throwArc[client][arc][1], step);
        view[2] = 0.0;
        float velocity[3];
        GetEntPropVector(client, Prop_Data, "m_vecVelocity", velocity);
        if (GetVectorLength(velocity) > THROW_STILL_SPEED || !MeasureRackReady(client, weapon)
            || (g_throwKind[client] == THROW_LAUNCHER && MeasureClip(weapon) == 0)
            || GetEntProp(client, Prop_Send, "m_iCurrentStance") != 0)
        {
            return true;
        }
        if (blocked)
        {
            ThrowEnd(client, "no_clear_arc");
            return true;
        }
        if (FloatAbs(view[0] - g_throwArc[client][arc][0]) > THROW_AIM_DEGREES
            || FloatAbs(TurnToward(0.0, g_throwArc[client][arc][1] - view[1], 180.0)) > THROW_AIM_DEGREES)
        {
            return true;
        }
        // A round leaves along the view of the command before (`g_cmdAim`), so a launcher waits until that is on the line.
        if (g_throwKind[client] == THROW_LAUNCHER && (FloatAbs(view[0] - g_cmdAim[client][0]) > THROW_AIM_DEGREES
            || FloatAbs(TurnToward(0.0, view[1] - g_cmdAim[client][1], 180.0)) > THROW_AIM_DEGREES))
        {
            return true;
        }
        g_throwView[client] = view;
        g_throwCook[client] = g_throwArc[client][arc][2];
        g_throwSince[client] = now;
        g_throwState[client] = THROW_HOLD;
        g_throwPin[client] = false;
        g_throwUsed[client] = arc;
        buttons |= INS_ATTACK1;
        return true;
    }
    view = g_throwView[client];
    // The game reports a charge as a thrown grenade too, but its thrower keeps the trigger (`THROW_CHARGE` below).
    if (g_throwReleased[client] && g_throwKind[client] != THROW_CHARGE)
    {
        ThrowEnd(client, "thrown");
        return true;
    }
    if (g_throwState[client] == THROW_HOLD && g_throwKind[client] == THROW_LAUNCHER)
    {
        return LauncherStep(client, weapon, now, view, eye, buttons);
    }
    if (g_throwState[client] == THROW_HOLD && g_throwKind[client] == THROW_CHARGE)
    {
        // A charge has no pin: it leaves the hand 0.94 s after the press. A longer press could reach its trigger.
        if (ChargeOwned(client) != -1)
        {
            // From here on the puppet walks again. Its gun comes back when the trigger is ready.
            LogToGame("mapgen_puppet throw uid=%d kind=c4 result=thrown t=%.2f", GetClientUserId(client), RoundTime());
            ThrowReset(client);
            g_chargeOld[client] = g_throwOld[client];
            g_chargeSince[client] = now;
            g_chargeThrown[client] = now;
            g_chargePull[client] = false;
            return true;
        }
        if (now - g_throwSince[client] > THROW_DRAW_SECONDS)
        {
            ThrowEnd(client, "no_release");
            return true;
        }
        if (GetGameTickCount() % 4 < 2)
        {
            buttons |= INS_ATTACK1;
        }
        return true;
    }
    if (g_throwState[client] == THROW_HOLD)
    {
        if (!g_throwPin[client])
        {
            // The game takes the press only when the draw is over, which `m_flNextPrimaryAttack` does not show. The
            // cook counts from there.
            if (weapon == INVALID_ENT_REFERENCE || now - g_throwSince[client] > THROW_DRAW_SECONDS)
            {
                ThrowEnd(client, weapon == INVALID_ENT_REFERENCE ? "grenade_gone" : "no_pin");
                return true;
            }
            buttons |= INS_ATTACK1;
            if (GetEntProp(weapon, Prop_Send, "m_bPinPulled") == 0)
            {
                return true;
            }
            g_throwPin[client] = true;
            g_throwSince[client] = now;
            LogToGame("mapgen_puppet throw uid=%d kind=%s result=pin arc=%d pitch=%.2f yaw=%.2f cook=%.2f eye=%.1f,%.1f,%.1f t=%.2f",
                GetClientUserId(client), THROW_KINDS[g_throwKind[client]], g_throwUsed[client], view[0], view[1],
                g_throwCook[client], eye[0], eye[1], eye[2], RoundTime());
            return true;
        }
        if (now - g_throwSince[client] < g_throwCook[client])
        {
            buttons |= INS_ATTACK1;
            return true;
        }
        g_throwSince[client] = now;
        g_throwState[client] = THROW_LET_GO;
        return true;
    }
    if (now - g_throwSince[client] > THROW_RELEASE_SECONDS)
    {
        ThrowEnd(client, "no_release");
    }
    return true;
}
