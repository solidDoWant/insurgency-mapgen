// The orders of an intent for the body and the gun: included by mapgen_puppet.sp.
//
// `lean` (-1 left, 1 right) holds the lean key. `fire_mode` (semi, burst or auto) taps the fire-mode button until the
// gun in the hands is in that mode; a gun without the mode keeps its own. `weapon_switch` changes between the primary and
// the secondary, and `switch` between the launcher and the gun that was in the hands before it: one change for each
// order, however many answers it stands for. Prone is the command's stance.
//
// A `speed` above the run speed is a sprint, as in the simulator (`mapgen.sim.jaxmotor`): not with an order to fire, a
// primitive or another stance. `slide` presses crouch once the sprint has lasted long enough. `view_change` (yaw and
// pitch up, in degrees) turns the view by that much over one decision step, in place of the plugin's own turn to the aim
// target. `aim_heights` (standing, crouched, prone) moves the aim to that height above the target's feet.

// The game's numbers of the fire modes (m_iActiveFiremode), and the names of the wire in that order.
char ORDER_MODES[][] = {"semi", "burst", "auto"};
#define ORDER_MODE_NONE -1
// A gun has at most three modes, so two taps reach each of them, and they bring a gun with two back to its own.
#define ORDER_MODE_TAPS 2
// The bit of m_iPlayerFlags that a deployed bipod sets, and the seconds between two presses of its key.
#define ORDER_BIPOD_FLAG (1 << 1)
#define ORDER_BIPOD_WAIT 1.0
#define ORDER_SLOT_PRIMARY 0
#define ORDER_SLOT_SECONDARY 1
// A sprint this long can slide, and the crouch key is held for as long as a slide runs (`mapgen.sim.jaxmotor`).
#define ORDER_SLIDE_AFTER 1.5
#define ORDER_SLIDE_SECONDS 0.531

int g_orderLean[MAXPLAYERS + 1];
int g_orderMode[MAXPLAYERS + 1];
bool g_orderBipod[MAXPLAYERS + 1];
float g_orderBipodAt[MAXPLAYERS + 1];
float g_orderPeek[MAXPLAYERS + 1] = {PEEK_HOLD, ...};
int g_orderTaps[MAXPLAYERS + 1];
int g_orderTapped[MAXPLAYERS + 1];
bool g_orderTapDown[MAXPLAYERS + 1];
int g_orderBefore[MAXPLAYERS + 1];
bool g_orderSwapped[MAXPLAYERS + 1];
bool g_orderTubed[MAXPLAYERS + 1];
bool g_orderSlide[MAXPLAYERS + 1];
float g_orderSlideUntil[MAXPLAYERS + 1];
float g_orderSprintSince[MAXPLAYERS + 1];
bool g_orderTurns[MAXPLAYERS + 1];
float g_orderTurn[MAXPLAYERS + 1][2];
// The aim error in the view of a puppet that turns its own view: yaw and pitch (up) in degrees.
float g_orderError[MAXPLAYERS + 1][2];
float g_orderTurnUntil[MAXPLAYERS + 1];
bool g_orderAims[MAXPLAYERS + 1];
float g_orderHeights[MAXPLAYERS + 1][3];

void OrderErrorForget(int client)
{
    g_orderError[client][0] = 0.0;
    g_orderError[client][1] = 0.0;
}

// Takes the aim error out of `view`: what is left is the view that the policy ordered and is told of.
void OrderErrorOut(int client, float view[3])
{
    view[1] = WrapAngle(view[1] - g_orderError[client][0]);
    // Source pitch grows downward and the error's pitch upward.
    view[0] = view[0] + g_orderError[client][1];
}

// Puts the aim error into `view`, which the bullets follow. The simulator puts it on the bullets alone.
void OrderErrorIn(int client, float errorYaw, float errorPitch, float view[3])
{
    g_orderError[client][0] = errorYaw;
    g_orderError[client][1] = errorPitch;
    view[1] = WrapAngle(view[1] + errorYaw);
    view[0] = view[0] - errorPitch;
}

void OrdersReset(int client)
{
    g_orderLean[client] = 0;
    g_orderMode[client] = ORDER_MODE_NONE;
    g_orderTaps[client] = 0;
    g_orderTapped[client] = INVALID_ENT_REFERENCE;
    g_orderTapDown[client] = false;
    g_orderBefore[client] = INVALID_ENT_REFERENCE;
    g_orderSwapped[client] = false;
    g_orderTubed[client] = false;
    g_orderSlide[client] = false;
    g_orderSlideUntil[client] = 0.0;
    g_orderSprintSince[client] = -1.0;
    g_orderTurns[client] = false;
    OrderErrorForget(client);
    g_orderAims[client] = false;
}

// Reads the orders out of an intent; false when one is malformed.
bool ReadOrders(JSONObject intent, int client)
{
    int lean = intent.HasKey("lean") ? intent.GetInt("lean") : 0;
    int mode = ORDER_MODE_NONE;
    if (intent.HasKey("fire_mode"))
    {
        char name[8];
        intent.GetString("fire_mode", name, sizeof(name));
        mode = IndexOf(name, ORDER_MODES, sizeof(ORDER_MODES));
        if (mode < 0)
        {
            return false;
        }
    }
    if (lean < -1 || lean > 1)
    {
        return false;
    }
    float turn[3], heights[3];
    bool turns, aims;
    if (!ReadOptionalVector(intent, "view_change", turn, turns) || !ReadOptionalVector(intent, "aim_heights", heights, aims))
    {
        return false;
    }
    g_orderTurns[client] = turns;
    g_orderTurnUntil[client] = GetGameTime() + DECISION_STEP;
    g_orderTurn[client][0] = turn[0];
    g_orderTurn[client][1] = turn[1];
    g_orderAims[client] = aims;
    g_orderHeights[client] = heights;
    g_orderPeek[client] = intent.HasKey("primitive_hold") ? intent.GetFloat("primitive_hold") : PEEK_HOLD;
    g_orderBipod[client] = intent.HasKey("bipod") && intent.GetBool("bipod");
    g_orderSlide[client] = intent.HasKey("slide") && intent.GetBool("slide");
    g_orderLean[client] = lean;
    if (mode != g_orderMode[client])
    {
        g_orderMode[client] = mode;
        g_orderTaps[client] = 0;
    }
    // An order of the policy can stand for many answers, and it is one change: the next one needs an answer without it.
    bool swap = intent.HasKey("weapon_switch") && intent.GetBool("weapon_switch");
    bool tube = intent.HasKey("switch") && intent.GetBool("switch");
    g_orderSwapped[client] = swap && (g_orderSwapped[client] || OrderSwap(client, false));
    g_orderTubed[client] = tube && (g_orderTubed[client] || OrderSwap(client, true));
    return true;
}

// The launchers of the server's theater. An underbarrel launcher is a weapon of its own, which its upgrade gives.
char ORDER_LAUNCHERS[] = " weapon_rpg7 weapon_at4 weapon_m79 weapon_m203_he weapon_m203_smoke weapon_m203_incid weapon_rifle_grenade ";

bool OrderIsLauncher(int weapon)
{
    char name[66];
    GetEntityClassname(weapon, name, 64);
    Format(name, sizeof(name), " %s ", name);
    return StrContains(ORDER_LAUNCHERS, name) != -1;
}

// The first launcher that `client` holds, loaded or empty, or -1.
int OrderLauncherFind(int client)
{
    int slots = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
    for (int i = 0; i < slots; i++)
    {
        int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", i);
        if (weapon > 0 && IsValidEntity(weapon) && OrderIsLauncher(weapon))
        {
            return weapon;
        }
    }
    return -1;
}

// Takes the other gun out: with `launcher` the launcher or the gun before it, else the secondary or the primary.
// False while the hands are busy, so that the order waits. A launcher that has fired its round is not busy: the game puts
// it away in the next command, 0.7 to 1.7 s before it could fire again.
bool OrderSwap(int client, bool launcher)
{
    int held = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (g_throwState[client] != THROW_NONE || held <= 0 || !IsValidEntity(held))
    {
        return false;
    }
    bool spent = OrderIsLauncher(held) && MeasureClip(held) == 0 && !InReload(held);
    if (!spent && !WeaponReady(held))
    {
        return false;
    }
    int primary = GetPlayerWeaponSlot(client, ORDER_SLOT_PRIMARY);
    int to = held == primary ? GetPlayerWeaponSlot(client, ORDER_SLOT_SECONDARY) : primary;
    if (launcher)
    {
        int before = EntRefToEntIndex(g_orderBefore[client]);
        // By its class and not by its rounds: the launcher in the hands is empty after its shot.
        to = !OrderIsLauncher(held) ? OrderLauncherFind(client) : before != INVALID_ENT_REFERENCE ? before : primary;
    }
    if (to <= 0 || to == held)
    {
        LogToGame("mapgen_puppet order uid=%d switch=%s result=none_held", GetClientUserId(client), launcher ? "launcher" : "gun");
        return true;
    }
    g_orderBefore[client] = EntIndexToEntRef(held);
    bool done = MeasureSwitch(client, to) != -1;
    char name[64];
    GetEntityClassname(to, name, sizeof(name));
    LogToGame("mapgen_puppet order uid=%d switch=%s weapon=%s result=%s", GetClientUserId(client), launcher ? "launcher" : "gun", name,
        done ? "drawn" : "refused");
    return true;
}

// The bipod key of this command: one press when the bipod is up and ordered down, or down and no longer ordered. The key
// toggles, and the bipod takes time to move, so the next press waits. The game refuses it where the gun has no rest.
int OrderBipodKey(int client)
{
    bool down = (GetEntProp(client, Prop_Send, "m_iPlayerFlags") & ORDER_BIPOD_FLAG) != 0;
    float now = GetGameTime();
    if (down == g_orderBipod[client] || now < g_orderBipodAt[client])
    {
        return 0;
    }
    g_orderBipodAt[client] = now + ORDER_BIPOD_WAIT;
    return INS_BIPOD;
}

// The lean key of this command. A prone player does not lean.
int OrderLeanKey(int client, bool prone)
{
    if (prone || g_orderLean[client] == 0)
    {
        return 0;
    }
    return g_orderLean[client] < 0 ? INS_LEAN_LEFT : INS_LEAN_RIGHT;
}

// Whether the gun must still change its mode; the button is tapped every second command, in place of the trigger.
bool OrderModeStep(int client, int weapon, int &buttons)
{
    if (g_orderMode[client] == ORDER_MODE_NONE || !HasEntProp(weapon, Prop_Send, "m_iActiveFiremode"))
    {
        return false;
    }
    int ref = EntIndexToEntRef(weapon);
    if (g_orderTapped[client] != ref)
    {
        g_orderTapped[client] = ref;
        g_orderTaps[client] = 0;
    }
    if (GetEntProp(weapon, Prop_Send, "m_iActiveFiremode") == g_orderMode[client] || g_orderTaps[client] >= ORDER_MODE_TAPS)
    {
        g_orderTapDown[client] = false;
        return false;
    }
    if (!g_orderTapDown[client] && WeaponReady(weapon) && !InReload(weapon))
    {
        buttons |= INS_FIREMODE;
        g_orderTapDown[client] = true;
        g_orderTaps[client]++;
    }
    else
    {
        g_orderTapDown[client] = false;
    }
    return true;
}

// Whether the intent orders a sprint.
bool OrderSprints(int client)
{
    return g_hasIntent[client] && g_intentSpeed[client] > g_sprintSpeed.FloatValue && !g_intentFire[client] && !g_intentCrouch[client]
        && g_intentPrimitive[client] == PRIMITIVE_NONE && g_stance[client] != STANCE_PRONE;
}

// The sprint and slide keys of this command. `ahead`: the forward key is down, without which the game does not sprint.
int OrderRunButtons(int client, bool ahead)
{
    float now = GetGameTime();
    if (now < g_orderSlideUntil[client])
    {
        return INS_DUCK;
    }
    if (!ahead || !OrderSprints(client))
    {
        g_orderSprintSince[client] = -1.0;
        return 0;
    }
    if (g_orderSprintSince[client] < 0.0)
    {
        g_orderSprintSince[client] = now;
    }
    if (g_orderSlide[client] && now - g_orderSprintSince[client] >= ORDER_SLIDE_AFTER)
    {
        g_orderSlideUntil[client] = now + ORDER_SLIDE_SECONDS;
        g_orderSprintSince[client] = -1.0;
        return INS_DUCK;
    }
    return INS_SPRINT;
}

// Turns the view by this tick's part of the ordered change, at most `step` degrees on each axis. A late answer finds the
// view where the last order ends.
void OrderTurnStep(int client, float step, float tick, float view[3])
{
    if (GetGameTime() >= g_orderTurnUntil[client] - 0.0001)
    {
        return;
    }
    float share = tick / DECISION_STEP;
    view[1] = WrapAngle(view[1] + Clamp(g_orderTurn[client][0] * share, -step, step));
    // Source pitch grows downward; the order's pitch is upward, as in the simulator.
    view[0] = Clamp(view[0] - Clamp(g_orderTurn[client][1] * share, -step, step), -PITCH_LIMIT, PITCH_LIMIT);
    view[2] = 0.0;
}

// Moves the aim point from the target's eye to the ordered height for its stance.
void OrderAimHeight(int client, int other, float target[3])
{
    if (!g_orderAims[client])
    {
        return;
    }
    float eye[3], feet[3];
    GetClientEyePosition(other, eye);
    GetClientAbsOrigin(other, feet);
    int stance = GetEntProp(other, Prop_Send, "m_iCurrentStance");
    target[2] += g_orderHeights[client][stance < 0 || stance > 2 ? 0 : stance] - (eye[2] - feet[2]);
}
