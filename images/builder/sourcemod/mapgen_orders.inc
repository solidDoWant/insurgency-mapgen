// The orders of an intent for the body and the gun: included by mapgen_puppet.sp.
//
// `lean` (-1 left, 1 right) holds the lean key. `fire_mode` (semi, burst or auto) taps the fire-mode button until the
// gun in the hands is in that mode; a gun without the mode keeps its own. `weapon_switch` changes between the primary and
// the secondary, and `switch` between the launcher and the gun that was in the hands before it: one change for each
// answer that asks for it, none while the last one still runs. Prone is the command's stance.

// The game's numbers of the fire modes (m_iActiveFiremode), and the names of the wire in that order.
char ORDER_MODES[][] = {"semi", "burst", "auto"};
#define ORDER_MODE_NONE -1
// A gun has at most three modes, so two taps reach each of them, and they bring a gun with two back to its own.
#define ORDER_MODE_TAPS 2
#define ORDER_SLOT_PRIMARY 0
#define ORDER_SLOT_SECONDARY 1

int g_orderLean[MAXPLAYERS + 1];
int g_orderMode[MAXPLAYERS + 1];
int g_orderTaps[MAXPLAYERS + 1];
int g_orderTapped[MAXPLAYERS + 1];
bool g_orderTapDown[MAXPLAYERS + 1];
int g_orderBefore[MAXPLAYERS + 1];

void OrdersReset(int client)
{
    g_orderLean[client] = 0;
    g_orderMode[client] = ORDER_MODE_NONE;
    g_orderTaps[client] = 0;
    g_orderTapped[client] = INVALID_ENT_REFERENCE;
    g_orderTapDown[client] = false;
    g_orderBefore[client] = INVALID_ENT_REFERENCE;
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
    g_orderLean[client] = lean;
    if (mode != g_orderMode[client])
    {
        g_orderMode[client] = mode;
        g_orderTaps[client] = 0;
    }
    if (intent.HasKey("weapon_switch") && intent.GetBool("weapon_switch"))
    {
        OrderSwap(client, false);
    }
    if (intent.HasKey("switch") && intent.GetBool("switch"))
    {
        OrderSwap(client, true);
    }
    return true;
}

// Takes the other gun out: with `launcher` the launcher or the gun before it, else the secondary or the primary.
void OrderSwap(int client, bool launcher)
{
    int held = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (g_throwState[client] != THROW_NONE || held <= 0 || !IsValidEntity(held) || !WeaponReady(held))
    {
        return;
    }
    int primary = GetPlayerWeaponSlot(client, ORDER_SLOT_PRIMARY);
    int to = held == primary ? GetPlayerWeaponSlot(client, ORDER_SLOT_SECONDARY) : primary;
    if (launcher)
    {
        int tube = ThrowFind(client, THROW_LAUNCHER);
        int before = EntRefToEntIndex(g_orderBefore[client]);
        to = held != tube ? tube : before != INVALID_ENT_REFERENCE ? before : primary;
    }
    if (to <= 0 || to == held)
    {
        LogToGame("mapgen_puppet order uid=%d switch=%s result=none_held", GetClientUserId(client), launcher ? "launcher" : "gun");
        return;
    }
    g_orderBefore[client] = EntIndexToEntRef(held);
    bool done = MeasureSwitch(client, to) != -1;
    char name[64];
    GetEntityClassname(to, name, sizeof(name));
    LogToGame("mapgen_puppet order uid=%d switch=%s weapon=%s result=%s", GetClientUserId(client), launcher ? "launcher" : "gun", name,
        done ? "drawn" : "refused");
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
