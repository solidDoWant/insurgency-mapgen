// The orders of an intent for the body and the gun: included by mapgen_puppet.sp.
//
// `lean` (-1 left, 1 right) holds the lean key. `fire_mode` (semi, burst, auto or own) taps the fire-mode button until the
// gun in the hands is in that mode; a gun without the mode keeps its own. `own` is the mode that the gun starts in.
// `weapon_place` takes out the gun at that place of the gun list (0 the primary, 1 the secondary), and `switch` changes
// between the launcher and the gun that was in the hands before it: one change for each order, however many answers it
// stands for. `knife` takes out the weapon of the melee slot: one change for each order as well. With it in the hands,
// `fire` strikes and `weapon_place` goes back to a gun. Prone is the command's stance.
// `detonate` sets the charge of the puppet off, `plant` puts its C4 on the surface in its view, and `take_back` takes the
// lying charge back into the kit (`mapgen_throw.inc`).
//
// `jump` holds the jump key for as long as the answers ask for it. The game takes one press as one jump and wants the key
// up before the next, as the simulator does, so an order that stands is one jump. The game itself refuses a jump that
// starts crouched, prone, in the air or less than a second after the last one. A puppet whose intent has the field, true or
// false, jumps by order only: the stuck recovery then steps aside without a jump.
//
// `sights` holds the aim button while a gun is in the hands. A sprint or a slide by order lets go of it, as in
// the simulator: in the game no sprint starts while the button is down. With a grenade in the hands that button is a throw.
//
// `siderail` keeps the flashlight or the laser of the gun in the hands on, and `night_vision` the goggles: on for as long as
// the answers ask for it, off without the order. Only the policy decides this; the plugin never looks at the light of a place.
//
// A `speed` above the run speed is a sprint, as in the simulator (`mapgen.sim.jaxmotor`): not with an order to fire, a
// primitive or another stance. `slide` presses crouch once the sprint has lasted long enough. `view_change` (yaw and
// pitch up, in degrees) turns the view by that much over one decision step, in place of the plugin's own turn to the aim
// target. `fire_along_view` lets an order to fire go along the view, whatever is there: the intent then has no aim target, so
// the view waits for no reaction time and no shot needs an enemy in sight. A teammate in the line still holds the shot.
// `aim_heights` (standing, crouched, prone) moves the aim to that height above the target's feet.

// The game's numbers of the fire modes (m_iActiveFiremode), and the names of the wire in that order.
char ORDER_MODES[][] = {"semi", "burst", "auto", "own"};
#define ORDER_MODE_OWN 3
#define ORDER_MODE_NONE -1
// A gun has at most three modes, so two taps reach each of them, and they bring a gun with two back to its own.
#define ORDER_MODE_TAPS 2
// The bit of m_iPlayerFlags that a deployed bipod sets.
#define ORDER_BIPOD_FLAG (1 << 1)
// The bit that a sprint sets.
#define ORDER_SPRINT_FLAG (1 << 2)
// The seconds between two presses of the bipod key.
#define ORDER_BIPOD_WAIT 1.0
#define ORDER_SLOT_PRIMARY 0
#define ORDER_SLOT_SECONDARY 1
#define ORDER_SLOT_MELEE 2
// In the place of a gun: the launcher, or the gun before it.
#define ORDER_PLACE_LAUNCHER -1
// In the place of a gun: the weapon of the melee slot.
#define ORDER_PLACE_KNIFE -2
// A sprint this long can slide, and the crouch key is held for as long as a slide runs with the stock theater
// (`mapgen.sim.jaxmotor`). With the TUG theater a slide runs 0.1 s longer. Letting go of the key does not end it: measured,
// one command with the key slides the whole way.
#define ORDER_SLIDE_AFTER 1.2
#define ORDER_SLIDE_SECONDS 0.531
// The key of the light or laser of a gun, and that of the goggles (server_srv.so, sha256 as for the lean buttons). When the
// first goes down, CINSWeapon::ItemPostFrame (0x2fdf3f) switches the light or laser, or takes out the launcher under the
// barrel of a gun without either. When the second goes down, CINSPlayer::HandleGearInteraction (0x286910) switches the item
// in the accessory slot. Both switch in the tick of the press.
#define INS_SIDERAIL (1 << 22)
#define INS_NIGHT_VISION (1 << 28)
#define ORDER_LIGHT 0
#define ORDER_GOGGLES 1
#define ORDER_SWITCHES 2
// The seconds between two presses of such a key: the game can refuse one, for example while the gun is drawn.
#define ORDER_SWITCH_WAIT 0.25
// The seconds between two searches for the goggles of a player that has none.
#define ORDER_GOGGLES_WAIT 1.0
// Not a button of the game: the crouch key of a slide in the key lines.
#define ORDER_SLIDE_KEY (1 << 30)
#define ORDER_KEY_COUNT 14

int g_orderLean[MAXPLAYERS + 1];
int g_orderKeyHeld[MAXPLAYERS + 1][ORDER_KEY_COUNT];
int g_orderMode[MAXPLAYERS + 1];
bool g_orderBipod[MAXPLAYERS + 1];
float g_orderBipodAt[MAXPLAYERS + 1];
float g_orderPeek[MAXPLAYERS + 1] = {PEEK_HOLD, ...};
// The mode in which a puppet first had each gun in its hands, by the edict of the gun, and the gun it stands for.
int g_orderOwnMode[2049];
int g_orderOwnGun[2049] = {INVALID_ENT_REFERENCE, ...};
int g_orderTaps[MAXPLAYERS + 1];
int g_orderTapped[MAXPLAYERS + 1];
bool g_orderTapDown[MAXPLAYERS + 1];
int g_orderBefore[MAXPLAYERS + 1];
// The place that the last answer named, or -1: another place is a new order, without an answer in between.
int g_orderPlaced[MAXPLAYERS + 1] = {-1, ...};
// The place that is still to be taken out, or -1: an order lasts one decision, and the hands may be busy for longer.
int g_orderPlaceWaits[MAXPLAYERS + 1] = {-1, ...};
bool g_orderTubed[MAXPLAYERS + 1];
bool g_orderKnifed[MAXPLAYERS + 1];
bool g_orderSights[MAXPLAYERS + 1];
// The light or laser and the goggles: whether each is ordered on, and when its key may go down again.
bool g_orderSwitch[MAXPLAYERS + 1][ORDER_SWITCHES];
float g_orderSwitchAt[MAXPLAYERS + 1][ORDER_SWITCHES];
int g_orderGoggles[MAXPLAYERS + 1] = {INVALID_ENT_REFERENCE, ...};
bool g_orderJump[MAXPLAYERS + 1];
bool g_orderJumps[MAXPLAYERS + 1];
bool g_orderSlide[MAXPLAYERS + 1];
float g_orderSlideUntil[MAXPLAYERS + 1];
float g_orderSprintSince[MAXPLAYERS + 1];
bool g_orderTurns[MAXPLAYERS + 1];
float g_orderTurn[MAXPLAYERS + 1][2];
bool g_orderAlongView[MAXPLAYERS + 1];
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
    g_orderPlaced[client] = -1;
    g_orderPlaceWaits[client] = -1;
    g_orderTubed[client] = false;
    g_orderKnifed[client] = false;
    g_orderSights[client] = false;
    for (int s = 0; s < ORDER_SWITCHES; s++)
    {
        g_orderSwitch[client][s] = false;
        g_orderSwitchAt[client][s] = 0.0;
    }
    g_orderGoggles[client] = INVALID_ENT_REFERENCE;
    g_orderJump[client] = false;
    g_orderJumps[client] = false;
    g_orderSlide[client] = false;
    g_orderSlideUntil[client] = 0.0;
    g_orderSprintSince[client] = -1.0;
    g_orderTurns[client] = false;
    g_orderAlongView[client] = false;
    OrderErrorForget(client);
    g_orderAims[client] = false;
    for (int k = 0; k < ORDER_KEY_COUNT; k++)
    {
        g_orderKeyHeld[client][k] = 0;
    }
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
    g_orderAlongView[client] = intent.HasKey("fire_along_view") && intent.GetBool("fire_along_view");
    g_orderTurnUntil[client] = GetGameTime() + DECISION_STEP;
    g_orderTurn[client][0] = turn[0];
    g_orderTurn[client][1] = turn[1];
    g_orderAims[client] = aims;
    g_orderHeights[client] = heights;
    g_orderPeek[client] = intent.HasKey("primitive_hold") ? intent.GetFloat("primitive_hold") : PEEK_HOLD;
    g_orderBipod[client] = intent.HasKey("bipod") && intent.GetBool("bipod");
    g_orderSights[client] = intent.HasKey("sights") && intent.GetBool("sights");
    g_orderSwitch[client][ORDER_LIGHT] = intent.HasKey("siderail") && intent.GetBool("siderail");
    g_orderSwitch[client][ORDER_GOGGLES] = intent.HasKey("night_vision") && intent.GetBool("night_vision");
    g_orderJumps[client] = intent.HasKey("jump");
    g_orderJump[client] = g_orderJumps[client] && intent.GetBool("jump");
    g_orderSlide[client] = intent.HasKey("slide") && intent.GetBool("slide");
    g_orderLean[client] = lean;
    if (mode != g_orderMode[client])
    {
        g_orderMode[client] = mode;
        g_orderTaps[client] = 0;
    }
    // An order of the policy can stand for many answers, and it is one change: the next one needs an answer without it.
    int place = intent.HasKey("weapon_place") ? intent.GetInt("weapon_place") : -1;
    if (intent.HasKey("detonate") && intent.GetBool("detonate"))
    {
        ChargeOrder(client);
    }
    if (intent.HasKey("plant") && intent.GetBool("plant"))
    {
        PlantOrder(client);
    }
    if (intent.HasKey("take_back") && intent.GetBool("take_back"))
    {
        TakeBackOrder(client);
    }
    bool tube = intent.HasKey("switch") && intent.GetBool("switch");
    if (place >= 0 && place != g_orderPlaced[client])
    {
        g_orderPlaceWaits[client] = place;
    }
    g_orderPlaced[client] = place;
    if (g_orderPlaceWaits[client] >= 0 && OrderSwap(client, g_orderPlaceWaits[client]))
    {
        g_orderPlaceWaits[client] = -1;
    }
    g_orderTubed[client] = tube && (g_orderTubed[client] || OrderSwap(client, ORDER_PLACE_LAUNCHER));
    bool knife = intent.HasKey("knife") && intent.GetBool("knife");
    g_orderKnifed[client] = knife && (g_orderKnifed[client] || OrderSwap(client, ORDER_PLACE_KNIFE));
    return true;
}

// The classnames of the theater's launchers, each between two spaces. The brain's answers name them (`launchers`), so
// that another theater needs no other plugin. An underbarrel launcher is a weapon of its own, which its upgrade gives:
// it is put away by the change to the gun that was in the hands before it.
char g_orderLaunchers[1024];
bool g_orderLaunchersAsked;

// Keeps the launchers that the brain's answer names. The first answer with them counts until the plugin loads again.
void OrderReadLaunchers(JSONObject answer)
{
    if (g_orderLaunchers[0] != '\0' || !answer.HasKey("launchers"))
    {
        return;
    }
    JSONArray names = view_as<JSONArray>(answer.Get("launchers"));
    if (names == null)
    {
        return;
    }
    OrderKeepNames(names, g_orderLaunchers, sizeof(g_orderLaunchers));
    delete names;
}

// Logs the explosives that the puppet carries, once a life and again at each change: grenades and charges as
// `classname:count`, launchers as `classname:loaded+spare`, or `none`. The observations have only the counts by kind.
void CarriedLog(int client)
{
    char items[sizeof(g_carried[])];
    char name[64];
    int slots = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
    for (int i = 0; i < slots; i++)
    {
        int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", i);
        if (weapon <= 0 || !IsValidEntity(weapon))
        {
            continue;
        }
        GetEntityClassname(weapon, name, sizeof(name));
        if (ThrowNamed(g_orderLaunchers, name))
        {
            Format(items, sizeof(items), "%s %s:%d+%d", items, name, MeasureClip(weapon), SpareMagazines(client, weapon));
            continue;
        }
        for (int kind = 0; kind < THROW_LAUNCHER; kind++)
        {
            if (ThrowIsKind(name, kind))
            {
                Format(items, sizeof(items), "%s %s:%d", items, name, MeasureReserve(client, weapon));
                break;
            }
        }
    }
    if (items[0] == '\0')
    {
        strcopy(items, sizeof(items), " none");
    }
    if (!StrEqual(items, g_carried[client]))
    {
        strcopy(g_carried[client], sizeof(g_carried[]), items);
        LogToGame("mapgen_puppet carries uid=%d t=%.2f items=%s", GetClientUserId(client), RoundTime(), items[1]);
    }
}

// Writes the classnames of `names` to `list`, each between two spaces.
void OrderKeepNames(JSONArray names, char[] list, int size)
{
    char name[64];
    strcopy(list, size, " ");
    for (int i = 0; i < names.Length; i++)
    {
        names.GetString(i, name, sizeof(name));
        if (strlen(list) + strlen(name) + 2 > size)
        {
            LogError("mapgen_puppet names: no room for %s and those after it", name);
            break;
        }
        StrCat(list, size, name);
        StrCat(list, size, " ");
    }
}

bool OrderIsLauncher(int weapon)
{
    if (g_orderLaunchers[0] == '\0' && !g_orderLaunchersAsked)
    {
        g_orderLaunchersAsked = true;
        LogError("mapgen_puppet launchers: the brain has named none, so every weapon counts as a gun");
    }
    char name[66];
    GetEntityClassname(weapon, name, 64);
    Format(name, sizeof(name), " %s ", name);
    return StrContains(g_orderLaunchers, name) != -1;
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

// CINSWeapon::GetParentWeapon: the gun over a launcher under the barrel.
Handle g_orderParentWeapon = null;

// The gun over `weapon` when that is a launcher under a barrel, a weapon of its own that names the gun as its parent; or -1.
int OrderGunOver(int weapon)
{
    return g_orderParentWeapon != null && HasEntProp(weapon, Prop_Send, "m_bFlashlightOn") ? SDKCall(g_orderParentWeapon, weapon) : -1;
}

bool OrderUnderBarrel(int weapon)
{
    return OrderGunOver(weapon) > 0;
}

// The first gun of `slot`, or -1. A launcher under a barrel sits in the slot of its rifle, and before it in the game's list
// when an earlier place of that list was free as the launcher came. The rifle is the gun then.
int OrderSlotGun(int client, int slot)
{
    int weapon = GetPlayerWeaponSlot(client, slot);
    int over = weapon > 0 ? OrderGunOver(weapon) : -1;
    return over > 0 ? over : weapon;
}

// The gun at `place` of the gun list, or -1. The list has the primary first, so a player without one has the secondary there.
int OrderGunAt(int client, int place)
{
    int primary = OrderSlotGun(client, ORDER_SLOT_PRIMARY);
    if (place == ORDER_SLOT_PRIMARY && primary > 0)
    {
        return primary;
    }
    return place > ORDER_SLOT_SECONDARY ? -1 : OrderSlotGun(client, ORDER_SLOT_SECONDARY);
}

// The place at which an order takes `weapon` out, or -1 when none does: a launcher, and a second gun of one slot.
int OrderPlaceOf(int client, int weapon)
{
    for (int place = ORDER_SLOT_PRIMARY; place <= ORDER_SLOT_SECONDARY; place++)
    {
        if (OrderGunAt(client, place) == weapon)
        {
            return place;
        }
    }
    return -1;
}

// Takes out the gun at `place`, or for ORDER_PLACE_LAUNCHER the launcher or the gun before it, or for ORDER_PLACE_KNIFE
// the weapon of the melee slot.
// False while the hands are busy, so that the order waits: in a throw, and with a launcher in it. From gun to gun nothing
// waits: the game changes at once in a reload, which stops and leaves the rounds in the gun as they were.
// A launcher that has fired its round is not busy: the game puts
// it away in the next command, 0.7 to 1.7 s before it could fire again.
bool OrderSwap(int client, int place)
{
    bool launcher = place == ORDER_PLACE_LAUNCHER;
    int held = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (g_throwState[client] != THROW_NONE || ChargeBusy(client) || held <= 0 || !IsValidEntity(held))
    {
        return false;
    }
    bool spent = OrderIsLauncher(held) && MeasureClip(held) == 0 && !InReload(held);
    if ((launcher || OrderIsLauncher(held)) && !spent && !WeaponReady(held))
    {
        return false;
    }
    bool knife = place == ORDER_PLACE_KNIFE;
    int to = OrderGunAt(client, place);
    if (knife)
    {
        to = GetPlayerWeaponSlot(client, ORDER_SLOT_MELEE);
    }
    else if (launcher)
    {
        int before = EntRefToEntIndex(g_orderBefore[client]);
        // By its class and not by its rounds: the launcher in the hands is empty after its shot.
        to = !OrderIsLauncher(held) ? OrderLauncherFind(client) : before != INVALID_ENT_REFERENCE ? before : OrderSlotGun(client, ORDER_SLOT_PRIMARY);
    }
    if (to <= 0 || to == held)
    {
        LogToGame("mapgen_puppet order uid=%d switch=%s result=%s", GetClientUserId(client),
            launcher ? "launcher" : knife ? "knife" : "gun", to == held ? "in_hand" : "none_held");
        return true;
    }
    g_orderBefore[client] = EntIndexToEntRef(held);
    bool done = MeasureSwitch(client, to) != -1;
    char name[64];
    GetEntityClassname(to, name, sizeof(name));
    LogToGame("mapgen_puppet order uid=%d switch=%s weapon=%s result=%s", GetClientUserId(client),
        launcher ? "launcher" : knife ? "knife" : "gun", name, done ? "drawn" : "refused");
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

Handle g_orderHasFlashlight = null;
Handle g_orderHasLaser = null;
Handle g_orderFlashlightOn = null;
Handle g_orderLaserOn = null;

Handle OrderWeaponCall(GameData conf, const char[] name, SDKType type = SDKType_Bool, SDKPassMethod pass = SDKPass_Plain)
{
    StartPrepSDKCall(SDKCall_Entity);
    if (!PrepSDKCall_SetFromConf(conf, SDKConf_Signature, name))
    {
        LogError("Could not prepare %s: the orders that ask it do nothing", name);
        return null;
    }
    PrepSDKCall_SetReturnInfo(type, pass);
    return EndPrepSDKCall();
}

// Prepares the game's own questions about the light of a gun. The game knows it by the ability of the gun's upgrades, so
// no upgrade is named here.
void OrdersPrepare(GameData conf)
{
    g_orderHasFlashlight = OrderWeaponCall(conf, "CINSWeapon::HasFlashlight");
    g_orderHasLaser = OrderWeaponCall(conf, "CINSWeapon::HasLasersights");
    g_orderFlashlightOn = OrderWeaponCall(conf, "CINSWeapon::IsFlashlightOn");
    g_orderLaserOn = OrderWeaponCall(conf, "CINSWeapon::IsLasersightsOn");
    g_orderParentWeapon = OrderWeaponCall(conf, "CINSWeapon::GetParentWeapon", SDKType_CBaseEntity, SDKPass_Pointer);
    g_throwAllowsPlant = OrderWeaponCall(conf, "CINSRemoteBase::AllowPlant");
}

// The key of the light or laser in this command: one press when it is not as ordered.
int OrderLightKey(int client)
{
    if (g_orderHasFlashlight == null || g_orderHasLaser == null || g_orderFlashlightOn == null || g_orderLaserOn == null
        || g_orderParentWeapon == null)
    {
        return 0;
    }
    int held = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    float now = GetGameTime();
    if (held <= 0 || !IsValidEntity(held) || !HasEntProp(held, Prop_Send, "m_bFlashlightOn") || now < g_orderSwitchAt[client][ORDER_LIGHT])
    {
        return 0;
    }
    // While the hands are busy (a draw or a reload), the game takes this key for the launcher under the barrel, also with a
    // gun that has a light: that would stop the reload. So the press waits until they are free.
    if (GetEntPropFloat(client, Prop_Send, "m_flNextAttack") > now)
    {
        return 0;
    }
    // With the launcher under a gun in the hands, the key switches the light of the gun. The game's answer for the laser is
    // that of the entity asked, so the gun is asked and not the launcher.
    int parent = SDKCall(g_orderParentWeapon, held);
    int gun = parent > 0 ? parent : held;
    bool light = SDKCall(g_orderHasFlashlight, gun);
    // Without a light and a laser the same key takes out the launcher under the barrel.
    if (!light && !SDKCall(g_orderHasLaser, gun))
    {
        return 0;
    }
    bool on = SDKCall(light ? g_orderFlashlightOn : g_orderLaserOn, gun);
    if (on == g_orderSwitch[client][ORDER_LIGHT])
    {
        return 0;
    }
    g_orderSwitchAt[client][ORDER_LIGHT] = now + ORDER_SWITCH_WAIT;
    return INS_SIDERAIL;
}

// The night vision goggles that `client` wears, or -1. The theater names the item and gives it the game's class of goggles.
int OrderGogglesFind(int client)
{
    int goggles = EntRefToEntIndex(g_orderGoggles[client]);
    if (goggles != INVALID_ENT_REFERENCE && GetEntPropEnt(goggles, Prop_Send, "m_hOwnerEntity") == client)
    {
        return goggles;
    }
    char name[32];
    int last = GetMaxEntities();
    for (int entity = MaxClients + 1; entity < last; entity++)
    {
        if (IsValidEntity(entity) && GetEntityNetClass(entity, name, sizeof(name)) && StrEqual(name, "CINSGearNVG")
            && GetEntPropEnt(entity, Prop_Send, "m_hOwnerEntity") == client)
        {
            g_orderGoggles[client] = EntIndexToEntRef(entity);
            return entity;
        }
    }
    g_orderGoggles[client] = INVALID_ENT_REFERENCE;
    return -1;
}

// The key of the goggles in this command: one press when they are not as ordered.
int OrderGogglesKey(int client)
{
    float now = GetGameTime();
    bool ordered = g_orderSwitch[client][ORDER_GOGGLES];
    // Goggles that no order has switched on are off, so nobody searches for them.
    if (now < g_orderSwitchAt[client][ORDER_GOGGLES] || (!ordered && g_orderGoggles[client] == INVALID_ENT_REFERENCE))
    {
        return 0;
    }
    int goggles = OrderGogglesFind(client);
    if (goggles == -1)
    {
        g_orderSwitchAt[client][ORDER_GOGGLES] = now + ORDER_GOGGLES_WAIT;
        return 0;
    }
    if ((GetEntProp(goggles, Prop_Send, "m_bEnabled") != 0) == ordered)
    {
        return 0;
    }
    g_orderSwitchAt[client][ORDER_GOGGLES] = now + ORDER_SWITCH_WAIT;
    return INS_NIGHT_VISION;
}

// The jump key of this command. In the game the key gets a prone player up; in the simulator it does nothing there.
int OrderJumpKey(int client, bool prone)
{
    return !prone && g_hasIntent[client] && g_orderJump[client] ? INS_JUMP : 0;
}

// The aim button of this command; `buttons` has its sprint key already.
int OrderAimKey(int client, int buttons)
{
    if ((buttons & INS_SPRINT) != 0 || GetGameTime() < g_orderSlideUntil[client])
    {
        return 0;
    }
    int held = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (!g_hasIntent[client] || !g_orderSights[client] || held <= 0 || !IsValidEntity(held))
    {
        return 0;
    }
    bool gun = held == GetPlayerWeaponSlot(client, ORDER_SLOT_PRIMARY) || held == GetPlayerWeaponSlot(client, ORDER_SLOT_SECONDARY);
    return gun || OrderIsLauncher(held) ? INS_AIM : 0;
}

// The keys whose presses are logged, with their names. INS_DUCK stands as `slide` while a slide by order runs.
int ORDER_KEYS[] = {INS_JUMP, INS_LEAN_LEFT, INS_LEAN_RIGHT, INS_DUCK, ORDER_SLIDE_KEY, INS_SPRINT, INS_PRONE, INS_RELOAD, INS_FIREMODE,
    INS_BIPOD, INS_AIM, INS_USE, INS_SIDERAIL, INS_NIGHT_VISION};
char ORDER_KEY_NAMES[][] = {"jump", "lean_left", "lean_right", "crouch", "slide", "sprint", "prone", "reload", "fire_mode", "bipod", "aim", "use",
    "siderail", "night_vision"};

// Logs each key that goes down or up in this command. An `up` line has the user commands that the key was down.
void OrderLogKeys(int client, int buttons)
{
    if ((buttons & INS_DUCK) != 0 && GetGameTime() < g_orderSlideUntil[client])
    {
        buttons = (buttons & ~INS_DUCK) | ORDER_SLIDE_KEY;
    }
    for (int k = 0; k < sizeof(ORDER_KEYS); k++)
    {
        bool down = (buttons & ORDER_KEYS[k]) != 0;
        int held = g_orderKeyHeld[client][k];
        if (down != (held > 0))
        {
            LogToGame("mapgen_puppet key uid=%d key=%s state=%s commands=%d t=%.3f", GetClientUserId(client), ORDER_KEY_NAMES[k],
                down ? "down" : "up", held, RoundTime());
        }
        g_orderKeyHeld[client][k] = down ? held + 1 : 0;
    }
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

// Remembers the mode of a gun that no puppet has held before. Each gun starts in the highest mode it has.
void OrderNoteMode(int weapon)
{
    int ref = EntIndexToEntRef(weapon);
    if (g_orderOwnGun[weapon] != ref && HasEntProp(weapon, Prop_Send, "m_iActiveFiremode"))
    {
        g_orderOwnGun[weapon] = ref;
        g_orderOwnMode[weapon] = GetEntProp(weapon, Prop_Send, "m_iActiveFiremode");
    }
}

// Whether the gun must still change its mode; the button is tapped every second command, in place of the trigger.
bool OrderModeStep(int client, int weapon, int &buttons)
{
    if (g_orderMode[client] == ORDER_MODE_NONE || !HasEntProp(weapon, Prop_Send, "m_iActiveFiremode"))
    {
        return false;
    }
    int wanted = g_orderMode[client] == ORDER_MODE_OWN ? g_orderOwnMode[weapon] : g_orderMode[client];
    int ref = EntIndexToEntRef(weapon);
    if (g_orderTapped[client] != ref)
    {
        g_orderTapped[client] = ref;
        g_orderTaps[client] = 0;
    }
    if (GetEntProp(weapon, Prop_Send, "m_iActiveFiremode") == wanted || g_orderTaps[client] >= ORDER_MODE_TAPS)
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
    // By the game's own sprint: after a slide it starts about 0.1 s later than the key goes down, and a crouch pressed too
    // early is no slide.
    if (g_orderSprintSince[client] < 0.0 && (GetEntProp(client, Prop_Send, "m_iPlayerFlags") & ORDER_SPRINT_FLAG) != 0)
    {
        g_orderSprintSince[client] = now;
    }
    if (g_orderSlide[client] && g_orderSprintSince[client] >= 0.0 && now - g_orderSprintSince[client] >= ORDER_SLIDE_AFTER)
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
