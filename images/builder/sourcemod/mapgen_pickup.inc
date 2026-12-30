// The pickup and drop tries of the measurement mode (mapgen_measure.inc). The line formats are the
// contract with mapgen.build.measure (docs/dev/puppet-protocol.md, "Measurement lines").
//
// The items come from mapgen_puppet_measure_pickup (firearms and throwables; the drop_life items from
// mapgen_puppet_measure_pickup_life, as each watch is long), the weapon the puppet holds
// from mapgen_puppet_measure_pickup_held, and the firearms whose magazines a load try carries from
// mapgen_puppet_measure_pickup_carried; the engine check sets them, so no classname is written here. The
// tries run at measure_slide, the long flat lane of fixture_measure, facing +x along it.
//
// A pickup, a load and a drop_life try need a second living puppet on the measuring puppet's team, the
// teammate. The plugin strips the teammate, gives it the item (a firearm with MEASURE_PICKUP_CLIP rounds in
// its magazine and MEASURE_RESERVE_ROUNDS in reserve, a throwable with one in reserve), puts it
// MEASURE_PICKUP_AHEAD units down the lane and kills it (ForcePlayerSuicide). The dropped item is the
// entity of the item's classname that has no owner, nearest to the body, found within
// MEASURE_PICKUP_DROP_SECONDS of the death; the try then waits for it to come to rest (PickupAtRest).
// The game drops no gun of the theater's secondary slot at a death, and no gun with an empty clip
// (CINSWeaponBallistic::CanBeDropped, read from server_srv.so): such an item fails with no_drop. Only an
// ammo_pickup try (mapgen_ammo.inc) has the teammate drop its gun first.
//
// - pickup: the puppet holds the held weapon. It is put MEASURE_PICKUP_DISTANCES units short of the item
//   (on the lane, at the station's height), looks at the item and holds use for at most
//   MEASURE_PICKUP_WATCH seconds. It picked the item up when the item's owner is the puppet, or, for a
//   throwable whose entity the game merges into the inventory, when its reserve of the item's ammo type
//   rose. The line gives the time from the press, whether the held weapon left the puppet, the slot, the
//   clip and the reserve the pickup added.
// - pickup_load: the puppet holds only one firearm, the carried one, reloads it once (the game makes
//   the player's magazine inventory of an ammo type only on its first use) and then has its reserve and
//   magazines filled as a reload try fills them. The puppet then picks the dropped item up (which swaps the carried
//   firearm out) from MEASURE_PICKUP_LOAD_DISTANCE, draws it and presses reload.
//   A carried magazine loaded when the clip rose within MEASURE_PICKUP_LOAD_SECONDS.
// - drop_life: the puppet stays at the station and the plugin watches the dropped item for
//   MEASURE_PICKUP_LIFE_WATCH game seconds. It lasted until the entity is gone or has an owner.
// - drop_limit: the plugin gives the puppet the held weapon and drops it (SDKHooks_DropWeapon, as tug2's
//   gg2_weapon_spam.sp drops a weapon) MEASURE_PICKUP_LIMIT_DROPS times, one per command, waits
//   MEASURE_PICKUP_LIMIT_SETTLE seconds and counts the ownerless entities of that classname.
// - pickup_aim: a pickup try of the first item of mapgen_puppet_measure_pickup, holding the held weapon, from
//   each of MEASURE_PICKUP_AIM_DISTANCES, with the view turned off the item (PickupAimPlan). Each kind of
//   try runs MEASURE_PICKUP_AIM_TRIES times. Its line gives the try kind, the distance, the pitch of the
//   line from the eye to the item, the yaw and pitch offsets of the view from that line (pitch up
//   positive), the angle between the view and that line, and which item the puppet picked up.
//
// Every try first removes the ownerless entities of its item's classname, so the items of a try before do
// not count. tug2 has no plugin that picks weapons up or removes dropped ones: only the drop call is from it.

#define MEASURE_PICKUP_TRIES_LOAD 2
// The rounds in the magazine of a firearm the teammate drops: fewer than any stock magazine holds, so a
// clip the pickup refilled shows.
#define MEASURE_PICKUP_CLIP 7
// How far down the lane the teammate dies, so its body is clear of the puppet at the station.
#define MEASURE_PICKUP_AHEAD 192.0
#define MEASURE_PICKUP_DROP_SECONDS 3.0
#define MEASURE_PICKUP_REST_MOVE 0.1
#define MEASURE_PICKUP_REST_LIMIT 6.0
// How long a pickup try holds use.
#define MEASURE_PICKUP_WATCH 2.0
// How long a try waits after it put the puppet near the item, so the puppet stands still.
#define MEASURE_PICKUP_SETTLE 0.5
// How long the teammate holds the item before its death, so the item is drawn.
#define MEASURE_PICKUP_DRAW_SECONDS 1.0
#define MEASURE_PICKUP_LOAD_DISTANCE 32.0
#define MEASURE_PICKUP_LOAD_SECONDS 8.0
// How long a load try waits for the picked-up firearm to be drawn before it presses reload.
#define MEASURE_PICKUP_LOAD_DRAW 3.0
#define MEASURE_PICKUP_LIFE_WATCH 120.0
#define MEASURE_PICKUP_LIMIT_DROPS 20
#define MEASURE_PICKUP_LIMIT_SETTLE 2.0
// The distances of the pickup tries, in units from the puppet's origin to the item, nearest first.
float MEASURE_PICKUP_DISTANCES[] = {32.0, 64.0, 96.0, 128.0, 160.0};
// The off-aim tries: the distances (horizontal, from the puppet's origin to the item), the yaw and pitch
// offsets in degrees, and how often each try runs.
float MEASURE_PICKUP_AIM_DISTANCES[] = {32.0, 64.0};
float MEASURE_PICKUP_AIM_OFFSETS[] = {0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 90.0};
#define MEASURE_PICKUP_AIM_TRIES 3
// The kinds of off-aim try: a turned view; the view on the item's edge; the view 1 unit past that edge
// (a line trace misses there, a hull may not); the view through a thin wall; the view at the item with a
// second item on the line from the eye to the item, nearer the eye.
#define PICKUP_AIM_TURN 0
#define PICKUP_AIM_EDGE 1
#define PICKUP_AIM_PAST 2
#define PICKUP_AIM_WALL 3
#define PICKUP_AIM_SECOND 4
char PICKUP_AIM_NAMES[][] = {"aim", "edge", "past", "wall", "second"};
// The tries at one distance: each yaw offset, each pitch offset but 0 up and down, then the edge, past,
// wall and second-item tries.
#define PICKUP_AIM_PER_DISTANCE 29
// The yaw steps of the edge search, in degrees, and its widest yaw.
#define PICKUP_AIM_EDGE_STEP 0.05
#define PICKUP_AIM_EDGE_LIMIT 45.0
// How far past the edge a past try aims, in units at the item.
#define PICKUP_AIM_PAST_UNITS 1.0
// The wall of a wall try: a box of the item's precached model made solid (SOLID_BBOX) and not drawn,
// PICKUP_AIM_WALL_AHEAD units ahead of the eye along the lane, PICKUP_AIM_WALL_THICK thick, wide and high
// enough to cover the line from the eye to the item at every distance. It stands clear of the puppet's
// body, whose box reaches 16 units from the origin.
#define PICKUP_AIM_WALL_AHEAD 17.0
#define PICKUP_AIM_WALL_THICK 1.0
#define PICKUP_AIM_WALL_HALF_WIDTH 32.0
#define PICKUP_AIM_WALL_DOWN 96.0
#define PICKUP_AIM_WALL_UP 16.0
// The entity effect flag that stops the engine drawing the wall (EF_NODRAW).
#define PICKUP_AIM_NODRAW 32
// The solid type of an axis-aligned box (SOLID_BBOX).
#define PICKUP_AIM_SOLID_BBOX 2
// The second item of a second-item try hangs, frozen, on the line from the eye to the item, halfway
// (horizontally), but at least this far from the eye so that it is clear of the puppet's body.
#define PICKUP_AIM_SECOND_NEAREST 24.0
// How far the puppet's body box reaches from its origin, along the lane.
#define PICKUP_AIM_BODY_HALF 16.0
// The widest view pitch the plugin applies, up or down: the engine turns a view no further.
#define PICKUP_AIM_PITCH_LIMIT 89.0

ConVar g_measurePickup;
ConVar g_measurePickupHeld;
ConVar g_measurePickupCarried;
ConVar g_measurePickupLife;
// The firearm whose magazines each load try carries.
char g_tryCarried[MEASURE_MAX_TRIES][64];

// The running pickup try: the teammate, the dropped item, the weapon the puppet held, when the teammate
// died, when use was pressed, the clip of the item on the ground, the puppet's reserve of the item's ammo
// type before, the clip of a load try before its reload, and what the pickup gave.
int g_pickupTeammate = 0;
int g_pickupItem = INVALID_ENT_REFERENCE;
int g_pickupHeld = INVALID_ENT_REFERENCE;
float g_pickupDeathAt = -1.0;
float g_pickupPressAt = -1.0;
float g_pickupSince = -1.0;
int g_pickupLoaded = -1;
int g_pickupReserveBefore = -1;
int g_pickupClipBefore = -1;
int g_pickupDrops = 0;
// The running off-aim try: its kind, the view's offsets from the item (yaw, then pitch up positive), the
// wall and the second item it spawned, and whether a trace from the eye to the item hit the wall. The
// last view the plugin applied: the pitch of the line from the eye to the item (up positive), the pitch
// offset after the clamp, and the angles in degrees between the view and the lines from the eye to the
// item and to the second item (-1 without a second item).
int g_pickupAimKind = PICKUP_AIM_TURN;
float g_pickupAimYaw = 0.0;
float g_pickupAimPitch = 0.0;
float g_pickupAimBase = 0.0;
float g_pickupAimApplied = 0.0;
float g_pickupAimAngle = 0.0;
float g_pickupAimSecondAngle = -1.0;
int g_pickupWall = INVALID_ENT_REFERENCE;
int g_pickupSecond = INVALID_ENT_REFERENCE;
int g_pickupBlocked = -1;
// Where the dropped item was at the command before, while a try waits for it to come to rest.
float g_pickupLastAt[3];
bool g_pickupLastSeen = false;

void PickupCreateConVars()
{
    g_measurePickup = CreateConVar("mapgen_puppet_measure_pickup", "", "Comma-separated firearm and throwable classnames whose drop on death, pickup and life on the ground the measurement takes");
    g_measurePickupHeld = CreateConVar("mapgen_puppet_measure_pickup_held", "", "The firearm the puppet holds in a pickup try, whose drops a drop_limit try counts and that a load try picks up");
    g_measurePickupLife = CreateConVar("mapgen_puppet_measure_pickup_life", "", "Comma-separated firearm and throwable classnames whose life on the ground a drop_life try watches");
    g_measurePickupCarried = CreateConVar("mapgen_puppet_measure_pickup_carried", "", "Comma-separated firearm classnames whose magazines a pickup_load try carries");
}

// Whether `kind` is a pickup or drop try.
bool PickupKind(int kind)
{
    return kind == MEASURE_PICKUP || kind == MEASURE_PICKUP_LOAD || kind == MEASURE_DROP_LIFE || kind == MEASURE_DROP_LIMIT
        || kind == MEASURE_PICKUP_AIM;
}

// The off-aim try of `plan`: its kind (PICKUP_AIM_*), distance and the planned yaw and pitch offsets.
// An edge or past try finds its yaw at the item (PickupAimEdge).
int PickupAimPlan(int plan, float &distance, float &yaw, float &pitch)
{
    int a = plan % PICKUP_AIM_PER_DISTANCE;
    int offsets = sizeof(MEASURE_PICKUP_AIM_OFFSETS);
    distance = MEASURE_PICKUP_AIM_DISTANCES[plan / PICKUP_AIM_PER_DISTANCE];
    yaw = 0.0;
    pitch = 0.0;
    if (a < offsets)
    {
        yaw = MEASURE_PICKUP_AIM_OFFSETS[a];
        return PICKUP_AIM_TURN;
    }
    if (a < 2 * offsets - 1)
    {
        pitch = MEASURE_PICKUP_AIM_OFFSETS[a - offsets + 1];
        return PICKUP_AIM_TURN;
    }
    if (a < 3 * offsets - 2)
    {
        pitch = -MEASURE_PICKUP_AIM_OFFSETS[a - 2 * offsets + 2];
        return PICKUP_AIM_TURN;
    }
    return PICKUP_AIM_EDGE + a - (3 * offsets - 2);
}

// The pickup and drop tries at measure_slide: for each item the pickups at each distance, a drop_life try
// for each drop_life item, then the load tries of the held weapon with each carried firearm, then the drop_limit try.
void PickupAddTries()
{
    char list[512];
    char items[MEASURE_MAX_WEAPONS][64];
    char held[64];
    float station[3];
    g_measurePickupHeld.GetString(held, sizeof(held));
    TrimString(held);
    if (held[0] == '\0' || !MeasureStation("measure_slide", station))
    {
        return;
    }
    g_measurePickup.GetString(list, sizeof(list));
    int count = ExplodeString(list, ",", items, sizeof(items), sizeof(items[]));
    for (int i = 0; i < count; i++)
    {
        TrimString(items[i]);
        if (items[i][0] == '\0')
        {
            continue;
        }
        for (int d = 0; d < sizeof(MEASURE_PICKUP_DISTANCES); d++)
        {
            MeasureAdd(MEASURE_PICKUP, station, 0, d, items[i]);
        }
    }
    g_measurePickupLife.GetString(list, sizeof(list));
    count = ExplodeString(list, ",", items, sizeof(items), sizeof(items[]));
    for (int i = 0; i < count; i++)
    {
        TrimString(items[i]);
        if (items[i][0] != '\0')
        {
            MeasureAdd(MEASURE_DROP_LIFE, station, 0, 0, items[i]);
        }
    }
    g_measurePickupCarried.GetString(list, sizeof(list));
    count = ExplodeString(list, ",", items, sizeof(items), sizeof(items[]));
    for (int i = 0; i < count; i++)
    {
        TrimString(items[i]);
        for (int n = 0; n < MEASURE_PICKUP_TRIES_LOAD && items[i][0] != '\0'; n++)
        {
            int before = g_measureTries;
            MeasureAdd(MEASURE_PICKUP_LOAD, station, 0, 0, held);
            if (g_measureTries > before)
            {
                strcopy(g_tryCarried[before], sizeof(g_tryCarried[]), items[i]);
            }
        }
    }
    MeasureAdd(MEASURE_DROP_LIMIT, station, 0, 0, held);
    g_measurePickup.GetString(list, sizeof(list));
    ExplodeString(list, ",", items, sizeof(items), sizeof(items[]));
    TrimString(items[0]);
    for (int v = 0; v < sizeof(MEASURE_PICKUP_AIM_DISTANCES) * PICKUP_AIM_PER_DISTANCE && items[0][0] != '\0'; v++)
    {
        for (int n = 0; n < MEASURE_PICKUP_AIM_TRIES; n++)
        {
            MeasureAdd(MEASURE_PICKUP_AIM, station, 0, v, items[0]);
        }
    }
}

// Whether an entity has no owner: a dropped item.
bool PickupOwnerless(int entity)
{
    return GetEntPropEnt(entity, Prop_Send, "m_hOwnerEntity") == -1;
}

// Removes every ownerless entity of class `name` and returns how many there were.
int PickupClear(const char[] name, bool remove = true)
{
    int count = 0;
    int entity = -1;
    while ((entity = FindEntityByClassname(entity, name)) != -1)
    {
        if (!PickupOwnerless(entity))
        {
            continue;
        }
        count++;
        if (remove)
        {
            AcceptEntityInput(entity, "Kill");
        }
    }
    return count;
}

// The ownerless entity of class `name` nearest to `point`, -1 when there is none.
int PickupNearest(const char[] name, const float point[3])
{
    int best = -1;
    float bestDistance = 0.0;
    int entity = -1;
    float origin[3];
    while ((entity = FindEntityByClassname(entity, name)) != -1)
    {
        if (!PickupOwnerless(entity))
        {
            continue;
        }
        GetEntPropVector(entity, Prop_Data, "m_vecAbsOrigin", origin);
        float distance = GetVectorDistance(origin, point);
        if (best == -1 || distance < bestDistance)
        {
            best = entity;
            bestDistance = distance;
        }
    }
    return best;
}

// Gives `client` the weapon `name` and, with `draw`, draws it; -1 when the game gives none.
int PickupGive(int client, const char[] name, bool draw = true)
{
    int weapon = GivePlayerItem(client, name);
    if (weapon == -1)
    {
        return -1;
    }
    if (GetEntPropEnt(weapon, Prop_Send, "m_hOwnerEntity") != client)
    {
        EquipPlayerWeapon(client, weapon);
    }
    if (draw)
    {
        MeasureSwitch(client, weapon);
    }
    return weapon;
}

// The start of a pickup or drop try, at the teleport: clears the items of the try before and equips the
// puppet. A pickup try holds the held weapon; the other tries hold nothing.
void PickupPrepare(int client, int t)
{
    PickupClear(g_tryWeapon[t]);
    MeasureStripWeapons(client);
    g_measureWeapon = INVALID_ENT_REFERENCE;
    g_pickupHeld = INVALID_ENT_REFERENCE;
    g_pickupTeammate = 0;
    g_pickupItem = INVALID_ENT_REFERENCE;
    g_pickupDeathAt = -1.0;
    g_pickupPressAt = -1.0;
    g_pickupSince = -1.0;
    g_pickupLoaded = -1;
    g_pickupReserveBefore = -1;
    g_pickupClipBefore = -1;
    g_pickupDrops = 0;
    g_pickupLastSeen = false;
    g_pickupAimKind = PICKUP_AIM_TURN;
    g_pickupAimYaw = 0.0;
    g_pickupAimPitch = 0.0;
    g_pickupAimBase = 0.0;
    g_pickupAimApplied = 0.0;
    g_pickupAimAngle = 0.0;
    g_pickupAimSecondAngle = -1.0;
    // A try that failed after its wall was spawned did not reach PickupEnd.
    PickupAimRemoveWall();
    g_pickupSecond = INVALID_ENT_REFERENCE;
    g_pickupBlocked = -1;
    if (g_tryKind[t] == MEASURE_PICKUP || g_tryKind[t] == MEASURE_PICKUP_AIM)
    {
        char held[64];
        g_measurePickupHeld.GetString(held, sizeof(held));
        TrimString(held);
        int weapon = PickupGive(client, held);
        if (weapon != -1)
        {
            g_pickupHeld = EntIndexToEntRef(weapon);
        }
    }
}

// Points the view of a pickup or load try at its dropped item, an off-aim try off it by its offsets.
void PickupView(int client, float angles[3])
{
    int item = EntRefToEntIndex(g_pickupItem);
    if (item == INVALID_ENT_REFERENCE || g_pickupDeathAt < 0.0)
    {
        return;
    }
    float eye[3];
    float point[3];
    float toward[3];
    float view[3];
    GetClientEyePosition(client, eye);
    GetEntPropVector(item, Prop_Data, "m_vecAbsOrigin", point);
    SubtractVectors(point, eye, toward);
    GetVectorAngles(toward, view);
    if (view[0] > 180.0)
    {
        view[0] -= 360.0;
    }
    angles[0] = view[0];
    angles[1] = view[1];
    if (g_tryKind[g_measureTry] == MEASURE_PICKUP_AIM)
    {
        // A view pitch above 0 looks down, and the offset counts up as positive.
        float pitch = view[0] - g_pickupAimPitch;
        pitch = pitch > PICKUP_AIM_PITCH_LIMIT ? PICKUP_AIM_PITCH_LIMIT : pitch;
        pitch = pitch < -PICKUP_AIM_PITCH_LIMIT ? -PICKUP_AIM_PITCH_LIMIT : pitch;
        angles[0] = pitch;
        angles[1] = view[1] + g_pickupAimYaw;
        // The view runs before the try checks for the pickup, so once the puppet holds an item the angle to
        // it is the angle to its own hands: the try keeps the view of the last command before the pickup.
        if (PickupOwnerless(item))
        {
            g_pickupAimBase = -view[0];
            g_pickupAimApplied = view[0] - pitch;
            g_pickupAimAngle = PickupAimAngle(eye, angles, point);
        }
        int second = EntRefToEntIndex(g_pickupSecond);
        if (second != INVALID_ENT_REFERENCE && PickupOwnerless(second))
        {
            float other[3];
            GetEntPropVector(second, Prop_Data, "m_vecAbsOrigin", other);
            g_pickupAimSecondAngle = PickupAimAngle(eye, angles, other);
        }
    }
}

// The angle in degrees between the view `angles` from `eye` and the line from `eye` to `point`.
float PickupAimAngle(const float eye[3], const float angles[3], const float point[3])
{
    float ahead[3];
    float toward[3];
    GetAngleVectors(angles, ahead, NULL_VECTOR, NULL_VECTOR);
    SubtractVectors(point, eye, toward);
    NormalizeVector(toward, toward);
    float dot = GetVectorDotProduct(ahead, toward);
    dot = dot > 1.0 ? 1.0 : dot;
    dot = dot < -1.0 ? -1.0 : dot;
    return RadToDeg(ArcCosine(dot));
}

// Gives the teammate the item of try `t` with a known clip and reserve, puts it down the lane and draws
// the item; false (and the try failed) without a teammate or the item.
bool PickupArmTeammate(int client, int t)
{
    g_pickupTeammate = GrenadeTeammate(client);
    if (g_pickupTeammate == 0)
    {
        MeasureFail(client, "no_teammate");
        return false;
    }
    float place[3];
    place = g_tryStation[t];
    place[0] += MEASURE_PICKUP_AHEAD;
    float still[3] = {0.0, 0.0, 0.0};
    TeleportEntity(g_pickupTeammate, place, NULL_VECTOR, still);
    MeasureStripWeapons(g_pickupTeammate);
    // A throwable is drawn only after its reserve is set: the game removes one whose reserve is 0.
    int weapon = PickupGive(g_pickupTeammate, g_tryWeapon[t], false);
    if (weapon == -1)
    {
        MeasureFail(client, "give");
        return false;
    }
    if (MeasureClip(weapon) >= 0)
    {
        SetEntProp(weapon, Prop_Send, "m_iClip1", MEASURE_PICKUP_CLIP);
        MeasureFillReserve(g_pickupTeammate, weapon);
    }
    else if (!GrenadeFillReserve(g_pickupTeammate, weapon))
    {
        MeasureFail(client, "no_ammo_type");
        return false;
    }
    MeasureSwitch(g_pickupTeammate, weapon);
    return true;
}

// Logs what the teammate holds as it dies, after it dropped its gun when `drop` is set. The slot and the clip
// tell whether the game drops the gun at the death.
void PickupRelease(int teammate, bool drop)
{
    int t = g_measureTry;
    char active[64];
    MeasureActiveWeapon(teammate, active, sizeof(active));
    int weapon = MeasureOwned(teammate, g_tryWeapon[t]);
    LogToGame("mapgen_puppet measure_pickup_death uid=%d weapon=%s active=%s slot=%d clip=%d chambered=%d dropped=%d",
        GetClientUserId(g_measureClient), g_tryWeapon[t], active, weapon == -1 ? -1 : MeasureWeaponSlot(teammate, weapon),
        MeasureClip(weapon), weapon == -1 ? -1 : MagazineChambered(weapon), drop && weapon != -1);
    if (drop && weapon != -1)
    {
        SDKHooks_DropWeapon(teammate, weapon, NULL_VECTOR, NULL_VECTOR);
    }
}

// Finds the item the teammate dropped; false while it is not there yet, and the try failed after
// MEASURE_PICKUP_DROP_SECONDS.
bool PickupFindDrop(int client, float now)
{
    int t = g_measureTry;
    float body[3];
    body = g_tryStation[t];
    body[0] += MEASURE_PICKUP_AHEAD;
    int item = PickupNearest(g_tryWeapon[t], body);
    if (item == -1)
    {
        if (now - g_pickupDeathAt >= MEASURE_PICKUP_DROP_SECONDS)
        {
            // An entity that is left still has an owner; with none left, the game removed the item.
            int left = 0;
            int entity = -1;
            while ((entity = FindEntityByClassname(entity, g_tryWeapon[t])) != -1)
            {
                left++;
            }
            LogToGame("mapgen_puppet measure_pickup_no_drop uid=%d weapon=%s teammate_alive=%d entities=%d",
                GetClientUserId(client), g_tryWeapon[t], IsClientInGame(g_pickupTeammate) && IsPlayerAlive(g_pickupTeammate), left);
            PickupRespawnTeammate();
            MeasureFail(client, "no_drop");
        }
        return false;
    }
    g_pickupItem = EntIndexToEntRef(item);
    g_pickupLoaded = MeasureClip(item);
    return true;
}

void PickupRespawnTeammate()
{
    int teammate = g_pickupTeammate;
    g_pickupTeammate = 0;
    if (teammate != 0 && IsClientInGame(teammate) && !IsPlayerAlive(teammate))
    {
        ForceRespawnPuppet(teammate);
    }
}

// Puts the puppet `distance` units short of the dropped item along the lane, at the station's height.
void PickupApproach(int client, float distance)
{
    int item = EntRefToEntIndex(g_pickupItem);
    float point[3];
    GetEntPropVector(item, Prop_Data, "m_vecAbsOrigin", point);
    point[0] -= distance;
    point[2] = g_tryStation[g_measureTry][2];
    float still[3] = {0.0, 0.0, 0.0};
    TeleportEntity(client, point, NULL_VECTOR, still);
}

// The puppet's reserve of the item's ammo type: the item's own ammo type, read from the item entity.
int PickupReserve(int client, int item)
{
    int type = MeasureAmmoType(client, item);
    return type < 0 ? -1 : GetEntProp(client, Prop_Send, "m_iAmmo", _, type);
}

// Whether the puppet has the item: the item's owner is the puppet, or the item is gone (a throwable the
// game merged into the inventory) and the reserve of its ammo type rose.
bool PickupHas(int client)
{
    int item = EntRefToEntIndex(g_pickupItem);
    if (item != INVALID_ENT_REFERENCE)
    {
        return GetEntPropEnt(item, Prop_Send, "m_hOwnerEntity") == client;
    }
    int owned = MeasureOwnedWeapon(client, g_tryWeapon[g_measureTry]);
    return owned != -1 && PickupReserve(client, owned) > g_pickupReserveBefore;
}

// One command of a pickup or drop try.
void PickupAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    int kind = g_tryKind[t];
    if (kind == MEASURE_DROP_LIMIT)
    {
        PickupLimitAct(client, now, map, uid);
        return;
    }
    if (g_measureStep == 0)
    {
        if (PickupArmTeammate(client, t))
        {
            g_pickupSince = now;
            g_measureStep = 1;
        }
        return;
    }
    if (g_measureStep == 1)
    {
        if (now - g_pickupSince >= MEASURE_PICKUP_DRAW_SECONDS)
        {
            PickupRelease(g_pickupTeammate, AmmoPickupTry(t));
            g_pickupDeathAt = now;
            ForcePlayerSuicide(g_pickupTeammate);
            g_measureStep = 2;
        }
        return;
    }
    if (g_measureStep == 2)
    {
        if (!PickupFindDrop(client, now) || !PickupAtRest(now))
        {
            return;
        }
        if (kind == MEASURE_DROP_LIFE)
        {
            g_measureStep = 10;
            return;
        }
        if (kind == MEASURE_PICKUP_LOAD)
        {
            if (PickupCarry(client, t))
            {
                g_pickupSince = now;
                g_measureStep = 7;
            }
            return;
        }
        PickupStartApproach(client, t, now);
        return;
    }
    if (g_measureStep == 7 || g_measureStep == 8)
    {
        if (PickupCarryReload(client, buttons, now, uid))
        {
            PickupStartApproach(client, t, now);
        }
        return;
    }
    if (kind == MEASURE_DROP_LIFE)
    {
        PickupLifeAct(client, now, map, uid);
        return;
    }
    if (g_measureStep == 3)
    {
        if (now - g_pickupSince >= MEASURE_PICKUP_SETTLE)
        {
            // What the puppet presses use at: the item's class, owner, solid flags and distance.
            int item = EntRefToEntIndex(g_pickupItem);
            if (item != INVALID_ENT_REFERENCE)
            {
                char cls[64];
                GetEntityClassname(item, cls, sizeof(cls));
                float eye[3];
                float at[3];
                GetClientEyePosition(client, eye);
                GetEntPropVector(item, Prop_Data, "m_vecAbsOrigin", at);
                LogToGame("mapgen_puppet measure_pickup_press uid=%d class=%s owner=%d solid=%d flags=%d eye_distance=%.1f",
                    uid, cls, GetEntPropEnt(item, Prop_Send, "m_hOwnerEntity"), GetEntProp(item, Prop_Send, "m_nSolidType"),
                    GetEntProp(item, Prop_Send, "m_usSolidFlags"), GetVectorDistance(eye, at));
            }
            g_pickupPressAt = now;
            g_measureStep = 4;
        }
        return;
    }
    if (g_measureStep == 4 && kind == MEASURE_PICKUP_AIM)
    {
        buttons |= INS_USE;
        PickupAimWatch(client, now, map, uid);
        return;
    }
    if (g_measureStep == 4)
    {
        buttons |= INS_USE;
        bool has = PickupHas(client);
        if (!has && now - g_pickupPressAt < MEASURE_PICKUP_WATCH)
        {
            return;
        }
        if (kind == MEASURE_PICKUP)
        {
            PickupLog(client, has, now, map, uid);
            PickupEnd(client);
            return;
        }
        if (!has)
        {
            PickupRespawnTeammate();
            MeasureFail(client, "no_pickup");
            return;
        }
        MeasureSwitch(client, EntRefToEntIndex(g_pickupItem));
        g_pickupSince = now;
        g_measureStep = 5;
        return;
    }
    PickupLoadAct(client, buttons, now, map, uid);
}

// Whether the dropped item has come to rest: it moved less than MEASURE_PICKUP_REST_MOVE units since
// the command before. A dropped item falls and a throwable can roll, so a distance taken while it moves
// is not the distance at the press. After MEASURE_PICKUP_REST_LIMIT seconds from the death the try goes
// on with the item where it is.
bool PickupAtRest(float now)
{
    float at[3];
    GetEntPropVector(EntRefToEntIndex(g_pickupItem), Prop_Data, "m_vecAbsOrigin", at);
    bool still = g_pickupLastSeen && GetVectorDistance(at, g_pickupLastAt) < MEASURE_PICKUP_REST_MOVE;
    g_pickupLastAt = at;
    g_pickupLastSeen = true;
    return still || now - g_pickupDeathAt >= MEASURE_PICKUP_REST_LIMIT;
}

// Puts the puppet near the dropped item, for the pickup's press of use.
void PickupStartApproach(int client, int t, float now)
{
    int item = EntRefToEntIndex(g_pickupItem);
    g_pickupReserveBefore = PickupReserve(client, item);
    if (g_tryKind[t] == MEASURE_PICKUP_AIM)
    {
        if (!PickupAimSetUp(client, t))
        {
            return;
        }
    }
    else
    {
        PickupApproach(client, g_tryKind[t] == MEASURE_PICKUP ? MEASURE_PICKUP_DISTANCES[g_tryVariant[t]] : MEASURE_PICKUP_LOAD_DISTANCE);
    }
    g_pickupSince = now;
    g_measureStep = 3;
}

// Puts the puppet of an off-aim try near the item and sets its view offsets; spawns the wall of a wall
// try and the second item of a second-item try. False (and the try failed) when that is not possible.
bool PickupAimSetUp(int client, int t)
{
    float distance;
    g_pickupAimKind = PickupAimPlan(g_tryVariant[t], distance, g_pickupAimYaw, g_pickupAimPitch);
    PickupApproach(client, distance);
    if (g_pickupAimKind == PICKUP_AIM_EDGE || g_pickupAimKind == PICKUP_AIM_PAST)
    {
        float edge = PickupAimEdge(client);
        if (edge < 0.0)
        {
            PickupRespawnTeammate();
            MeasureFail(client, "no_edge");
            return false;
        }
        g_pickupAimYaw = edge;
        if (g_pickupAimKind == PICKUP_AIM_PAST)
        {
            g_pickupAimYaw += RadToDeg(ArcTangent(PICKUP_AIM_PAST_UNITS / PickupAimReach(client)));
        }
    }
    if (g_pickupAimKind == PICKUP_AIM_WALL && !PickupAimWall(client))
    {
        PickupRespawnTeammate();
        MeasureFail(client, "no_wall");
        return false;
    }
    // A wall that does not stand between the eye and the item would measure a plain pickup.
    if (g_pickupAimKind == PICKUP_AIM_WALL && g_pickupBlocked != 1)
    {
        PickupAimRemoveWall();
        PickupRespawnTeammate();
        MeasureFail(client, "wall_open");
        return false;
    }
    if (g_pickupAimKind == PICKUP_AIM_SECOND)
    {
        char reason[16];
        if (!PickupAimSecond(client, t, reason, sizeof(reason)))
        {
            PickupRespawnTeammate();
            MeasureFail(client, reason);
            return false;
        }
    }
    return true;
}

// The horizontal distance from the puppet's eye to the item.
float PickupAimReach(int client)
{
    float eye[3];
    float at[3];
    GetClientEyePosition(client, eye);
    GetEntPropVector(EntRefToEntIndex(g_pickupItem), Prop_Data, "m_vecAbsOrigin", at);
    eye[2] = 0.0;
    at[2] = 0.0;
    return GetVectorDistance(eye, at);
}

// The view from the eye to the item, turned by `yaw` degrees, as a direction.
void PickupAimDirection(const float eye[3], const float at[3], float yaw, float direction[3])
{
    float toward[3];
    float view[3];
    SubtractVectors(at, eye, toward);
    GetVectorAngles(toward, view);
    view[1] += yaw;
    GetAngleVectors(view, direction, NULL_VECTOR, NULL_VECTOR);
}

// The yaw offset of the item's edge: the widest yaw, in PICKUP_AIM_EDGE_STEP steps from the view at the
// item, at which a line from the eye still hits the item's collision (TR_ClipRayToEntity, the item alone);
// -1 when no line hits it.
float PickupAimEdge(int client)
{
    int item = EntRefToEntIndex(g_pickupItem);
    float eye[3];
    float at[3];
    float direction[3];
    float end[3];
    GetClientEyePosition(client, eye);
    GetEntPropVector(item, Prop_Data, "m_vecAbsOrigin", at);
    float reach = 2.0 * GetVectorDistance(eye, at);
    float edge = -1.0;
    for (float yaw = 0.0; yaw <= PICKUP_AIM_EDGE_LIMIT; yaw += PICKUP_AIM_EDGE_STEP)
    {
        PickupAimDirection(eye, at, yaw, direction);
        ScaleVector(direction, reach);
        AddVectors(eye, direction, end);
        TR_ClipRayToEntity(eye, end, MASK_ALL, RayType_EndPoint, item);
        if (TR_DidHit())
        {
            edge = yaw;
        }
        else if (edge >= 0.0)
        {
            break;
        }
    }
    return edge;
}

// Spawns the wall of a wall try ahead of the eye and records whether a line from the eye to the item hits
// it; false when the game made no wall.
bool PickupAimWall(int client)
{
    int item = EntRefToEntIndex(g_pickupItem);
    char model[PLATFORM_MAX_PATH];
    GetEntPropString(item, Prop_Data, "m_ModelName", model, sizeof(model));
    int wall = CreateEntityByName("func_brush");
    if (wall == -1 || model[0] == '\0')
    {
        return false;
    }
    DispatchSpawn(wall);
    ActivateEntity(wall);
    SetEntityModel(wall, model);
    float mins[3];
    float maxs[3];
    mins[0] = 0.0;
    mins[1] = -PICKUP_AIM_WALL_HALF_WIDTH;
    mins[2] = -PICKUP_AIM_WALL_DOWN;
    maxs[0] = PICKUP_AIM_WALL_THICK;
    maxs[1] = PICKUP_AIM_WALL_HALF_WIDTH;
    maxs[2] = PICKUP_AIM_WALL_UP;
    SetEntPropVector(wall, Prop_Send, "m_vecMins", mins);
    SetEntPropVector(wall, Prop_Send, "m_vecMaxs", maxs);
    SetEntProp(wall, Prop_Send, "m_nSolidType", PICKUP_AIM_SOLID_BBOX);
    SetEntProp(wall, Prop_Send, "m_fEffects", GetEntProp(wall, Prop_Send, "m_fEffects") | PICKUP_AIM_NODRAW);
    float eye[3];
    GetClientEyePosition(client, eye);
    float place[3];
    place = eye;
    place[0] += PICKUP_AIM_WALL_AHEAD;
    TeleportEntity(wall, place, NULL_VECTOR, NULL_VECTOR);
    g_pickupWall = EntIndexToEntRef(wall);
    float at[3];
    GetEntPropVector(item, Prop_Data, "m_vecAbsOrigin", at);
    TR_TraceRayFilter(eye, at, MASK_SOLID, RayType_EndPoint, PickupAimNotPuppet, client);
    g_pickupBlocked = TR_DidHit() && TR_GetEntityIndex() == wall ? 1 : 0;
    return true;
}

bool PickupAimNotPuppet(int entity, int mask, any data)
{
    return entity != data;
}

// Spawns the second item of a second-item try on the line from the eye to the item, halfway (horizontally)
// but at least PICKUP_AIM_SECOND_NEAREST from the eye, and freezes it there so that it stays on the line.
// False, with the failure reason, when the game made none (no_second) or when the item does not fit
// between the puppet's body and the first item (second_no_room).
bool PickupAimSecond(int client, int t, char[] reason, int size)
{
    int second = CreateEntityByName(g_tryWeapon[t]);
    if (second == -1)
    {
        strcopy(reason, size, "no_second");
        return false;
    }
    DispatchSpawn(second);
    float eye[3];
    float at[3];
    float toward[3];
    GetClientEyePosition(client, eye);
    GetEntPropVector(EntRefToEntIndex(g_pickupItem), Prop_Data, "m_vecAbsOrigin", at);
    float reach = PickupAimReach(client);
    float nearer = reach / 2.0;
    nearer = nearer < PICKUP_AIM_SECOND_NEAREST ? PICKUP_AIM_SECOND_NEAREST : nearer;
    // The item lies along the lane (+x), so the part of its box behind its origin points at the puppet:
    // that part must stay out of the puppet's body box too, and the item must stay short of the first.
    float mins[3];
    GetEntPropVector(second, Prop_Send, "m_vecMins", mins);
    float clear = PICKUP_AIM_BODY_HALF + 1.0 - mins[0];
    nearer = nearer < clear ? clear : nearer;
    if (nearer >= reach)
    {
        AcceptEntityInput(second, "Kill");
        strcopy(reason, size, "second_no_room");
        return false;
    }
    SubtractVectors(at, eye, toward);
    ScaleVector(toward, reach > 0.0 ? nearer / reach : 0.0);
    AddVectors(eye, toward, at);
    float still[3] = {0.0, 0.0, 0.0};
    TeleportEntity(second, at, NULL_VECTOR, still);
    SetEntityMoveType(second, MOVETYPE_NONE);
    AcceptEntityInput(second, "DisableMotion");
    g_pickupSecond = EntIndexToEntRef(second);
    return true;
}

// Whether the puppet has the ownerless item `reference` was: it owns it, or the item is gone (a throwable
// the game merged into the inventory) and the reserve of its ammo type rose.
bool PickupAimOwns(int client, int reference)
{
    int item = EntRefToEntIndex(reference);
    if (item != INVALID_ENT_REFERENCE)
    {
        return GetEntPropEnt(item, Prop_Send, "m_hOwnerEntity") == client;
    }
    int owned = MeasureOwnedWeapon(client, g_tryWeapon[g_measureTry]);
    return owned != -1 && PickupReserve(client, owned) > g_pickupReserveBefore;
}

// An off-aim try holding use: ends with its line once the puppet has an item, or after MEASURE_PICKUP_WATCH.
void PickupAimWatch(int client, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    bool item = PickupAimOwns(client, g_pickupItem);
    bool second = g_pickupSecond != INVALID_ENT_REFERENCE && !item && PickupAimOwns(client, g_pickupSecond);
    if (!item && !second && now - g_pickupPressAt < MEASURE_PICKUP_WATCH)
    {
        return;
    }
    float distance;
    float yaw;
    float pitch;
    PickupAimPlan(g_tryVariant[t], distance, yaw, pitch);
    LogToGame("mapgen_puppet measure pickup_aim map=%s uid=%d weapon=%s try=%s distance=%.1f base_pitch=%.2f yaw=%.2f planned_pitch=%.2f pitch=%.2f angle=%.2f second_angle=%.2f blocked=%d picked=%s",
        map, uid, g_tryWeapon[t], PICKUP_AIM_NAMES[g_pickupAimKind], distance, g_pickupAimBase, g_pickupAimYaw,
        pitch, g_pickupAimApplied, g_pickupAimAngle, g_pickupAimSecondAngle, g_pickupBlocked,
        item ? "item" : second ? "second" : "none");
    PickupEnd(client);
}

// Gives a load try's puppet its carried firearm, drawn, with a full reserve and one round short of a
// full clip, so its first reload has a round to add. The puppet keeps holding it, and the pickup swaps
// it out as a player's would.
bool PickupCarry(int client, int t)
{
    int carried = PickupGive(client, g_tryCarried[t]);
    if (carried == -1)
    {
        PickupRespawnTeammate();
        MeasureFail(client, "give_carried");
        return false;
    }
    g_pickupHeld = EntIndexToEntRef(carried);
    MeasureFillReserve(client, carried);
    int size = MeasureMaxClip(carried);
    if (size > 1)
    {
        SetEntProp(carried, Prop_Send, "m_iClip1", size - 1);
    }
    return true;
}

// The seconds a load try waits for a gun to be drawn. An ammo_pickup try waits out the rack of any gun: its
// guns are new, and some rack for longer than a load try waits.
float PickupDrawLimit()
{
    return AmmoPickupTry(g_measureTry) ? MEASURE_RACK_SECONDS : MEASURE_PICKUP_LOAD_DRAW;
}

// Reloads a load try's carried firearm once, then fills the magazines of its ammo type as a reload try
// does. The player has no magazine inventory of an ammo type until the game's own first use of it, and
// the fill adds none, so without this reload the puppet carries no magazine at the pickup. Returns
// whether the carry is done; logs the magazine list it left.
bool PickupCarryReload(int client, int &buttons, float now, int uid)
{
    int carried = EntRefToEntIndex(g_pickupHeld);
    if (carried == INVALID_ENT_REFERENCE)
    {
        PickupRespawnTeammate();
        MeasureFail(client, "carried_gone");
        return false;
    }
    if (g_measureStep == 7)
    {
        if (GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") == carried && WeaponReady(carried) && !InReload(carried))
        {
            if (AmmoPickupTry(g_measureTry))
            {
                if (AmmoCarry(client, carried, EntRefToEntIndex(g_pickupItem), uid))
                {
                    return true;
                }
                PickupRespawnTeammate();
                MeasureFail(client, "no_magazines");
                return false;
            }
            buttons |= INS_RELOAD;
            g_pickupSince = now;
            g_measureStep = 8;
        }
        else if (now - g_pickupSince >= PickupDrawLimit())
        {
            PickupRespawnTeammate();
            MeasureFail(client, "carried_equip");
        }
        return false;
    }
    if (now - g_pickupSince < MEASURE_PICKUP_LOAD_SECONDS && (InReload(carried) || MeasureClip(carried) < MeasureMaxClip(carried)))
    {
        return false;
    }
    MeasureFillReserve(client, carried);
    MeasureAddMagazines(client, carried, false);
    char list[128];
    if (!MeasureReadMagazines(MeasureMagazines(client, carried), list, sizeof(list)))
    {
        strcopy(list, sizeof(list), "none");
    }
    LogToGame("mapgen_puppet measure_pickup_carry uid=%d carried=%s clip=%d reserve=%d magazines=%s",
        uid, g_tryCarried[g_measureTry], MeasureClip(carried), MeasureReserve(client, carried), list);
    return true;
}

// A load try after the pickup: draws the item, presses reload once it is drawn and watches the clip.
void PickupLoadAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    int item = EntRefToEntIndex(g_pickupItem);
    if (item == INVALID_ENT_REFERENCE)
    {
        PickupRespawnTeammate();
        MeasureFail(client, "weapon_gone");
        return;
    }
    if (g_measureStep == 5)
    {
        // A press counts only once the drawn weapon can act, as for a reload try.
        if (GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") != item || !WeaponReady(item) || InReload(item))
        {
            if (now - g_pickupSince >= PickupDrawLimit())
            {
                PickupRespawnTeammate();
                MeasureFail(client, "equip");
            }
            return;
        }
        g_pickupClipBefore = MeasureClip(item);
        char list[128];
        if (!MeasureReadMagazines(MeasureMagazines(client, item), list, sizeof(list)))
        {
            strcopy(list, sizeof(list), "none");
        }
        LogToGame("mapgen_puppet measure_pickup_load_press uid=%d weapon=%s carried=%s clip=%d reserve=%d magazines=%s",
            uid, g_tryWeapon[t], g_tryCarried[t], g_pickupClipBefore, MeasureReserve(client, item), list);
        if (AmmoPickupTry(t))
        {
            AmmoPickupPress(client, item);
        }
        g_pickupPressAt = now;
        buttons |= INS_RELOAD;
        g_measureStep = 6;
        return;
    }
    bool loaded = MeasureClip(item) > g_pickupClipBefore;
    if (!loaded && now - g_pickupPressAt < MEASURE_PICKUP_LOAD_SECONDS)
    {
        return;
    }
    if (AmmoPickupTry(t))
    {
        // The chamber fills at the end of the reload, after the clip rose.
        if (loaded && InReload(item) && now - g_pickupPressAt < MEASURE_RELOAD_SECONDS)
        {
            return;
        }
        AmmoPickupLog(client, item, loaded, map, uid);
        PickupEnd(client);
        return;
    }
    LogToGame("mapgen_puppet measure pickup_load map=%s uid=%d weapon=%s carried=%s loaded=%d",
        map, uid, g_tryWeapon[t], g_tryCarried[t], loaded);
    PickupEnd(client);
}

// The line of a pickup try.
void PickupLog(int client, bool has, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    int item = EntRefToEntIndex(g_pickupItem);
    char held[64];
    g_measurePickupHeld.GetString(held, sizeof(held));
    TrimString(held);
    int heldWeapon = EntRefToEntIndex(g_pickupHeld);
    bool swapped = has && (heldWeapon == INVALID_ENT_REFERENCE || GetEntPropEnt(heldWeapon, Prop_Send, "m_hOwnerEntity") != client);
    char seconds[16];
    GrenadeSeconds(has ? now - g_pickupPressAt : -1.0, seconds, sizeof(seconds));
    int slot = -1;
    int clip = -1;
    int reserve = -1;
    int gained = 0;
    if (has)
    {
        int owned = item != INVALID_ENT_REFERENCE ? item : MeasureOwnedWeapon(client, g_tryWeapon[t]);
        slot = MeasureWeaponSlot(client, owned);
        clip = MeasureClip(owned);
        int after = PickupReserve(client, owned);
        if (clip >= 0)
        {
            gained = 1;
            reserve = after >= g_pickupReserveBefore && g_pickupReserveBefore >= 0 ? after - g_pickupReserveBefore : -1;
        }
        else
        {
            gained = after - (g_pickupReserveBefore < 0 ? 0 : g_pickupReserveBefore);
            gained = gained < 0 ? 0 : gained;
        }
    }
    LogToGame("mapgen_puppet measure pickup map=%s uid=%d weapon=%s held=%s distance=%.1f picked=%d seconds=%s swapped=%d slot=%d clip=%d loaded=%d reserve=%d gained=%d",
        map, uid, g_tryWeapon[t], held, MEASURE_PICKUP_DISTANCES[g_tryVariant[t]], has, seconds, swapped,
        slot, clip, has ? g_pickupLoaded : -1, reserve, gained);
}

// A drop_life try after the drop: watches the item until it is gone or owned, or the watch ends.
void PickupLifeAct(int client, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    int item = EntRefToEntIndex(g_pickupItem);
    bool gone = item == INVALID_ENT_REFERENCE || !PickupOwnerless(item);
    float elapsed = now - g_pickupDeathAt;
    if (!gone && elapsed < MEASURE_PICKUP_LIFE_WATCH)
    {
        return;
    }
    char lasted[16];
    GrenadeSeconds(gone ? elapsed : -1.0, lasted, sizeof(lasted));
    LogToGame("mapgen_puppet measure drop_life map=%s uid=%d weapon=%s lasted=%s watch=%.1f",
        map, uid, g_tryWeapon[t], lasted, MEASURE_PICKUP_LIFE_WATCH);
    PickupEnd(client);
}

// A drop_limit try: one give and drop per command, then a wait, then a count of the ownerless items.
void PickupLimitAct(int client, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    if (g_pickupDrops < MEASURE_PICKUP_LIMIT_DROPS)
    {
        int weapon = PickupGive(client, g_tryWeapon[t]);
        if (weapon == -1)
        {
            MeasureFail(client, "give");
            return;
        }
        SDKHooks_DropWeapon(client, weapon, NULL_VECTOR, NULL_VECTOR);
        g_pickupDrops++;
        g_pickupSince = now;
        return;
    }
    if (now - g_pickupSince < MEASURE_PICKUP_LIMIT_SETTLE)
    {
        return;
    }
    LogToGame("mapgen_puppet measure drop_limit map=%s uid=%d weapon=%s dropped=%d remaining=%d",
        map, uid, g_tryWeapon[t], g_pickupDrops, PickupClear(g_tryWeapon[t], false));
    PickupEnd(client);
}

// Removes the wall of an off-aim try, if there is one.
void PickupAimRemoveWall()
{
    int wall = EntRefToEntIndex(g_pickupWall);
    if (wall != INVALID_ENT_REFERENCE)
    {
        AcceptEntityInput(wall, "Kill");
    }
    g_pickupWall = INVALID_ENT_REFERENCE;
}

// The end of a pickup or drop try: removes its items, respawns the teammate and goes on.
void PickupEnd(int client)
{
    int t = g_measureTry;
    PickupRespawnTeammate();
    PickupAimRemoveWall();
    PickupClear(g_tryWeapon[t]);
    MeasureStripWeapons(client);
    g_measureWeapon = INVALID_ENT_REFERENCE;
    MeasureNext(client);
}

// The launcher tries of the measurement mode (mapgen_measure.inc): the flight, arming and spread of the
// round that a rocket or grenade launcher fires. The line formats are the contract with
// mapgen.build.measure_launcher (docs/dev/puppet-protocol.md, "Measurement lines").
//
// mapgen_puppet_measure_launchers names the launcher weapons (the operator takes them from the round
// server's theater, so none is written here). Each try is one shot: the puppet gets a new launcher, as a
// reload try gets its weapon, and fires it once along the damage lane of fixture_measure, from a point
// south of measure_damage_target toward it. The target is a second living puppet on the measuring
// puppet's team (as for the damage tries), with mp_friendlyfire on for the step. The health of both
// puppets is raised to MEASURE_DAMAGE_HEALTH for the shot, so no blast kills either.
//
// - flight: the puppet stands LAUNCHER_FLIGHT_DISTANCES units short of the target, which stands at
//   measure_damage_target, and fires level (pitch 0) toward it.
// - wall: the puppet stands at the lane's far end (3000 units short of the target) and fires level at a
//   wall spawned LAUNCHER_NEAR_DISTANCES units ahead of its eye.
// - puppet: the target stands LAUNCHER_NEAR_DISTANCES units ahead of the puppet, which aims at its chest.
// - puppet_enemy: as puppet, at LAUNCHER_ENEMY_DISTANCES, with a target puppet of the other team (no_enemy
//   when there is none), so a round that skips a teammate can hit it.
// - spread_aimed_still and spread_aimed_move: LAUNCHER_AIMED_SHOTS shots each as the spread tries, with the
//   aim button held; the shot waits for the iron sights (or LAUNCHER_AIM_SECONDS).
// - spread_still and spread_move: LAUNCHER_SPREAD_SHOTS shots each at a wall spawned
//   LAUNCHER_SPREAD_DISTANCE units ahead of the eye, fired level; a spread_move try strafes to its left
//   at LAUNCHER_MOVE_SPEED units per second and fires once it moves that fast (or after
//   LAUNCHER_MOVE_SECONDS). A grenade round falls to the floor short of the wall: its spread is the
//   angle between the view and the round's velocity when it is first seen, which the reader computes.
//
// The round is the first entity whose classname starts with "grenade_" or "rocket_", whose owner is the
// puppet and which was not there before the shot. A flight, wall or puppet try logs its origin and
// velocity in every command from then until it is gone (removed) or LAUNCHER_WATCH_SECONDS after the
// shot (live). Events of the round give their own lines: when it is first seen (spawn), a bounce (its
// velocity turned back or lost half its speed in one command), its grenade_detonate event (detonate),
// its removal and the damage either puppet took (hurt, from player_hurt). A spread try logs only the
// events. Each try ends with one launcher_shot line: the view, the eye, the stance and speed at the
// shot, the round's classname and its outcome.

#define LAUNCHER_FLIGHT 0
#define LAUNCHER_WALL 1
#define LAUNCHER_PUPPET 2
#define LAUNCHER_SPREAD_STILL 3
#define LAUNCHER_SPREAD_MOVE 4
#define LAUNCHER_PUPPET_ENEMY 5
#define LAUNCHER_AIMED_STILL 6
#define LAUNCHER_AIMED_MOVE 7
char LAUNCHER_TRIES[][] = {"flight", "wall", "puppet", "spread_still", "spread_move", "puppet_enemy", "spread_aimed_still", "spread_aimed_move"};
int LAUNCHER_FLIGHT_DISTANCES[] = {1000, 2000, 3000};
int LAUNCHER_NEAR_DISTANCES[] = {100, 200};
#define LAUNCHER_SPREAD_DISTANCE 2000
#define LAUNCHER_SPREAD_SHOTS 30
// The distances of a puppet_enemy try: inside and beyond the arming distance of a 40 mm round.
int LAUNCHER_ENEMY_DISTANCES[] = {300, 1000};
// The shots of each aimed spread try.
#define LAUNCHER_AIMED_SHOTS 15
// The longest wait, from the start of the try, for the iron sights to come up before the shot.
#define LAUNCHER_AIM_SECONDS 3.0
// The far end of the damage lane: the wall and spread tries fire from there.
#define LAUNCHER_LANE 3000.0
#define LAUNCHER_MOVE_SPEED 200.0
#define LAUNCHER_MOVE_SECONDS 1.5
// The wall of a wall or spread try: LAUNCHER_WALL_THICK thick, from the floor of the lane to its
// ceiling, and wide enough to catch a round off the view by 15 degrees at the spread distance.
#define LAUNCHER_WALL_THICK 16.0
#define LAUNCHER_WALL_HALF_WIDTH 560.0
#define LAUNCHER_WALL_DOWN 80.0
#define LAUNCHER_WALL_UP 320.0
// The aim point of a puppet try: the target's chest, up from its feet.
#define LAUNCHER_CHEST 50.0
// How long after the press the try waits for the round to appear, and how long it watches the round.
#define LAUNCHER_SPAWN_SECONDS 1.0
#define LAUNCHER_WATCH_SECONDS 8.0
// The most rounds the puppet can own before a shot (a smoke round lingers) that the try leaves aside.
#define LAUNCHER_KNOWN 16
// A bounce: the velocity turned back, or the speed fell below this share of the speed before, while the
// speed before was at least LAUNCHER_BOUNCE_SPEED.
#define LAUNCHER_BOUNCE_SHARE 0.5
#define LAUNCHER_BOUNCE_SPEED 100.0
// The most weapons mapgen_puppet_measure_launchers can name.
#define MEASURE_MAX_LAUNCHERS 16

ConVar g_measureLaunchers;
// The shot number of each launcher try among the tries of its weapon, kind and distance.
int g_tryLauncherShot[MEASURE_MAX_TRIES];
// The running launcher try: the round (an entity reference), its classname, the rounds the puppet owned
// before the shot, when the trigger went down (-1 before), its
// last velocity, whether it bounced, whether its detonation came, the damage each puppet took, the target,
// the spawned wall and the view, eye, stance and speed at the shot.
int g_launcherRound = INVALID_ENT_REFERENCE;
char g_launcherClass[64];
int g_launcherKnown[LAUNCHER_KNOWN];
int g_launcherKnownCount = 0;
float g_launcherShotAt = -1.0;
float g_launcherLast[3];
float g_launcherLastVelocity[3];
float g_launcherLastAt;
bool g_launcherBounced = false;
bool g_launcherDetonated = false;
int g_launcherDamage = 0;
int g_launcherSelfDamage = 0;
int g_launcherTarget = 0;
int g_launcherWall = INVALID_ENT_REFERENCE;
float g_launcherEye[3];
float g_launcherView[3];
int g_launcherStance = 0;
float g_launcherSpeed = 0.0;
float g_launcherTargetAt[3];

void LauncherCreateConVars()
{
    g_measureLaunchers = CreateConVar("mapgen_puppet_measure_launchers", "", "Comma-separated launcher weapon classnames whose round flight, arming and spread the launcher_fire step measures");
}

// Whether `kind` is a launcher try.
bool LauncherKind(int kind)
{
    return kind == MEASURE_LAUNCHER;
}

// Adds one launcher try: `station` is where the puppet stands.
void LauncherAdd(const float station[3], int kind, int distance, int shot, const char[] weapon)
{
    int before = g_measureTries;
    MeasureAdd(MEASURE_LAUNCHER, station, distance, kind, weapon);
    if (g_measureTries > before)
    {
        g_tryLauncherShot[before] = shot;
    }
}

// The point `distance` units short of measure_damage_target along the damage lane (toward -y).
void LauncherLanePoint(const float target[3], float distance, float point[3])
{
    point = target;
    point[1] -= distance;
}

// The launcher tries of every weapon of mapgen_puppet_measure_launchers: one step for each weapon.
// A map without measure_damage_target has none.
void LauncherAddTries()
{
    float target[3];
    if (!MeasureStation("measure_damage_target", target))
    {
        return;
    }
    char list[512];
    char weapons[MEASURE_MAX_LAUNCHERS][64];
    g_measureLaunchers.GetString(list, sizeof(list));
    int count = ExplodeString(list, ",", weapons, sizeof(weapons), sizeof(weapons[]));
    float station[3];
    float far[3];
    LauncherLanePoint(target, LAUNCHER_LANE, far);
    for (int w = 0; w < count; w++)
    {
        TrimString(weapons[w]);
        if (weapons[w][0] == '\0')
        {
            continue;
        }
        for (int i = 0; i < sizeof(LAUNCHER_FLIGHT_DISTANCES); i++)
        {
            LauncherLanePoint(target, float(LAUNCHER_FLIGHT_DISTANCES[i]), station);
            LauncherAdd(station, LAUNCHER_FLIGHT, LAUNCHER_FLIGHT_DISTANCES[i], 0, weapons[w]);
        }
        for (int i = 0; i < sizeof(LAUNCHER_NEAR_DISTANCES); i++)
        {
            LauncherAdd(far, LAUNCHER_WALL, LAUNCHER_NEAR_DISTANCES[i], 0, weapons[w]);
            LauncherLanePoint(target, float(LAUNCHER_NEAR_DISTANCES[i]), station);
            LauncherAdd(station, LAUNCHER_PUPPET, LAUNCHER_NEAR_DISTANCES[i], 0, weapons[w]);
        }
        for (int i = 0; i < sizeof(LAUNCHER_ENEMY_DISTANCES); i++)
        {
            LauncherLanePoint(target, float(LAUNCHER_ENEMY_DISTANCES[i]), station);
            LauncherAdd(station, LAUNCHER_PUPPET_ENEMY, LAUNCHER_ENEMY_DISTANCES[i], 0, weapons[w]);
        }
        for (int kind = LAUNCHER_SPREAD_STILL; kind <= LAUNCHER_SPREAD_MOVE; kind++)
        {
            for (int shot = 0; shot < LAUNCHER_SPREAD_SHOTS; shot++)
            {
                LauncherAdd(far, kind, LAUNCHER_SPREAD_DISTANCE, shot, weapons[w]);
            }
        }
        for (int kind = LAUNCHER_AIMED_STILL; kind <= LAUNCHER_AIMED_MOVE; kind++)
        {
            for (int shot = 0; shot < LAUNCHER_AIMED_SHOTS; shot++)
            {
                LauncherAdd(far, kind, LAUNCHER_SPREAD_DISTANCE, shot, weapons[w]);
            }
        }
    }
}

// Whether a try of `tryKind` has its target at the try's distance ahead of the station.
bool LauncherTargetAhead(int tryKind)
{
    return tryKind == LAUNCHER_PUPPET || tryKind == LAUNCHER_FLIGHT || tryKind == LAUNCHER_PUPPET_ENEMY;
}

// Whether a try of `tryKind` is a spread try (a level shot at a wall 2000 units ahead).
bool LauncherSpreadVariant(int tryKind)
{
    return (tryKind >= LAUNCHER_SPREAD_STILL && tryKind <= LAUNCHER_SPREAD_MOVE) || tryKind >= LAUNCHER_AIMED_STILL;
}

// Whether a try of `tryKind` holds the aim button, and whether it strafes.
bool LauncherAimedVariant(int tryKind)
{
    return tryKind == LAUNCHER_AIMED_STILL || tryKind == LAUNCHER_AIMED_MOVE;
}

bool LauncherMovingVariant(int tryKind)
{
    return tryKind == LAUNCHER_SPREAD_MOVE || tryKind == LAUNCHER_AIMED_MOVE;
}

// A living puppet on the other team than `client`, or 0 when there is none.
int LauncherEnemy(int client)
{
    int team = PuppetTeam(client);
    for (int i = 0; i < g_puppetCount; i++)
    {
        int other = g_puppets[i];
        if (other != client && g_puppetTeam[i] != team && IsClientInGame(other) && IsPlayerAlive(other))
        {
            return other;
        }
    }
    return 0;
}

// Where the target stands in the running try: at measure_damage_target, or for a puppet try at the try's
// distance ahead of the shooter's station.
void LauncherTargetPoint(int t, float point[3])
{
    point = g_tryStation[t];
    if (LauncherTargetAhead(g_tryVariant[t]))
    {
        point[1] += float(g_tryHeight[t]);
    }
    else
    {
        point[1] += LAUNCHER_LANE;
    }
}

// Stands the target at its point, facing the shooter, still.
void LauncherPlaceTarget()
{
    if (g_launcherTarget == 0 || !IsClientInGame(g_launcherTarget) || !IsPlayerAlive(g_launcherTarget))
    {
        return;
    }
    float view[3] = {0.0, 270.0, 0.0};
    float still[3] = {0.0, 0.0, 0.0};
    TeleportEntity(g_launcherTarget, g_launcherTargetAt, view, still);
}

// Raises the health and maximum health of `client`, so no blast kills it.
void LauncherRaiseHealth(int client)
{
    if (client == 0 || !IsClientInGame(client) || !IsPlayerAlive(client))
    {
        return;
    }
    if (HasEntProp(client, Prop_Data, "m_iMaxHealth"))
    {
        SetEntProp(client, Prop_Data, "m_iMaxHealth", MEASURE_DAMAGE_HEALTH);
    }
    SetEntityHealth(client, MEASURE_DAMAGE_HEALTH);
}

// Puts the spawn health back on `client`.
void LauncherLowerHealth(int client)
{
    if (client == 0 || !IsClientInGame(client) || !IsPlayerAlive(client))
    {
        return;
    }
    if (HasEntProp(client, Prop_Data, "m_iMaxHealth"))
    {
        SetEntProp(client, Prop_Data, "m_iMaxHealth", MEASURE_DAMAGE_SPAWN_HEALTH);
    }
    SetEntityHealth(client, MEASURE_DAMAGE_SPAWN_HEALTH);
}

// The view of the shooter in a launcher try: level along the lane (+y), or at the target's chest in a
// puppet try.
void LauncherView(int client, float angles[3])
{
    int t = g_measureTry;
    angles[0] = 0.0;
    angles[1] = 90.0;
    if (g_tryVariant[t] != LAUNCHER_PUPPET && g_tryVariant[t] != LAUNCHER_PUPPET_ENEMY)
    {
        return;
    }
    float aim[3];
    LauncherTargetPoint(t, aim);
    aim[2] += LAUNCHER_CHEST;
    float eye[3];
    float line[3];
    float view[3];
    GetClientEyePosition(client, eye);
    SubtractVectors(aim, eye, line);
    GetVectorAngles(line, view);
    if (view[0] > 180.0)
    {
        view[0] -= 360.0;
    }
    angles[0] = view[0];
    angles[1] = view[1];
}

// Whether `entity` is a round the puppet owns: a grenade or rocket entity whose owner or thrower is it.
bool LauncherOwnedRound(int entity, int client, char[] classname, int size)
{
    if (!IsValidEntity(entity) || !GetEntityClassname(entity, classname, size))
    {
        return false;
    }
    if (StrContains(classname, "grenade_") != 0 && StrContains(classname, "rocket_") != 0)
    {
        return false;
    }
    if (HasEntProp(entity, Prop_Send, "m_hOwnerEntity") && GetEntPropEnt(entity, Prop_Send, "m_hOwnerEntity") == client)
    {
        return true;
    }
    return HasEntProp(entity, Prop_Send, "m_hThrower") && GetEntPropEnt(entity, Prop_Send, "m_hThrower") == client;
}

// Records the rounds the puppet owns before the shot, so the try takes only a new one.
void LauncherRememberRounds(int client)
{
    g_launcherKnownCount = 0;
    char classname[64];
    for (int entity = MaxClients + 1; entity < GetMaxEntities() && g_launcherKnownCount < LAUNCHER_KNOWN; entity++)
    {
        if (LauncherOwnedRound(entity, client, classname, sizeof(classname)))
        {
            g_launcherKnown[g_launcherKnownCount++] = EntIndexToEntRef(entity);
        }
    }
}

// The new round of the puppet, or -1 when none is there yet.
int LauncherFindRound(int client)
{
    char classname[64];
    for (int entity = MaxClients + 1; entity < GetMaxEntities(); entity++)
    {
        if (!LauncherOwnedRound(entity, client, classname, sizeof(classname)))
        {
            continue;
        }
        int ref = EntIndexToEntRef(entity);
        bool known = false;
        for (int i = 0; i < g_launcherKnownCount; i++)
        {
            known = known || g_launcherKnown[i] == ref;
        }
        if (!known)
        {
            strcopy(g_launcherClass, sizeof(g_launcherClass), classname);
            return entity;
        }
    }
    return -1;
}

// Spawns the wall of a wall or spread try `distance` units ahead of the eye along the lane; false when the
// game made no wall. The wall is a box of the puppet's model made solid and not drawn, as the off-aim
// pickup tries make theirs.
bool LauncherSpawnWall(int client, float distance)
{
    char model[PLATFORM_MAX_PATH];
    GetClientModel(client, model, sizeof(model));
    int wall = CreateEntityByName("func_brush");
    if (wall == -1 || model[0] == '\0')
    {
        return false;
    }
    DispatchSpawn(wall);
    ActivateEntity(wall);
    SetEntityModel(wall, model);
    float mins[3];
    float maxs[3];
    mins[0] = -LAUNCHER_WALL_HALF_WIDTH;
    mins[1] = 0.0;
    mins[2] = -LAUNCHER_WALL_DOWN;
    maxs[0] = LAUNCHER_WALL_HALF_WIDTH;
    maxs[1] = LAUNCHER_WALL_THICK;
    maxs[2] = LAUNCHER_WALL_UP;
    SetEntPropVector(wall, Prop_Send, "m_vecMins", mins);
    SetEntPropVector(wall, Prop_Send, "m_vecMaxs", maxs);
    SetEntProp(wall, Prop_Send, "m_nSolidType", PICKUP_AIM_SOLID_BBOX);
    SetEntProp(wall, Prop_Send, "m_fEffects", GetEntProp(wall, Prop_Send, "m_fEffects") | PICKUP_AIM_NODRAW);
    float place[3];
    GetClientEyePosition(client, place);
    place[1] += distance;
    TeleportEntity(wall, place, NULL_VECTOR, NULL_VECTOR);
    g_launcherWall = EntIndexToEntRef(wall);
    return true;
}

// Ends what a launcher try changed: removes its wall and puts the spawn health back on both puppets.
void LauncherCleanup(int client)
{
    int wall = EntRefToEntIndex(g_launcherWall);
    if (wall != INVALID_ENT_REFERENCE)
    {
        AcceptEntityInput(wall, "Kill");
    }
    g_launcherWall = INVALID_ENT_REFERENCE;
    LauncherLowerHealth(client);
    LauncherLowerHealth(g_launcherTarget);
}

// Logs one event of the round of the running try.
void LauncherEvent(int client, const char[] event, const float at[3], const float velocity[3], const char[] victim, int damage)
{
    int t = g_measureTry;
    char map[64];
    GetCurrentMap(map, sizeof(map));
    LogToGame("mapgen_puppet measure launcher_event map=%s uid=%d weapon=%s try=%s distance=%d shot=%d event=%s t=%.4f x=%.1f y=%.1f z=%.1f vx=%.1f vy=%.1f vz=%.1f victim=%s damage=%d",
        map, GetClientUserId(client), g_tryWeapon[t], LAUNCHER_TRIES[g_tryVariant[t]], g_tryHeight[t], g_tryLauncherShot[t],
        event, GetGameTime() - g_launcherShotAt, at[0], at[1], at[2], velocity[0], velocity[1], velocity[2], victim, damage);
}

// Logs the launcher_shot line of the running try, cleans up and ends it.
void LauncherEnd(int client, const char[] outcome)
{
    int t = g_measureTry;
    char map[64];
    GetCurrentMap(map, sizeof(map));
    LogToGame("mapgen_puppet measure launcher_shot map=%s uid=%d weapon=%s try=%s distance=%d shot=%d stance=%d speed=%.1f eye_x=%.1f eye_y=%.1f eye_z=%.1f pitch=%.2f yaw=%.2f round=%s outcome=%s bounced=%d damage=%d self_damage=%d",
        map, GetClientUserId(client), g_tryWeapon[t], LAUNCHER_TRIES[g_tryVariant[t]], g_tryHeight[t], g_tryLauncherShot[t],
        g_launcherStance, g_launcherSpeed, g_launcherEye[0], g_launcherEye[1], g_launcherEye[2], g_launcherView[0],
        g_launcherView[1], g_launcherClass[0] == '\0' ? "none" : g_launcherClass, outcome, g_launcherBounced ? 1 : 0,
        g_launcherDamage, g_launcherSelfDamage);
    LauncherCleanup(client);
    MeasureNext(client);
}

// Clears the running launcher try.
void LauncherReset()
{
    g_launcherRound = INVALID_ENT_REFERENCE;
    g_launcherClass[0] = '\0';
    g_launcherKnownCount = 0;
    g_launcherShotAt = -1.0;
    g_launcherBounced = false;
    g_launcherDetonated = false;
    g_launcherDamage = 0;
    g_launcherSelfDamage = 0;
    g_launcherTarget = 0;
}

// One command of a launcher try. Step 0 sets the try up, step 1 waits for the weapon (and for a moving
// try, the speed) and fires, step 2 waits for the round, step 3 watches it.
void LauncherAct(int client, int &buttons, float vel[3], float now)
{
    int t = g_measureTry;
    int kind = g_tryVariant[t];
    if (g_measureStep == 0)
    {
        LauncherReset();
        bool enemy = kind == LAUNCHER_PUPPET_ENEMY;
        g_launcherTarget = enemy ? LauncherEnemy(client) : GrenadeTeammate(client);
        if (g_launcherTarget == 0)
        {
            MeasureFail(client, enemy ? "no_enemy" : "no_teammate");
            return;
        }
        DamageFriendlyFireOn(client);
        LauncherTargetPoint(t, g_launcherTargetAt);
        LauncherPlaceTarget();
        if ((kind == LAUNCHER_WALL || LauncherSpreadVariant(kind))
            && !LauncherSpawnWall(client, kind == LAUNCHER_WALL ? float(g_tryHeight[t]) : float(LAUNCHER_SPREAD_DISTANCE)))
        {
            MeasureFail(client, "no_wall");
            return;
        }
        g_measureStep = 1;
        return;
    }
    LauncherPlaceTarget();
    LauncherRaiseHealth(client);
    LauncherRaiseHealth(g_launcherTarget);
    float velocity[3];
    GetEntPropVector(client, Prop_Data, "m_vecVelocity", velocity);
    if (g_measureStep == 1)
    {
        int weapon = EntRefToEntIndex(g_measureWeapon);
        if (weapon == INVALID_ENT_REFERENCE)
        {
            MeasureFail(client, "weapon_gone");
            return;
        }
        bool moving = LauncherMovingVariant(kind);
        bool aimed = LauncherAimedVariant(kind);
        if (aimed)
        {
            // Hold the aim button from the start: the shot waits for the iron sights to come up.
            buttons |= INS_AIM;
        }
        if (moving)
        {
            // Sidemove to the left of the view (+y is ahead, so the left is -x), as fast as the try wants:
            // the engine moves a player at the asked speed when it is below the player's run speed.
            vel[1] = -LAUNCHER_MOVE_SPEED;
            buttons |= INS_LEFT;
        }
        float speed = SquareRoot(velocity[0] * velocity[0] + velocity[1] * velocity[1]);
        bool sights = !aimed || MeasureAimRangeSights(client) || now - g_measureSince >= LAUNCHER_AIM_SECONDS;
        bool fast = !moving || speed >= LAUNCHER_MOVE_SPEED * 0.95 || now - g_measureSince >= LAUNCHER_MOVE_SECONDS;
        if (!fast || !sights || !WeaponReady(weapon) || InReload(weapon))
        {
            if (now - g_measureSince >= MEASURE_EQUIP_SECONDS + LAUNCHER_MOVE_SECONDS + LAUNCHER_AIM_SECONDS)
            {
                MeasureFail(client, "not_ready");
            }
            return;
        }
        LauncherRememberRounds(client);
        buttons |= INS_ATTACK1;
        g_launcherShotAt = now;
        GetClientEyePosition(client, g_launcherEye);
        GetClientEyeAngles(client, g_launcherView);
        if (g_launcherView[0] > 180.0)
        {
            g_launcherView[0] -= 360.0;
        }
        g_launcherStance = GetEntProp(client, Prop_Send, "m_iCurrentStance");
        g_launcherSpeed = speed;
        g_measureStep = 2;
        return;
    }
    if (LauncherMovingVariant(kind) && g_measureStep == 2)
    {
        vel[1] = -LAUNCHER_MOVE_SPEED;
        buttons |= INS_LEFT;
    }
    if (LauncherAimedVariant(kind) && g_measureStep == 2)
    {
        buttons |= INS_AIM;
    }
    if (g_measureStep == 2)
    {
        int round = LauncherFindRound(client);
        if (round == -1)
        {
            if (now - g_launcherShotAt >= LAUNCHER_SPAWN_SECONDS)
            {
                LauncherEnd(client, "none");
            }
            return;
        }
        g_launcherRound = EntIndexToEntRef(round);
        GetEntPropVector(round, Prop_Data, "m_vecAbsOrigin", g_launcherLast);
        GetEntPropVector(round, Prop_Data, "m_vecAbsVelocity", g_launcherLastVelocity);
        g_launcherLastAt = now;
        LauncherEvent(client, "spawn", g_launcherLast, g_launcherLastVelocity, "none", 0);
        g_measureStep = 3;
        return;
    }
    int round = EntRefToEntIndex(g_launcherRound);
    if (round == INVALID_ENT_REFERENCE)
    {
        LauncherEvent(client, "removed", g_launcherLast, g_launcherLastVelocity, "none", 0);
        LauncherEnd(client, g_launcherDetonated ? "detonated" : "removed");
        return;
    }
    float at[3];
    float speed[3];
    GetEntPropVector(round, Prop_Data, "m_vecAbsOrigin", at);
    GetEntPropVector(round, Prop_Data, "m_vecAbsVelocity", speed);
    // A physics round (a 40 mm grenade) keeps its launch velocity in this property: take the move since the
    // last command instead.
    float elapsed = now - g_launcherLastAt;
    if (elapsed > 0.0)
    {
        for (int axis = 0; axis < 3; axis++)
        {
            speed[axis] = (at[axis] - g_launcherLast[axis]) / elapsed;
        }
    }
    g_launcherLastAt = now;
    float before = GetVectorLength(g_launcherLastVelocity);
    if (before >= LAUNCHER_BOUNCE_SPEED
        && (GetVectorDotProduct(speed, g_launcherLastVelocity) < 0.0 || GetVectorLength(speed) < before * LAUNCHER_BOUNCE_SHARE))
    {
        g_launcherBounced = true;
        LauncherEvent(client, "bounce", at, speed, "none", 0);
    }
    g_launcherLast = at;
    g_launcherLastVelocity = speed;
    if (!LauncherSpreadVariant(kind))
    {
        char map[64];
        GetCurrentMap(map, sizeof(map));
        LogToGame("mapgen_puppet measure launcher_tick map=%s uid=%d weapon=%s try=%s distance=%d shot=%d t=%.4f x=%.1f y=%.1f z=%.1f vx=%.1f vy=%.1f vz=%.1f",
            map, GetClientUserId(client), g_tryWeapon[t], LAUNCHER_TRIES[kind], g_tryHeight[t], g_tryLauncherShot[t],
            now - g_launcherShotAt, at[0], at[1], at[2], speed[0], speed[1], speed[2]);
    }
    if (now - g_launcherShotAt >= LAUNCHER_WATCH_SECONDS)
    {
        LauncherEvent(client, "live", at, speed, "none", 0);
        LauncherEnd(client, g_launcherDetonated ? "detonated" : "live");
    }
}

// A grenade_detonate event: logs the detonation of the round of the running launcher try.
void LauncherDetonated(int entity, float x, float y, float z)
{
    if (g_measureClient == 0 || g_measureState != MEASURE_ACT || !LauncherKind(g_tryKind[g_measureTry])
        || g_launcherRound == INVALID_ENT_REFERENCE || g_launcherDetonated || EntRefToEntIndex(g_launcherRound) != entity)
    {
        return;
    }
    g_launcherDetonated = true;
    float at[3];
    at[0] = x;
    at[1] = y;
    at[2] = z;
    LauncherEvent(g_measureClient, "detonate", at, g_launcherLastVelocity, "none", 0);
}

// A player_hurt event: logs the damage the shooter or the target took during a launcher try.
void LauncherHurt(int victim, int damage)
{
    if (g_measureClient == 0 || g_measureState != MEASURE_ACT || !LauncherKind(g_tryKind[g_measureTry])
        || g_launcherShotAt < 0.0 || victim == 0 || (victim != g_measureClient && victim != g_launcherTarget))
    {
        return;
    }
    bool self = victim == g_measureClient;
    if (self)
    {
        g_launcherSelfDamage += damage;
    }
    else
    {
        g_launcherDamage += damage;
    }
    float at[3];
    GetClientAbsOrigin(victim, at);
    float still[3] = {0.0, 0.0, 0.0};
    LauncherEvent(g_measureClient, "hurt", at, still, self ? "shooter" : "target", damage);
}

// The kit-change tries of the measurement puppet: when a kit change made in a resupply zone takes effect.
// They live in this file to keep the plugin within the build service's file cap for an engine check.
//
// - kit_change_at: in the Security spawn zone, the puppet resupplies with one primary in its kit (the
//   old weapon), waits the try's seconds, then changes the kit to another primary (the new weapon) as a
//   player does: it sells the kit (inventory_sell_all) and buys the new weapon (inventory_buy_weapon),
//   as the rack resupply tries do (MeasureSellKit, MeasureBuy). Then it sends inventory_resupply on
//   every command until it holds the new weapon. When it does not hold it after the resupply delay and
//   KIT_CHANGE_SLACK_SECONDS, it forces a respawn and waits for the new weapon. The game's resupply
//   delay is what the try times, so the try sets the resupply delay cvars to
//   mapgen_puppet_measure_kit_change_delay (the checkpoint cfg's flat 15 s by default, no penalty)
//   while it runs, and puts them back to 0 (MeasureNoResupplyDelay) when it ends. The first resupply of
//   a try also waits out the delay of the try before it: the puppet holds no weapon then, and the try
//   counts from the first resupply that gave the old weapon back.
//
// One kit_change_at line per try: the seconds waited before the change, the delay, the two weapons, the
// game ticks of the first resupply, of the change and of the first command that held the new weapon,
// the seconds from the change and from the first resupply to it, and what gave the new weapon: buy
// (already held right after the buy), resupply or respawn.

// The seconds a try waits after its first resupply before it changes the kit, from
// mapgen_puppet_measure_kit_change_waits; and how many tries each wait gets.
#define KIT_CHANGE_MAX_WAITS 16
// How long past the resupply delay a try keeps sending inventory_resupply before it respawns instead,
// and how long its first resupply may take past the delay.
#define KIT_CHANGE_SLACK_SECONDS 10.0
char KIT_CHANGE_BY[][] = {"buy", "resupply", "respawn"};
#define KIT_CHANGE_BY_BUY 0
#define KIT_CHANGE_BY_RESUPPLY 1
#define KIT_CHANGE_BY_RESPAWN 2

ConVar g_measureKitChangeWeapons;
ConVar g_measureKitChangeWaits;
ConVar g_measureKitChangeTries;
ConVar g_measureKitChangeDelay;
// The seconds each try waits before the change, by try index.
float g_kitChangeWait[MEASURE_MAX_TRIES];
// The new weapon of every kit-change try.
char g_kitChangeNew[64];
// The running try: the delay it set, when its current phase began, and the game time and tick of its
// first resupply and of its change.
int g_kitChangeDelaySet = 0;
float g_kitChangeSince = 0.0;
float g_kitChangeResuppliedAt = 0.0;
int g_kitChangeResuppliedTick = 0;
float g_kitChangeAt = 0.0;
int g_kitChangeTick = 0;

void KitChangeCreateConVars()
{
    g_measureKitChangeWeapons = CreateConVar("mapgen_puppet_measure_kit_change_weapons", "", "Two primary classnames, old,new: the kit_change_at tries change the kit from the first to the second; empty takes the first two of mapgen_puppet_measure_weapons");
    g_measureKitChangeWaits = CreateConVar("mapgen_puppet_measure_kit_change_waits", "1,5,10,15,16,20", "Comma-separated seconds that a kit_change_at try waits after its resupply before it changes the kit");
    g_measureKitChangeTries = CreateConVar("mapgen_puppet_measure_kit_change_tries", "3", "How many kit_change_at tries each wait gets", _, true, 1.0, true, 10.0);
    g_measureKitChangeDelay = CreateConVar("mapgen_puppet_measure_kit_change_delay", "15", "The resupply delay in seconds that the kit_change_at tries run with (the checkpoint cfg's value)", _, true, 0.0, true, 60.0);
}

// The old and new weapon of the tries; false when the cvars do not name two.
bool KitChangeWeapons(char[] old, int oldSize, char[] fresh, int freshSize)
{
    char list[512];
    char weapons[MEASURE_MAX_WEAPONS][64];
    g_measureKitChangeWeapons.GetString(list, sizeof(list));
    TrimString(list);
    if (list[0] == '\0')
    {
        g_measureWeapons.GetString(list, sizeof(list));
    }
    int count = ExplodeString(list, ",", weapons, MEASURE_MAX_WEAPONS, sizeof(weapons[]));
    int found = 0;
    for (int w = 0; w < count && found < 2; w++)
    {
        TrimString(weapons[w]);
        if (weapons[w][0] == '\0')
        {
            continue;
        }
        if (found == 0)
        {
            strcopy(old, oldSize, weapons[w]);
        }
        else
        {
            strcopy(fresh, freshSize, weapons[w]);
        }
        found++;
    }
    return found == 2;
}

// Plans the kit-change tries at the resupply zone: each wait of mapgen_puppet_measure_kit_change_waits,
// in its order, mapgen_puppet_measure_kit_change_tries times.
void KitChangeAddTries(const float zone[3])
{
    char old[64];
    if (!KitChangeWeapons(old, sizeof(old), g_kitChangeNew, sizeof(g_kitChangeNew)))
    {
        return;
    }
    char list[256];
    char waits[KIT_CHANGE_MAX_WAITS][16];
    g_measureKitChangeWaits.GetString(list, sizeof(list));
    int count = ExplodeString(list, ",", waits, KIT_CHANGE_MAX_WAITS, sizeof(waits[]));
    for (int i = 0; i < count; i++)
    {
        TrimString(waits[i]);
        if (waits[i][0] == '\0')
        {
            continue;
        }
        float wait = StringToFloat(waits[i]);
        if (wait < 0.0)
        {
            continue;
        }
        for (int n = 0; n < g_measureKitChangeTries.IntValue; n++)
        {
            int before = g_measureTries;
            MeasureAdd(MEASURE_KIT_CHANGE, zone, 0, 0, old);
            if (g_measureTries > before)
            {
                g_kitChangeWait[before] = wait;
            }
        }
    }
}

// Sets the resupply delay cvars to `seconds` with no penalty.
void KitChangeSetDelay(int seconds)
{
    for (int i = 0; i < sizeof(MEASURE_RESUPPLY_DELAY_CVARS); i++)
    {
        ConVar cvar = FindConVar(MEASURE_RESUPPLY_DELAY_CVARS[i]);
        if (cvar != null)
        {
            cvar.SetInt(StrContains(MEASURE_RESUPPLY_DELAY_CVARS[i], "penalty") >= 0 ? 0 : seconds);
        }
    }
}

// Ends a kit-change try: the other resupply tries run with no delay.
void KitChangeEnd()
{
    MeasureNoResupplyDelay();
}

// Logs the try's line and goes on with the next try.
void KitChangeTook(int client, float now, int by, const char[] map, int uid)
{
    int t = g_measureTry;
    LogToGame("mapgen_puppet measure kit_change_at map=%s uid=%d wait=%.2f delay=%d old=%s new=%s resupply_tick=%d change_tick=%d took_tick=%d seconds=%.4f after_resupply=%.4f by=%s",
        map, uid, g_kitChangeWait[t], g_kitChangeDelaySet, g_tryWeapon[t], g_kitChangeNew, g_kitChangeResuppliedTick,
        g_kitChangeTick, GetGameTickCount(), now - g_kitChangeAt, now - g_kitChangeResuppliedAt, KIT_CHANGE_BY[by]);
    MeasureNext(client);
}

// One command of a kit-change try. Step 0 sets the delay, buys the old weapon into the kit and takes the
// puppet's weapons; step 1 resupplies until the old weapon is back; step 2 waits the try's seconds and
// changes the kit; step 3 resupplies until the new weapon is held, then respawns; step 4 waits for the
// respawn to give the new weapon.
void KitChangeAct(int client, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    if (g_measureStep == 0)
    {
        if (!g_zoneFound)
        {
            MeasureFail(client, "no_resupply_zone");
            return;
        }
        g_kitChangeDelaySet = g_measureKitChangeDelay.IntValue;
        KitChangeSetDelay(g_kitChangeDelaySet);
        MeasureSellKit(client);
        MeasureBuy(client, g_tryWeapon[t]);
        if (!g_measureBuySpent)
        {
            MeasureFail(client, "buy_refused");
            return;
        }
        MeasureStripWeapons(client);
        g_kitChangeSince = now;
        g_measureStep = 1;
        return;
    }
    float limit = float(g_kitChangeDelaySet) + KIT_CHANGE_SLACK_SECONDS;
    if (g_measureStep == 1)
    {
        MeasureResupply(client);
        if (MeasureOwned(client, g_tryWeapon[t]) != -1)
        {
            g_kitChangeResuppliedAt = now;
            g_kitChangeResuppliedTick = GetGameTickCount();
            g_measureStep = 2;
        }
        else if (now - g_kitChangeSince >= limit)
        {
            MeasureFail(client, "no_refill");
        }
        return;
    }
    if (g_measureStep == 2)
    {
        if (now - g_kitChangeResuppliedAt < g_kitChangeWait[t])
        {
            return;
        }
        MeasureSellKit(client);
        MeasureBuy(client, g_kitChangeNew);
        if (!g_measureBuySpent)
        {
            MeasureFail(client, "buy_refused");
            return;
        }
        g_kitChangeAt = now;
        g_kitChangeTick = GetGameTickCount();
        if (MeasureOwned(client, g_kitChangeNew) != -1)
        {
            KitChangeTook(client, now, KIT_CHANGE_BY_BUY, map, uid);
            return;
        }
        g_measureStep = 3;
        return;
    }
    if (g_measureStep == 3)
    {
        if (now - g_kitChangeAt < limit)
        {
            MeasureResupply(client);
            if (MeasureOwned(client, g_kitChangeNew) != -1)
            {
                KitChangeTook(client, now, KIT_CHANGE_BY_RESUPPLY, map, uid);
            }
            return;
        }
        if (!ForceRespawnPuppet(client))
        {
            MeasureFail(client, "no_respawn");
            return;
        }
        g_kitChangeSince = now;
        g_measureStep = 4;
        return;
    }
    if (IsPlayerAlive(client) && MeasureOwned(client, g_kitChangeNew) != -1)
    {
        KitChangeTook(client, now, KIT_CHANGE_BY_RESPAWN, map, uid);
        return;
    }
    if (now - g_kitChangeSince >= MEASURE_RACK_SECONDS)
    {
        MeasureFail(client, "no_kit");
    }
}

// The drop_settle tries: how far a dropped weapon or a thrown
// grenade travels on flat ground and on a ramp. The line format is the contract with
// mapgen.build.measure_drop_settle (docs/dev/puppet-protocol.md, "Measurement lines").
//
// The items come from mapgen_puppet_measure_drop (firearms the puppet drops, with SDKHooks_DropWeapon as
// the drop_limit tries drop one) and mapgen_puppet_measure_drop_throw (throwables the puppet throws
// overhand, a tap of fire); the engine check sets them, so no classname is written here. Each item runs
// at each station of DROP_SURFACES that the map has (measure_drop_<surface> in fixture_measure: the flat
// lane, and the foot and the top of the 30 and 40 degree ramps), at each speed of DROP_SPEEDS,
// DROP_TRIES times.
//
// A try holds the puppet at the point where it settled and, each command, sets its velocity to the try's
// speed along its view (east, or west on a down surface; the view is level). After DROP_RUNUP seconds a
// drop try drops the weapon; a throw try taps fire until the game's grenade_thrown event and then finds
// the puppet's new grenade entity. From then on the puppet stands still, and the plugin logs one line per
// tick with the item's origin until the item stays within DROP_REST_MOVE units for DROP_REST_SECONDS
// (settled=1 on that last line), the game removes it (a grenade that went off), or DROP_WATCH seconds
// pass. The puppet takes no damage during a try, so its own frag or fire does not end the run. The try
// removes its item at the end, and removes any grenade of the puppet's before it throws, so the entity it
// follows is the one it threw.

#define DROP_TRIES 3
char DROP_SURFACES[][] = {"flat", "30_up", "30_down", "40_up", "40_down"};
float DROP_SPEEDS[] = {0.0, 200.0, 400.0};
// The seconds the puppet is held at the try's speed before the drop or the first tap of fire.
#define DROP_RUNUP 0.2
// The most seconds a throw try taps fire before the throw, and waits for the grenade entity after it.
#define DROP_THROW_LIMIT 4.0
#define DROP_FIND_LIMIT 1.0
// The longest watch of an item, in game seconds.
#define DROP_WATCH 10.0
// An item that moved less than DROP_REST_MOVE units from one tick to the next for DROP_REST_SECONDS has
// stopped.
#define DROP_REST_MOVE 0.1
#define DROP_REST_SECONDS 0.5

ConVar g_measureDrop;
ConVar g_measureDropThrow;
// The try number of each try within its case (item, surface and speed), and whether it throws.
int g_tryDropTry[MEASURE_MAX_TRIES];
bool g_tryDropThrows[MEASURE_MAX_TRIES];
// The running try: the item followed, the game time of the grenade_thrown event (-1 before it), the tick
// the watch began, the item's last origin and the game time from which it has not moved.
int g_dropItem = INVALID_ENT_REFERENCE;
float g_dropThrownAt = -1.0;
int g_dropStartTick = 0;
float g_dropLast[3];
float g_dropStillSince = -1.0;
// Whether the detour of mapgen_bounce.inc set the spin of the grenade of the running bounce try.
bool g_bounceSpun;
// The client whose damage the drop tries block, 0 for none.
int g_dropSheltered = 0;

void DropCreateConVars()
{
    g_measureDrop = CreateConVar("mapgen_puppet_measure_drop", "", "Comma-separated firearm classnames that the drop_settle step drops");
    g_measureDropThrow = CreateConVar("mapgen_puppet_measure_drop_throw", "", "Comma-separated throwable classnames that the drop_settle step throws");
}

bool DropKind(int kind)
{
    return kind == MEASURE_DROP_SETTLE || BounceKind(kind);
}

// The tries of each item of `list`, dropped or thrown.
void DropAddList(ConVar list, bool throws)
{
    char text[512];
    char names[MEASURE_MAX_WEAPONS][64];
    char name[64];
    float station[3];
    list.GetString(text, sizeof(text));
    int count = ExplodeString(text, ",", names, MEASURE_MAX_WEAPONS, sizeof(names[]));
    for (int w = 0; w < count; w++)
    {
        TrimString(names[w]);
        if (names[w][0] == '\0')
        {
            continue;
        }
        for (int s = 0; s < sizeof(DROP_SURFACES); s++)
        {
            Format(name, sizeof(name), "measure_drop_%s", DROP_SURFACES[s]);
            if (!MeasureStation(name, station))
            {
                continue;
            }
            for (int v = 0; v < sizeof(DROP_SPEEDS); v++)
            {
                for (int n = 0; n < DROP_TRIES; n++)
                {
                    int before = g_measureTries;
                    MeasureAdd(MEASURE_DROP_SETTLE, station, RoundToNearest(DROP_SPEEDS[v]), s, names[w]);
                    if (g_measureTries > before)
                    {
                        g_tryDropTry[before] = n;
                        g_tryDropThrows[before] = throws;
                    }
                }
            }
        }
    }
}

void DropAddTries()
{
    DropAddList(g_measureDrop, false);
    DropAddList(g_measureDropThrow, true);
}

// Whether try `t` throws a throwable, which needs its reserve as a grenade try's does.
bool DropThrowable(int t)
{
    return DropKind(g_tryKind[t]) && (BounceKind(g_tryKind[t]) || g_tryDropThrows[t]);
}

// The yaw of the running drop try: down a ramp faces west, every other surface east.
float DropYaw()
{
    if (BounceKind(g_tryKind[g_measureTry]))
    {
        return 0.0;
    }
    return StrContains(DROP_SURFACES[g_tryVariant[g_measureTry]], "_down") != -1 ? 180.0 : 0.0;
}

void DropView(float angles[3])
{
    angles[0] = 0.0;
    angles[1] = DropYaw();
}

// The measuring puppet's grenade_thrown event during a throw try.
void DropThrown(int client)
{
    if (client != 0 && client == g_measureClient && g_measureState == MEASURE_ACT
        && DropKind(g_tryKind[g_measureTry]) && g_dropThrownAt < 0.0)
    {
        g_dropThrownAt = GetGameTime();
    }
}

Action DropShelter(int victim, int &attacker, int &inflictor, float &damage, int &damagetype)
{
    if (victim != g_measureClient || g_measureState == MEASURE_DONE || !DropKind(g_tryKind[g_measureTry]))
    {
        return Plugin_Continue;
    }
    damage = 0.0;
    return Plugin_Handled;
}

// A client that leaves loses its hooks, so a new client in its slot gets the shelter hook again.
void DropForget(int client)
{
    if (client == g_dropSheltered)
    {
        g_dropSheltered = 0;
    }
}

// Removes the item the running try follows, when it still stands.
void DropRemoveItem()
{
    int item = EntRefToEntIndex(g_dropItem);
    g_dropItem = INVALID_ENT_REFERENCE;
    if (item != INVALID_ENT_REFERENCE && item > MaxClients)
    {
        AcceptEntityInput(item, "Kill");
    }
}

// Holds the puppet at the point it settled, moving at the try's speed along its view, or to its left
// in a throw on the move.
void DropHold(int client, float speed)
{
    float velocity[3];
    float yaw = DegToRad(DropYaw() + BounceMoveTurn(g_measureTry));
    velocity[0] = speed * Cosine(yaw);
    velocity[1] = speed * Sine(yaw);
    velocity[2] = 0.0;
    TeleportEntity(client, g_measureStart, NULL_VECTOR, velocity);
}

void DropEnd(int client)
{
    DropRemoveItem();
    MeasureNext(client);
}

// A drop_settle try. Step 0 readies the try, step 1 holds the speed and drops or throws, step 2 finds the
// thrown grenade, step 3 starts the watch and step 4 follows the item.
void DropAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    float speed = float(g_tryHeight[t]);
    float elapsed = now - g_measureSince;
    if (g_measureStep == 0)
    {
        g_dropItem = INVALID_ENT_REFERENCE;
        g_dropThrownAt = -1.0;
        g_dropStillSince = -1.0;
        g_bounceSpun = false;
        g_measureTriggerDown = false;
        int stale;
        while ((stale = GrenadeOwned(client)) != -1)
        {
            AcceptEntityInput(stale, "Kill");
        }
        if (g_dropSheltered != client)
        {
            SDKHook(client, SDKHook_OnTakeDamage, DropShelter);
            g_dropSheltered = client;
        }
        g_measureSince = now;
        g_measureStep = 1;
        DropHold(client, speed);
        return;
    }
    if (g_measureStep == 1)
    {
        DropHold(client, speed);
        int weapon = EntRefToEntIndex(g_measureWeapon);
        if (elapsed < DROP_RUNUP)
        {
            return;
        }
        if (!DropThrowable(t))
        {
            if (weapon == INVALID_ENT_REFERENCE)
            {
                MeasureFail(client, "no_weapon");
                return;
            }
            SDKHooks_DropWeapon(client, weapon, NULL_VECTOR, NULL_VECTOR);
            MeasureLogStep(client, g_tryWeapon[t], "drop", weapon);
            // The dropped weapon is no longer the puppet's, so MeasureNext does not remove it as a held one.
            g_measureWeapon = INVALID_ENT_REFERENCE;
            g_dropItem = EntIndexToEntRef(weapon);
            g_measureStep = 3;
        }
        else if (g_dropThrownAt >= 0.0)
        {
            g_measureSince = now;
            g_measureStep = 2;
        }
        else if (elapsed >= DROP_RUNUP + DROP_THROW_LIMIT)
        {
            MeasureFail(client, "not_thrown");
            return;
        }
        else if (weapon != INVALID_ENT_REFERENCE && !g_measureTriggerDown && WeaponReady(weapon))
        {
            buttons |= INS_ATTACK1;
            g_measureTriggerDown = true;
        }
        else
        {
            g_measureTriggerDown = false;
        }
        if (g_measureStep == 1)
        {
            return;
        }
    }
    if (g_measureStep == 2)
    {
        DropHold(client, speed);
        int grenade = GrenadeOwned(client);
        if (grenade == -1)
        {
            if (elapsed >= DROP_FIND_LIMIT)
            {
                MeasureFail(client, "no_item");
            }
            return;
        }
        if (BounceKind(g_tryKind[t]) && !g_bounceSpun)
        {
            MeasureFail(client, "no_spin");
            return;
        }
        g_dropItem = EntIndexToEntRef(grenade);
        g_measureStep = 3;
    }
    if (g_measureStep == 3)
    {
        // The first command of the watch: the puppet stops, and the tick count starts.
        int item = EntRefToEntIndex(g_dropItem);
        if (item == INVALID_ENT_REFERENCE)
        {
            MeasureFail(client, "no_item");
            return;
        }
        float still[3] = {0.0, 0.0, 0.0};
        TeleportEntity(client, g_measureStart, NULL_VECTOR, still);
        g_dropStartTick = GetGameTickCount();
        g_dropStillSince = now;
        g_measureSince = now;
        GetEntPropVector(item, Prop_Data, "m_vecAbsOrigin", g_dropLast);
        DropLog(map, uid, 0, g_dropLast, false);
        g_measureStep = 4;
        return;
    }
    int item = EntRefToEntIndex(g_dropItem);
    if (item == INVALID_ENT_REFERENCE)
    {
        // The game removed the item: a grenade went off. Its last line was the command before.
        DropEnd(client);
        return;
    }
    float origin[3];
    GetEntPropVector(item, Prop_Data, "m_vecAbsOrigin", origin);
    if (GetVectorDistance(origin, g_dropLast) >= DROP_REST_MOVE)
    {
        g_dropStillSince = now;
    }
    g_dropLast = origin;
    bool settled = now - g_dropStillSince >= DROP_REST_SECONDS;
    DropLog(map, uid, GetGameTickCount() - g_dropStartTick, origin, settled);
    if (settled || now - g_measureSince >= DROP_WATCH)
    {
        DropEnd(client);
    }
}

// One line of the watch: the item's origin `tick` ticks after the watch began.
void DropLog(const char[] map, int uid, int tick, const float origin[3], bool settled)
{
    if (BounceKind(g_tryKind[g_measureTry]))
    {
        BounceLog(map, uid, tick, origin, settled);
        return;
    }
    int t = g_measureTry;
    LogToGame("mapgen_puppet measure drop_settle map=%s uid=%d item=%s surface=%s speed=%d try=%d tick=%d x=%.2f y=%.2f z=%.2f settled=%d",
        map, uid, g_tryWeapon[t], DROP_SURFACES[g_tryVariant[t]], g_tryHeight[t], g_tryDropTry[t], tick,
        origin[0], origin[1], origin[2], settled);
}
