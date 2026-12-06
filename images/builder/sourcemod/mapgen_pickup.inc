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
    return kind == MEASURE_PICKUP || kind == MEASURE_PICKUP_LOAD || kind == MEASURE_DROP_LIFE || kind == MEASURE_DROP_LIMIT;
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
    if (g_tryKind[t] == MEASURE_PICKUP)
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

// Points the view of a pickup or load try at its dropped item.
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
            char active[64];
            MeasureActiveWeapon(g_pickupTeammate, active, sizeof(active));
            LogToGame("mapgen_puppet measure_pickup_death uid=%d weapon=%s active=%s", uid, g_tryWeapon[t], active);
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
    PickupApproach(client, g_tryKind[t] == MEASURE_PICKUP ? MEASURE_PICKUP_DISTANCES[g_tryVariant[t]] : MEASURE_PICKUP_LOAD_DISTANCE);
    g_pickupSince = now;
    g_measureStep = 3;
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
            buttons |= INS_RELOAD;
            g_pickupSince = now;
            g_measureStep = 8;
        }
        else if (now - g_pickupSince >= MEASURE_PICKUP_LOAD_DRAW)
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
            if (now - g_pickupSince >= MEASURE_PICKUP_LOAD_DRAW)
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

// The end of a pickup or drop try: removes its items, respawns the teammate and goes on.
void PickupEnd(int client)
{
    int t = g_measureTry;
    PickupRespawnTeammate();
    PickupClear(g_tryWeapon[t]);
    MeasureStripWeapons(client);
    g_measureWeapon = INVALID_ENT_REFERENCE;
    MeasureNext(client);
}
