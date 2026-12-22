// The ammunition tries of the measurement mode (mapgen_measure.inc): the rounds of a full gun, the reload of
// a gun with an empty chamber, the reserve a kit gives a shotgun, the end of a round-by-round load, and
// which carried magazines a picked-up gun loads. Every line gives the clip (m_iClip1) and the
// chambered-round flag (m_bChamberedRound, -1 when the weapon has no such prop). The line formats are the
// contract with mapgen.build.measure_ammo (docs/dev/puppet-protocol.md, "Measurement lines").
//
// The weapons come from the mapgen_puppet_measure_ammo_* ConVars. Each weapon or pair gets AMMO_TRIES tries.
//
// - ammo_dry (at measure_reload): the puppet gets a new gun and taps fire until the gun is dry: the clip is 0
//   and the chamber is empty. The clip reaches 0 with one round still in the chamber, and that round's shot
//   does not lower the clip, so the shots are counted from the weapon_fire events. A gun whose flag stays
//   set, or that has none, is dry when AMMO_QUIET_SECONDS of taps give no shot. The ammo_dry line gives the
//   shots. Then the try fills the magazines, presses reload and writes the ammo_reload line.
// - ammo_hold (at measure_reload): empties the gun the same way, presses reload and holds fire until the
//   first shot. Press "start" holds from the command after the reload press; press "full" from the first
//   command that sees the clip full. A press in the middle of a load can stop it, so only "full" is sure to
//   show the time from the last round of a full load to the shot. The rounds are counted in the clip and the
//   chamber: a gun with the theater's tacticalreload key puts its first round into the chamber. A gun without
//   it has no round in yet when an early press stops the load, so the load ends with an empty gun and the held
//   trigger fires nothing. The line then has no shot (-1), AMMO_QUIET_SECONDS after the end of the load.
// - ammo_spares (in the Security spawn zone): sells the kit, buys the vest of
//   mapgen_puppet_measure_ammo_vest and the gun, and resupplies as a player does, so the game's own kit
//   hand-out sets the reserve. It logs the values at the hand-out and again once the gun is drawn and can fire.
// - ammo_pickup (at measure_slide): a load try (mapgen_pickup.inc) with a known inventory. A puppet keeps
//   the magazines of its spawn kit and of the tries before, and they would load as the carried ones do. So
//   the try empties the magazines of the item's ammo type and of the carried gun's, and then gives
//   MEASURE_ADD_MAGAZINES full magazines of the carried gun. Its line gives the magazine list of the item's
//   ammo type before and after the reload. The teammate drops the gun just before it dies (PickupRelease),
//   because the game keeps a gun of the secondary slot at a death.
//
// A dry or hold try that fails logs the state of its gun first (AmmoFail).

#define AMMO_TRIES 3
#define AMMO_DRY 0
#define AMMO_HOLD 1
#define AMMO_SPARES 2
#define AMMO_PRESS_START 0
#define AMMO_PRESS_FULL 1
char AMMO_PRESSES[][] = {"start", "full"};
// Longer than the cycle of a pump or a bolt, so a gun that has a round left fires it in this time.
#define AMMO_QUIET_SECONDS 3.0

ConVar g_ammoDryWeapons;
ConVar g_ammoHoldWeapons;
ConVar g_ammoSparesWeapons;
ConVar g_ammoVest;
ConVar g_ammoPickups;
Handle g_removeMagazines = null;

// The running try: the clip and the flag before the first shot, the shots since, when the last one left, the
// clip and the flag at the reload press, whether the reload was seen, the seconds from the press to its end
// (-1 before), and for a hold try the rounds in the gun at the last command, the rounds that went in, the last
// of them and the fire press.
int g_ammoClipStart = -1;
int g_ammoChamberStart = -1;
int g_ammoShots = 0;
float g_ammoShotAt = -1.0;
int g_ammoClipBefore = -1;
int g_ammoChamberBefore = -1;
bool g_ammoInReload = false;
float g_ammoEnd = -1.0;
int g_ammoLastRounds = 0;
int g_ammoLoaded = 0;
float g_ammoLastRound = -1.0;
float g_ammoHoldAt = -1.0;
// The hand-out of a spares try, and the inventory of a pickup try at its reload press.
int g_ammoReserve = -1;
int g_ammoWorn = 0;
char g_ammoListBefore[MEASURE_LIST_MAGAZINES * 5 + 1];

void AmmoCreateConVars()
{
    g_ammoDryWeapons = CreateConVar("mapgen_puppet_measure_ammo_dry", "", "Comma-separated firearm classnames the ammo_dry step fires until the clip and the chamber are empty, then reloads");
    g_ammoHoldWeapons = CreateConVar("mapgen_puppet_measure_ammo_hold", "", "Comma-separated round-by-round firearm classnames the ammo_hold step reloads with the trigger held");
    g_ammoSparesWeapons = CreateConVar("mapgen_puppet_measure_ammo_spares", "", "Comma-separated firearm classnames whose kit reserve the ammo_spares step reads");
    g_ammoVest = CreateConVar("mapgen_puppet_measure_ammo_vest", "", "The theater gear name of the vest the ammo_spares step buys with each firearm");
    g_ammoPickups = CreateConVar("mapgen_puppet_measure_ammo_pickup", "", "Comma-separated picked=carried firearm classnames: the ammo_pickup step picks the first up with magazines of the second");
}

// Prepares CINSWeaponMagazines::RemoveAll(), called on the object that MeasureMagazines finds.
void AmmoPrepare(GameData conf)
{
    StartPrepSDKCall(SDKCall_Raw);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSWeaponMagazines::RemoveAll"))
    {
        g_removeMagazines = EndPrepSDKCall();
    }
}

bool AmmoKind(int kind)
{
    return kind == MEASURE_AMMO;
}

// Whether try `t` is given its weapon before it acts, as a reload try is. A spares try buys its weapon.
bool AmmoGivesWeapon(int t)
{
    return g_tryKind[t] == MEASURE_AMMO && g_tryVariant[t] != AMMO_SPARES;
}

// Whether try `t` is a load try of the ammo_pickup step.
bool AmmoPickupTry(int t)
{
    return g_tryKind[t] == MEASURE_PICKUP_LOAD && g_tryVariant[t] == AMMO_PICKUP_INPUT;
}

// Adds AMMO_TRIES tries with input `input` (AMMO_DRY, ...) for each weapon of `list` and each of its first
// `presses` fire presses.
void AmmoAddList(ConVar list, const float station[3], int input, int presses)
{
    char text[512];
    char names[MEASURE_MAX_WEAPONS][64];
    list.GetString(text, sizeof(text));
    int count = ExplodeString(text, ",", names, sizeof(names), sizeof(names[]));
    for (int w = 0; w < count; w++)
    {
        TrimString(names[w]);
        if (names[w][0] == '\0')
        {
            continue;
        }
        for (int press = 0; press < presses; press++)
        {
            for (int i = 0; i < AMMO_TRIES; i++)
            {
                MeasureAdd(MEASURE_AMMO, station, press, input, names[w]);
            }
        }
    }
}

// The ammunition tries of the run. The spares come last: they change the puppet's kit.
void AmmoAddTries(const float zone[3])
{
    float station[3];
    if (MeasureStation("measure_slide", station))
    {
        char text[512];
        char pairs[MEASURE_MAX_WEAPONS][128];
        char parts[2][64];
        g_ammoPickups.GetString(text, sizeof(text));
        int count = ExplodeString(text, ",", pairs, sizeof(pairs), sizeof(pairs[]));
        for (int p = 0; p < count; p++)
        {
            TrimString(pairs[p]);
            if (ExplodeString(pairs[p], "=", parts, sizeof(parts), sizeof(parts[])) != 2)
            {
                continue;
            }
            for (int i = 0; i < AMMO_TRIES; i++)
            {
                int before = g_measureTries;
                MeasureAdd(MEASURE_PICKUP_LOAD, station, 0, AMMO_PICKUP_INPUT, parts[0]);
                if (g_measureTries > before)
                {
                    strcopy(g_tryCarried[before], sizeof(g_tryCarried[]), parts[1]);
                }
            }
        }
    }
    if (MeasureStation("measure_reload", station))
    {
        AmmoAddList(g_ammoDryWeapons, station, AMMO_DRY, 1);
        AmmoAddList(g_ammoHoldWeapons, station, AMMO_HOLD, sizeof(AMMO_PRESSES));
    }
    AmmoAddList(g_ammoSparesWeapons, zone, AMMO_SPARES, 1);
}

// Empties the player's magazines and reserve of `weapon`'s ammo type; false when it cannot.
bool AmmoEmpty(int client, int weapon)
{
    int type = MeasureAmmoType(client, weapon);
    if (type < 0)
    {
        return false;
    }
    Address magazines = MeasureMagazines(client, weapon);
    if (magazines != Address_Null)
    {
        if (g_removeMagazines == null)
        {
            return false;
        }
        SDKCall(g_removeMagazines, magazines);
    }
    SetEntProp(client, Prop_Send, "m_iAmmo", 0, _, type);
    return true;
}

// Leaves the player MEASURE_ADD_MAGAZINES full magazines of `weapon` and no other of its ammo type; false when
// the inventory does not hold exactly them. Ammo with no magazines gets a full reserve. The game's GiveAmmo
// comes first: it creates the magazine object, and room in it, for the write of the weapon's own size.
bool AmmoLoad(int client, int weapon)
{
    g_measureMagazine = MeasureMaxClip(weapon);
    if (g_measureMagazine <= 0 || g_giveAmmo == null || g_roundCount == null || !AmmoEmpty(client, weapon))
    {
        return false;
    }
    SDKCall(g_giveAmmo, client, MEASURE_ADD_MAGAZINES, MeasureAmmoType(client, weapon), true);
    MeasureAddMagazines(client, weapon, false);
    MeasureFillReserve(client, weapon);
    Address magazines = MeasureMagazines(client, weapon);
    return magazines == Address_Null || SDKCall(g_roundCount, magazines) == MEASURE_ADD_MAGAZINES * g_measureMagazine;
}

// The magazine list of `weapon`'s ammo type: "none" without a magazine, "unreadable" when it does not read.
void AmmoMagazines(int client, int weapon, char[] out, int size)
{
    Address magazines = MeasureMagazines(client, weapon);
    if (magazines == Address_Null)
    {
        strcopy(out, size, "none");
    }
    else if (!MeasureReadMagazines(magazines, out, size))
    {
        strcopy(out, size, "unreadable");
    }
}

// A weapon_fire event of the measuring puppet.
void AmmoWeaponFire(int client)
{
    if (client != 0 && client == g_measureClient && g_measureState == MEASURE_ACT && AmmoKind(g_tryKind[g_measureTry]))
    {
        g_ammoShots++;
        g_ammoShotAt = GetGameTime();
    }
}

// The rounds in a gun with clip `clip` and chambered-round flag `chambered`.
int AmmoRounds(int clip, int chambered)
{
    return clip + (chambered == 1 ? 1 : 0);
}

// Fails a dry or hold try and logs the gun as it is then, so the log says why the try has no value.
void AmmoFail(int client, int weapon, const char[] reason)
{
    LogToGame("mapgen_puppet measure_ammo_state uid=%d weapon=%s step=%d elapsed=%.3f clip=%d chambered=%d reserve=%d in_reload=%d ready=%d shots=%d reload_seen=%d loaded=%d hold=%.3f end=%.3f",
        GetClientUserId(client), g_tryWeapon[g_measureTry], g_measureStep, GetGameTime() - g_measureSince, MeasureClip(weapon),
        MagazineChambered(weapon), MeasureReserve(client, weapon), InReload(weapon), WeaponReady(weapon), g_ammoShots,
        g_ammoInReload, g_ammoLoaded, g_ammoHoldAt, g_ammoEnd);
    MeasureFail(client, reason);
}

// One command of a dry or hold try. Step 0 waits for the drawn gun, 1 fires it dry, 2 presses reload, 3 watches
// the reload.
void AmmoAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    if (g_tryVariant[t] == AMMO_SPARES)
    {
        AmmoSparesAct(client, now, map, uid);
        return;
    }
    int weapon = EntRefToEntIndex(g_measureWeapon);
    if (weapon == INVALID_ENT_REFERENCE)
    {
        MeasureFail(client, "weapon_gone");
        return;
    }
    float elapsed = now - g_measureSince;
    int clip = MeasureClip(weapon);
    int chambered = MagazineChambered(weapon);
    bool ready = WeaponReady(weapon) && !InReload(weapon);
    if (g_measureStep == 0)
    {
        if (ready)
        {
            g_ammoClipStart = clip;
            g_ammoChamberStart = chambered;
            g_ammoShots = 0;
            g_ammoShotAt = now;
            g_ammoInReload = false;
            g_ammoLoaded = 0;
            g_ammoHoldAt = -1.0;
            g_ammoEnd = -1.0;
            g_measureTriggerDown = false;
            g_measureSince = now;
            g_measureStep = 1;
        }
        else if (elapsed >= MEASURE_RELOAD_SECONDS)
        {
            AmmoFail(client, weapon, "not_ready");
        }
        return;
    }
    if (g_measureStep == 1)
    {
        bool empty = clip == 0 && (chambered == 0 || now - g_ammoShotAt >= AMMO_QUIET_SECONDS);
        if (empty && ready)
        {
            if (g_tryVariant[t] == AMMO_DRY)
            {
                LogToGame("mapgen_puppet measure ammo_dry map=%s uid=%d weapon=%s magazine=%d clip_start=%d chambered_start=%d shots=%d clip_end=%d chambered_end=%d",
                    map, uid, g_tryWeapon[t], MeasureMaxClip(weapon), g_ammoClipStart, g_ammoChamberStart, g_ammoShots, clip, chambered);
            }
            g_measureSince = now;
            g_measureStep = 2;
        }
        else if (elapsed >= MEASURE_DRY_SECONDS)
        {
            AmmoFail(client, weapon, "not_dry");
        }
        else if (!g_measureTriggerDown && ready)
        {
            buttons |= INS_ATTACK1;
            g_measureTriggerDown = true;
        }
        else
        {
            g_measureTriggerDown = false;
        }
        return;
    }
    if (g_measureStep == 2)
    {
        if (!AmmoLoad(client, weapon))
        {
            AmmoFail(client, weapon, "no_magazines");
            return;
        }
        g_ammoClipBefore = clip;
        g_ammoChamberBefore = chambered;
        g_ammoLastRounds = AmmoRounds(clip, chambered);
        g_ammoLastRound = -1.0;
        g_measureFireAt = -1.0;
        g_measureFiredAt = -1.0;
        buttons |= INS_RELOAD;
        g_measureSince = now;
        g_measureStep = 3;
        return;
    }
    if (InReload(weapon))
    {
        g_ammoInReload = true;
    }
    else if (g_ammoInReload && g_ammoEnd < 0.0 && (clip > 0 || g_tryVariant[t] == AMMO_HOLD))
    {
        g_ammoEnd = elapsed;
    }
    if (!g_ammoInReload && elapsed >= MAGAZINE_START_SECONDS)
    {
        AmmoFail(client, weapon, "no_reload");
        return;
    }
    if (g_tryVariant[t] == AMMO_HOLD)
    {
        AmmoHoldAct(client, buttons, weapon, clip, chambered, elapsed, map, uid);
        return;
    }
    if (g_ammoEnd >= 0.0 && ready)
    {
        LogToGame("mapgen_puppet measure ammo_reload map=%s uid=%d weapon=%s clip_before=%d chambered_before=%d seconds=%.3f ready=%.3f clip_after=%d chambered_after=%d",
            map, uid, g_tryWeapon[t], g_ammoClipBefore, g_ammoChamberBefore, g_ammoEnd, elapsed, clip, chambered);
        MeasureNext(client);
    }
    else if (elapsed >= MEASURE_RELOAD_SECONDS)
    {
        AmmoFail(client, weapon, "reload_timeout");
    }
}

// The reload of a hold try: notes each round that goes in, holds fire from the try's press on and ends at the
// first shot (MeasureWeaponFire notes it once g_measureFireAt is set), or when an early press ended the load, the
// gun is empty and the held trigger gave no shot.
void AmmoHoldAct(int client, int &buttons, int weapon, int clip, int chambered, float elapsed, const char[] map, int uid)
{
    int t = g_measureTry;
    int magazine = MeasureMaxClip(weapon);
    int rounds = AmmoRounds(clip, chambered);
    // Only an early press can stop a load before its first round: a full load that leaves the gun empty is a failure.
    bool stopped = g_tryHeight[t] == AMMO_PRESS_START && g_ammoEnd >= 0.0 && !InReload(weapon) && rounds == 0
        && elapsed - g_ammoEnd >= AMMO_QUIET_SECONDS;
    if (g_measureFiredAt >= 0.0 || stopped)
    {
        LogToGame("mapgen_puppet measure ammo_hold map=%s uid=%d weapon=%s press=%s magazine=%d loaded=%d last=%.3f hold=%.3f end=%.3f shot=%.3f clip_shot=%d chambered_shot=%d",
            map, uid, g_tryWeapon[t], AMMO_PRESSES[g_tryHeight[t]], magazine, g_ammoLoaded, g_ammoLastRound, g_ammoHoldAt,
            g_ammoEnd, g_measureFiredAt >= 0.0 ? g_measureFiredAt - g_measureSince : -1.0, clip, chambered);
        MeasureNext(client);
        return;
    }
    if (elapsed >= MEASURE_RELOAD_SECONDS)
    {
        AmmoFail(client, weapon, "no_shot");
        return;
    }
    if (rounds > g_ammoLastRounds)
    {
        g_ammoLastRound = elapsed;
        g_ammoLoaded += rounds - g_ammoLastRounds;
    }
    g_ammoLastRounds = rounds;
    // A load that ends short of full has had its last round too.
    bool press = g_tryHeight[t] == AMMO_PRESS_START || clip >= magazine || g_ammoEnd >= 0.0;
    if (g_ammoHoldAt < 0.0 && press)
    {
        g_ammoHoldAt = elapsed;
        g_measureFireAt = GetGameTime();
    }
    if (g_ammoHoldAt >= 0.0)
    {
        buttons |= INS_ATTACK1;
    }
}

// The theater id of gear `name`, read from the slot it takes when the puppet wears nothing else;
// DAMAGE_NO_GEAR when the game does not give it. Leaves the puppet with no gear.
int AmmoGearId(int client, const char[] name)
{
    SDKCall(g_removeAllGear, client);
    DamageGiveGear(client, name);
    int id = DAMAGE_NO_GEAR;
    for (int i = 0; i < DAMAGE_GEAR_SLOTS && id == DAMAGE_NO_GEAR; i++)
    {
        id = SDKCall(g_gearInSlot, client, i);
    }
    SDKCall(g_removeAllGear, client);
    return id;
}

// One command of a spares try. Step 0 buys the vest and the gun and resupplies, step 1 waits for the drawn gun.
void AmmoSparesAct(int client, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    char vest[64];
    g_ammoVest.GetString(vest, sizeof(vest));
    if (g_measureStep == 0)
    {
        if (!g_zoneFound)
        {
            MeasureFail(client, "no_resupply_zone");
            return;
        }
        if (g_removeAllGear == null || g_gearInSlot == null)
        {
            MeasureFail(client, "no_gamedata");
            return;
        }
        MeasureStripWeapons(client);
        int gear = AmmoGearId(client, vest);
        if (gear == DAMAGE_NO_GEAR)
        {
            MeasureFail(client, "no_vest");
            return;
        }
        MeasureSellKit(client);
        FakeClientCommand(client, "inventory_buy_gear %d", gear);
        if (MeasureBuy(client, g_tryWeapon[t]) == 0)
        {
            MeasureFail(client, "give");
            return;
        }
        // The reserve of the tries before must not count as the kit's.
        for (int type = 0; type < GetEntPropArraySize(client, Prop_Send, "m_iAmmo"); type++)
        {
            SetEntProp(client, Prop_Send, "m_iAmmo", 0, _, type);
        }
        MeasureResupply(client);
        int given = MeasureOwned(client, g_tryWeapon[t]);
        MeasureLogStep(client, g_tryWeapon[t], "buy", given);
        if (given == -1)
        {
            MeasureFail(client, g_measureBuySpent ? "no_refill" : "buy_refused");
            return;
        }
        bool worn = false;
        g_ammoWorn = 0;
        for (int i = 0; i < DAMAGE_GEAR_SLOTS; i++)
        {
            int id = SDKCall(g_gearInSlot, client, i);
            worn = worn || id == gear;
            g_ammoWorn += id == DAMAGE_NO_GEAR ? 0 : 1;
        }
        if (!worn)
        {
            MeasureFail(client, "vest_not_worn");
            return;
        }
        g_measureWeapon = EntIndexToEntRef(given);
        g_ammoClipStart = MeasureClip(given);
        g_ammoChamberStart = MagazineChambered(given);
        g_ammoReserve = MeasureReserve(client, given);
        MeasureSwitch(client, given);
        g_measureNextSwitch = now + MEASURE_SWITCH_SECONDS;
        g_measureSince = now;
        g_measureStep = 1;
        return;
    }
    int weapon = EntRefToEntIndex(g_measureWeapon);
    if (weapon == INVALID_ENT_REFERENCE)
    {
        MeasureFail(client, "weapon_gone");
        return;
    }
    if (MeasureRackReady(client, weapon))
    {
        LogToGame("mapgen_puppet measure ammo_spares map=%s uid=%d weapon=%s vest=%s worn=%d magazine=%d clip_given=%d chambered_given=%d reserve_given=%d clip=%d chambered=%d reserve=%d",
            map, uid, g_tryWeapon[t], vest, g_ammoWorn, MeasureMaxClip(weapon), g_ammoClipStart, g_ammoChamberStart, g_ammoReserve,
            MeasureClip(weapon), MagazineChambered(weapon), MeasureReserve(client, weapon));
        MeasureNext(client);
    }
    else if (now - g_measureSince >= MEASURE_RACK_SECONDS)
    {
        MeasureFail(client, "not_ready");
    }
    else if (now >= g_measureNextSwitch && GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") != weapon)
    {
        MeasureSwitch(client, weapon);
        g_measureNextSwitch = now + MEASURE_SWITCH_SECONDS;
    }
}

// Gives an ammo_pickup try its known inventory while the puppet holds the carried gun; false when it cannot.
bool AmmoCarry(int client, int carried, int item, int uid)
{
    if (!AmmoEmpty(client, item) || !AmmoLoad(client, carried))
    {
        return false;
    }
    char ofItem[MEASURE_LIST_MAGAZINES * 5 + 1];
    char ofCarried[MEASURE_LIST_MAGAZINES * 5 + 1];
    AmmoMagazines(client, item, ofItem, sizeof(ofItem));
    AmmoMagazines(client, carried, ofCarried, sizeof(ofCarried));
    LogToGame("mapgen_puppet measure_ammo_carry uid=%d weapon=%s carried=%s item_type=%d carried_type=%d item_magazines=%s carried_magazines=%s",
        uid, g_tryWeapon[g_measureTry], g_tryCarried[g_measureTry], MeasureAmmoType(client, item), MeasureAmmoType(client, carried),
        ofItem, ofCarried);
    return true;
}

// Notes the inventory of an ammo_pickup try at its reload press, with the carried gun swapped out.
void AmmoPickupPress(int client, int item)
{
    g_ammoClipBefore = MeasureClip(item);
    g_ammoChamberBefore = MagazineChambered(item);
    g_ammoReserve = MeasureReserve(client, item);
    AmmoMagazines(client, item, g_ammoListBefore, sizeof(g_ammoListBefore));
}

void AmmoPickupLog(int client, int item, bool loaded, const char[] map, int uid)
{
    int t = g_measureTry;
    char after[MEASURE_LIST_MAGAZINES * 5 + 1];
    AmmoMagazines(client, item, after, sizeof(after));
    LogToGame("mapgen_puppet measure ammo_pickup map=%s uid=%d weapon=%s carried=%s loaded=%d clip_before=%d chambered_before=%d reserve_before=%d magazines_before=%s clip_after=%d chambered_after=%d magazines_after=%s",
        map, uid, g_tryWeapon[t], g_tryCarried[t], loaded, g_ammoClipBefore, g_ammoChamberBefore, g_ammoReserve, g_ammoListBefore,
        MeasureClip(item), MagazineChambered(item), after);
}
