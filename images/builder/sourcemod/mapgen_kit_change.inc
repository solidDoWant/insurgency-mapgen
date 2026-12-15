// The kit-change tries of the measurement puppet: when a kit change made in a resupply zone takes effect.
// Included by mapgen_puppet.sp after mapgen_measure.inc.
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
