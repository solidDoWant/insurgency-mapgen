// The loadout that a match gives the Security puppets of each squad slot (mapgen_puppet_loadout 1).
// Included by mapgen_puppet.sp. The worker writes data/mapgen_loadout.txt, one item a line:
// `slot gear name count places` or `slot weapon name count places`, with theater names, in the order
// of the buys. `count` is what the puppet then carries, `places` the place of each buy (-1: the game's
// choice). A carrier gives one more explosive in its second place, so the buys can be fewer than the count.
// The puppets buy with the commands of a player, so the game checks class, slot and supply. A short
// time after each spawn the plugin reads what the puppet carries. A kit that the puppet has not
// bought yet, or one that lacks an item the game gave it before, is sold, bought again and taken with
// a new spawn. Every other spawn only logs what the puppet carries.

#define LOADOUT_PATH "data/mapgen_loadout.txt"
// The squad slots, and the items of one of them: 7 gear places, 8 weapons and 8 explosives.
#define LOADOUT_SLOTS 8
#define LOADOUT_ITEMS 23
// The places an explosive can be bought into.
#define LOADOUT_PLACES 8
// Game seconds from a spawn to the reading of the kit, so that the game has handed it out.
#define LOADOUT_CHECK_SECONDS 0.5

ConVar g_loadoutOn;
bool g_loadoutRead = false;
int g_loadoutItems[LOADOUT_SLOTS];
char g_loadoutName[LOADOUT_SLOTS][LOADOUT_ITEMS][64];
bool g_loadoutGear[LOADOUT_SLOTS][LOADOUT_ITEMS];
int g_loadoutWanted[LOADOUT_SLOTS][LOADOUT_ITEMS];
int g_loadoutBuys[LOADOUT_SLOTS][LOADOUT_ITEMS];
int g_loadoutPlace[LOADOUT_SLOTS][LOADOUT_ITEMS][LOADOUT_PLACES];
// The game's theater id of each item name, as far as a puppet asked for it on this map.
StringMap g_loadoutIds = null;
// The slot whose kit the puppet bought, -1 for none; whether the next reading is the first after the
// buy; and what the game gave of each item then.
int g_loadoutSlot[MAXPLAYERS + 1] = {-1, ...};
bool g_loadoutNew[MAXPLAYERS + 1];
int g_loadoutGot[MAXPLAYERS + 1][LOADOUT_ITEMS];

void LoadoutCreateConVars()
{
    g_loadoutOn = CreateConVar("mapgen_puppet_loadout", "0", "1: the Security puppets buy the items of data/mapgen_loadout.txt for their squad slot", _, true, 0.0, true, 1.0);
}

void LoadoutMapStart()
{
    g_loadoutRead = false;
    delete g_loadoutIds;
}

void LoadoutForget(int client)
{
    g_loadoutSlot[client] = -1;
    g_loadoutNew[client] = false;
}

// Reads the file once per map.
void LoadoutRead()
{
    if (g_loadoutRead)
    {
        return;
    }
    g_loadoutRead = true;
    for (int slot = 0; slot < LOADOUT_SLOTS; slot++)
    {
        g_loadoutItems[slot] = 0;
    }
    char path[PLATFORM_MAX_PATH];
    BuildPath(Path_SM, path, sizeof(path), LOADOUT_PATH);
    File file = OpenFile(path, "r");
    if (file == null)
    {
        SetupLog("mapgen_puppet loadout_failed reason=no_file");
        return;
    }
    char line[128];
    while (file.ReadLine(line, sizeof(line)))
    {
        TrimString(line);
        char parts[5][64];
        if (ExplodeString(line, " ", parts, sizeof(parts), sizeof(parts[])) != 5)
        {
            continue;
        }
        int slot = StringToInt(parts[0]);
        if (slot < 0 || slot >= LOADOUT_SLOTS || g_loadoutItems[slot] >= LOADOUT_ITEMS)
        {
            continue;
        }
        int item = g_loadoutItems[slot]++;
        g_loadoutGear[slot][item] = StrEqual(parts[1], "gear");
        strcopy(g_loadoutName[slot][item], sizeof(g_loadoutName[][]), parts[2]);
        g_loadoutWanted[slot][item] = StringToInt(parts[3]);
        char places[LOADOUT_PLACES][4];
        g_loadoutBuys[slot][item] = ExplodeString(parts[4], ",", places, sizeof(places), sizeof(places[]));
        for (int n = 0; n < g_loadoutBuys[slot][item]; n++)
        {
            g_loadoutPlace[slot][item][n] = StringToInt(places[n]);
        }
    }
    delete file;
}

void LoadoutSpawned(int client)
{
    if (g_loadoutOn.BoolValue && PuppetTeam(client) == SECURITY_TEAM)
    {
        CreateTimer(LOADOUT_CHECK_SECONDS, Timer_Loadout, GetClientUserId(client), TIMER_FLAG_NO_MAPCHANGE);
    }
}

public Action Timer_Loadout(Handle timer, int userid)
{
    int client = GetClientOfUserId(userid);
    if (client == 0 || !IsClientInGame(client) || !IsPlayerAlive(client) || GetClientTeam(client) != SECURITY_TEAM)
    {
        return Plugin_Stop;
    }
    int squad;
    int slot;
    HeldSlot(client, squad, slot);
    LoadoutRead();
    if (slot < 0 || slot >= LOADOUT_SLOTS || g_loadoutItems[slot] == 0)
    {
        return Plugin_Stop;
    }
    if (g_removeAllGear == null || g_gearInSlot == null || g_forceRespawn == null)
    {
        SetupLog("mapgen_puppet loadout_failed reason=no_gamedata");
        return Plugin_Stop;
    }
    int got[LOADOUT_ITEMS];
    bool buy = g_loadoutSlot[client] != slot;
    if (!buy)
    {
        LoadoutCarried(client, slot, got);
        for (int i = 0; i < g_loadoutItems[slot] && !g_loadoutNew[client]; i++)
        {
            buy = buy || got[i] < g_loadoutGot[client][i];
        }
    }
    if (buy)
    {
        // Before the respawn, whose player_spawn starts the next reading.
        g_loadoutSlot[client] = slot;
        g_loadoutNew[client] = true;
        LoadoutBuy(client, slot);
        ForceRespawnPuppet(client);
        return Plugin_Stop;
    }
    if (g_loadoutNew[client])
    {
        g_loadoutNew[client] = false;
        for (int i = 0; i < g_loadoutItems[slot]; i++)
        {
            g_loadoutGot[client][i] = got[i] < g_loadoutWanted[slot][i] ? got[i] : g_loadoutWanted[slot][i];
        }
    }
    LoadoutReport(client, slot, got);
    return Plugin_Stop;
}

// The game's theater id of item `item` of `slot`, -1 when the game does not give the item. Learning an
// id gives the puppet the item for a moment and takes all its gear off, so the caller buys a new kit.
// The game gives no second weapon of a kind that a player holds, so the caller takes the weapons away
// first.
int LoadoutId(int client, int slot, int item)
{
    if (g_loadoutIds == null)
    {
        g_loadoutIds = new StringMap();
    }
    int id = -1;
    if (g_loadoutIds.GetValue(g_loadoutName[slot][item], id))
    {
        return id;
    }
    if (g_loadoutGear[slot][item])
    {
        id = AmmoGearId(client, g_loadoutName[slot][item]);
        id = id == DAMAGE_NO_GEAR ? -1 : id;
    }
    else
    {
        id = MeasureWeaponId(client, g_loadoutName[slot][item]);
        id = id > 0 ? id : -1;
    }
    if (id != -1)
    {
        g_loadoutIds.SetValue(g_loadoutName[slot][item], id);
    }
    return id;
}

// Sells the puppet's kit and buys the items of `slot` as a player does (see MeasureBuy), at the supply
// the game gives the puppet. Logs the supply points left before and after each buy.
void LoadoutBuy(int client, int slot)
{
    float began = GetEngineTime();
    MeasureStripWeapons(client);
    int ids[LOADOUT_ITEMS];
    for (int i = 0; i < g_loadoutItems[slot]; i++)
    {
        ids[i] = LoadoutId(client, slot, i);
    }
    FakeClientCommand(client, "inventory_sell_all");
    for (int i = 0; i < g_loadoutItems[slot]; i++)
    {
        for (int n = 0; n < g_loadoutBuys[slot][i]; n++)
        {
            int before = GetEntProp(client, Prop_Send, "m_nAvailableTokens");
            if (ids[i] != -1 && g_loadoutGear[slot][i])
            {
                FakeClientCommand(client, "inventory_buy_gear %d", ids[i]);
            }
            else if (ids[i] != -1)
            {
                FakeClientCommand(client, "inventory_buy_weapon %d %d 0 -1", ids[i], g_loadoutPlace[slot][i][n]);
            }
            SetupLog("mapgen_puppet loadout_buy uid=%d item=%s id=%d place=%d supply_before=%d supply_after=%d",
                GetClientUserId(client), g_loadoutName[slot][i], ids[i], g_loadoutPlace[slot][i][n], before,
                GetEntProp(client, Prop_Send, "m_nAvailableTokens"));
        }
    }
    FakeClientCommand(client, "inventory_confirm");
    SetupLog("mapgen_puppet loadout_bought uid=%d slot=%d seconds=%.4f", GetClientUserId(client), slot,
        GetEngineTime() - began);
}

// How many of the weapon entity a puppet carries: a thrown kind counts its ammunition.
int LoadoutCount(int client, int weapon)
{
    if (MeasureMaxClip(weapon) > 0)
    {
        return 1;
    }
    int reserve = MeasureReserve(client, weapon);
    return reserve > 0 ? reserve : 1;
}

// What the puppet carries of each item of `slot`. A gear item needs its id from an earlier buy.
void LoadoutCarried(int client, int slot, int got[LOADOUT_ITEMS])
{
    int size = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
    char name[64];
    for (int i = 0; i < g_loadoutItems[slot]; i++)
    {
        got[i] = 0;
        if (g_loadoutGear[slot][i])
        {
            int id = -1;
            if (g_loadoutIds == null || !g_loadoutIds.GetValue(g_loadoutName[slot][i], id))
            {
                continue;
            }
            for (int place = 0; place < DAMAGE_GEAR_SLOTS; place++)
            {
                if (SDKCall(g_gearInSlot, client, place) == id)
                {
                    got[i] = 1;
                }
            }
            continue;
        }
        for (int held = 0; held < size; held++)
        {
            int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", held);
            if (weapon > 0 && IsValidEntity(weapon) && GetEntityClassname(weapon, name, sizeof(name))
                && StrEqual(name, g_loadoutName[slot][i]))
            {
                got[i] += LoadoutCount(client, weapon);
            }
        }
    }
}

// Logs what the puppet carries: each asked item, every weapon, and one line for each item it lacks.
void LoadoutReport(int client, int slot, int got[LOADOUT_ITEMS])
{
    int uid = GetClientUserId(client);
    char items[1024];
    char one[96];
    for (int i = 0; i < g_loadoutItems[slot]; i++)
    {
        Format(one, sizeof(one), "%s%s:%d/%d", i == 0 ? "" : ",", g_loadoutName[slot][i], got[i], g_loadoutWanted[slot][i]);
        StrCat(items, sizeof(items), one);
    }
    char carried[512];
    char name[64];
    int size = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
    for (int held = 0; held < size; held++)
    {
        int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", held);
        if (weapon > 0 && IsValidEntity(weapon) && GetEntityClassname(weapon, name, sizeof(name)))
        {
            Format(one, sizeof(one), "%s%s:%d", carried[0] == '\0' ? "" : ",", name, LoadoutCount(client, weapon));
            StrCat(carried, sizeof(carried), one);
        }
    }
    LogToGame("mapgen_puppet loadout uid=%d slot=%d items=%s carried=%s supply=%d t=%.2f", uid, slot, items, carried,
        GetEntProp(client, Prop_Send, "m_nAvailableTokens"), RoundTime());
    for (int i = 0; i < g_loadoutItems[slot]; i++)
    {
        if (got[i] < g_loadoutWanted[slot][i])
        {
            LogToGame("mapgen_puppet loadout_refused uid=%d slot=%d item=%s wanted=%d got=%d", uid, slot,
                g_loadoutName[slot][i], g_loadoutWanted[slot][i], got[i]);
        }
    }
}
