// The bot-fire tries of the measurement mode (mapgen_measure.inc): how a stock Insurgent bot fires at a
// player in the open while its own suppression level is held at a fixed value. The line formats are the
// contract with mapgen.build.measure_bot_fire (docs/dev/puppet-protocol.md, "Measurement lines").
//
// mapgen_puppet_measure_bot_fire names the gun of the bot; empty (the default) means no bot-fire tries. The
// run asks the engine check for one stock bot (EngineRun.bots), and the server loads the fixture's nav mesh so
// the bot can act. One try is one case, a distance of BOT_FIRE_DISTANCES and a level of BOT_FIRE_LEVELS:
//
// - The puppet stands at measure_damage_target of fixture_measure, faces the bot and never fires. Its health
//   goes back to BOT_FIRE_HEALTH at each command, so it cannot die.
// - The bot first waits BOT_FIRE_REST seconds at BOT_FIRE_REST_STATION, inside a closed room, with its level at
//   0. A bot forgets an enemy 30 seconds after it last knew where it was, so each case starts with a bot that
//   has to find the puppet. There it gets its gun, full magazines and the difficulty of the run.
// - The plugin then puts the bot on the damage lane, the try's distance south of the puppet and turned to it,
//   and starts the clock. For BOT_FIRE_WATCH seconds it counts the bot's weapon_fire events (one bot_shot line
//   each), the bullets of the bot that hurt the puppet, and the bot's stance at each tick, then writes the
//   bot_fire line. A gun that stays empty for BOT_FIRE_DRY seconds without a reload gets a full magazine, so
//   the rounds per second are those of a bot that pauses about as long as a reload.
//
// The bots of our servers play with changed settings. The run hands them over in a file, as for the stock-fire
// tries (mapgen.build.bot_settings). The first try sets them, reads each back from the game and writes it as a
// bot_setting line (StockFireApplySettings). Without the file, or with a cvar that the game does not have, every
// try fails. The file leaves out the difficulty, which the run gives in a cvar of its own, and bot_damage.
//
// The bot chooses its aim, its bursts and its stance itself. The plugin takes only its movement away
// (BotFireRunCmd), so that the distance stays the same, and puts it back when something else moves it more
// than BOT_FIRE_DRIFT units. The line gives the farthest it strayed (moved).
//
// The game adds Insurgent bots of its own, and with a nav mesh they hunt the puppet. The plugin kills every one
// but the bot of the try (BotFireRemoveOthers), from the start of the rest on, so no other bot fires, stands in
// the line of fire or fights beside it. The line gives how many it killed during the watch (others).
//
// The level is written at each tick (SuppressionSetLevel). The game's own update lowers it a little between
// two writes, so the line gives the lowest and highest level seen before a write. The first try checks the
// level field on the puppet, as the suppression tries do (SuppressionProbe).
//
// The second round plays the cases in the reverse order, so that a change over the run does not look like an
// effect of the level or the distance.
//
// server_srv.so, sha256 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483:
// CINSNextBot::GetDifficulty 0x7346d0 reads the bot's difficulty at 0x2288 (0 easy, 1 normal, 2 hard, 3
// impossible). A change of ins_bot_difficulty reaches the bots in the game (0x7345e0) only while
// ins_bot_change_difficulty is not 0. The bot reads its level in CINSNextBot::FireWeaponAtEnemy (0x74b0b7) and
// CINSBotBody::DetermineCurrentStance (0x746ed3), and CINSNextBot::IsSuppressed 0x74b860 compares it with a
// share of the full level, 0.35. CKnownEntity::IsObsolete 0x75c4b0 drops an enemy after 30 seconds.

#define BOT_DIFFICULTY_OFFSET 0x2288
#define BOT_FIRE_WATCH 60.0
#define BOT_FIRE_REST 32.0
#define BOT_FIRE_BOT_WAIT 20.0
#define BOT_FIRE_HEALTH 10000
#define BOT_FIRE_DRY 4.0
#define BOT_FIRE_DRIFT 16.0
#define BOT_FIRE_ROUNDS 2
#define BOT_FIRE_TARGET "measure_damage_target"
#define BOT_FIRE_REST_STATION "measure_light_dark_bot"
#define BOT_SETTINGS_UNREAD 0
#define BOT_SETTINGS_SET 1
#define BOT_SETTINGS_FAILED 2

int BOT_FIRE_DISTANCES[] = {500, 1000, 2000};
int BOT_FIRE_LEVELS[] = {0, 50, 100};

ConVar g_botFireWeapon;
ConVar g_botFireDifficulty;
int g_botSettings = BOT_SETTINGS_UNREAD;
// The running try: the bot and its gun, where it is held, the level it is held at, and the start of its rest
// and of its watch.
int g_botFireClient = 0;
int g_botFireGun = INVALID_ENT_REFERENCE;
float g_botFirePoint[3];
float g_botFireLevel = 0.0;
float g_botFireRestAt = -1.0;
float g_botFireStart = -1.0;
float g_botFireNextSwitch = 0.0;
bool g_botFireReloading = false;
// Since when the gun has been empty with no reload running, -1 when it is not.
float g_botFireDryAt = -1.0;
// What the watch saw so far.
int g_botFireShots = 0;
int g_botFireHits = 0;
float g_botFireFirst = -1.0;
int g_botFireStances[sizeof(STANCE_NAMES)];
int g_botFireReloads = 0;
int g_botFireOthers = 0;
float g_botFireLow = 0.0;
float g_botFireHigh = 0.0;
float g_botFireMoved = 0.0;
float g_botFireDistance = 0.0;

void BotFireCreateConVars()
{
    g_botFireWeapon = CreateConVar("mapgen_puppet_measure_bot_fire", "",
        "Gun that the stock bot of the bot-fire tries holds (empty: no bot-fire tries)");
    g_botFireDifficulty = CreateConVar("mapgen_puppet_measure_bot_fire_difficulty", "1",
        "Difficulty of the stock bot of the bot-fire tries: 0 easy, 1 normal, 2 hard, 3 impossible", _, true, 0.0, true, 3.0);
}

// The tries: BOT_FIRE_ROUNDS rounds of every distance with every level, each second round in the reverse
// order. The try's height is the distance, and its input is round * sizeof(BOT_FIRE_LEVELS) + level index.
void BotFireAddTries()
{
    char weapon[64];
    float station[3];
    float rest[3];
    g_botFireWeapon.GetString(weapon, sizeof(weapon));
    TrimString(weapon);
    if (weapon[0] == '\0' || !MeasureStation(BOT_FIRE_TARGET, station) || !MeasureStation(BOT_FIRE_REST_STATION, rest))
    {
        return;
    }
    int cases = sizeof(BOT_FIRE_DISTANCES) * sizeof(BOT_FIRE_LEVELS);
    for (int round = 0; round < BOT_FIRE_ROUNDS; round++)
    {
        for (int i = 0; i < cases; i++)
        {
            int n = round % 2 == 0 ? i : cases - 1 - i;
            int level = n % sizeof(BOT_FIRE_LEVELS);
            MeasureAdd(MEASURE_BOT_FIRE, station, BOT_FIRE_DISTANCES[n / sizeof(BOT_FIRE_LEVELS)],
                round * sizeof(BOT_FIRE_LEVELS) + level, weapon);
        }
    }
}

// The view of the puppet in a bot-fire try: due south, toward the bot.
void BotFireView(float angles[3])
{
    angles[0] = 0.0;
    angles[1] = 270.0;
}

// Whether a bot-fire try acts and holds a bot.
bool BotFireRunning()
{
    return g_measureClient != 0 && g_measureState == MEASURE_ACT && g_tryKind[g_measureTry] == MEASURE_BOT_FIRE
        && g_botFireClient != 0;
}

// The user command of the stock bot while a try holds it: the game's own aim, trigger, reload and stance, with
// no movement. False for every other player, whose command stays as it is.
bool BotFireRunCmd(int client, int &buttons, float vel[3])
{
    if (!BotFireRunning() || client != g_botFireClient)
    {
        return false;
    }
    buttons &= ~(INS_FORWARD | INS_BACKWARD | INS_LEFT | INS_RIGHT | INS_JUMP | INS_SPRINT);
    vel[0] = 0.0;
    vel[1] = 0.0;
    vel[2] = 0.0;
    return true;
}

// A weapon_fire event: a shot of the running try's bot in its watch.
void BotFireWeaponFire(int client)
{
    if (!BotFireRunning() || client != g_botFireClient || g_botFireStart < 0.0)
    {
        return;
    }
    float seconds = GetGameTime() - g_botFireStart;
    if (seconds > BOT_FIRE_WATCH)
    {
        return;
    }
    if (g_botFireShots == 0)
    {
        g_botFireFirst = seconds;
    }
    g_botFireShots++;
    char map[64];
    GetCurrentMap(map, sizeof(map));
    LogToGame("mapgen_puppet measure bot_shot map=%s uid=%d shot=%d seconds=%.3f", map,
        GetClientUserId(g_measureClient), g_botFireShots, seconds);
}

// Bullet damage to a player: a bullet of the running try's bot that hit the puppet.
void BotFireHit(int victim, int attacker)
{
    if (BotFireRunning() && victim == g_measureClient && attacker == g_botFireClient && g_botFireStart >= 0.0
        && GetGameTime() - g_botFireStart <= BOT_FIRE_WATCH)
    {
        g_botFireHits++;
    }
}

// Puts the bot at `point`, turned to `target`, standing still, and holds it there.
void BotFirePlace(int bot, const float point[3], const float target[3])
{
    float still[3] = {0.0, 0.0, 0.0};
    float toward[3];
    float angles[3];
    SubtractVectors(target, point, toward);
    GetVectorAngles(toward, angles);
    angles[2] = 0.0;
    g_botFirePoint = point;
    TeleportEntity(bot, point, angles, still);
}

// Kills every living Insurgent bot of the game but `bot`; returns how many.
int BotFireRemoveOthers(int bot)
{
    int killed = 0;
    for (int client = 1; client <= MaxClients; client++)
    {
        if (client != bot && IsClientInGame(client) && IsFakeClient(client) && !IsPuppet(client)
            && GetClientTeam(client) == INSURGENT_TEAM && IsPlayerAlive(client))
        {
            ForcePlayerSuicide(client);
            killed++;
        }
    }
    return killed;
}

// Holds the bot at its point and its level, alone; returns how far it had strayed.
float BotFireHold(int bot)
{
    int killed = BotFireRemoveOthers(bot);
    if (g_botFireStart >= 0.0)
    {
        g_botFireOthers += killed;
    }
    float origin[3];
    GetClientAbsOrigin(bot, origin);
    float moved = GetVectorDistance(origin, g_botFirePoint);
    if (moved > BOT_FIRE_DRIFT)
    {
        float still[3] = {0.0, 0.0, 0.0};
        TeleportEntity(bot, g_botFirePoint, NULL_VECTOR, still);
    }
    SuppressionSetLevel(bot, g_botFireLevel);
    return moved;
}

// Gives the bot the gun of the try and nothing else, unless it has it from the try before. False without it.
bool BotFireArm(int bot, const char[] name)
{
    int gun = MeasureOwnedWeapon(bot, name);
    if (gun == -1)
    {
        MeasureStripWeapons(bot);
        gun = GivePlayerItem(bot, name);
        if (gun == -1)
        {
            return false;
        }
        if (GetEntPropEnt(gun, Prop_Send, "m_hOwnerEntity") != bot)
        {
            EquipPlayerWeapon(bot, gun);
        }
    }
    g_botFireGun = EntIndexToEntRef(gun);
    MeasureSwitch(bot, gun);
    return true;
}

// Sets the game's bot difficulty, for the bots that are in the game too.
void BotFireSetDifficulty()
{
    ConVar change = FindConVar("ins_bot_change_difficulty");
    ConVar difficulty = FindConVar("ins_bot_difficulty");
    if (change != null && difficulty != null)
    {
        change.IntValue = 1;
        difficulty.IntValue = g_botFireDifficulty.IntValue;
    }
}

// Clears the running try.
void BotFireReset()
{
    g_botFireClient = 0;
    g_botFireGun = INVALID_ENT_REFERENCE;
    g_botFireLevel = 0.0;
    g_botFireRestAt = -1.0;
    g_botFireStart = -1.0;
    g_botFireReloading = false;
    g_botFireDryAt = -1.0;
    g_botFireShots = 0;
    g_botFireHits = 0;
    g_botFireFirst = -1.0;
    g_botFireReloads = 0;
    g_botFireOthers = 0;
    g_botFireMoved = 0.0;
    for (int i = 0; i < sizeof(g_botFireStances); i++)
    {
        g_botFireStances[i] = 0;
    }
}

// Fails the running try and lets the bot go.
void BotFireFail(int client, const char[] reason)
{
    BotFireReset();
    MeasureFail(client, reason);
}

// Finds the bot, arms it and sends it to its rest.
void BotFirePrepare(int client, float now, int uid)
{
    int t = g_measureTry;
    BotFireReset();
    if (g_botSettings == BOT_SETTINGS_UNREAD)
    {
        g_botSettings = StockFireApplySettings(true) && g_stockFireSettings ? BOT_SETTINGS_SET : BOT_SETTINGS_FAILED;
    }
    if (g_botSettings == BOT_SETTINGS_FAILED)
    {
        BotFireFail(client, "bot_settings");
        return;
    }
    int bot = LightFindBot();
    if (bot == 0)
    {
        if (now - g_tryBegan >= BOT_FIRE_BOT_WAIT)
        {
            BotFireFail(client, "no_bot");
        }
        return;
    }
    float rest[3];
    if (!MeasureStation(BOT_FIRE_REST_STATION, rest))
    {
        BotFireFail(client, "no_station");
        return;
    }
    BotFireSetDifficulty();
    if (!BotFireArm(bot, g_tryWeapon[t]))
    {
        BotFireFail(client, "give");
        return;
    }
    LogToGame("mapgen_puppet measure_bot uid=%d bot=%d team=%d alive=%d", uid, GetClientUserId(bot), GetClientTeam(bot),
        IsPlayerAlive(bot));
    g_botFireClient = bot;
    g_botFireRestAt = now;
    g_botFireNextSwitch = now + MEASURE_SWITCH_SECONDS;
    BotFirePlace(bot, rest, g_tryStation[t]);
    g_measureStep = 1;
}

// Waits for the end of the rest, then puts the bot on the lane and starts the watch.
void BotFireBegin(int client, int bot, int gun, float now)
{
    int t = g_measureTry;
    bool active = GetEntPropEnt(bot, Prop_Send, "m_hActiveWeapon") == gun;
    if (!active && now >= g_botFireNextSwitch)
    {
        MeasureSwitch(bot, gun);
        g_botFireNextSwitch = now + MEASURE_SWITCH_SECONDS;
    }
    BotFireHold(bot);
    if (now - g_botFireRestAt < BOT_FIRE_REST)
    {
        return;
    }
    if (!active)
    {
        BotFireFail(client, "equip");
        return;
    }
    if (GetEntData(bot, BOT_DIFFICULTY_OFFSET) != g_botFireDifficulty.IntValue)
    {
        BotFireFail(client, "difficulty");
        return;
    }
    if (InReload(gun))
    {
        // A bot reloads on its own; the case starts with a full gun. The try's own time limit ends a reload
        // that never does.
        return;
    }
    if (!AmmoLoad(bot, gun))
    {
        BotFireFail(client, "ammo");
        return;
    }
    SetEntProp(gun, Prop_Send, "m_iClip1", MeasureMaxClip(gun));
    float point[3];
    point = g_tryStation[t];
    point[1] -= float(g_tryHeight[t]);
    BotFirePlace(bot, point, g_tryStation[t]);
    float eye[3];
    float botEye[3];
    GetClientEyePosition(client, eye);
    GetClientEyePosition(bot, botEye);
    g_botFireDistance = GetVectorDistance(eye, botEye);
    g_botFireLevel = float(BOT_FIRE_LEVELS[g_tryVariant[t] % sizeof(BOT_FIRE_LEVELS)]);
    g_botFireLow = g_botFireLevel;
    g_botFireHigh = g_botFireLevel;
    SuppressionSetLevel(bot, g_botFireLevel);
    g_botFireStart = now;
    g_measureStep = 2;
}

// One tick of the watch: the bot's level, place, stance and reloads.
void BotFireSample(int bot, int gun)
{
    float level = SuppressionLevel(bot);
    if (level < g_botFireLow)
    {
        g_botFireLow = level;
    }
    if (level > g_botFireHigh)
    {
        g_botFireHigh = level;
    }
    float moved = BotFireHold(bot);
    if (moved > g_botFireMoved)
    {
        g_botFireMoved = moved;
    }
    int stance = GetEntProp(bot, Prop_Send, "m_iCurrentStance");
    if (stance >= 0 && stance < sizeof(g_botFireStances))
    {
        g_botFireStances[stance]++;
    }
    bool reloading = InReload(gun);
    if (reloading && !g_botFireReloading)
    {
        g_botFireReloads++;
    }
    else if (!reloading && g_botFireReloading)
    {
        // The magazines are filled again after each reload, so the bot never runs out of rounds.
        AmmoLoad(bot, gun);
    }
    g_botFireReloading = reloading;
    // A held bot mostly does not reload in the open: it stands with an empty gun for the rest of the watch.
    float now = GetGameTime();
    if (reloading || MeasureClip(gun) != 0)
    {
        g_botFireDryAt = -1.0;
    }
    else if (g_botFireDryAt < 0.0)
    {
        g_botFireDryAt = now;
    }
    else if (now - g_botFireDryAt >= BOT_FIRE_DRY)
    {
        AmmoLoad(bot, gun);
        SetEntProp(gun, Prop_Send, "m_iClip1", MeasureMaxClip(gun));
        g_botFireDryAt = -1.0;
    }
}

// One command of a bot-fire try that acts. Steps: 0 finds and arms the bot, 1 is its rest, 2 is the watch.
void BotFireAct(int client, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    // With the maximum health too: the game takes back a health above it, and then five hits kill the puppet.
    CombatHealth(client, BOT_FIRE_HEALTH);
    if (g_measureStep == 0)
    {
        if (SuppressionProbe(client, now))
        {
            BotFirePrepare(client, now, uid);
        }
        return;
    }
    int bot = g_botFireClient;
    if (bot == 0 || !IsClientInGame(bot) || !IsPlayerAlive(bot))
    {
        BotFireFail(client, "bot_died");
        return;
    }
    int gun = EntRefToEntIndex(g_botFireGun);
    if (gun == INVALID_ENT_REFERENCE)
    {
        BotFireFail(client, "no_gun");
        return;
    }
    if (g_measureStep == 1)
    {
        BotFireBegin(client, bot, gun, now);
        return;
    }
    if (now - g_botFireStart < BOT_FIRE_WATCH)
    {
        BotFireSample(bot, gun);
        return;
    }
    LogToGame("mapgen_puppet measure bot_fire map=%s uid=%d weapon=%s difficulty=%d distance=%d level=%d round=%d watch=%.1f shots=%d hits=%d first=%.3f stand=%d crouch=%d prone=%d reloads=%d others=%d eyes=%.0f moved=%.1f level_low=%.2f level_high=%.2f",
        map, uid, g_tryWeapon[t], GetEntData(bot, BOT_DIFFICULTY_OFFSET), g_tryHeight[t],
        BOT_FIRE_LEVELS[g_tryVariant[t] % sizeof(BOT_FIRE_LEVELS)], g_tryVariant[t] / sizeof(BOT_FIRE_LEVELS) + 1,
        BOT_FIRE_WATCH, g_botFireShots, g_botFireHits, g_botFireFirst, g_botFireStances[0], g_botFireStances[1],
        g_botFireStances[2], g_botFireReloads, g_botFireOthers, g_botFireDistance, g_botFireMoved, g_botFireLow, g_botFireHigh);
    SuppressionSetLevel(bot, 0.0);
    BotFireReset();
    MeasureNext(client);
}
