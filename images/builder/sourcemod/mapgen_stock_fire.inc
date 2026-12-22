// The stock-fire tries of the measurement mode (mapgen_measure.inc): when a stock Insurgent bot fires after it
// sees a player, how far each bullet leaves from the player's chest, and which bullets hit. The line formats
// are the contract with mapgen.build.measure_stock_fire (docs/dev/puppet-protocol.md, "Measurement lines").
//
// The tries use the closed dark and bright rooms of fixture_measure (mapgen_light.inc). The puppet stands at the
// room's station measure_light_<area> and the bot at STOCK_FIRE_RANGES units from it, on the line to
// measure_light_<area>_bot_far. A range longer than that line puts each of the two half of the rest past its
// station; the room has the space for 2500 units. The run asks the engine check for one stock Insurgent bot, and
// the server loads the fixture's nav mesh, whose corner light the bot reads. In each try:
//
// - The puppet stands still with no weapon. The plugin sets its health and its maximum health to STOCK_FIRE_HEALTH
//   at each command: the game takes a health above the maximum back, and then a few hits kill the puppet. Two
//   tries in a row are in different rooms, so the bot does not see the puppet before its try starts. If the puppet
//   dies all the same, its try fails, the game spawns it again and the step goes on (MeasureGoesOnAfterDeath).
// - The plugin fills the bot's magazine, moves the bot to its place with its view on the puppet's eye, and makes
//   it forget every player it knows. Then it reads the bot's own vision at each command (IVision::GetKnown,
//   CKnownEntity::IsVisibleInFOVNow). Until the bot sees the puppet, the plugin keeps the bot's view on it: a bot
//   that knows no enemy turns to its path, and can look away for the whole wait. The first command at which the bot has the puppet in view is the first
//   sight. The game counts the bot's aim penalty from the same change (CKnownEntity::GetTimeSinceBecameVisible).
// - For STOCK_FIRE_WATCH game seconds from the first sight, each weapon_fire event of the bot gives one
//   stock_fire_shot line, and each bullet damage it does to the puppet one stock_fire_hit line. The stock_fire
//   line ends the try. A bot that does not see the puppet in STOCK_FIRE_SIGHT_WAIT seconds gives a sight of -1.
// - The bot aims, fires, reloads and changes its stance as the game decides. The plugin takes only its move
//   input, jump and sprint out of its commands, so the range stays that of the try. The game then writes "stuck"
//   lines for the bot, because it wants to walk and does not move. They do not show an obstacle.
//
// The direction of a bullet comes from the game's "FireBullets" temp entity, which CINSPlayer::FireBullet sends
// with the start and the direction it fires along, before the weapon's own spread (source=bullet). When no such
// entity came with a shot, the line gives the direction of CINSWeapon::FindMuzzle at the shot, which leaves out the
// aim punch (source=muzzle), or an angle of -1 without that call (source=none).
//
// The names of the temp entity and of its props, and the calls, were read from server_srv.so (sha256
// 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483).
//
// The bots of our servers play with changed settings. The run hands them over in STOCK_FIRE_SETTINGS_FILE, one
// "name value" line for each cvar; the plugin sets them before the first try and writes the value that the game
// then holds in a stock_fire_setting line. The bot-fire tries (mapgen_bot_fire.inc) set the settings of their run
// with the same function, and write bot_setting lines. Without the file the step has no tries, and with an unknown
// cvar in it every try fails.

#define STOCK_FIRE_WATCH 10.0
#define STOCK_FIRE_SIGHT_WAIT 20.0
#define STOCK_FIRE_BOT_WAIT 20.0
#define STOCK_FIRE_HEALTH 10000
#define STOCK_FIRE_TRIES 10
#define STOCK_FIRE_SETTINGS_FILE "data/mapgen_bot_settings.txt"
#define STOCK_FIRE_MAX_SETTINGS 128
#define STOCK_FIRE_TEMP_ENTITY "FireBullets"
// The chest above the feet of a standing player, the aim point of the damage tries.
#define STOCK_FIRE_CHEST 50.0

char STOCK_FIRE_LIGHTS[][] = {"dark", "bright"};
int STOCK_FIRE_RANGES[] = {300, 1000, 2500};

Handle g_visionInterface = null;
Handle g_forgetKnown = null;
Handle g_getKnown = null;
Handle g_visibleNow = null;
bool g_stockFireHooked = false;
bool g_stockFireSettings = false;
// The number of the running try, which never starts again: a round that ends in the middle of the step runs its
// tries again, and their lines must not mix with those of the tries before.
int g_stockFireTry = 0;
// The place of the bot in each room and range.
float g_stockFireBotAt[sizeof(STOCK_FIRE_LIGHTS)][sizeof(STOCK_FIRE_RANGES)][3];
// The running try: its bot, when the bot was moved and first saw the puppet (-1 before), and the counts since.
int g_stockFireBot = 0;
float g_stockFireMoved = -1.0;
float g_stockFireSight = -1.0;
float g_stockFireDistance = 0.0;
int g_stockFireShots = 0;
int g_stockFireHits = 0;
char g_stockFireWeapon[64];
// The bullet the game sent since the bot's last weapon_fire event.
bool g_stockFireBullet = false;
float g_stockFireStart[3];
float g_stockFireDirection[3];

// Prepares the calls that read a stock bot's vision, from mapgen_director.games.
void StockFirePrepare(GameData conf)
{
    StartPrepSDKCall(SDKCall_Player);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSNextBot::GetVisionInterface"))
    {
        PrepSDKCall_SetReturnInfo(SDKType_PlainOldData, SDKPass_Plain);
        g_visionInterface = EndPrepSDKCall();
    }
    StartPrepSDKCall(SDKCall_Raw);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSBotVision::ForgetAllKnownEntities"))
    {
        g_forgetKnown = EndPrepSDKCall();
    }
    StartPrepSDKCall(SDKCall_Raw);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "IVision::GetKnown"))
    {
        PrepSDKCall_AddParameter(SDKType_CBaseEntity, SDKPass_Pointer);
        PrepSDKCall_SetReturnInfo(SDKType_PlainOldData, SDKPass_Plain);
        g_getKnown = EndPrepSDKCall();
    }
    StartPrepSDKCall(SDKCall_Raw);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CKnownEntity::IsVisibleInFOVNow"))
    {
        PrepSDKCall_SetReturnInfo(SDKType_Bool, SDKPass_Plain);
        g_visibleNow = EndPrepSDKCall();
    }
}

// The tries of the run: every range in both rooms, STOCK_FIRE_TRIES times. The try's input carries the room and
// the range: light * sizeof(STOCK_FIRE_RANGES) + range.
void StockFireAddTries()
{
    if (!MeasureStepChosen(MEASURE_STEP_STOCK_FIRE) || !StockFireApplySettings())
    {
        return;
    }
    char name[64];
    float puppet[sizeof(STOCK_FIRE_LIGHTS)][sizeof(STOCK_FIRE_RANGES)][3];
    bool found[sizeof(STOCK_FIRE_LIGHTS)];
    for (int light = 0; light < sizeof(STOCK_FIRE_LIGHTS); light++)
    {
        float station[3], far[3], along[3];
        Format(name, sizeof(name), "measure_light_%s", STOCK_FIRE_LIGHTS[light]);
        found[light] = MeasureStation(name, station);
        Format(name, sizeof(name), "measure_light_%s_bot_far", STOCK_FIRE_LIGHTS[light]);
        found[light] = MeasureStation(name, far) && found[light];
        SubtractVectors(far, station, along);
        float length = NormalizeVector(along, along);
        for (int range = 0; range < sizeof(STOCK_FIRE_RANGES); range++)
        {
            float past = (float(STOCK_FIRE_RANGES[range]) - length) / 2.0;
            past = past > 0.0 ? past : 0.0;
            for (int axis = 0; axis < 3; axis++)
            {
                puppet[light][range][axis] = station[axis] - along[axis] * past;
                g_stockFireBotAt[light][range][axis] = puppet[light][range][axis] + along[axis] * float(STOCK_FIRE_RANGES[range]);
            }
        }
    }
    for (int i = 0; i < STOCK_FIRE_TRIES; i++)
    {
        for (int range = 0; range < sizeof(STOCK_FIRE_RANGES); range++)
        {
            for (int light = 0; light < sizeof(STOCK_FIRE_LIGHTS); light++)
            {
                if (found[light])
                {
                    MeasureAdd(MEASURE_STOCK_FIRE, puppet[light][range], 0, light * sizeof(STOCK_FIRE_RANGES) + range, "");
                }
            }
        }
    }
    if (!g_stockFireHooked)
    {
        AddTempEntHook(STOCK_FIRE_TEMP_ENTITY, StockFireBullet);
        g_stockFireHooked = true;
    }
}

// Sets the bot settings of STOCK_FIRE_SETTINGS_FILE and logs the value that the game then holds for each, in a
// bot_setting line for the bot-fire tries and a stock_fire_setting line for the stock-fire tries. False without
// the file. g_stockFireSettings tells whether the game has every cvar of it.
bool StockFireApplySettings(bool botFire = false)
{
    g_stockFireSettings = false;
    char path[PLATFORM_MAX_PATH];
    BuildPath(Path_SM, path, sizeof(path), STOCK_FIRE_SETTINGS_FILE);
    File file = OpenFile(path, "r");
    if (file == null)
    {
        LogToGame("mapgen_puppet measure_bot_settings file=none");
        return false;
    }
    char line[128];
    char parts[2][64];
    char value[64];
    char map[64];
    GetCurrentMap(map, sizeof(map));
    int uid = GetClientUserId(g_measureClient);
    int count = 0;
    int missing = 0;
    while (count < STOCK_FIRE_MAX_SETTINGS && file.ReadLine(line, sizeof(line)))
    {
        TrimString(line);
        if (ExplodeString(line, " ", parts, sizeof(parts), sizeof(parts[])) != 2)
        {
            continue;
        }
        count++;
        ConVar setting = FindConVar(parts[0]);
        if (setting == null)
        {
            missing++;
            strcopy(value, sizeof(value), "missing");
        }
        else
        {
            setting.SetString(parts[1]);
            setting.GetString(value, sizeof(value));
        }
        if (botFire)
        {
            LogToGame("mapgen_puppet measure bot_setting map=%s uid=%d name=%s asked=%s value=%s", map, uid, parts[0],
                parts[1], value);
            continue;
        }
        LogToGame("mapgen_puppet measure stock_fire_setting map=%s uid=%d name=%s asked=%s value=%s", map, uid, parts[0],
            parts[1], value);
    }
    delete file;
    LogToGame("mapgen_puppet measure_bot_settings file=read count=%d missing=%d", count, missing);
    g_stockFireSettings = count > 0 && missing == 0;
    return true;
}

// Whether a stock-fire try acts and `client` is its bot.
bool StockFireIsBot(int client)
{
    return g_measureClient != 0 && g_measureState == MEASURE_ACT && g_tryKind[g_measureTry] == MEASURE_STOCK_FIRE
        && client != 0 && client == g_stockFireBot;
}

// Whether the running try watches `client`: its bot, after the first sight and before the end of the watch.
bool StockFireWatches(int client)
{
    return StockFireIsBot(client) && g_stockFireSight >= 0.0 && GetGameTime() - g_stockFireSight < STOCK_FIRE_WATCH;
}

// Takes the move input, the jump and the sprint out of a command of the running try's bot. False for any
// other player.
bool StockFireHold(int client, int &buttons, float vel[3])
{
    if (!StockFireIsBot(client))
    {
        return false;
    }
    buttons &= ~(INS_FORWARD | INS_BACKWARD | INS_LEFT | INS_RIGHT | INS_JUMP | INS_SPRINT);
    vel[0] = 0.0;
    vel[1] = 0.0;
    vel[2] = 0.0;
    return true;
}

// The game's temp entity of a fired bullet: keeps the first one since the bot's last weapon_fire event, because
// the game can send more for one shot.
public Action StockFireBullet(const char[] name, const int[] players, int count, float delay)
{
    if (!g_stockFireBullet && StockFireWatches(TE_ReadNum("m_iEntity")))
    {
        TE_ReadVector("m_vecOrigin", g_stockFireStart);
        TE_ReadVector("m_vecDirection", g_stockFireDirection);
        g_stockFireBullet = true;
    }
    return Plugin_Continue;
}

// A weapon_fire event: one shot of the running try's bot, which the game sends after the bullet.
void StockFireWeaponFire(int client)
{
    if (!StockFireWatches(client))
    {
        return;
    }
    char source[8] = "none";
    float angle = -1.0;
    if (g_stockFireBullet)
    {
        strcopy(source, sizeof(source), "bullet");
    }
    else
    {
        int weapon = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
        if (g_findMuzzle != null && weapon > MaxClients && IsValidEntity(weapon))
        {
            // The same arguments as the game's own FireBullet gives.
            SDKCall(g_findMuzzle, weapon, g_stockFireStart, g_stockFireDirection, false);
            strcopy(source, sizeof(source), "muzzle");
        }
    }
    g_stockFireBullet = false;
    if (!StrEqual(source, "none"))
    {
        angle = StockFireAngle(g_measureClient);
    }
    int t = g_tryVariant[g_measureTry];
    char map[64];
    GetCurrentMap(map, sizeof(map));
    g_stockFireShots++;
    LogToGame("mapgen_puppet measure stock_fire_shot map=%s uid=%d light=%s range=%d try=%d shot=%d t=%.3f angle=%.3f source=%s",
        map, GetClientUserId(g_measureClient), STOCK_FIRE_LIGHTS[t / sizeof(STOCK_FIRE_RANGES)],
        STOCK_FIRE_RANGES[t % sizeof(STOCK_FIRE_RANGES)], g_stockFireTry, g_stockFireShots,
        GetGameTime() - g_stockFireSight, angle, source);
}

// The degrees between the kept bullet's direction and the line from its start to the chest of `target`.
float StockFireAngle(int target)
{
    float chest[3], to[3], direction[3];
    GetClientAbsOrigin(target, chest);
    chest[2] += STOCK_FIRE_CHEST;
    SubtractVectors(chest, g_stockFireStart, to);
    NormalizeVector(to, to);
    NormalizeVector(g_stockFireDirection, direction);
    float dot = GetVectorDotProduct(to, direction);
    dot = dot > 1.0 ? 1.0 : (dot < -1.0 ? -1.0 : dot);
    return RadToDeg(ArcCosine(dot));
}

// Bullet damage a player did to another: one hit of the running try's bot on the puppet.
void StockFireHit(int victim, int attacker, float damage)
{
    if (victim != g_measureClient || !StockFireWatches(attacker))
    {
        return;
    }
    int t = g_tryVariant[g_measureTry];
    char map[64];
    GetCurrentMap(map, sizeof(map));
    g_stockFireHits++;
    LogToGame("mapgen_puppet measure stock_fire_hit map=%s uid=%d light=%s range=%d try=%d hit=%d t=%.3f damage=%.1f",
        map, GetClientUserId(victim), STOCK_FIRE_LIGHTS[t / sizeof(STOCK_FIRE_RANGES)],
        STOCK_FIRE_RANGES[t % sizeof(STOCK_FIRE_RANGES)], g_stockFireTry, g_stockFireHits,
        GetGameTime() - g_stockFireSight, damage);
}

// Whether the bot has the puppet in view now, by its own vision.
bool StockFireSees(int bot, int client)
{
    Address vision = SDKCall(g_visionInterface, bot);
    if (vision == Address_Null)
    {
        return false;
    }
    Address known = SDKCall(g_getKnown, vision, client);
    return known != Address_Null && SDKCall(g_visibleNow, known);
}

// Raises the health and the maximum health of the puppet, so that no hit of a try kills it.
void StockFireKeepAlive(int client)
{
    CombatHealth(client, STOCK_FIRE_HEALTH);
}

// Turns the bot's view to the eye of the puppet.
void StockFireFace(int bot, int client)
{
    float eye[3], botEye[3], dir[3], angles[3];
    GetClientEyePosition(client, eye);
    GetClientEyePosition(bot, botEye);
    SubtractVectors(eye, botEye, dir);
    GetVectorAngles(dir, angles);
    angles[2] = 0.0;
    TeleportEntity(bot, NULL_VECTOR, angles, NULL_VECTOR);
}

// Starts the try: fills the bot's magazine, moves the bot to its place, facing the puppet, and makes it forget
// the players it knows.
void StockFireStart(int client, int bot, float now)
{
    int t = g_tryVariant[g_measureTry];
    float at[3], eye[3], botEye[3], origin[3], dir[3], angles[3], still[3] = {0.0, 0.0, 0.0};
    at = g_stockFireBotAt[t / sizeof(STOCK_FIRE_RANGES)][t % sizeof(STOCK_FIRE_RANGES)];
    int weapon = GetEntPropEnt(bot, Prop_Send, "m_hActiveWeapon");
    if (weapon > MaxClients && IsValidEntity(weapon))
    {
        int full = MeasureMaxClip(weapon);
        if (full > 0 && HasEntProp(weapon, Prop_Send, "m_iClip1"))
        {
            SetEntProp(weapon, Prop_Send, "m_iClip1", full);
        }
        MeasureFillReserve(bot, weapon);
    }
    GetClientEyePosition(client, eye);
    GetClientEyePosition(bot, botEye);
    GetClientAbsOrigin(bot, origin);
    botEye[0] = at[0];
    botEye[1] = at[1];
    botEye[2] = at[2] + (botEye[2] - origin[2]);
    g_stockFireDistance = GetVectorDistance(eye, botEye);
    SubtractVectors(eye, botEye, dir);
    GetVectorAngles(dir, angles);
    angles[2] = 0.0;
    TeleportEntity(bot, at, angles, still);
    Address vision = SDKCall(g_visionInterface, bot);
    if (vision != Address_Null)
    {
        SDKCall(g_forgetKnown, vision);
    }
    MeasureActiveWeapon(bot, g_stockFireWeapon, sizeof(g_stockFireWeapon));
    g_stockFireTry++;
    g_stockFireBot = bot;
    g_stockFireMoved = now;
    g_stockFireSight = -1.0;
    g_stockFireShots = 0;
    g_stockFireHits = 0;
    g_stockFireBullet = false;
}

// One command of a stock-fire try that acts: find the bot and move it, wait for its first sight of the puppet,
// then watch it.
void StockFireAct(int client, float now, const char[] map, int uid)
{
    int t = g_tryVariant[g_measureTry];
    StockFireKeepAlive(client);
    if (g_measureStep == 0)
    {
        g_stockFireBot = 0;
        if (!g_stockFireSettings)
        {
            MeasureFail(client, "bot_settings");
            return;
        }
        if (g_visionInterface == null || g_forgetKnown == null || g_getKnown == null || g_visibleNow == null)
        {
            MeasureFail(client, "no_vision_calls");
            return;
        }
        int bot = LightFindBot();
        if (bot == 0)
        {
            if (now - g_tryBegan >= STOCK_FIRE_BOT_WAIT)
            {
                MeasureFail(client, "no_bot");
            }
            return;
        }
        StockFireStart(client, bot, now);
        g_measureStep = 1;
        return;
    }
    if (!IsClientInGame(g_stockFireBot) || !IsPlayerAlive(g_stockFireBot))
    {
        g_stockFireBot = 0;
        MeasureFail(client, "bot_died");
        return;
    }
    if (g_stockFireSight < 0.0)
    {
        if (StockFireSees(g_stockFireBot, client))
        {
            g_stockFireSight = now;
        }
        else if (now - g_stockFireMoved < STOCK_FIRE_SIGHT_WAIT)
        {
            StockFireFace(g_stockFireBot, client);
            return;
        }
    }
    if (g_stockFireSight >= 0.0 && now - g_stockFireSight < STOCK_FIRE_WATCH)
    {
        return;
    }
    LogToGame("mapgen_puppet measure stock_fire map=%s uid=%d light=%s range=%d try=%d weapon=%s distance=%.0f watch=%.1f sight=%.3f shots=%d hits=%d",
        map, uid, STOCK_FIRE_LIGHTS[t / sizeof(STOCK_FIRE_RANGES)], STOCK_FIRE_RANGES[t % sizeof(STOCK_FIRE_RANGES)],
        g_stockFireTry, g_stockFireWeapon, g_stockFireDistance, STOCK_FIRE_WATCH,
        g_stockFireSight < 0.0 ? -1.0 : g_stockFireSight - g_stockFireMoved, g_stockFireShots, g_stockFireHits);
    g_stockFireBot = 0;
    MeasureNext(client);
}
