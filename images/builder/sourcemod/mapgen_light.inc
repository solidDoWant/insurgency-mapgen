// The light tries of the measurement mode (mapgen_measure.inc): how long a stock Insurgent bot takes to
// fire at a player who stands in a dark, a medium-lit and a bright area. The line format is the contract
// with mapgen.build.measure_light (docs/dev/puppet-protocol.md, "Measurement lines").
//
// fixture_measure has three closed rooms, one for each area of MEASURE_LIGHT_AREAS. Each has a puppet
// station measure_light_<area> and a bot station measure_light_<area>_bot 768 units from it. The run
// asks the engine check for one stock Insurgent bot (EngineRun.bots), and the server loads the fixture's
// nav mesh so the bot can act. In each try:
//
// - The puppet stands at the area's station with its health raised to MEASURE_LIGHT_HEALTH, so the
//   bot's shots do not end the round, and holds no weapon, so it never fires back.
// - The plugin moves the bot to the area's bot station, turned to the puppet's eye, and starts the
//   clock. The bot is the game's own: the plugin gives it no command and reads only its weapon_fire
//   events.
// - The distance is from the puppet's eye to the bot's eye at the move, so each area reads as one row.
// - The bot's first weapon_fire event in MEASURE_LIGHT_WATCH game seconds ends the try with the seconds
//   since the move; with none, the line gives -1. The first try of the run also logs the bot it found
//   (measure_bot), so the log shows a live Insurgent bot.
//
// The tries go round the areas in turn (dark, medium, bright, dark, ...), so two tries in a row are in
// different closed rooms. The bot keeps what it saw in the try before; the areas share that condition.
// If no live Insurgent bot is on the server within MEASURE_LIGHT_BOT_WAIT game seconds of the try's
// start, the try fails with no_bot.

#define MEASURE_LIGHT_TRIES 3
#define MEASURE_LIGHT_WATCH 20.0
#define MEASURE_LIGHT_BOT_WAIT 20.0
#define MEASURE_LIGHT_HEALTH 10000

char MEASURE_LIGHT_AREAS[][] = {"dark", "medium", "bright"};

// The bot stations of the areas, in the order of MEASURE_LIGHT_AREAS.
float g_lightBot[sizeof(MEASURE_LIGHT_AREAS)][3];
// The running light try: the bot it moved, when it moved it, and the first shot after that.
int g_lightBotClient = 0;
float g_lightStart = -1.0;
float g_lightShot = -1.0;
float g_lightDistance = 0.0;
bool g_lightBotLogged = false;

// The light tries: MEASURE_LIGHT_TRIES rounds of the areas whose two stations are in the map. The
// area's index rides in the try's input.
void LightAddTries()
{
    char name[64];
    float station[3];
    bool found[sizeof(MEASURE_LIGHT_AREAS)];
    for (int a = 0; a < sizeof(MEASURE_LIGHT_AREAS); a++)
    {
        Format(name, sizeof(name), "measure_light_%s_bot", MEASURE_LIGHT_AREAS[a]);
        found[a] = MeasureStation(name, g_lightBot[a]);
    }
    for (int round = 0; round < MEASURE_LIGHT_TRIES; round++)
    {
        for (int a = 0; a < sizeof(MEASURE_LIGHT_AREAS); a++)
        {
            Format(name, sizeof(name), "measure_light_%s", MEASURE_LIGHT_AREAS[a]);
            if (found[a] && MeasureStation(name, station))
            {
                MeasureAdd(MEASURE_LIGHT, station, 0, a, "");
            }
        }
    }
}

// The live stock Insurgent bot of the server: a fake client on the Insurgent team that is not a puppet.
int LightFindBot()
{
    for (int client = 1; client <= MaxClients; client++)
    {
        if (IsClientInGame(client) && IsFakeClient(client) && !IsPuppet(client)
            && GetClientTeam(client) == INSURGENT_TEAM && IsPlayerAlive(client))
        {
            return client;
        }
    }
    return 0;
}

// A weapon_fire event: the first shot of the running try's bot after it was moved.
void LightWeaponFire(int client)
{
    if (g_measureClient == 0 || g_measureState != MEASURE_ACT || g_tryKind[g_measureTry] != MEASURE_LIGHT
        || client == 0 || client != g_lightBotClient || g_lightStart < 0.0 || g_lightShot >= 0.0)
    {
        return;
    }
    float now = GetGameTime();
    if (now - g_lightStart <= MEASURE_LIGHT_WATCH)
    {
        g_lightShot = now;
    }
}

// One command of a light try that acts: find the bot, move it to the area's bot station facing the
// puppet, then wait for its first shot or the end of the watch.
void LightAct(int client, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    int area = g_tryVariant[t];
    if (g_measureStep == 0)
    {
        g_lightStart = -1.0;
        g_lightShot = -1.0;
        int bot = LightFindBot();
        if (bot == 0)
        {
            if (now - g_tryBegan >= MEASURE_LIGHT_BOT_WAIT)
            {
                MeasureFail(client, "no_bot");
            }
            return;
        }
        if (!g_lightBotLogged)
        {
            LogToGame("mapgen_puppet measure_bot uid=%d bot=%d team=%d alive=%d",
                uid, GetClientUserId(bot), GetClientTeam(bot), IsPlayerAlive(bot));
            g_lightBotLogged = true;
        }
        SetEntityHealth(client, MEASURE_LIGHT_HEALTH);
        float eye[3], botEye[3], dir[3], angles[3], still[3] = {0.0, 0.0, 0.0};
        GetClientEyePosition(client, eye);
        float origin[3];
        GetClientEyePosition(bot, botEye);
        GetClientAbsOrigin(bot, origin);
        botEye[0] = g_lightBot[area][0];
        botEye[1] = g_lightBot[area][1];
        botEye[2] = g_lightBot[area][2] + (botEye[2] - origin[2]);
        g_lightDistance = GetVectorDistance(eye, botEye);
        SubtractVectors(eye, botEye, dir);
        GetVectorAngles(dir, angles);
        angles[2] = 0.0;
        TeleportEntity(bot, g_lightBot[area], angles, still);
        g_lightBotClient = bot;
        g_lightStart = now;
        g_measureStep = 1;
        return;
    }
    if (g_lightShot < 0.0 && now - g_lightStart < MEASURE_LIGHT_WATCH)
    {
        return;
    }
    float seconds = g_lightShot < 0.0 ? -1.0 : g_lightShot - g_lightStart;
    LogToGame("mapgen_puppet measure light map=%s uid=%d area=%s distance=%.0f watch=%.1f seconds=%.3f",
        map, uid, MEASURE_LIGHT_AREAS[area], g_lightDistance, MEASURE_LIGHT_WATCH, seconds);
    g_lightStart = -1.0;
    g_lightShot = -1.0;
    g_lightBotClient = 0;
    MeasureNext(client);
}
