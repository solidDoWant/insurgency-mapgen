// The combat rule tries of the measurement mode (mapgen_measure.inc): how a hit slows a moving player, when
// a fresh spawn takes damage, and whether bot_damage scales what a stock bot's bullet takes. The line
// formats are the contract with mapgen.build.measure_combat (docs/dev/puppet-protocol.md, "Measurement
// lines"). tug2 has no plugin that measures any of the three.
//
// hit_slow (mapgen_puppet_measure_hit_slow names the weapon; empty means no tries). The measuring puppet
// stands at measure_damage_target of fixture_measure and faces south. The runner, a living puppet of the
// other team (mapgen_puppet_insurgent_count), starts HIT_SLOW_LANE units south of it and moves north up the
// clear lane, so its path crosses no aim line. The try's gait is run, sprint or crouch.
//
// - After HIT_SLOW_WARMUP seconds the shooter fires one bullet. A command's bullet leaves along the view of
//   the command before, so the shooter first casts a grid of rays at the runner and turns to the ray
//   deepest inside the planned hit group, and presses fire only in a command whose own bullet line meets
//   that group. A bullet that hit another group ends the attempt, and the try starts again, at most
//   HIT_SLOW_ATTEMPTS times: a second bullet would mix two slow-downs.
// - The leg_arm case fires a second bullet, at the arm, HIT_SLOW_SECOND seconds after the first hit.
// - From the hit on, each command of the runner for HIT_SLOW_WATCH seconds gives one hit_slow_tick line: its
//   horizontal speed and m_flVelocityModifier, the factor that the game puts on a player's speed. Then one
//   hit_slow line gives the planned and traced hit groups and `top`, the highest speed from the end of the
//   warm-up to the hit.
// - The runner's health is raised and its gear is removed; the armour case wears the item of
//   mapgen_puppet_measure_hit_slow_armour (DamageDress).
//
// spawn_protection (mapgen_puppet_measure_spawn_protection names the shooter's weapon; empty means no tries).
// The game protects only a team that is not the bots' team, so the victim is a Security puppet and an
// Insurgent one measures (MeasurePuppet). Each try spawns the victim again, holds it at a point just inside
// the west edge of the Security spawn zone, or just outside it, and fires one bullet at its chest at the
// planned time after the spawn.
//
// - In a fired or thrown case, the victim fires its weapon or throws its grenade north at the planned time;
//   the line gives when the shot or the throw left it.
// - In the wave case the victim dies first and comes back with CINSRules::RespawnPlayers, called as the
//   game's CheckRespawnWaves calls it. The game refuses it until its shortest respawn time is over, so the
//   try asks again each PROTECTION_WAVE_GAP seconds. A second living Security puppet keeps the round going.
// - The line gives the pellets whose trace met the victim beside the health lost: a miss shows nothing about
//   the protection. It also gives what the game's HasSpawnProtection and InSpawnZone answer at the press.
//
// bot_damage (mapgen_puppet_measure_bot_damage lists the values; empty means no tries). The victim stands
// at the bright room's station of the light tries, and a stock Insurgent bot at that room's near one.
//
// - The game leaves the factor out when the victim is a bot. So the victim is a real client on Security when
//   one is on the server, else the measuring puppet. The bot_damage_victim line says which, and what the
//   game's CBasePlayer::IsBot answers for it.
// - Each hit of a stock Insurgent bot gives one bot_damage line. A value that takes all damage off may send
//   no player_hurt event, so the bot_damage_try line at the end also counts the pellets that met the victim.
//
// server_srv.so, sha256 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483: CINSPlayer::TraceAttack
// writes the velocity modifier at 0x69afe9; CheckRespawnWaves 0x2373b0 calls RespawnPlayers at 0x237410 with
// (false, true, team, false); CINSPlayer::NoteWeaponFired 0x69d9f0 ends the protection.

#define HIT_SLOW_LANE 1800.0
#define HIT_SLOW_WARMUP 1.5
#define HIT_SLOW_WATCH 3.0
#define HIT_SLOW_SECOND 0.5
#define HIT_SLOW_TRIES 3
#define HIT_SLOW_ATTEMPTS 6
// The longest a hit may come after its press, and the longest the shooter looks for the planned group.
#define HIT_SLOW_HIT_SECONDS 0.25
#define HIT_SLOW_AIM_SECONDS 1.5
#define HIT_SLOW_HEALTH 10000
// The grid of rays: across the runner and up from its feet, in units.
#define HIT_SLOW_GRID_STEP 3.0
#define HIT_SLOW_GRID_ACROSS 13
#define HIT_SLOW_GRID_UP 24

#define HIT_SLOW_RUN 0
#define HIT_SLOW_SPRINT 1
#define HIT_SLOW_CROUCH 2
char HIT_SLOW_GAITS[][] = {"run", "sprint", "crouch"};

// The cases of a hit_slow try: the group of its first bullet, and whether it has a second one or armour.
#define HIT_SLOW_LEG 4
#define HIT_SLOW_LEG_ARM 5
#define HIT_SLOW_ARMOUR 6
char HIT_SLOW_CASES[][] = {"head", "chest", "stomach", "arm", "leg", "leg_arm", "chest_armour"};
// The game's hit groups of each case's first bullet (insurgencydy.inc in tug2: 1 head, 2 chest, 3 stomach,
// 4 and 5 the arms, 6 and 7 the legs).
int HIT_SLOW_GROUPS[][2] = {{1, 1}, {2, 2}, {3, 3}, {4, 5}, {6, 7}, {6, 7}, {2, 2}};
#define HIT_SLOW_ARM 3

#define PROTECTION_TRIES 3
#define PROTECTION_HEALTH 10000
// The victim's points on each side of the zone's edge, and the shooter's distance from the outer one.
#define PROTECTION_EDGE 48.0
#define PROTECTION_RANGE 250.0
#define PROTECTION_CHEST 45.0
#define PROTECTION_HIT_SECONDS 0.25
#define PROTECTION_LATE 1.0
#define PROTECTION_PULL 0.2
#define PROTECTION_WAVE_GAP 0.5
#define PROTECTION_WAVE_SECONDS 60.0
#define PROTECTION_GUN "weapon_m4a1"
#define PROTECTION_GRENADE "weapon_m67"

#define PROTECTION_NONE 0
#define PROTECTION_FIRE 1
#define PROTECTION_THROW 2
#define PROTECTION_CASE_OUTSIDE 5
#define PROTECTION_CASE_WAVE 6
char PROTECTION_CASES[][] = {"early", "late", "fired_early", "fired_late", "thrown", "outside", "wave"};
// The seconds from the spawn to the shot at the victim, what the victim does before it, and when.
float PROTECTION_SHOT[] = {10.0, 31.0, 10.0, 10.0, 10.0, 10.0, 10.0};
int PROTECTION_ACTS[] = {PROTECTION_NONE, PROTECTION_NONE, PROTECTION_FIRE, PROTECTION_FIRE, PROTECTION_THROW, PROTECTION_NONE, PROTECTION_NONE};
float PROTECTION_ACT_AT[] = {0.0, 0.0, 3.0, 6.0, 6.0, 0.0, 0.0};

#define BOT_DAMAGE_VALUES 4
#define BOT_DAMAGE_ROUNDS 3
#define BOT_DAMAGE_HITS 8
#define BOT_DAMAGE_WATCH 30.0
#define BOT_DAMAGE_WAIT 20.0
#define BOT_DAMAGE_HEALTH 10000
#define BOT_DAMAGE_STATION "measure_light_bright"
#define BOT_DAMAGE_BOT_STATION "measure_light_bright_bot"

ConVar g_measureHitSlow;
ConVar g_measureHitSlowArmour;
ConVar g_measureProtection;
ConVar g_measureBotDamage;
Handle g_respawnPlayers = null;
Handle g_hasProtection = null;
Handle g_inSpawnZone = null;
Handle g_isBot = null;

// The running hit_slow try: the runner, the bullets of this attempt, and when each was pressed and hit.
int g_hitSlowRunner = 0;
int g_hitSlowAttempt = 0;
int g_hitSlowBullet = 0;
float g_hitSlowBegan = -1.0;
float g_hitSlowAimAt = -1.0;
float g_hitSlowPressAt = -1.0;
float g_hitSlowHitAt[2];
int g_hitSlowTraced[2];
int g_hitSlowLost = 0;
float g_hitSlowTop = 0.0;

// The running spawn_protection try.
int g_protectionVictim = 0;
int g_protectionWeapon = INVALID_ENT_REFERENCE;
float g_protectionPoint[2][3];
float g_protectionSpawnAt = -1.0;
float g_protectionDeadAt = -1.0;
float g_protectionAskAt = -1.0;
float g_protectionPullAt = -1.0;
float g_protectionActedAt = -1.0;
float g_protectionNextSwitch = 0.0;
bool g_protectionTrigger = false;
float g_protectionPressAt = -1.0;
bool g_protectionHeld = false;
bool g_protectionInZone = false;
int g_protectionPellets = 0;
int g_protectionLost = 0;

// The running bot_damage try, and the game's value before the step.
float g_botDamageValue[BOT_DAMAGE_VALUES];
float g_botDamageStation[3];
float g_botDamageBotStation[3];
int g_botDamageVictim = 0;
float g_botDamageSince = -1.0;
int g_botDamagePellets = 0;
int g_botDamageHits = 0;
bool g_botDamageSet = false;
float g_botDamageWas = 1.0;

void CombatCreateConVars()
{
    g_measureHitSlow = CreateConVar("mapgen_puppet_measure_hit_slow", "", "Weapon that the hit_slow tries fire at a moving Insurgent puppet (empty: no hit_slow tries)");
    g_measureHitSlowArmour = CreateConVar("mapgen_puppet_measure_hit_slow_armour", "", "Theater gear name of the armour that the runner of the chest_armour tries wears (empty: no such tries)");
    g_measureProtection = CreateConVar("mapgen_puppet_measure_spawn_protection", "", "Weapon that an Insurgent puppet fires at a Security puppet after its spawn (empty: no spawn_protection tries)");
    g_measureBotDamage = CreateConVar("mapgen_puppet_measure_bot_damage", "", "Comma-separated bot_damage values to measure a stock bot's hits at, at most 4 (empty: no bot_damage tries)");
}

void CombatPrepare(GameData conf)
{
    StartPrepSDKCall(SDKCall_GameRules);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSRules::RespawnPlayers"))
    {
        PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);
        PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);
        PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
        PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);
        g_respawnPlayers = EndPrepSDKCall();
    }
    g_hasProtection = CombatPrepareAnswer(conf, "CINSPlayer::HasSpawnProtection");
    g_inSpawnZone = CombatPrepareAnswer(conf, "CINSPlayer::InSpawnZone");
    g_isBot = CombatPrepareAnswer(conf, "CBasePlayer::IsBot");
}

// A call of a player method that takes nothing and answers a bool; null when the gamedata lacks it.
Handle CombatPrepareAnswer(GameData conf, const char[] name)
{
    StartPrepSDKCall(SDKCall_Player);
    if (!PrepSDKCall_SetFromConf(conf, SDKConf_Signature, name))
    {
        return null;
    }
    PrepSDKCall_SetReturnInfo(SDKType_Bool, SDKPass_Plain);
    return EndPrepSDKCall();
}

bool CombatKind(int kind)
{
    return kind == MEASURE_HIT_SLOW || kind == MEASURE_SPAWN_PROTECTION || kind == MEASURE_BOT_DAMAGE;
}

// Whether a try of `kind` fires a weapon that the measuring puppet is given; a bot_damage try fires none.
bool CombatGivesWeapon(int kind)
{
    return kind == MEASURE_HIT_SLOW || kind == MEASURE_SPAWN_PROTECTION;
}

// Whether the running try is one of `kind` that acts.
bool CombatActing(int kind)
{
    return g_measureClient != 0 && g_measureState == MEASURE_ACT && g_tryKind[g_measureTry] == kind;
}

// The team that the measuring puppet must be on, 0 for either. The victim of the spawn_protection tries is a
// Security puppet that dies, so an Insurgent one measures. The runner of the hit_slow tries is an Insurgent
// puppet, so a Security one measures.
int CombatMeasureTeam()
{
    char weapon[64];
    g_measureProtection.GetString(weapon, sizeof(weapon));
    if (weapon[0] != '\0')
    {
        return INSURGENT_TEAM;
    }
    g_measureHitSlow.GetString(weapon, sizeof(weapon));
    return weapon[0] == '\0' ? 0 : SECURITY_TEAM;
}

void CombatAddTries()
{
    HitSlowAddTries();
    ProtectionAddTries();
    BotDamageAddTries();
}

void HitSlowAddTries()
{
    char weapon[64], armour[64];
    float station[3];
    g_measureHitSlow.GetString(weapon, sizeof(weapon));
    g_measureHitSlowArmour.GetString(armour, sizeof(armour));
    if (weapon[0] == '\0' || !MeasureStation("measure_damage_target", station))
    {
        return;
    }
    for (int gait = HIT_SLOW_RUN; gait <= HIT_SLOW_CROUCH; gait++)
    {
        for (int which = 0; which < sizeof(HIT_SLOW_CASES); which++)
        {
            // Every hit group is hit in a run and in a sprint, the other two cases in a sprint, and a
            // crouched runner only in the leg, the group that slows it most.
            bool planned = gait == HIT_SLOW_CROUCH ? which == HIT_SLOW_LEG : gait == HIT_SLOW_SPRINT || which <= HIT_SLOW_LEG;
            if (!planned || (which == HIT_SLOW_ARMOUR && armour[0] == '\0'))
            {
                continue;
            }
            for (int i = 0; i < HIT_SLOW_TRIES; i++)
            {
                MeasureAdd(MEASURE_HIT_SLOW, station, which, gait, weapon);
            }
        }
    }
}

// The points inside [0] and outside [1] the west edge of the Security spawn zone; false without a zone.
bool ProtectionPoints()
{
    int zone = -1;
    while ((zone = FindEntityByClassname(zone, "ins_spawnzone")) != -1)
    {
        if (GetEntProp(zone, Prop_Send, "m_iTeamNum") != SECURITY_TEAM)
        {
            continue;
        }
        float origin[3], mins[3], maxs[3];
        GetEntPropVector(zone, Prop_Data, "m_vecAbsOrigin", origin);
        GetEntPropVector(zone, Prop_Send, "m_vecMins", mins);
        GetEntPropVector(zone, Prop_Send, "m_vecMaxs", maxs);
        for (int side = 0; side < 2; side++)
        {
            g_protectionPoint[side][0] = origin[0] + mins[0] + (side == 0 ? PROTECTION_EDGE : -PROTECTION_EDGE);
            g_protectionPoint[side][1] = origin[1] + (mins[1] + maxs[1]) / 2.0;
            g_protectionPoint[side][2] = origin[2] + mins[2] + 8.0;
        }
        return true;
    }
    return false;
}

void ProtectionAddTries()
{
    char weapon[64];
    g_measureProtection.GetString(weapon, sizeof(weapon));
    if (weapon[0] == '\0' || !ProtectionPoints())
    {
        return;
    }
    float station[3];
    station = g_protectionPoint[1];
    station[0] -= PROTECTION_RANGE;
    for (int which = 0; which < sizeof(PROTECTION_CASES); which++)
    {
        for (int i = 0; i < PROTECTION_TRIES; i++)
        {
            MeasureAdd(MEASURE_SPAWN_PROTECTION, station, which, 0, weapon);
        }
    }
}

void BotDamageAddTries()
{
    char list[64];
    char values[BOT_DAMAGE_VALUES][16];
    g_measureBotDamage.GetString(list, sizeof(list));
    if (list[0] == '\0' || !MeasureStation(BOT_DAMAGE_STATION, g_botDamageStation)
        || !MeasureStation(BOT_DAMAGE_BOT_STATION, g_botDamageBotStation))
    {
        return;
    }
    int count = ExplodeString(list, ",", values, sizeof(values), sizeof(values[]));
    for (int v = 0; v < count; v++)
    {
        TrimString(values[v]);
        g_botDamageValue[v] = StringToFloat(values[v]);
    }
    // The values take turns, so a change over the run is the same for each.
    for (int round = 0; round < BOT_DAMAGE_ROUNDS; round++)
    {
        for (int v = 0; v < count; v++)
        {
            MeasureAdd(MEASURE_BOT_DAMAGE, g_botDamageStation, v, 0, "");
        }
    }
}

// Sets the health of `client` and its maximum health.
void CombatHealth(int client, int health)
{
    if (HasEntProp(client, Prop_Data, "m_iMaxHealth"))
    {
        SetEntProp(client, Prop_Data, "m_iMaxHealth", health);
    }
    SetEntityHealth(client, health);
}

// Puts back what the running try changed. Every end of a try, a failure and a new round come here.
void CombatCleanup()
{
    if (g_hitSlowRunner != 0 && IsClientInGame(g_hitSlowRunner) && IsPlayerAlive(g_hitSlowRunner))
    {
        CombatHealth(g_hitSlowRunner, 100);
    }
    g_hitSlowRunner = 0;
    if (g_protectionVictim != 0 && IsClientInGame(g_protectionVictim))
    {
        SDKUnhook(g_protectionVictim, SDKHook_TraceAttackPost, ProtectionTrace);
        if (IsPlayerAlive(g_protectionVictim))
        {
            CombatHealth(g_protectionVictim, 100);
        }
        else
        {
            ForceRespawnPuppet(g_protectionVictim);
        }
    }
    g_protectionVictim = 0;
    if (g_botDamageVictim != 0 && IsClientInGame(g_botDamageVictim))
    {
        SDKUnhook(g_botDamageVictim, SDKHook_TraceAttackPost, BotDamageTrace);
        if (IsPlayerAlive(g_botDamageVictim))
        {
            SetEntityMoveType(g_botDamageVictim, MOVETYPE_WALK);
            // The bot goes on shooting between two tries, so the victim keeps the raised health.
            CombatHealth(g_botDamageVictim, BOT_DAMAGE_HEALTH);
        }
    }
    g_botDamageVictim = 0;
    if (g_botDamageSet)
    {
        ConVar factor = FindConVar("bot_damage");
        if (factor != null)
        {
            factor.FloatValue = g_botDamageWas;
        }
        g_botDamageSet = false;
    }
}

void CombatEnd(int client)
{
    CombatCleanup();
    MeasureNext(client);
}

// The angles from the eye of `client` toward `point`.
void CombatAimAt(int client, const float point[3], float angles[3])
{
    float eye[3], line[3];
    GetClientEyePosition(client, eye);
    SubtractVectors(point, eye, line);
    GetVectorAngles(line, angles);
    if (angles[0] > 180.0)
    {
        angles[0] -= 360.0;
    }
    angles[2] = 0.0;
}

// Fills an empty magazine in place, and answers whether `weapon` can fire now.
bool CombatCanFire(int weapon)
{
    if (MeasureClip(weapon) == 0)
    {
        SetEntProp(weapon, Prop_Send, "m_iClip1", MeasureMaxClip(weapon));
        return false;
    }
    return WeaponReady(weapon) && !InReload(weapon);
}

// The view of the measuring puppet in a combat try.
void CombatView(int client, float angles[3])
{
    int kind = g_tryKind[g_measureTry];
    if (kind == MEASURE_HIT_SLOW)
    {
        angles[1] = 270.0;
        if (g_measureState == MEASURE_ACT && g_hitSlowRunner != 0 && IsClientInGame(g_hitSlowRunner))
        {
            HitSlowAim(client, angles);
        }
    }
    else if (kind == MEASURE_SPAWN_PROTECTION)
    {
        float chest[3];
        chest = g_protectionPoint[g_tryHeight[g_measureTry] == PROTECTION_CASE_OUTSIDE ? 1 : 0];
        chest[2] += PROTECTION_CHEST;
        CombatAimAt(client, chest, angles);
    }
    else if (kind == MEASURE_BOT_DAMAGE)
    {
        CombatAimAt(client, g_botDamageBotStation, angles);
        angles[0] = 0.0;
    }
}

// Fills the command of a puppet that a combat try moves and that does not measure: the runner of a hit_slow
// try and the victim of a spawn_protection try.
void CombatOtherCmd(int client, int &buttons, float vel[3], float angles[3])
{
    if (CombatActing(MEASURE_HIT_SLOW) && client == g_hitSlowRunner)
    {
        angles[1] = 90.0;
        buttons |= INS_FORWARD;
        vel[0] = MOVE_INPUT;
        int gait = g_tryVariant[g_measureTry];
        buttons |= gait == HIT_SLOW_SPRINT ? INS_SPRINT : gait == HIT_SLOW_CROUCH ? INS_DUCK : 0;
    }
    else if (CombatActing(MEASURE_SPAWN_PROTECTION) && client == g_protectionVictim)
    {
        angles[1] = 90.0;
        ProtectionVictimAct(client, buttons, GetGameTime());
    }
}

// The hit group of the ray from `eye` along `direction` on the runner, -1 when it missed.
int HitSlowRay(const float eye[3], const float direction[3])
{
    float end[3];
    for (int i = 0; i < 3; i++)
    {
        end[i] = eye[i] + direction[i] * (HIT_SLOW_LANE + 256.0);
    }
    TR_TraceRayFilter(eye, end, MASK_SHOT, RayType_EndPoint, HitGroupOnlyPuppet, g_hitSlowRunner);
    return TR_DidHit() && TR_GetEntityIndex() == g_hitSlowRunner ? TR_GetHitGroup() : -1;
}

// The case whose hit group the next bullet of the attempt is planned for.
int HitSlowGroupCase()
{
    return g_hitSlowBullet == 0 ? g_tryHeight[g_measureTry] : HIT_SLOW_ARM;
}

bool HitSlowMatches(int which, int group)
{
    return group == HIT_SLOW_GROUPS[which][0] || group == HIT_SLOW_GROUPS[which][1];
}

// Whether the running attempt still has a bullet to fire, so the shooter looks for its hit group.
bool HitSlowWants()
{
    return g_measureStep == 2 || (g_measureStep == 4 && g_hitSlowBullet == 1 && g_tryHeight[g_measureTry] == HIT_SLOW_LEG_ARM);
}

// Turns the shooter to the ray of the grid that lies deepest in the planned hit group: the one with the most
// rays of the group around it, the first of them on a tie. Without one, it looks at the runner's chest.
void HitSlowAim(int client, float angles[3])
{
    float feet[3], eye[3], point[3], line[3];
    GetClientAbsOrigin(g_hitSlowRunner, feet);
    point = feet;
    point[2] += PROTECTION_CHEST;
    CombatAimAt(client, point, angles);
    if (!HitSlowWants())
    {
        return;
    }
    GetClientEyePosition(client, eye);
    int which = HitSlowGroupCase();
    bool inside[HIT_SLOW_GRID_UP][HIT_SLOW_GRID_ACROSS];
    for (int up = 0; up < HIT_SLOW_GRID_UP; up++)
    {
        for (int across = 0; across < HIT_SLOW_GRID_ACROSS; across++)
        {
            HitSlowGridPoint(feet, up, across, point);
            SubtractVectors(point, eye, line);
            NormalizeVector(line, line);
            inside[up][across] = HitSlowMatches(which, HitSlowRay(eye, line));
        }
    }
    int best = -1;
    for (int up = 0; up < HIT_SLOW_GRID_UP; up++)
    {
        for (int across = 0; across < HIT_SLOW_GRID_ACROSS; across++)
        {
            if (!inside[up][across])
            {
                continue;
            }
            int around = 0;
            for (int u = up - 1; u <= up + 1; u++)
            {
                for (int a = across - 1; a <= across + 1; a++)
                {
                    if (u >= 0 && u < HIT_SLOW_GRID_UP && a >= 0 && a < HIT_SLOW_GRID_ACROSS && inside[u][a])
                    {
                        around++;
                    }
                }
            }
            if (around > best)
            {
                best = around;
                HitSlowGridPoint(feet, up, across, point);
                CombatAimAt(client, point, angles);
            }
        }
    }
}

// The point of the grid across the runner (the lane runs north, so across is x) and up from its feet.
void HitSlowGridPoint(const float feet[3], int up, int across, float point[3])
{
    point = feet;
    point[0] += (float(across) - float(HIT_SLOW_GRID_ACROSS - 1) / 2.0) * HIT_SLOW_GRID_STEP;
    point[2] += (float(up) + 0.5) * HIT_SLOW_GRID_STEP;
}

// Starts an attempt: the runner stands at the south end of the lane, dressed and with full stamina.
bool HitSlowBegin(int client, float now)
{
    int t = g_measureTry;
    g_hitSlowRunner = LauncherEnemy(client);
    if (g_hitSlowRunner == 0)
    {
        MeasureFail(client, "no_enemy");
        return false;
    }
    char armour[64] = "none";
    if (g_tryHeight[t] == HIT_SLOW_ARMOUR)
    {
        g_measureHitSlowArmour.GetString(armour, sizeof(armour));
    }
    char reason[16];
    if (!DamageDress(g_hitSlowRunner, armour, reason, sizeof(reason)))
    {
        MeasureFail(client, reason);
        return false;
    }
    if (HasEntProp(g_hitSlowRunner, Prop_Send, "m_flStamina"))
    {
        SetEntPropFloat(g_hitSlowRunner, Prop_Send, "m_flStamina", 100.0);
    }
    float start[3], north[3] = {0.0, 90.0, 0.0}, still[3] = {0.0, 0.0, 0.0};
    start = g_tryStation[t];
    start[1] -= HIT_SLOW_LANE;
    TeleportEntity(g_hitSlowRunner, start, north, still);
    CombatHealth(g_hitSlowRunner, HIT_SLOW_HEALTH);
    g_hitSlowBegan = now;
    g_hitSlowBullet = 0;
    g_hitSlowTop = 0.0;
    g_hitSlowLost = 0;
    for (int i = 0; i < 2; i++)
    {
        g_hitSlowHitAt[i] = -1.0;
        g_hitSlowTraced[i] = 0;
    }
    return true;
}

// Ends an attempt that gave no measurement: the try starts again, or fails with `reason` after the last one.
void HitSlowAgain(int client, const char[] reason)
{
    g_hitSlowAttempt++;
    if (g_hitSlowAttempt >= HIT_SLOW_ATTEMPTS)
    {
        MeasureFail(client, reason);
        return;
    }
    g_measureStep = 1;
    g_hitSlowBegan = -1.0;
}

// One command of the shooter of a hit_slow try. Step 1 lets the runner reach its top speed, step 2 fires the
// first bullet, step 3 waits for its hit, step 4 watches the runner (and fires the second bullet).
void HitSlowAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    buttons |= INS_AIM;
    if (g_measureStep == 0)
    {
        g_hitSlowAttempt = 0;
        g_hitSlowBegan = -1.0;
        g_measureStep = 1;
    }
    if (g_measureStep == 1 && g_hitSlowBegan < 0.0)
    {
        HitSlowBegin(client, now);
        return;
    }
    if (!IsClientInGame(g_hitSlowRunner) || !IsPlayerAlive(g_hitSlowRunner))
    {
        MeasureFail(client, "target_gone");
        return;
    }
    int weapon = EntRefToEntIndex(g_measureWeapon);
    if (weapon == INVALID_ENT_REFERENCE)
    {
        MeasureFail(client, "weapon_gone");
        return;
    }
    if (g_measureStep == 1)
    {
        if (now - g_hitSlowBegan < HIT_SLOW_WARMUP)
        {
            return;
        }
        if (g_tryVariant[t] == HIT_SLOW_CROUCH && GetEntProp(g_hitSlowRunner, Prop_Send, "m_iCurrentStance") != 1)
        {
            HitSlowAgain(client, "not_crouched");
            return;
        }
        g_hitSlowAimAt = now;
        g_measureStep = 2;
        return;
    }
    if (g_measureStep == 2)
    {
        if (HitSlowPress(client, weapon, buttons))
        {
            g_hitSlowPressAt = now;
            g_measureStep = 3;
        }
        else if (now - g_hitSlowAimAt >= HIT_SLOW_AIM_SECONDS)
        {
            HitSlowAgain(client, "no_line");
        }
        return;
    }
    if (g_measureStep == 3)
    {
        if (now - g_hitSlowPressAt >= HIT_SLOW_HIT_SECONDS)
        {
            HitSlowAgain(client, "missed");
        }
        return;
    }
    float since = now - g_hitSlowHitAt[0];
    bool second = g_tryHeight[t] == HIT_SLOW_LEG_ARM;
    if (second && g_hitSlowBullet == 1 && since >= HIT_SLOW_SECOND && since < HIT_SLOW_WATCH)
    {
        // A hit comes in the command of its press; a miss gets a new press once that is sure.
        if (now - g_hitSlowPressAt >= HIT_SLOW_HIT_SECONDS && HitSlowPress(client, weapon, buttons))
        {
            g_hitSlowPressAt = now;
        }
    }
    if (since < HIT_SLOW_WATCH)
    {
        return;
    }
    char armour[64] = "none";
    if (g_tryHeight[t] == HIT_SLOW_ARMOUR)
    {
        g_measureHitSlowArmour.GetString(armour, sizeof(armour));
    }
    LogToGame("mapgen_puppet measure hit_slow map=%s uid=%d weapon=%s gait=%s case=%s armour=%s try=%d attempt=%d traced=%d second=%d second_at=%.4f top=%.1f lost=%d",
        map, uid, g_tryWeapon[t], HIT_SLOW_GAITS[g_tryVariant[t]], HIT_SLOW_CASES[g_tryHeight[t]], armour, t, g_hitSlowAttempt,
        g_hitSlowTraced[0], g_hitSlowTraced[1], g_hitSlowHitAt[1] < 0.0 ? -1.0 : g_hitSlowHitAt[1] - g_hitSlowHitAt[0],
        g_hitSlowTop, g_hitSlowLost);
    if (HitSlowMatches(g_tryHeight[t], g_hitSlowTraced[0]) && (!second || HitSlowMatches(HIT_SLOW_ARM, g_hitSlowTraced[1])))
    {
        CombatEnd(client);
        return;
    }
    HitSlowAgain(client, "wrong_group");
}

// Presses fire when the weapon is ready and the bullet of this command would meet the planned hit group.
bool HitSlowPress(int client, int weapon, int &buttons)
{
    bool triggerDown = g_measureTriggerDown;
    g_measureTriggerDown = false;
    if (triggerDown || !CombatCanFire(weapon))
    {
        return false;
    }
    float eye[3], direction[3];
    GetClientEyePosition(client, eye);
    GetAngleVectors(g_cmdAim[client], direction, NULL_VECTOR, NULL_VECTOR);
    if (!HitSlowMatches(HitSlowGroupCase(), HitSlowRay(eye, direction)))
    {
        return false;
    }
    buttons |= INS_ATTACK1;
    g_measureTriggerDown = true;
    return true;
}

// After a command of the runner: its top speed before the hit, then one line for each command after it.
void CombatRunCmdPost(int client)
{
    if (!CombatActing(MEASURE_HIT_SLOW) || client != g_hitSlowRunner || g_measureStep < 2)
    {
        return;
    }
    float speed = MeasureHorizontalSpeed(client);
    if (g_hitSlowHitAt[0] < 0.0)
    {
        if (speed > g_hitSlowTop)
        {
            g_hitSlowTop = speed;
        }
        return;
    }
    float since = GetGameTime() - g_hitSlowHitAt[0];
    if (since > HIT_SLOW_WATCH)
    {
        return;
    }
    float modifier = HasEntProp(client, Prop_Send, "m_flVelocityModifier") ? GetEntPropFloat(client, Prop_Send, "m_flVelocityModifier") : -1.0;
    char map[64];
    GetCurrentMap(map, sizeof(map));
    LogToGame("mapgen_puppet measure hit_slow_tick map=%s uid=%d try=%d attempt=%d seconds=%.4f speed=%.1f modifier=%.4f",
        map, GetClientUserId(g_measureClient), g_measureTry, g_hitSlowAttempt, since, speed, modifier);
}

// Sets the victim up right after its spawn: its point, its health and the weapon it fires or throws.
void ProtectionSpawned(int client, float now)
{
    int act = PROTECTION_ACTS[g_tryHeight[g_measureTry]];
    int victim = g_protectionVictim;
    g_protectionSpawnAt = now;
    g_protectionPullAt = -1.0;
    g_protectionActedAt = -1.0;
    g_protectionPressAt = -1.0;
    g_protectionTrigger = false;
    g_protectionPellets = 0;
    g_protectionLost = 0;
    g_protectionWeapon = INVALID_ENT_REFERENCE;
    SDKUnhook(victim, SDKHook_TraceAttackPost, ProtectionTrace);
    SDKHook(victim, SDKHook_TraceAttackPost, ProtectionTrace);
    ProtectionPlace();
    g_measureStep = 2;
    if (act == PROTECTION_NONE)
    {
        return;
    }
    MeasureStripWeapons(victim);
    int weapon = GivePlayerItem(victim, act == PROTECTION_FIRE ? PROTECTION_GUN : PROTECTION_GRENADE);
    if (weapon == -1)
    {
        MeasureFail(client, "give");
        return;
    }
    if (GetEntPropEnt(weapon, Prop_Send, "m_hOwnerEntity") != victim)
    {
        EquipPlayerWeapon(victim, weapon);
    }
    if (act == PROTECTION_THROW && !GrenadeFillReserve(victim, weapon))
    {
        MeasureFail(client, "no_ammo_type");
        return;
    }
    g_protectionWeapon = EntIndexToEntRef(weapon);
    MeasureSwitch(victim, weapon);
    g_protectionNextSwitch = now + MEASURE_SWITCH_SECONDS;
}

// Holds the victim at its point, still, with its health raised.
void ProtectionPlace()
{
    float still[3] = {0.0, 0.0, 0.0};
    TeleportEntity(g_protectionVictim, g_protectionPoint[g_tryHeight[g_measureTry] == PROTECTION_CASE_OUTSIDE ? 1 : 0], NULL_VECTOR, still);
    CombatHealth(g_protectionVictim, PROTECTION_HEALTH);
}

// One command of the Insurgent shooter of a spawn_protection try. Step 0 spawns the victim, or kills it for the
// wave, step 1 asks for the wave, step 2 waits for the planned time and fires, step 3 waits for the hit.
void ProtectionAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int which = g_tryHeight[g_measureTry];
    buttons |= INS_AIM;
    if (g_respawnPlayers == null || g_hasProtection == null || g_inSpawnZone == null)
    {
        MeasureFail(client, "no_gamedata");
        return;
    }
    if (g_measureStep == 0)
    {
        g_protectionVictim = LauncherEnemy(client);
        if (g_protectionVictim == 0)
        {
            MeasureFail(client, "no_enemy");
            return;
        }
        if (which == PROTECTION_CASE_WAVE)
        {
            ForcePlayerSuicide(g_protectionVictim);
            g_protectionDeadAt = now;
            g_protectionAskAt = now;
            g_measureStep = 1;
            return;
        }
        if (!ForceRespawnPuppet(g_protectionVictim))
        {
            MeasureFail(client, "no_gamedata");
            return;
        }
        ProtectionSpawned(client, now);
        return;
    }
    if (!IsClientInGame(g_protectionVictim))
    {
        MeasureFail(client, "target_gone");
        return;
    }
    if (g_measureStep == 1)
    {
        if (now - g_protectionAskAt >= PROTECTION_WAVE_GAP)
        {
            g_protectionAskAt = now;
            SDKCall(g_respawnPlayers, false, true, SECURITY_TEAM, false);
            if (IsPlayerAlive(g_protectionVictim))
            {
                ProtectionSpawned(client, now);
                return;
            }
        }
        if (now - g_protectionDeadAt >= PROTECTION_WAVE_SECONDS)
        {
            MeasureFail(client, "no_wave");
        }
        return;
    }
    if (!IsPlayerAlive(g_protectionVictim))
    {
        MeasureFail(client, "target_gone");
        return;
    }
    ProtectionPlace();
    float since = now - g_protectionSpawnAt;
    if (g_measureStep == 2)
    {
        if (since < PROTECTION_SHOT[which])
        {
            return;
        }
        if (PROTECTION_ACTS[which] != PROTECTION_NONE && g_protectionActedAt < 0.0)
        {
            MeasureFail(client, "not_acted");
            return;
        }
        int weapon = EntRefToEntIndex(g_measureWeapon);
        if (weapon == INVALID_ENT_REFERENCE)
        {
            MeasureFail(client, "weapon_gone");
            return;
        }
        if (!CombatCanFire(weapon))
        {
            if (since >= PROTECTION_SHOT[which] + PROTECTION_LATE)
            {
                MeasureFail(client, "not_fired");
            }
            return;
        }
        g_protectionHeld = SDKCall(g_hasProtection, g_protectionVictim);
        g_protectionInZone = SDKCall(g_inSpawnZone, g_protectionVictim);
        buttons |= INS_ATTACK1;
        g_protectionPressAt = now;
        g_measureStep = 3;
        return;
    }
    if (now - g_protectionPressAt < PROTECTION_HIT_SECONDS)
    {
        return;
    }
    LogToGame("mapgen_puppet measure spawn_protection map=%s uid=%d weapon=%s case=%s planned=%.1f shot=%.3f acted=%.3f in_zone=%d protected=%d pellets=%d lost=%d",
        map, uid, g_tryWeapon[g_measureTry], PROTECTION_CASES[which], PROTECTION_SHOT[which], g_protectionPressAt - g_protectionSpawnAt,
        g_protectionActedAt < 0.0 ? -1.0 : g_protectionActedAt - g_protectionSpawnAt, g_protectionInZone, g_protectionHeld,
        g_protectionPellets, g_protectionLost);
    CombatEnd(client);
}

// The victim's own input: from the planned time on, it taps fire until its gun fired, or pulls the pin of its
// grenade and lets go.
void ProtectionVictimAct(int client, int &buttons, float now)
{
    int which = g_tryHeight[g_measureTry];
    int weapon = EntRefToEntIndex(g_protectionWeapon);
    if (g_measureStep != 2 || PROTECTION_ACTS[which] == PROTECTION_NONE || g_protectionActedAt >= 0.0 || weapon == INVALID_ENT_REFERENCE)
    {
        return;
    }
    if (GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") != weapon)
    {
        if (now >= g_protectionNextSwitch)
        {
            MeasureSwitch(client, weapon);
            g_protectionNextSwitch = now + MEASURE_SWITCH_SECONDS;
        }
        return;
    }
    if (now - g_protectionSpawnAt < PROTECTION_ACT_AT[which])
    {
        return;
    }
    if (PROTECTION_ACTS[which] == PROTECTION_THROW)
    {
        if (g_protectionPullAt < 0.0)
        {
            g_protectionPullAt = now;
        }
        if (now - g_protectionPullAt < PROTECTION_PULL)
        {
            buttons |= INS_ATTACK1;
        }
        return;
    }
    g_protectionTrigger = !g_protectionTrigger && WeaponReady(weapon);
    if (g_protectionTrigger)
    {
        buttons |= INS_ATTACK1;
    }
}

// A weapon_fire event (`act` PROTECTION_FIRE) or a grenade_thrown event of `client`: when the victim acted.
void CombatActed(int client, int act)
{
    if (CombatActing(MEASURE_SPAWN_PROTECTION) && client != 0 && client == g_protectionVictim && g_measureStep == 2
        && PROTECTION_ACTS[g_tryHeight[g_measureTry]] == act && g_protectionActedAt < 0.0)
    {
        g_protectionActedAt = GetGameTime();
    }
}

// A pellet of the shooter's bullet met the victim, whether or not it did damage. The hook changes nothing.
public void ProtectionTrace(int victim, int attacker, int inflictor, float damage, int damagetype, int ammotype,
    int hitbox, int hitgroup)
{
    if (CombatActing(MEASURE_SPAWN_PROTECTION) && victim == g_protectionVictim && attacker == g_measureClient)
    {
        g_protectionPellets++;
    }
}

// A real client on Security that is alive, or 0.
int BotDamageRealClient()
{
    for (int client = 1; client <= MaxClients; client++)
    {
        if (IsClientInGame(client) && !IsFakeClient(client) && !IsPuppet(client) && GetClientTeam(client) == SECURITY_TEAM
            && IsPlayerAlive(client))
        {
            return client;
        }
    }
    return 0;
}

// One command of the measuring puppet of a bot_damage try: set the value, stand the victim and the bot at
// their stations, then count the bot's hits until BOT_DAMAGE_HITS or the end of the watch.
void BotDamageAct(int client, float now, const char[] map, int uid)
{
    float value = g_botDamageValue[g_tryHeight[g_measureTry]];
    ConVar factor = FindConVar("bot_damage");
    if (factor == null || g_isBot == null || g_removeAllGear == null)
    {
        MeasureFail(client, factor == null ? "no_convar" : "no_gamedata");
        return;
    }
    if (g_measureStep == 0)
    {
        int bot = LightFindBot();
        if (bot == 0)
        {
            if (now - g_tryBegan >= BOT_DAMAGE_WAIT)
            {
                MeasureFail(client, "no_bot");
            }
            return;
        }
        if (!g_botDamageSet)
        {
            g_botDamageWas = factor.FloatValue;
            g_botDamageSet = true;
        }
        factor.FloatValue = value;
        int real = BotDamageRealClient();
        g_botDamageVictim = real == 0 ? client : real;
        g_botDamagePellets = 0;
        g_botDamageHits = 0;
        float still[3] = {0.0, 0.0, 0.0}, away[3], north[3], south[3];
        if (real != 0 && MeasureStation("measure_reload", away))
        {
            // The bot must see the real client only.
            TeleportEntity(client, away, NULL_VECTOR, still);
        }
        SubtractVectors(g_botDamageStation, g_botDamageBotStation, north);
        GetVectorAngles(north, north);
        SubtractVectors(g_botDamageBotStation, g_botDamageStation, south);
        GetVectorAngles(south, south);
        TeleportEntity(g_botDamageVictim, g_botDamageStation, south, still);
        if (real != 0)
        {
            SetEntityMoveType(real, MOVETYPE_NONE);
        }
        SDKCall(g_removeAllGear, g_botDamageVictim);
        CombatHealth(g_botDamageVictim, BOT_DAMAGE_HEALTH);
        SDKUnhook(g_botDamageVictim, SDKHook_TraceAttackPost, BotDamageTrace);
        SDKHook(g_botDamageVictim, SDKHook_TraceAttackPost, BotDamageTrace);
        TeleportEntity(bot, g_botDamageBotStation, north, still);
        LogToGame("mapgen_puppet measure bot_damage_victim map=%s uid=%d victim=%d client=%d is_bot=%d flags=%d", map, uid,
            GetClientUserId(g_botDamageVictim), real != 0, SDKCall(g_isBot, g_botDamageVictim), GetEntityFlags(g_botDamageVictim));
        g_botDamageSince = now;
        g_measureStep = 1;
        return;
    }
    if (!IsClientInGame(g_botDamageVictim) || !IsPlayerAlive(g_botDamageVictim))
    {
        MeasureFail(client, "target_gone");
        return;
    }
    if (g_botDamageHits < BOT_DAMAGE_HITS && now - g_botDamageSince < BOT_DAMAGE_WATCH)
    {
        return;
    }
    LogToGame("mapgen_puppet measure bot_damage_try map=%s uid=%d value=%.2f set=%.2f seconds=%.2f pellets=%d hits=%d", map, uid,
        value, factor.FloatValue, now - g_botDamageSince, g_botDamagePellets, g_botDamageHits);
    CombatEnd(client);
}

// Whether `client` is a stock Insurgent bot, not a puppet.
bool BotDamageShooter(int client)
{
    return client > 0 && client <= MaxClients && IsClientInGame(client) && IsFakeClient(client) && !IsPuppet(client)
        && GetClientTeam(client) == INSURGENT_TEAM;
}

public void BotDamageTrace(int victim, int attacker, int inflictor, float damage, int damagetype, int ammotype,
    int hitbox, int hitgroup)
{
    if (CombatActing(MEASURE_BOT_DAMAGE) && victim == g_botDamageVictim && BotDamageShooter(attacker))
    {
        g_botDamagePellets++;
    }
}

// A player_hurt event: the hit of a combat try's bullet. `damage` is the event's dmg_health.
void CombatHurt(int victim, int attacker, int hitgroup, int damage)
{
    if (victim == 0 || attacker == 0)
    {
        return;
    }
    if (CombatActing(MEASURE_HIT_SLOW) && victim == g_hitSlowRunner && attacker == g_measureClient)
    {
        if (g_hitSlowBullet < 2)
        {
            g_hitSlowTraced[g_hitSlowBullet] = hitgroup;
            g_hitSlowHitAt[g_hitSlowBullet] = GetGameTime();
            g_hitSlowBullet++;
        }
        g_hitSlowLost += damage;
        if (g_measureStep == 3)
        {
            g_measureStep = 4;
        }
        CombatHealth(victim, HIT_SLOW_HEALTH);
    }
    else if (CombatActing(MEASURE_SPAWN_PROTECTION) && victim == g_protectionVictim && attacker == g_measureClient)
    {
        g_protectionLost += damage;
    }
    else if (CombatActing(MEASURE_BOT_DAMAGE) && victim == g_botDamageVictim && BotDamageShooter(attacker))
    {
        char map[64], weapon[64];
        GetCurrentMap(map, sizeof(map));
        GetClientWeapon(attacker, weapon, sizeof(weapon));
        g_botDamageHits++;
        LogToGame("mapgen_puppet measure bot_damage map=%s uid=%d value=%.2f weapon=%s hitgroup=%d lost=%d", map,
            GetClientUserId(g_measureClient), g_botDamageValue[g_tryHeight[g_measureTry]], weapon[0] == '\0' ? "none" : weapon,
            hitgroup, damage);
        CombatHealth(victim, BOT_DAMAGE_HEALTH);
    }
}

// One command of the measuring puppet of a combat try.
void CombatAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int kind = g_tryKind[g_measureTry];
    if (kind == MEASURE_HIT_SLOW)
    {
        HitSlowAct(client, buttons, now, map, uid);
    }
    else if (kind == MEASURE_SPAWN_PROTECTION)
    {
        ProtectionAct(client, buttons, now, map, uid);
    }
    else
    {
        BotDamageAct(client, now, map, uid);
    }
}
