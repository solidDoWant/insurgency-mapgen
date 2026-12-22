// The damage tries of the measurement mode (mapgen_measure.inc): the health that one bullet takes from a
// player, by weapon, ammo, armour, hit group and distance. The line format is the contract with
// mapgen.build.measure_damage (docs/dev/puppet-protocol.md, "Measurement lines").
//
// mapgen_puppet_measure_damage names the weapons, each with the theater name of its ammo
// (weapon=ammo, the operator's engine check takes one weapon for each ammo type the kits use), and
// mapgen_puppet_measure_armour names the armour items the kits buy (theater player_gear names). One try
// is one weapon, one armour (none first, then each item) and one distance of
// mapgen_puppet_measure_damage_distances: the puppet stands that far south of measure_damage_target of
// fixture_measure, on the clear lane, and shoots the target, a second living puppet on its team, which
// stands still at measure_damage_target and faces the shooter.
//
// - Every bullet that leaves the gun gives one damage_shot line, a hit or a miss. A shotgun fires several
//   pellets a shot, so the line also gives the pellets whose trace met the target: spread lowers the count
//   little by little with distance, and a range limit cuts it to nothing.
// - mapgen_puppet_measure_damage_shots above 0 makes each try fire that many shots at the chest, hit or
//   miss, so two distances and two weapons compare over the same count.
//
// - mapgen_puppet_measure_damage_walls 1 replaces the distances and the armour: each weapon has one try at
//   each station measure_damage_wall_<thickness> of MEASURE_DAMAGE_WALLS, with the target, in no armour,
//   MEASURE_DAMAGE_WALL_DISTANCE units north of it. A wood wall of that many units stands between them (none
//   for 0, the lane the walls compare with). Each bullet gives one damage_wall line and neither a damage nor
//   a damage_shot line. The line gives the thickness of the wall and the gap from the eye to its face, both
//   traced in the map along the bullet's line (0 with no wall), the hit group the bullet hit (none for a
//   bullet the wall stopped), and the health lost without the cap below.
//   With a fixed shot count, each weapon then has one more try at the station with no wall: the target lies
//   prone with its left side to the shooter, and every shot goes at its lower left leg
//   (MEASURE_DAMAGE_SIDE_AIM), which the body covers only when it is seen from the side: from the front, the
//   same point is beside it. Each bullet gives one damage_side line and no other line. The line gives the angle
//   between the target's body and the line to the shooter (90 for a side view).
//
// - Target: the target's health and its maximum health (m_iMaxHealth) are raised to MEASURE_DAMAGE_HEALTH
//   before each bullet, so no bullet kills it. The health lost is the player_hurt event's dmg_health, the
//   damage the game took off for that hit: a measured run read the health back after the hit and always
//   got the cap, because the raised health did not hold. The line caps the loss at
//   MEASURE_DAMAGE_SPAWN_HEALTH, the health that a spawn gives, as the game would at full health. The
//   target is a teammate, so the try sets mp_friendlyfire to 1 and mp_friendlyfire_damage (the factor the
//   game puts on a teammate's damage: a measured run's arm and chest hits were a quarter of the theater's)
//   to 1 for the step. It also sets bullet_ff_through_walls to 1. While that cvar is 0, the game's default,
//   a bullet that has already hit something (a wall or another player) stops at a teammate and does nothing
//   to it, so every wall try would read 0 (TraceBullet, 0x2129b8 and 0x2142d0 of the server_srv.so named
//   below). All three go back after the step; the damage_setup line logs the values the step runs with.
// - Armour: the plugin removes all of the target's gear (CINSPlayer::RemoveAllGear). For an armour try it
//   then equips the item with the game's give_gear command, which takes a theater gear name. The game
//   runs a command that a client sends only when the command has FCVAR_GAMEDLL_FOR_REMOTE_CLIENTS
//   (the inventory_* commands the puppet buys with have it, give_gear does not), and give_gear only with
//   sv_cheats on, so the try adds the flag and turns sv_cheats on for the command and puts both back at
//   once. The target wears armour when CINSPlayer::GetGearInSlot gives a gear id (not DAMAGE_NO_GEAR, the
//   value that CINSPlayer::RemoveGear writes into an empty slot) for one of the DAMAGE_GEAR_SLOTS slots;
//   a try whose equip or removal does not hold fails with no_armour. The worn gear is not a network prop:
//   the only sent m_EquippedGear is m_PlayerInventory's, the kit the player bought, which give_gear and
//   RemoveAllGear leave alone (server_srv.so, sha256
//   5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483: GetGearInSlot reads the player's own
//   slots at 0x2868fa, and the sent array is at offset 0x10 of the inventory table). Reading or emptying
//   the sent array made every armour try, or every no-armour try, fail.
// - Hit group: the puppet aims at a fixed point for each hit group (MEASURE_DAMAGE_AIM), given in the
//   target's frame: across (to the target's right) and up from its origin. The target stands, faces the
//   shooter and does not move. The puppet holds the aim input (sights) and fires one bullet each
//   MEASURE_DAMAGE_GAP seconds, so the recoil of the last one is gone. The hit group that the bullet
//   traced is the player_hurt event's hitgroup. Each hit of a group of MEASURE_DAMAGE_GROUP_NAMES gives one
//   line; a bullet that hit another group is logged and not counted by the reader. A group ends at a hit
//   of the planned group or after MEASURE_DAMAGE_SHOTS bullets; a bullet that missed the target, or hit
//   a group with no name there (generic, gear), gives no line.
//
// tug2 has no plugin that measures bullet damage: the hit groups follow its insurgencydy.inc.

#define MEASURE_DAMAGE_HEALTH 10000
#define MEASURE_DAMAGE_SPAWN_HEALTH 100
#define MEASURE_DAMAGE_SHOTS 8
// Seconds between bullets, and from the start of a group to its first bullet (the sights come up).
#define MEASURE_DAMAGE_GAP 0.5
#define MEASURE_DAMAGE_SIGHTS 1.0
// The longest a hit may come after its shot.
#define MEASURE_DAMAGE_HIT_SECONDS 0.25
#define MEASURE_DAMAGE_MAX_ARMOUR 8
#define MEASURE_DAMAGE_GROUPS 7
// The distances of a run, and the longest the lane of fixture_measure holds.
#define MEASURE_DAMAGE_DISTANCES 4
#define MEASURE_DAMAGE_MAX_DISTANCE 3000
#define MEASURE_DAMAGE_MAX_SHOTS 50
// The wall tries: the target's distance from the shooter, and the g_tryVariant of a wall try, the entry of
// g_damageDistance after the distances of the run. Such a try keeps its wall's thickness in g_tryHeight.
#define MEASURE_DAMAGE_WALL_DISTANCE 200
#define MEASURE_DAMAGE_WALL MEASURE_DAMAGE_DISTANCES
// The g_tryVariant of a side try, the entry of g_damageDistance after the wall tries' one, and its planned group,
// an index of MEASURE_DAMAGE_GROUP_NAMES.
#define MEASURE_DAMAGE_SIDE (MEASURE_DAMAGE_DISTANCES + 1)
#define MEASURE_DAMAGE_SIDE_GROUP 5
// The longest the target may take to reach the stance of a try, and the wait after it until the sights come up,
// so that the model's pose has followed.
#define MEASURE_DAMAGE_STANCE_SECONDS 8.0
#define MEASURE_DAMAGE_POSE 2.0
// The index of the chest in MEASURE_DAMAGE_GROUP_NAMES, the group of a try with a fixed shot count.
#define MEASURE_DAMAGE_CHEST 1
// The gear id of an empty gear slot.
#define DAMAGE_NO_GEAR -1
// The gear slots of a player: CINSPlayer::RemoveAllGear empties slots 0 to 6.
#define DAMAGE_GEAR_SLOTS 7
// FCVAR_GAMEDLL_FOR_REMOTE_CLIENTS of the game's engine (1 << 10, the bit the inventory_* commands carry):
// the server runs the command when a client sends it.
#define DAMAGE_CLIENT_CAN_RUN (1 << 10)

// The distances of the running step, from mapgen_puppet_measure_damage_distances, then the wall and side tries' ones.
int g_damageDistance[MEASURE_DAMAGE_DISTANCES + 2];
// The thickness of the wall at each wall station of fixture_measure, in units.
int MEASURE_DAMAGE_WALLS[] = {0, 4, 12};
// The planned groups, in try order, with the game's hit group number of each (insurgencydy.inc in tug2:
// 1 head, 2 chest, 3 stomach, 4 left arm, 5 right arm, 6 left leg, 7 right leg) and its aim point:
// across to the target's right, and up from its feet. A standing player's eyes are about 64 units up.
char MEASURE_DAMAGE_GROUP_NAMES[MEASURE_DAMAGE_GROUPS][] = {"head", "chest", "stomach", "leftarm", "rightarm", "leftleg", "rightleg"};
int MEASURE_DAMAGE_GROUP_IDS[MEASURE_DAMAGE_GROUPS] = {1, 2, 3, 4, 5, 6, 7};
float MEASURE_DAMAGE_AIM[MEASURE_DAMAGE_GROUPS][2] = {
    {0.0, 62.0}, {0.0, 50.0}, {0.0, 38.0}, {-13.0, 50.0}, {13.0, 50.0}, {-6.0, 18.0}, {6.0, 18.0}
};
// The aim point of a side try in the prone target's frame: to its front, to its left and up from its origin. The
// legs of a prone player lie behind its origin.
float MEASURE_DAMAGE_SIDE_AIM[3] = {-40.0, 18.0, 3.0};

ConVar g_measureDamage;
ConVar g_measureArmour;
ConVar g_measureDamageDistances;
ConVar g_measureDamageShots;
ConVar g_measureDamageWalls;
Handle g_removeAllGear = null;
Handle g_gearInSlot = null;

// The ammo and armour of each damage try; the armour is "none" without one.
char g_tryAmmo[MEASURE_MAX_TRIES][64];
char g_tryArmour[MEASURE_MAX_TRIES][64];
float g_damageTarget[3];
// The running damage try: its target, the planned group, the bullets fired at it, the time of the last
// bullet, whether a hit of that bullet came, and the game's mp_friendlyfire, mp_friendlyfire_damage and
// bullet_ff_through_walls before the step.
int g_damageVictim = 0;
int g_damageGroup = 0;
int g_damageShots = 0;
float g_damageShotAt = -1.0;
float g_damageGroupAt = -1.0;
// The start of the running try.
float g_damageTryAt = 0.0;
bool g_damageHit = false;
// The bullet in flight: whether one waits for its line, its clip before the shot, whether the game sent
// the shot's weapon_fire event, the pellets that traced the target and the health they took.
bool g_damagePending = false;
int g_damageClip = -1;
bool g_damageFired = false;
int g_damagePellets = 0;
int g_damageLost = 0;
// The hit group it hit (an index of MEASURE_DAMAGE_GROUP_NAMES, -1 for none), and, in a wall try, the gap
// from the eye to the wall and the wall's thickness on its line.
int g_damageTraced = -1;
float g_damageGap = 0.0;
float g_damageThickness = 0.0;
int g_damageFriendlyFire = -1;
float g_damageFriendlyScale = 1.0;
int g_damageFriendlyWalls = 0;

void DamageCreateConVars()
{
    g_measureDamage = CreateConVar("mapgen_puppet_measure_damage", "", "Comma-separated weapon=ammo pairs (weapon classname, theater ammo name) whose bullet damage the measurement takes");
    g_measureArmour = CreateConVar("mapgen_puppet_measure_armour", "", "Comma-separated theater gear names of the armour items the damage target wears in turn, after a try with none");
    g_measureDamageDistances = CreateConVar("mapgen_puppet_measure_damage_distances", "300,3000", "Comma-separated distances of the damage tries in units, at most 4, each 1 to 3000");
    g_measureDamageShots = CreateConVar("mapgen_puppet_measure_damage_shots", "0", "Shots at the chest of each damage try, hit or miss; 0 tries each hit group until it is hit", _, true, 0.0, true, float(MEASURE_DAMAGE_MAX_SHOTS));
    g_measureDamageWalls = CreateConVar("mapgen_puppet_measure_damage_walls", "0", "1: each damage weapon fires at the wall stations measure_damage_wall_<thickness>, at a target with no armour behind the wall, and with a fixed shot count at a prone target seen from its side, in place of the tries at the distances", _, true, 0.0, true, 1.0);
}

// Prepares the RemoveAllGear and GetGearInSlot calls from the gamedata the puppet plugin already reads.
void DamagePrepare(GameData conf)
{
    StartPrepSDKCall(SDKCall_Player);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSPlayer::RemoveAllGear"))
    {
        g_removeAllGear = EndPrepSDKCall();
    }
    StartPrepSDKCall(SDKCall_Player);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSPlayer::GetGearInSlot"))
    {
        PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
        PrepSDKCall_SetReturnInfo(SDKType_PlainOldData, SDKPass_Plain);
        g_gearInSlot = EndPrepSDKCall();
    }
}

// Whether `kind` is a damage try.
bool DamageKind(int kind)
{
    return kind == MEASURE_DAMAGE;
}

// Whether try `t`, a damage try, fires at a wall station.
bool DamageWallTry(int t)
{
    return g_tryVariant[t] == MEASURE_DAMAGE_WALL;
}

// Whether try `t`, a damage try, fires at a prone target seen from its side.
bool DamageSideTry(int t)
{
    return g_tryVariant[t] == MEASURE_DAMAGE_SIDE;
}

// Sets the ammo and the armour of the try that MeasureAdd just added; `before` is the number of tries before it.
void DamageNameTry(int before, const char[] ammo, const char[] armour)
{
    if (g_measureTries > before)
    {
        strcopy(g_tryAmmo[before], sizeof(g_tryAmmo[]), ammo);
        strcopy(g_tryArmour[before], sizeof(g_tryArmour[]), armour);
    }
}

// The wall tries of one weapon: one at each wall station of the map, with no armour. With a fixed shot count, a
// side try at the station with no wall comes last.
void DamageAddWallTries(const char[] weapon, const char[] ammo)
{
    char name[64];
    float origin[3];
    for (int i = 0; i < sizeof(MEASURE_DAMAGE_WALLS); i++)
    {
        FormatEx(name, sizeof(name), "measure_damage_wall_%d", MEASURE_DAMAGE_WALLS[i]);
        if (!MeasureStation(name, origin))
        {
            continue;
        }
        int before = g_measureTries;
        MeasureAdd(MEASURE_DAMAGE, origin, MEASURE_DAMAGE_WALLS[i], MEASURE_DAMAGE_WALL, weapon);
        DamageNameTry(before, ammo, "none");
    }
    if (DamageFixedShots() && MeasureStation("measure_damage_wall_0", origin))
    {
        int before = g_measureTries;
        MeasureAdd(MEASURE_DAMAGE, origin, 0, MEASURE_DAMAGE_SIDE, weapon);
        DamageNameTry(before, ammo, "none");
    }
}

// The damage tries: for each weapon of mapgen_puppet_measure_damage, each armour (none first) and each
// distance with a station, one try; or its wall tries. A map without measure_damage_target has none.
void DamageAddTries()
{
    if (!MeasureStation("measure_damage_target", g_damageTarget))
    {
        return;
    }
    char list[512];
    char pairs[MEASURE_MAX_WEAPONS][128];
    char parts[2][64];
    char armour[MEASURE_DAMAGE_MAX_ARMOUR + 1][64];
    // The try with no armour comes first: "none" leads the list.
    strcopy(list, sizeof(list), "none,");
    g_measureArmour.GetString(list[5], sizeof(list) - 5);
    int armours = ExplodeString(list, ",", armour, sizeof(armour), sizeof(armour[]));
    g_measureDamage.GetString(list, sizeof(list));
    int count = ExplodeString(list, ",", pairs, MEASURE_MAX_WEAPONS, sizeof(pairs[]));
    char entries[MEASURE_DAMAGE_DISTANCES + 1][16];
    g_measureDamageDistances.GetString(list, sizeof(list));
    int given = ExplodeString(list, ",", entries, sizeof(entries), sizeof(entries[]));
    int distances = 0;
    for (int e = 0; e < given && distances < MEASURE_DAMAGE_DISTANCES; e++)
    {
        TrimString(entries[e]);
        int distance = StringToInt(entries[e]);
        if (distance > 0 && distance <= MEASURE_DAMAGE_MAX_DISTANCE)
        {
            g_damageDistance[distances++] = distance;
        }
    }
    g_damageDistance[MEASURE_DAMAGE_WALL] = MEASURE_DAMAGE_WALL_DISTANCE;
    g_damageDistance[MEASURE_DAMAGE_SIDE] = MEASURE_DAMAGE_WALL_DISTANCE;
    float origin[3];
    for (int w = 0; w < count; w++)
    {
        TrimString(pairs[w]);
        if (ExplodeString(pairs[w], "=", parts, sizeof(parts), sizeof(parts[])) != 2)
        {
            continue;
        }
        TrimString(parts[0]);
        TrimString(parts[1]);
        if (parts[0][0] == '\0' || parts[1][0] == '\0')
        {
            continue;
        }
        if (g_measureDamageWalls.BoolValue)
        {
            DamageAddWallTries(parts[0], parts[1]);
            continue;
        }
        for (int a = 0; a < armours; a++)
        {
            TrimString(armour[a]);
            if (armour[a][0] == '\0')
            {
                continue;
            }
            for (int d = 0; d < distances; d++)
            {
                origin = g_damageTarget;
                origin[1] -= float(g_damageDistance[d]);
                int before = g_measureTries;
                MeasureAdd(MEASURE_DAMAGE, origin, 0, d, parts[0]);
                DamageNameTry(before, parts[1], armour[a]);
            }
        }
    }
}

// Whether `client` wears gear: a gear slot that holds a gear id.
bool DamageWearsGear(int client)
{
    for (int i = 0; i < DAMAGE_GEAR_SLOTS; i++)
    {
        if (SDKCall(g_gearInSlot, client, i) != DAMAGE_NO_GEAR)
        {
            return true;
        }
    }
    return false;
}

// Puts gear `name` on `client` with the game's give_gear command, which needs sv_cheats and the client flag
// for that one command.
void DamageGiveGear(int client, const char[] name)
{
    ConVar cheats = FindConVar("sv_cheats");
    int was = cheats == null ? 0 : cheats.IntValue;
    if (cheats != null)
    {
        cheats.IntValue = 1;
    }
    int flags = GetCommandFlags("give_gear");
    if (flags != INVALID_FCVAR_FLAGS)
    {
        SetCommandFlags("give_gear", flags | DAMAGE_CLIENT_CAN_RUN);
    }
    FakeClientCommand(client, "give_gear %s", name);
    if (flags != INVALID_FCVAR_FLAGS)
    {
        SetCommandFlags("give_gear", flags);
    }
    if (cheats != null)
    {
        cheats.IntValue = was;
    }
}

// Puts the target at its station, still, and dresses it in the try's armour; false (and the try fails)
// when there is no target or the armour does not hold.
bool DamageSetTarget(int client, int t)
{
    g_damageVictim = GrenadeTeammate(client);
    if (g_damageVictim == 0)
    {
        MeasureFail(client, "no_teammate");
        return false;
    }
    DamageFriendlyFireOn(client);
    DamagePlaceTarget();
    char reason[16];
    if (!DamageDress(g_damageVictim, g_tryArmour[t], reason, sizeof(reason)))
    {
        MeasureFail(client, reason);
        return false;
    }
    return true;
}

// Takes all gear off `victim` and equips the item `armour`, or nothing for "none". False, with the reason in
// `reason`, when the plugin lacks the calls or the armour does not hold.
bool DamageDress(int victim, const char[] armour, char[] reason, int size)
{
    if (g_removeAllGear == null || g_gearInSlot == null)
    {
        strcopy(reason, size, "no_gamedata");
        return false;
    }
    SDKCall(g_removeAllGear, victim);
    if (!StrEqual(armour, "none"))
    {
        DamageGiveGear(victim, armour);
    }
    if (DamageWearsGear(victim) == StrEqual(armour, "none"))
    {
        strcopy(reason, size, "no_armour");
        return false;
    }
    return true;
}

// The yaw from the target's point to the shooter's station.
float DamageShooterYaw()
{
    float toward[3];
    float view[3];
    SubtractVectors(g_tryStation[g_measureTry], g_damageTarget, toward);
    GetVectorAngles(toward, view);
    return view[1];
}

// The yaw the target holds in the running try: toward the shooter, or a quarter turn to the right of that in a
// side try, so that the shooter is at the target's left.
float DamageTargetYaw()
{
    return DamageShooterYaw() - (DamageSideTry(g_measureTry) ? 90.0 : 0.0);
}

// Puts the target at its point with its view of the running try and no speed.
void DamagePlaceTarget()
{
    float view[3] = {0.0, 0.0, 0.0};
    view[1] = DamageTargetYaw();
    float still[3] = {0.0, 0.0, 0.0};
    TeleportEntity(g_damageVictim, g_damageTarget, view, still);
}

// The stance the target holds in the running try.
int DamageTargetStance()
{
    return DamageSideTry(g_measureTry) ? STANCE_PRONE : 0;
}

// The stance buttons of the target of a damage try. A side try leaves it prone, so the next try stands it up.
void DamageTargetButtons(int client, int &buttons)
{
    if (g_measureState == MEASURE_ACT && DamageKind(g_tryKind[g_measureTry]) && client == g_damageVictim)
    {
        buttons |= MeasureWallStance(client, DamageTargetStance());
    }
}

// The view of the target in a damage try (DamageTargetYaw). True when `client` is that target.
bool DamageTargetView(int client, float angles[3])
{
    if (g_measureState != MEASURE_ACT || !DamageKind(g_tryKind[g_measureTry]) || client != g_damageVictim)
    {
        return false;
    }
    angles[0] = 0.0;
    angles[1] = DamageTargetYaw();
    return true;
}

// The aim point of the planned group on the target.
void DamageAimPoint(float aim[3])
{
    float origin[3];
    GetClientAbsOrigin(g_damageVictim, origin);
    if (DamageSideTry(g_measureTry))
    {
        float facing[3] = {0.0, 0.0, 0.0};
        float ahead[3];
        facing[1] = DamageTargetYaw();
        GetAngleVectors(facing, ahead, NULL_VECTOR, NULL_VECTOR);
        // The left of a level direction (x, y) is (-y, x).
        aim[0] = origin[0] + ahead[0] * MEASURE_DAMAGE_SIDE_AIM[0] - ahead[1] * MEASURE_DAMAGE_SIDE_AIM[1];
        aim[1] = origin[1] + ahead[1] * MEASURE_DAMAGE_SIDE_AIM[0] + ahead[0] * MEASURE_DAMAGE_SIDE_AIM[1];
        aim[2] = origin[2] + MEASURE_DAMAGE_SIDE_AIM[2];
        return;
    }
    // The target's right, seen from the shooter: the target faces the shooter.
    float toward[3];
    SubtractVectors(g_tryStation[g_measureTry], g_damageTarget, toward);
    toward[2] = 0.0;
    NormalizeVector(toward, toward);
    float right[3];
    right[0] = toward[1];
    right[1] = -toward[0];
    right[2] = 0.0;
    for (int i = 0; i < 3; i++)
    {
        aim[i] = origin[i] + right[i] * MEASURE_DAMAGE_AIM[g_damageGroup][0];
    }
    aim[2] += MEASURE_DAMAGE_AIM[g_damageGroup][1];
}

// The view of the shooter in a damage try: from its eyes toward the aim point of the planned group.
void DamageView(int client, float angles[3])
{
    if (g_damageVictim == 0 || g_damageGroup >= MEASURE_DAMAGE_GROUPS)
    {
        return;
    }
    float aim[3];
    DamageAimPoint(aim);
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

// Turns friendly fire on at full damage, also behind a wall, for a step that hurts a teammate, once;
// DamageRestore puts the game's values back after it.
void DamageFriendlyFireOn(int client)
{
    if (g_damageFriendlyFire != -1)
    {
        return;
    }
    ConVar friendly = FindConVar("mp_friendlyfire");
    ConVar scale = FindConVar("mp_friendlyfire_damage");
    ConVar walls = FindConVar("bullet_ff_through_walls");
    g_damageFriendlyFire = friendly == null ? 0 : friendly.IntValue;
    g_damageFriendlyScale = scale == null ? 1.0 : scale.FloatValue;
    g_damageFriendlyWalls = walls == null ? 0 : walls.IntValue;
    if (friendly != null)
    {
        friendly.IntValue = 1;
    }
    if (scale != null)
    {
        scale.FloatValue = 1.0;
    }
    if (walls != null)
    {
        walls.IntValue = 1;
    }
    LogToGame("mapgen_puppet measure_damage_setup uid=%d friendlyfire=%d friendlyfire_damage=%.4f ff_through_walls=%d",
        GetClientUserId(client), friendly == null ? -1 : friendly.IntValue, scale == null ? -1.0 : scale.FloatValue,
        walls == null ? -1 : walls.IntValue);
}

// Clears the running damage try.
void DamageReset()
{
    g_damageVictim = 0;
    g_damageGroup = 0;
    g_damageShots = 0;
    g_damageShotAt = -1.0;
    g_damageGroupAt = -1.0;
    g_damageHit = false;
    g_damagePending = false;
}

// Whether each try fires a fixed number of shots at one group: the chest, or a side try's leg.
bool DamageFixedShots()
{
    return g_measureDamageShots.IntValue > 0;
}

// A weapon_fire event of the measuring puppet: the bullet in flight left the gun.
void DamageWeaponFire(int client)
{
    if (client == g_measureClient && g_damagePending)
    {
        g_damageFired = true;
    }
}

// A pellet of the bullet in flight traced the target. The hook never changes the damage.
public void DamageTrace(int victim, int attacker, int inflictor, float damage, int damagetype, int ammotype,
    int hitbox, int hitgroup)
{
    if (g_damagePending && victim == g_damageVictim && attacker == g_measureClient)
    {
        g_damagePellets++;
    }
}

// Measures the wall between the shooter's eye and the aim point: the near face from the eye, the far face
// from the aim point back. Both are 0 when nothing of the world stands between them.
void DamageMeasureWall(int client)
{
    g_damageGap = 0.0;
    g_damageThickness = 0.0;
    float eye[3];
    float aim[3];
    float near[3];
    float far[3];
    GetClientEyePosition(client, eye);
    DamageAimPoint(aim);
    Handle trace = TR_TraceRayFilterEx(eye, aim, MASK_SHOT, RayType_EndPoint, TraceWorldOnly);
    bool hit = TR_DidHit(trace);
    TR_GetEndPosition(near, trace);
    delete trace;
    if (!hit)
    {
        return;
    }
    trace = TR_TraceRayFilterEx(aim, eye, MASK_SHOT, RayType_EndPoint, TraceWorldOnly);
    TR_GetEndPosition(far, trace);
    delete trace;
    g_damageGap = GetVectorDistance(eye, near);
    g_damageThickness = GetVectorDistance(near, far);
}

// The angle between the target's body and the line to the shooter, 0 to 180 degrees.
float DamageTurned()
{
    float body[3];
    GetEntPropVector(g_damageVictim, Prop_Data, "m_angAbsRotation", body);
    float turned = body[1] - DamageShooterYaw();
    while (turned > 180.0)
    {
        turned -= 360.0;
    }
    while (turned < -180.0)
    {
        turned += 360.0;
    }
    return FloatAbs(turned);
}

// Writes the line of the bullet in flight, once all of its events are in. A press that fired nothing
// (no weapon_fire event, no round gone from the clip, nothing on the target) is not a shot.
void DamageLogShot(int client, int weapon)
{
    if (!g_damagePending)
    {
        return;
    }
    g_damagePending = false;
    if (!g_damageFired && MeasureClip(weapon) >= g_damageClip && g_damagePellets == 0 && g_damageLost == 0)
    {
        g_damageShots--;
        return;
    }
    int t = g_measureTry;
    char map[64];
    GetCurrentMap(map, sizeof(map));
    if (DamageWallTry(t))
    {
        LogToGame("mapgen_puppet measure damage_wall map=%s uid=%d weapon=%s ammo=%s armour=%s hitgroup=%s traced=%s distance=%d wall=%d thickness=%.2f gap=%.2f shot=%d result=%s pellets=%d lost=%d",
            map, GetClientUserId(client), g_tryWeapon[t], g_tryAmmo[t], g_tryArmour[t], MEASURE_DAMAGE_GROUP_NAMES[g_damageGroup],
            g_damageTraced == -1 ? "none" : MEASURE_DAMAGE_GROUP_NAMES[g_damageTraced], g_damageDistance[g_tryVariant[t]],
            g_tryHeight[t], g_damageThickness, g_damageGap, g_damageShots, g_damageLost > 0 ? "hit" : "miss", g_damagePellets, g_damageLost);
        return;
    }
    if (DamageSideTry(t))
    {
        LogToGame("mapgen_puppet measure damage_side map=%s uid=%d weapon=%s ammo=%s armour=%s hitgroup=%s traced=%s distance=%d turned=%.1f shot=%d result=%s pellets=%d lost=%d",
            map, GetClientUserId(client), g_tryWeapon[t], g_tryAmmo[t], g_tryArmour[t], MEASURE_DAMAGE_GROUP_NAMES[g_damageGroup],
            g_damageTraced == -1 ? "none" : MEASURE_DAMAGE_GROUP_NAMES[g_damageTraced], g_damageDistance[g_tryVariant[t]],
            DamageTurned(), g_damageShots, g_damageLost > 0 ? "hit" : "miss", g_damagePellets, g_damageLost);
        return;
    }
    LogToGame("mapgen_puppet measure damage_shot map=%s uid=%d weapon=%s ammo=%s armour=%s hitgroup=%s distance=%d shot=%d result=%s pellets=%d lost=%d",
        map, GetClientUserId(client), g_tryWeapon[t], g_tryAmmo[t], g_tryArmour[t], MEASURE_DAMAGE_GROUP_NAMES[g_damageGroup],
        g_damageDistance[g_tryVariant[t]], g_damageShots, g_damageLost > 0 ? "hit" : "miss", g_damagePellets, g_damageLost);
}

// Raises the target's health and maximum health, so that no bullet kills it.
void DamageRaiseHealth()
{
    if (HasEntProp(g_damageVictim, Prop_Data, "m_iMaxHealth"))
    {
        SetEntProp(g_damageVictim, Prop_Data, "m_iMaxHealth", MEASURE_DAMAGE_HEALTH);
    }
    SetEntityHealth(g_damageVictim, MEASURE_DAMAGE_HEALTH);
}

// Puts mp_friendlyfire, mp_friendlyfire_damage and bullet_ff_through_walls back once the damage tries are over.
void DamageRestore()
{
    if (g_damageFriendlyFire == -1)
    {
        return;
    }
    ConVar friendly = FindConVar("mp_friendlyfire");
    if (friendly != null)
    {
        friendly.IntValue = g_damageFriendlyFire;
    }
    ConVar scale = FindConVar("mp_friendlyfire_damage");
    if (scale != null)
    {
        scale.FloatValue = g_damageFriendlyScale;
    }
    ConVar walls = FindConVar("bullet_ff_through_walls");
    if (walls != null)
    {
        walls.IntValue = g_damageFriendlyWalls;
    }
    g_damageFriendlyFire = -1;
}

// One command of a damage try.
void DamageAct(int client, int &buttons, float now)
{
    int t = g_measureTry;
    if (g_measureStep == 0)
    {
        DamageReset();
        // The target's point of each try is its distance north of the shooter's station.
        g_damageTarget = g_tryStation[t];
        g_damageTarget[1] += float(g_damageDistance[g_tryVariant[t]]);
        if (!DamageSetTarget(client, t))
        {
            return;
        }
        DamageRaiseHealth();
        // A try that failed left its hook on the same target; a second one would count each pellet twice.
        SDKUnhook(g_damageVictim, SDKHook_TraceAttackPost, DamageTrace);
        SDKHook(g_damageVictim, SDKHook_TraceAttackPost, DamageTrace);
        if (DamageFixedShots())
        {
            g_damageGroup = DamageSideTry(t) ? MEASURE_DAMAGE_SIDE_GROUP : MEASURE_DAMAGE_CHEST;
        }
        g_damageTryAt = now;
        g_damageGroupAt = now;
        g_measureStep = 1;
        return;
    }
    buttons |= INS_AIM;
    if (!IsClientInGame(g_damageVictim) || !IsPlayerAlive(g_damageVictim))
    {
        MeasureFail(client, "target_gone");
        return;
    }
    DamagePlaceTarget();
    if (GetEntProp(g_damageVictim, Prop_Send, "m_iCurrentStance") != DamageTargetStance())
    {
        if (now - g_damageTryAt > MEASURE_DAMAGE_STANCE_SECONDS)
        {
            MeasureFail(client, "target_stance");
        }
        g_damageGroupAt = now + MEASURE_DAMAGE_POSE;
        return;
    }
    int weapon = EntRefToEntIndex(g_measureWeapon);
    if (weapon == INVALID_ENT_REFERENCE)
    {
        MeasureFail(client, "weapon_gone");
        return;
    }
    bool waiting = g_damageShotAt >= 0.0 && !g_damageHit && now - g_damageShotAt < MEASURE_DAMAGE_HIT_SECONDS;
    if (waiting)
    {
        return;
    }
    DamageLogShot(client, weapon);
    bool groupDone = DamageFixedShots() ? g_damageShots >= g_measureDamageShots.IntValue
        : g_damageShots >= MEASURE_DAMAGE_SHOTS || (g_damageHit && g_measureStep == 2);
    if (groupDone)
    {
        g_damageGroup = DamageFixedShots() ? MEASURE_DAMAGE_GROUPS : g_damageGroup + 1;
        g_damageShots = 0;
        g_damageShotAt = -1.0;
        g_damageHit = false;
        g_damageGroupAt = now;
        g_measureStep = 1;
        if (g_damageGroup >= MEASURE_DAMAGE_GROUPS)
        {
            if (HasEntProp(g_damageVictim, Prop_Data, "m_iMaxHealth"))
            {
                SetEntProp(g_damageVictim, Prop_Data, "m_iMaxHealth", MEASURE_DAMAGE_SPAWN_HEALTH);
            }
            SetEntityHealth(g_damageVictim, MEASURE_DAMAGE_SPAWN_HEALTH);
            SDKUnhook(g_damageVictim, SDKHook_TraceAttackPost, DamageTrace);
            MeasureNext(client);
            return;
        }
    }
    int clip = MeasureClip(weapon);
    if (clip == 0)
    {
        // A try fires more rounds than some magazines hold: the clip is filled in place, as the
        // aim-distance try does, and the try does not reload.
        int size = MeasureMaxClip(weapon);
        if (size > 0)
        {
            SetEntProp(weapon, Prop_Send, "m_iClip1", size);
        }
        if (size <= 0 || MeasureClip(weapon) != size)
        {
            MeasureFail(client, "no_refill");
        }
        return;
    }
    bool triggerDown = g_measureTriggerDown;
    g_measureTriggerDown = false;
    if (now - g_damageGroupAt < MEASURE_DAMAGE_SIGHTS || (g_damageShotAt >= 0.0 && now - g_damageShotAt < MEASURE_DAMAGE_GAP))
    {
        return;
    }
    if (!triggerDown && WeaponReady(weapon) && !InReload(weapon))
    {
        DamageRaiseHealth();
        buttons |= INS_ATTACK1;
        g_measureTriggerDown = true;
        g_damageShots++;
        g_damageShotAt = now;
        g_damageHit = false;
        g_damagePending = true;
        g_damageClip = clip;
        g_damageFired = false;
        g_damagePellets = 0;
        g_damageLost = 0;
        g_damageTraced = -1;
        if (DamageWallTry(t))
        {
            DamageMeasureWall(client);
        }
    }
}

// A player_hurt event: when the measuring puppet hit the target of the running damage try, logs the
// bullet's line. `hitgroup` is the game's hit group of the bullet and `damage` the event's dmg_health.
void DamageHurt(int victim, int attacker, int hitgroup, int damage)
{
    if (attacker == 0 || attacker != g_measureClient || victim == 0 || victim != g_damageVictim
        || g_measureState != MEASURE_ACT || !DamageKind(g_tryKind[g_measureTry]) || g_damageShotAt < 0.0
        || g_damageGroup >= MEASURE_DAMAGE_GROUPS)
    {
        return;
    }
    // Every hit of the bullet counts toward its damage_shot line; the damage line takes the first.
    if (g_damagePending)
    {
        g_damageLost += damage;
    }
    if (g_damageHit)
    {
        return;
    }
    int traced = -1;
    for (int g = 0; g < MEASURE_DAMAGE_GROUPS; g++)
    {
        if (MEASURE_DAMAGE_GROUP_IDS[g] == hitgroup)
        {
            traced = g;
        }
    }
    if (traced == -1)
    {
        return;
    }
    g_damageHit = true;
    g_damageTraced = traced;
    int lost = damage;
    if (lost > MEASURE_DAMAGE_SPAWN_HEALTH)
    {
        lost = MEASURE_DAMAGE_SPAWN_HEALTH;
    }
    if (lost < 0)
    {
        lost = 0;
    }
    if (traced == g_damageGroup)
    {
        g_measureStep = 2;
    }
    if (DamageWallTry(g_measureTry))
    {
        // The bullet's damage_wall line has it all; a damage line would read as a hit in the open.
        DamageRaiseHealth();
        return;
    }
    if (DamageSideTry(g_measureTry))
    {
        // The bullet's damage_side line has it all.
        DamageRaiseHealth();
        return;
    }
    int t = g_measureTry;
    char map[64];
    GetCurrentMap(map, sizeof(map));
    LogToGame("mapgen_puppet measure damage map=%s uid=%d weapon=%s ammo=%s armour=%s hitgroup=%s traced=%s distance=%d lost=%d",
        map, GetClientUserId(attacker), g_tryWeapon[t], g_tryAmmo[t], g_tryArmour[t], MEASURE_DAMAGE_GROUP_NAMES[g_damageGroup],
        MEASURE_DAMAGE_GROUP_NAMES[traced], g_damageDistance[g_tryVariant[t]], lost);
    DamageRaiseHealth();
}
