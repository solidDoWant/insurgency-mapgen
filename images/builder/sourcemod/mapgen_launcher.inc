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
char LAUNCHER_TRIES[][] = {"flight", "wall", "puppet", "spread_still", "spread_move"};
int LAUNCHER_FLIGHT_DISTANCES[] = {1000, 2000, 3000};
int LAUNCHER_NEAR_DISTANCES[] = {100, 200};
#define LAUNCHER_SPREAD_DISTANCE 2000
#define LAUNCHER_SPREAD_SHOTS 30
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
        for (int kind = LAUNCHER_SPREAD_STILL; kind <= LAUNCHER_SPREAD_MOVE; kind++)
        {
            for (int shot = 0; shot < LAUNCHER_SPREAD_SHOTS; shot++)
            {
                LauncherAdd(far, kind, LAUNCHER_SPREAD_DISTANCE, shot, weapons[w]);
            }
        }
    }
}

// Where the target stands in the running try: at measure_damage_target, or for a puppet try at the try's
// distance ahead of the shooter's station.
void LauncherTargetPoint(int t, float point[3])
{
    point = g_tryStation[t];
    if (g_tryVariant[t] == LAUNCHER_PUPPET || g_tryVariant[t] == LAUNCHER_FLIGHT)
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
    if (g_tryVariant[t] != LAUNCHER_PUPPET)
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
        g_launcherTarget = GrenadeTeammate(client);
        if (g_launcherTarget == 0)
        {
            MeasureFail(client, "no_teammate");
            return;
        }
        DamageFriendlyFireOn(client);
        LauncherTargetPoint(t, g_launcherTargetAt);
        LauncherPlaceTarget();
        if ((kind == LAUNCHER_WALL || kind == LAUNCHER_SPREAD_STILL || kind == LAUNCHER_SPREAD_MOVE)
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
        bool moving = kind == LAUNCHER_SPREAD_MOVE;
        if (moving)
        {
            // Sidemove to the left of the view (+y is ahead, so the left is -x), as fast as the try wants:
            // the engine moves a player at the asked speed when it is below the player's run speed.
            vel[1] = -LAUNCHER_MOVE_SPEED;
            buttons |= INS_LEFT;
        }
        float speed = SquareRoot(velocity[0] * velocity[0] + velocity[1] * velocity[1]);
        bool fast = !moving || speed >= LAUNCHER_MOVE_SPEED * 0.95 || now - g_measureSince >= LAUNCHER_MOVE_SECONDS;
        if (!fast || !WeaponReady(weapon) || InReload(weapon))
        {
            if (now - g_measureSince >= MEASURE_EQUIP_SECONDS + LAUNCHER_MOVE_SECONDS)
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
    if (kind == LAUNCHER_SPREAD_MOVE && g_measureStep == 2)
    {
        vel[1] = -LAUNCHER_MOVE_SPEED;
        buttons |= INS_LEFT;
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
    float before = GetVectorLength(g_launcherLastVelocity);
    if (before >= LAUNCHER_BOUNCE_SPEED
        && (GetVectorDotProduct(speed, g_launcherLastVelocity) < 0.0 || GetVectorLength(speed) < before * LAUNCHER_BOUNCE_SHARE))
    {
        g_launcherBounced = true;
        LauncherEvent(client, "bounce", at, speed, "none", 0);
    }
    g_launcherLast = at;
    g_launcherLastVelocity = speed;
    if (kind != LAUNCHER_SPREAD_STILL && kind != LAUNCHER_SPREAD_MOVE)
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
