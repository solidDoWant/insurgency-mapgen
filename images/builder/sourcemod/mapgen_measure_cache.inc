// The cache tries of the measurement mode (mapgen_measure.inc): the health of a weapon cache and the
// health that one blast, one fire or one bullet takes from it, from the measuring puppet's team. The line
// format is the contract with mapgen.build.measure_cache (docs/dev/puppet-protocol.md, "Measurement
// lines").
//
// The tries use the flashbang lane of fixture_measure: the cache stands on the floor under
// measure_flash_bang, the lane north of it is clear, and a wall runs across the strip south of it.
//
// - Cache: each try creates its own obj_weapon_cache there, on the defenders' team (the Insurgents defend
//   the caches in checkpoint), and removes it after the try, so every try starts from a new cache. A
//   cache's health is the cvar ins_cache_health, and its m_iHealth stays 0 (mapgen_cache.inc). The line
//   gives the cvar's value as the health. For the try, the plugin sets the cvar to MEASURE_CACHE_HOLD
//   before it creates the cache, and puts it back after: so no try destroys the cache, which would
//   explode and could end the fixture's round. The cache's constructor copies the cvar (as an int) into
//   m_iInitialHealth, and its Spawn sets the cache's health, a float, from m_iInitialHealth
//   (CBaseObject::SetHealth). The try needs both at MEASURE_CACHE_HOLD (else it fails with health_field).
//   The health lost is the drop of that float over the watch, capped at the cache's own health, so a
//   loss of its whole health means that the try would have destroyed it.
// - The health float has no prop name: no datamap or send table holds it. CBaseObject::SetHealth writes
//   it and CBaseObject::OnTakeDamage takes the damage from it, CACHE_HEALTH_BEFORE_ON_DESTROYED bytes
//   before the datamap field m_OnDestroyed. The plugin finds it from that field's offset, and reads it
//   only while m_OnDestroyed and m_iInitialHealth are at the offsets of the library it was read from;
//   otherwise the try fails with health_field.
// - Probe: mapgen_cache.inc says that a cache ignores bullets, melee and fire and refuses an attacker
//   whose team cannot take it. The measurement tests this. A cache_probe line after each try gives what
//   an SDKHook_OnTakeDamage hook on the cache saw (the damage offered, the damage types, the team of
//   the attacker and how many hits the plugin credited to the puppet) and how many traces an
//   SDKHook_TraceAttack hook saw, so a loss of 0 can be told apart from damage that never reached the
//   cache, and a shot that missed from one the cache refused.
// - Attacker: the damage of a thrown grenade has its thrower as attacker. A grenade or fire that the
//   plugin creates reaches the cache with no player attacker, even with the puppet as its owner and
//   thrower, so the hook gives such damage the puppet as attacker before the cache's own OnTakeDamage
//   runs (as tug2's gg2_bomber.sp credits its IEDs to their bomber). The cache then judges the puppet's
//   team as it would judge a thrower's.
// - Team: the puppet's team is the team of the damage. The engine check runs the step once with a
//   Security puppet (attacker) and once with an Insurgent one (defender).
// - Rocket: a rocket that is not fired from its launcher never arms and goes away as a dud, so a blast
//   whose entity is a rocket_ is fired by the puppet itself: it stands at measure_flash_1200, holds the
//   launcher and aims at the floor at the try's distance north of the cache. A rocket's blast reaches
//   further than the 600 units between the puppet and the farthest try, so while a try runs the puppet
//   takes no damage (CacheShelter); otherwise it dies, and with the only Security player dead the
//   round ends.
// - Blast and fire: the other explosive entities of the try (mapgen_puppet_measure_cache_blast and _fire name
//   weapon=entity pairs; the operator takes the entities from the theater) is created with the puppet as
//   its owner, as tug2's FireSupport.sp creates a smoke grenade and as the flash tries do, at the try's
//   distance north of the cache, a little above the floor, pointing down and moving down, so a launcher
//   round or a molotov that goes off on impact hits the floor there, and a timed grenade falls in place.
//   The puppet stands south of the wall (measure_flash_1200_blocked), out of the blast. The watch is
//   MEASURE_CACHE_BLAST_SECONDS for a blast and MEASURE_CACHE_FIRE_SECONDS for a fire, which burns for
//   some time. An incendiary's entity stays while it burns, so the game's grenade_detonate event of the
//   try's explosive (its entityid), not the entity going away, says that it went off. An explosive that
//   did not go off and whose damage did not reach the cache fails the try with no_detonation; one that
//   went off out of the cache's reach is a loss of 0.
// - Bullets: the puppet stands at measure_flash_<distance>, north of the cache, with the firearm of
//   mapgen_puppet_measure_cache_bullet, aims at the middle of the cache and fires one bullet. A press
//   during the weapon's draw fires nothing, so the puppet presses only when the weapon can fire, until
//   its clip drops, and the try fails with not_fired after MEASURE_CACHE_SHOT_WAIT seconds.
//
// The probe's hook is the one tug2's gg2_cache_protect.sp puts on each obj_weapon_cache
// (SDKHook_OnTakeDamage). Apart from the health float, the plugin reads and writes the props and the cvar
// by name.
//
// server_srv.so, sha256 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483:
// CObjWeaponCache::CObjWeaponCache 0x765c10, CObjWeaponCache::Spawn 0x7652a0, CBaseObject::SetHealth
// 0x67b870 and CBaseObject::OnTakeDamage 0x67d1b0 use the health float at 0xc30; the datamaps put
// m_OnDestroyed at 0xc38 and m_iInitialHealth at 0xcf0.

#define MEASURE_CACHE_HOLD 100000
// The place of the cache's health float, from m_OnDestroyed, and the two datamap offsets that show the
// layout is the one it was read from.
#define CACHE_HEALTH_BEFORE_ON_DESTROYED 8
#define CACHE_ON_DESTROYED_OFFSET 0xc38
#define CACHE_INITIAL_HEALTH_OFFSET 0xcf0
#define MEASURE_CACHE_TRIES 2
#define MEASURE_CACHE_MAX_SOURCES 8
#define MEASURE_CACHE_BLAST_SECONDS 8.0
#define MEASURE_CACHE_FIRE_SECONDS 20.0
#define MEASURE_CACHE_BULLET_SECONDS 2.0
// The longest wait for a fired try's shot to leave the weapon.
#define MEASURE_CACHE_SHOT_WAIT 5.0
// The station of a fired rocket.
#define MEASURE_CACHE_ROCKET_STATION "measure_flash_1200"
// The height above the floor at which an explosive starts, and the speed at which it moves down.
#define MEASURE_CACHE_DROP_HEIGHT 16.0
#define MEASURE_CACHE_DROP_SPEED 300.0
// The height above the cache's origin that a bullet try aims at.
#define MEASURE_CACHE_AIM_HEIGHT 24.0

#define MEASURE_CACHE_BLAST 0
#define MEASURE_CACHE_FIRE 1
#define MEASURE_CACHE_BULLET 2
char MEASURE_CACHE_CAUSES[][] = {"blast", "fire", "bullet"};

int MEASURE_CACHE_BLAST_DISTANCES[] = {100, 300, 600};
int MEASURE_CACHE_FIRE_DISTANCES[] = {50, 200};
// The bullet tries stand at the flash stations north of the cache.
int MEASURE_CACHE_BULLET_DISTANCES[] = {200, 1200};

ConVar g_measureCacheBlast;
ConVar g_measureCacheFire;
ConVar g_measureCacheBullet;
// The sources of the tries: the weapon each try names, the entity it creates (empty for a firearm) and
// its cause. A try's input is the index of its source.
char g_cacheWeapon[MEASURE_CACHE_MAX_SOURCES * 3][64];
char g_cacheEntity[MEASURE_CACHE_MAX_SOURCES * 3][64];
int g_cacheCause[MEASURE_CACHE_MAX_SOURCES * 3];
int g_cacheSources = 0;
// The point on the floor where each cache stands.
float g_cachePoint[3];
// The running try: its cache, its explosive, the cache's own health and when the watch began.
int g_cacheRef = INVALID_ENT_REFERENCE;
int g_cacheExplosive = INVALID_ENT_REFERENCE;
// Whether the game sent the grenade_detonate event of the running try's explosive.
bool g_cacheDetonated = false;
float g_cacheHealth = 0.0;
float g_cacheSince = -1.0;
// The cvar ins_cache_health and its own value while a try holds it up; -1 when no try holds it.
ConVar g_cacheHealthCvar = null;
float g_cacheHealthSaved = -1.0;
// What the probe hook saw in the running try.
float g_cacheOffered = 0.0;
int g_cacheTypes = 0;
int g_cacheHits = 0;
int g_cacheAttackerTeam = -1;
int g_cacheCredited = 0;
int g_cacheTraces = 0;
// The puppet of the running try, the attacker that the hook gives damage with no player attacker.
int g_cacheCredit = 0;
// The client whose damage CacheShelter hooks, 0 for none.
int g_cacheSheltered = 0;

void CacheCreateConVars()
{
    g_measureCacheBlast = CreateConVar("mapgen_puppet_measure_cache_blast", "", "weapon=entity pairs of the explosives that the cache tries set off as blasts, separated by commas; empty plans none");
    g_measureCacheFire = CreateConVar("mapgen_puppet_measure_cache_fire", "", "weapon=entity pairs of the explosives that the cache tries set off as fires, separated by commas; empty plans none");
    g_measureCacheBullet = CreateConVar("mapgen_puppet_measure_cache_bullet", "", "The firearms that the cache tries shoot at the cache, separated by commas; empty plans none");
}

bool CacheKind(int kind)
{
    return kind == MEASURE_CACHE;
}

// A source that the puppet fires from its own weapon: a firearm, or a rocket's launcher.
bool CacheFired(int source)
{
    return g_cacheCause[source] == MEASURE_CACHE_BULLET
        || (g_cacheCause[source] == MEASURE_CACHE_BLAST && StrContains(g_cacheEntity[source], "rocket_") == 0);
}

// A fired try gets its weapon the way a weapon try does.
bool CacheGivesWeapon(int t)
{
    return g_tryKind[t] == MEASURE_CACHE && CacheFired(g_tryVariant[t]);
}

// Reads one convar of sources into the table: weapon=entity pairs, or firearm names when `paired` is false.
void CacheReadSources(ConVar convar, int cause, bool paired)
{
    char text[512];
    char parts[MEASURE_CACHE_MAX_SOURCES][128];
    convar.GetString(text, sizeof(text));
    int count = ExplodeString(text, ",", parts, sizeof(parts), sizeof(parts[]));
    for (int i = 0; i < count && g_cacheSources < sizeof(g_cacheCause); i++)
    {
        TrimString(parts[i]);
        if (parts[i][0] == '\0')
        {
            continue;
        }
        char pair[2][64];
        if (paired)
        {
            if (ExplodeString(parts[i], "=", pair, sizeof(pair), sizeof(pair[])) != 2)
            {
                continue;
            }
            TrimString(pair[0]);
            TrimString(pair[1]);
        }
        else
        {
            strcopy(pair[0], sizeof(pair[]), parts[i]);
            pair[1][0] = '\0';
        }
        strcopy(g_cacheWeapon[g_cacheSources], sizeof(g_cacheWeapon[]), pair[0]);
        strcopy(g_cacheEntity[g_cacheSources], sizeof(g_cacheEntity[]), pair[1]);
        g_cacheCause[g_cacheSources] = cause;
        g_cacheSources++;
    }
}

void CacheAddAt(int source, const int[] distances, int count)
{
    char name[64];
    float station[3];
    for (int d = 0; d < count; d++)
    {
        if (g_cacheCause[source] == MEASURE_CACHE_BULLET)
        {
            Format(name, sizeof(name), "measure_flash_%d", distances[d]);
        }
        else if (CacheFired(source))
        {
            strcopy(name, sizeof(name), MEASURE_CACHE_ROCKET_STATION);
        }
        else
        {
            strcopy(name, sizeof(name), "measure_flash_1200_blocked");
        }
        if (!MeasureStation(name, station))
        {
            continue;
        }
        for (int n = 0; n < MEASURE_CACHE_TRIES; n++)
        {
            MeasureAdd(MEASURE_CACHE, station, distances[d], source, g_cacheWeapon[source]);
        }
    }
}

// The cache tries: for each source and each of its distances, MEASURE_CACHE_TRIES tries. The distance
// rides in the try's height, the source's index in its input.
void CacheAddTries()
{
    g_cacheSources = 0;
    float bang[3];
    if (!MeasureStation("measure_flash_bang", bang) || !MeasureStation("measure_flash_200", g_cachePoint))
    {
        return;
    }
    // The floor under the flashbang point: the stations stand at the same height above the floor.
    g_cachePoint[0] = bang[0];
    g_cachePoint[1] = bang[1];
    CacheReadSources(g_measureCacheBlast, MEASURE_CACHE_BLAST, true);
    CacheReadSources(g_measureCacheFire, MEASURE_CACHE_FIRE, true);
    CacheReadSources(g_measureCacheBullet, MEASURE_CACHE_BULLET, false);
    for (int s = 0; s < g_cacheSources; s++)
    {
        if (g_cacheCause[s] == MEASURE_CACHE_BLAST)
        {
            CacheAddAt(s, MEASURE_CACHE_BLAST_DISTANCES, sizeof(MEASURE_CACHE_BLAST_DISTANCES));
        }
        else if (g_cacheCause[s] == MEASURE_CACHE_FIRE)
        {
            CacheAddAt(s, MEASURE_CACHE_FIRE_DISTANCES, sizeof(MEASURE_CACHE_FIRE_DISTANCES));
        }
        else
        {
            CacheAddAt(s, MEASURE_CACHE_BULLET_DISTANCES, sizeof(MEASURE_CACHE_BULLET_DISTANCES));
        }
    }
}

// The view of a fired try: a bullet at the middle of the cache, a rocket at the floor at the try's
// distance north of the cache.
void CacheView(int client, float angles[3])
{
    int t = g_measureTry;
    if (!CacheGivesWeapon(t))
    {
        return;
    }
    float eye[3], aim[3], dir[3];
    GetClientEyePosition(client, eye);
    aim = g_cachePoint;
    if (g_cacheCause[g_tryVariant[t]] == MEASURE_CACHE_BULLET)
    {
        aim[2] += MEASURE_CACHE_AIM_HEIGHT;
    }
    else
    {
        aim[1] += float(g_tryHeight[t]);
    }
    SubtractVectors(aim, eye, dir);
    GetVectorAngles(dir, angles);
    angles[2] = 0.0;
}

// The probe: what the damage path offered the cache, before the cache's own OnTakeDamage ran.
Action CacheProbeDamage(int victim, int &attacker, int &inflictor, float &damage, int &damagetype)
{
    g_cacheOffered += damage;
    g_cacheTypes |= damagetype;
    g_cacheHits++;
    Action result = Plugin_Continue;
    bool player = attacker > 0 && attacker <= MaxClients && IsClientInGame(attacker);
    if (!player && g_cacheCredit > 0 && g_cacheCredit <= MaxClients && IsClientInGame(g_cacheCredit))
    {
        attacker = g_cacheCredit;
        g_cacheCredited++;
        player = true;
        result = Plugin_Changed;
    }
    if (player)
    {
        g_cacheAttackerTeam = GetClientTeam(attacker);
    }
    return result;
}

// The running try's puppet takes no damage, from its own try's blast or from anything else.
Action CacheShelter(int victim, int &attacker, int &inflictor, float &damage, int &damagetype)
{
    if (victim != g_cacheCredit)
    {
        return Plugin_Continue;
    }
    damage = 0.0;
    return Plugin_Handled;
}

// A client that leaves loses its hooks, so a new client in its slot gets the shelter hook again.
void CacheForget(int client)
{
    if (g_cacheSheltered == client)
    {
        g_cacheSheltered = 0;
    }
}

// The probe of a trace: a bullet that met the cache, whether or not damage followed.
Action CacheProbeTrace(int victim, int &attacker, int &inflictor, float &damage, int &damagetype, int &ammotype,
    int hitbox, int hitgroup)
{
    g_cacheTraces++;
    return Plugin_Continue;
}

// Puts ins_cache_health back to its own value.
void CacheRestoreHealth()
{
    if (g_cacheHealthCvar != null && g_cacheHealthSaved >= 0.0)
    {
        g_cacheHealthCvar.FloatValue = g_cacheHealthSaved;
    }
    g_cacheHealthSaved = -1.0;
}

// The cache's health float; -1 when the cache's layout is not the one the offset was read from.
float CacheField(int cache)
{
    int destroyed = FindDataMapInfo(cache, "m_OnDestroyed");
    if (destroyed != CACHE_ON_DESTROYED_OFFSET || FindDataMapInfo(cache, "m_iInitialHealth") != CACHE_INITIAL_HEALTH_OFFSET)
    {
        return -1.0;
    }
    return GetEntDataFloat(cache, destroyed - CACHE_HEALTH_BEFORE_ON_DESTROYED);
}

// The health that the cache took from the cvar when it was created; -1 when it has no such field.
int CacheInitialHealth(int cache)
{
    if (!HasEntProp(cache, Prop_Data, "m_iInitialHealth"))
    {
        return -1;
    }
    return GetEntProp(cache, Prop_Data, "m_iInitialHealth");
}

void CacheRemove()
{
    int cache = EntRefToEntIndex(g_cacheRef);
    if (cache != INVALID_ENT_REFERENCE)
    {
        AcceptEntityInput(cache, "Kill");
    }
    int explosive = EntRefToEntIndex(g_cacheExplosive);
    if (explosive != INVALID_ENT_REFERENCE)
    {
        AcceptEntityInput(explosive, "Kill");
    }
    g_cacheRef = INVALID_ENT_REFERENCE;
    g_cacheExplosive = INVALID_ENT_REFERENCE;
    g_cacheSince = -1.0;
    g_cacheCredit = 0;
    CacheRestoreHealth();
}

// Creates the try's cache with ins_cache_health held at MEASURE_CACHE_HOLD; `reason` says why it failed.
bool CacheCreate(char[] reason, int size)
{
    g_cacheHealthCvar = FindConVar("ins_cache_health");
    if (g_cacheHealthCvar == null || g_cacheHealthCvar.FloatValue <= 0.0)
    {
        strcopy(reason, size, "no_cache_health");
        return false;
    }
    g_cacheHealth = g_cacheHealthCvar.FloatValue;
    g_cacheHealthSaved = g_cacheHealth;
    g_cacheHealthCvar.FloatValue = float(MEASURE_CACHE_HOLD);
    g_cacheOffered = 0.0;
    g_cacheTypes = 0;
    g_cacheHits = 0;
    g_cacheAttackerTeam = -1;
    g_cacheCredited = 0;
    g_cacheTraces = 0;
    strcopy(reason, size, "no_cache");
    int cache = CreateEntityByName("obj_weapon_cache");
    if (cache == -1)
    {
        return false;
    }
    float still[3] = {0.0, 0.0, 0.0};
    DispatchKeyValueVector(cache, "origin", g_cachePoint);
    if (!DispatchSpawn(cache))
    {
        AcceptEntityInput(cache, "Kill");
        return false;
    }
    ActivateEntity(cache);
    TeleportEntity(cache, g_cachePoint, NULL_VECTOR, still);
    g_cacheRef = EntIndexToEntRef(cache);
    if (HasEntProp(cache, Prop_Send, "m_iTeamNum"))
    {
        SetEntProp(cache, Prop_Send, "m_iTeamNum", INSURGENT_TEAM);
    }
    SDKHook(cache, SDKHook_OnTakeDamage, CacheProbeDamage);
    SDKHook(cache, SDKHook_TraceAttack, CacheProbeTrace);
    if (CacheInitialHealth(cache) != MEASURE_CACHE_HOLD || CacheField(cache) != float(MEASURE_CACHE_HOLD))
    {
        strcopy(reason, size, "health_field");
        return false;
    }
    return true;
}

// Sets off the try's explosive at `distance` north of the cache, owned by the puppet.
bool CacheSetOff(int client, int source, int distance)
{
    int explosive = CreateEntityByName(g_cacheEntity[source]);
    if (explosive == -1)
    {
        return false;
    }
    SetEntPropEnt(explosive, Prop_Data, "m_hOwnerEntity", client);
    if (HasEntProp(explosive, Prop_Send, "m_hThrower"))
    {
        SetEntPropEnt(explosive, Prop_Send, "m_hThrower", client);
    }
    if (!DispatchSpawn(explosive))
    {
        AcceptEntityInput(explosive, "Kill");
        return false;
    }
    ActivateEntity(explosive);
    g_cacheDetonated = false;
    float point[3], down[3] = {90.0, 0.0, 0.0}, fall[3] = {0.0, 0.0, 0.0};
    point = g_cachePoint;
    point[1] += float(distance);
    point[2] += MEASURE_CACHE_DROP_HEIGHT;
    fall[2] = -MEASURE_CACHE_DROP_SPEED;
    TeleportEntity(explosive, point, down, fall);
    g_cacheExplosive = EntIndexToEntRef(explosive);
    return true;
}

// The grenade_detonate event of the explosive `entity`: notes that the running try's explosive went off.
void CacheDetonated(int entity)
{
    if (entity <= 0 || entity != EntRefToEntIndex(g_cacheExplosive))
    {
        return;
    }
    g_cacheDetonated = true;
}

// One command of a cache try that acts: make the cache, set off the explosive or fire the bullet, watch,
// then log the health the cache lost.
void CacheAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    int source = g_tryVariant[t];
    int cause = g_cacheCause[source];
    if (g_measureStep == 0)
    {
        CacheRemove();
        char reason[32];
        if (!CacheCreate(reason, sizeof(reason)))
        {
            CacheRemove();
            MeasureFail(client, reason);
            return;
        }
        if (!CacheFired(source) && !CacheSetOff(client, source, g_tryHeight[t]))
        {
            CacheRemove();
            MeasureFail(client, "no_explosive");
            return;
        }
        g_cacheCredit = client;
        if (g_cacheSheltered != client)
        {
            if (g_cacheSheltered > 0 && IsClientInGame(g_cacheSheltered))
            {
                SDKUnhook(g_cacheSheltered, SDKHook_OnTakeDamage, CacheShelter);
            }
            SDKHook(client, SDKHook_OnTakeDamage, CacheShelter);
            g_cacheSheltered = client;
        }
        g_cacheSince = now;
        g_measureStep = 1;
        g_measureTriggerDown = false;
        return;
    }
    // A fired try fires after the cache stands, so the shot meets it: a press each time the weapon can
    // fire, with the trigger let go between presses, until the clip drops.
    if (CacheFired(source) && g_measureStep == 1)
    {
        int weapon = EntRefToEntIndex(g_measureWeapon);
        if (weapon == INVALID_ENT_REFERENCE)
        {
            CacheRemove();
            MeasureFail(client, "weapon_gone");
            return;
        }
        int clip = MeasureClip(weapon);
        if (clip >= 0 && clip < g_measureLastClip)
        {
            g_cacheSince = now;
            g_measureStep = 2;
            return;
        }
        if (now - g_cacheSince >= MEASURE_CACHE_SHOT_WAIT)
        {
            CacheRemove();
            MeasureFail(client, "not_fired");
            return;
        }
        bool triggerDown = g_measureTriggerDown;
        g_measureTriggerDown = false;
        if (!triggerDown && WeaponReady(weapon) && !InReload(weapon))
        {
            buttons |= INS_ATTACK1;
            g_measureTriggerDown = true;
        }
        return;
    }
    float watch = cause == MEASURE_CACHE_BLAST ? MEASURE_CACHE_BLAST_SECONDS
        : (cause == MEASURE_CACHE_FIRE ? MEASURE_CACHE_FIRE_SECONDS : MEASURE_CACHE_BULLET_SECONDS);
    if (now - g_cacheSince < watch)
    {
        return;
    }
    int cache = EntRefToEntIndex(g_cacheRef);
    if (cache == INVALID_ENT_REFERENCE)
    {
        CacheRemove();
        MeasureFail(client, "cache_gone");
        return;
    }
    float left = CacheField(cache);
    LogToGame("mapgen_puppet cache_probe uid=%d weapon=%s cause=%s distance=%d hits=%d offered=%.1f types=%d attacker_team=%d credited=%d traces=%d detonated=%d health_left=%.1f m_iHealth=%d",
        uid, g_cacheWeapon[source], MEASURE_CACHE_CAUSES[cause], g_tryHeight[t], g_cacheHits, g_cacheOffered,
        g_cacheTypes, g_cacheAttackerTeam, g_cacheCredited, g_cacheTraces, g_cacheDetonated, left, GetEntProp(cache, Prop_Data, "m_iHealth"));
    if (cause != MEASURE_CACHE_BULLET && !CacheFired(source) && !g_cacheDetonated && g_cacheHits == 0)
    {
        CacheRemove();
        MeasureFail(client, "no_detonation");
        return;
    }
    float lost = float(MEASURE_CACHE_HOLD) - left;
    lost = lost < 0.0 ? 0.0 : (lost > g_cacheHealth ? g_cacheHealth : lost);
    LogToGame("mapgen_puppet measure cache map=%s uid=%d team=%s weapon=%s cause=%s distance=%d seconds=%.1f health=%.1f lost=%.1f",
        map, uid, GetClientTeam(client) == INSURGENT_TEAM ? "defender" : "attacker", g_cacheWeapon[source],
        MEASURE_CACHE_CAUSES[cause], g_tryHeight[t], watch, g_cacheHealth, lost);
    CacheRemove();
    MeasureNext(client);
}
