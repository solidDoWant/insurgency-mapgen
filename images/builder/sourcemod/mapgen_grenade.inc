// The grenade tries of the measurement mode (mapgen_measure.inc): fuse, cook, cancel and the armed
// grenade a dying holder drops. The line formats are the contract with mapgen.build.measure
// (docs/dev/puppet-protocol.md, "Measurement lines").
//
// The throwables come from mapgen_puppet_measure_grenades (the operator takes them from the round
// server's theater, so none is written here). Each try gives the puppet the throwable as a reload try
// gets its weapon, at measure_slide, the long flat lane of fixture_measure, facing +x along it.
//
// - grenade: the pin pull is the press of the throw input. There are three throws: attack (overhand,
//   which can cook), aim (overhand_aim: overhand at full speed, without a cook) and bipod (underhand,
//   which the game's CINSWeapon::ItemPostFrame gives to SecondaryAttack). The puppet holds the input for the try's cook, then lets go. The release is the
//   game's grenade_thrown event for the puppet; the detonation is its grenade_detonate event, whose
//   x, y and z give the point (tug2's gg2_stats2.sp reads the same fields). The distance is on the
//   floor plane, from the puppet's origin at the release. An uncooked try (cook 0) presses for one
//   command only, so the game throws as soon as the pin is out.
// - grenade_cancel: the puppet owns the throwable and the weapon it began the run with. It pulls the
//   pin, holds the input for MEASURE_GRENADE_HOLD seconds, then, still holding it, switches to the
//   other weapon (CBasePlayer::Weapon_Switch, as every measuring switch). The try then watches for a
//   detonation, whether the puppet still owns the throwable with the same reserve, and the first
//   command in which the other weapon is active and can fire.
// - grenade_death: needs a second living puppet on the measuring puppet's team, the teammate. The
//   teammate stands MEASURE_GRENADE_TEAMMATE units to the side of the station with its health raised
//   to MEASURE_GRENADE_HEALTH, so the blast cannot kill it and end the round. The puppet pulls the pin,
//   holds it for MEASURE_GRENADE_HOLD seconds and is killed (ForcePlayerSuicide). A dead puppet sends
//   no commands, so the rest of the try runs from events and a timer: the grenade_detonate event of the
//   dead puppet, the player_hurt events of the teammate, and after MEASURE_GRENADE_WATCH seconds a
//   timer that logs the line, puts the teammate's health back and respawns the puppet. A live grenade
//   fell when an entity whose classname starts with "grenade_" and whose owner is the puppet exists
//   just after the death, or when a detonation came. A fire started when there are more entities whose
//   classname names a fire ("fire", "flame" or "inferno") after the detonation than before the pin
//   pull, or when a grenade entity is still near the detonation at the end of the watch: the game's
//   incendiary burns as its own grenade entity. A throwable that is not in
//   mapgen_puppet_measure_fire logs fire=-1.

#define MEASURE_GRENADE_OVERHAND 0
#define MEASURE_GRENADE_OVERHAND_AIM 1
#define MEASURE_GRENADE_UNDERHAND 2
#define MEASURE_GRENADE_SWITCH 0
// The aim input of Insurgency (INS_AIM in tug2's insurgencydy.inc).
#define INS_AIM (1 << 18)
#define MEASURE_GRENADE_TRIES 3
#define MEASURE_GRENADE_DEATH_TRIES 2
#define MEASURE_GRENADE_CANCEL_TRIES 2
// The seconds a cancel or death try holds the armed grenade before its input or its death: below the
// shortest fuse of the stock throwables in the theater (1.8 s), so a fuse that runs from the pin pull
// has not yet gone off.
#define MEASURE_GRENADE_HOLD 1.0
// How long a try watches for the detonation after the release, the cancel input or the death.
#define MEASURE_GRENADE_WATCH 8.0
// How long a try waits for the release after it let go of the input.
#define MEASURE_GRENADE_RELEASE_SECONDS 5.0
// Where the teammate of a death try stands, to the side of the station, and the health it gets.
#define MEASURE_GRENADE_TEAMMATE 48.0
#define MEASURE_GRENADE_HEALTH 10000
// How soon after the death the try looks for the dropped grenade.
#define MEASURE_GRENADE_DROP_SECONDS 0.1
// How long after an unplanned death of the measuring puppet the plugin respawns it and ends the step.
#define MEASURE_DEATH_RESPAWN_SECONDS 0.5
// How near the station a grenade or a fire must be to keep a grenade try from going there, how often
// the wait looks again, and the longest it waits. A fire throwable that went off at the station (a
// cancel or a death try) burns on, and a puppet sent into it dies before its try begins. The distance
// is the widest fire area of the stock throwables in the theater (the molotov's AreaDamageMaxRadius,
// 260) and a margin of a player's width, so a fire that landed down the lane does not hold the next try.
#define MEASURE_GRENADE_CLEAR 320.0
#define MEASURE_GRENADE_CLEAR_POLL 0.25
#define MEASURE_GRENADE_CLEAR_LIMIT 60.0
// The distance from its station within which a reload-press throw try waits for the grenades and fires
// of the tries before: the whole run of a sprint try (mapgen_magazine.inc), with room to spare.
#define RELOAD_PRESS_CLEAR 2000.0
// The reserve a grenade try gives the puppet of the throwable's ammo type: one throwable, as a kit
// carries it.
#define MEASURE_GRENADE_RESERVE 1

// The throws, in the order of the MEASURE_GRENADE_* numbers above.
char MEASURE_GRENADE_MODES[][] = {"overhand", "overhand_aim", "underhand"};
// In MEASURE_GRENADE_SWITCH order.
char MEASURE_GRENADE_INPUTS[][] = {"switch"};
// The cooks of the overhand throws, in seconds. The game lets go of an overhand throw no sooner than
// 1.81 game seconds after the press (2.14 for the molotov), so a shorter cook is the same throw as no
// cook. Every stock throwable that detonates on a fuse went off 3.19 game seconds or more after the
// press, so this cook still leaves time to throw.
float MEASURE_GRENADE_COOKS[] = {0.0, 2.5};

ConVar g_measureGrenades;
ConVar g_measureFire;
// The planned cook of each grenade try.
float g_tryCook[MEASURE_MAX_TRIES];
// The running grenade try: the game time of the pin pull, of the release and of the detonation (-1
// before each), the puppet's origin at the release, the point of the detonation, the other weapon of
// a cancel try and when its input came, the reserve of the throwable before the input, the first time
// the other weapon could fire, the death, the body's origin, the teammate, its health before and the
// damage it took, whether a live grenade fell and the fire entities before the pin pull.
float g_grenadePinAt = -1.0;
float g_grenadeReleaseAt = -1.0;
float g_grenadeDetonateAt = -1.0;
float g_grenadeReleaseOrigin[3];
float g_grenadePoint[3];
// Whether g_grenadePoint holds where the grenade went off.
bool g_grenadePointKnown = false;
int g_grenadeOther = INVALID_ENT_REFERENCE;
float g_grenadeInputAt = -1.0;
int g_grenadeReserve = -1;
float g_grenadeOtherReadyAt = -1.0;
float g_grenadeDeathAt = -1.0;
float g_grenadeBody[3];
int g_grenadeTeammate = 0;
int g_grenadeTeammateHealth = 0;
int g_grenadeDamage = 0;
bool g_grenadeDropped = false;
int g_grenadeFiresBefore = 0;
// The wait for a clear station: when it began (-1 when no wait runs) and when it looks again.
float g_grenadeClearSince = -1.0;
float g_grenadeClearNext = 0.0;

void GrenadeCreateConVars()
{
    g_measureGrenades = CreateConVar("mapgen_puppet_measure_grenades", "", "Comma-separated throwable classnames whose fuse, cook, cancel and drop on death the measurement takes");
    g_measureFire = CreateConVar("mapgen_puppet_measure_fire", "", "Comma-separated throwable classnames that start a fire; a death try of another throwable logs fire=-1");
}

// Whether `kind` is a grenade try.
bool GrenadeKind(int kind)
{
    return kind == MEASURE_GRENADE || kind == MEASURE_GRENADE_CANCEL || kind == MEASURE_GRENADE_DEATH;
}

void GrenadeAdd(int kind, const float station[3], int input, float cook, const char[] weapon)
{
    int before = g_measureTries;
    MeasureAdd(kind, station, 0, input, weapon);
    if (g_measureTries > before)
    {
        g_tryCook[before] = cook;
    }
}

// The grenade tries of every throwable of mapgen_puppet_measure_grenades, at measure_slide. One step
// for each throwable and kind: the throws (every cook overhand, then overhand_aim and underhand without a cook), the cancels
// and the deaths.
void GrenadeAddTries()
{
    // A wait cut short by a round end starts again.
    g_grenadeClearSince = -1.0;
    float station[3];
    if (!MeasureStation("measure_slide", station))
    {
        return;
    }
    char list[512];
    char weapons[MEASURE_MAX_WEAPONS][64];
    g_measureGrenades.GetString(list, sizeof(list));
    int count = ExplodeString(list, ",", weapons, MEASURE_MAX_WEAPONS, sizeof(weapons[]));
    for (int w = 0; w < count; w++)
    {
        TrimString(weapons[w]);
        if (weapons[w][0] == '\0')
        {
            continue;
        }
        for (int c = 0; c < sizeof(MEASURE_GRENADE_COOKS); c++)
        {
            for (int i = 0; i < MEASURE_GRENADE_TRIES; i++)
            {
                GrenadeAdd(MEASURE_GRENADE, station, MEASURE_GRENADE_OVERHAND, MEASURE_GRENADE_COOKS[c], weapons[w]);
            }
        }
        for (int mode = MEASURE_GRENADE_OVERHAND_AIM; mode <= MEASURE_GRENADE_UNDERHAND; mode++)
        {
            for (int i = 0; i < MEASURE_GRENADE_TRIES; i++)
            {
                GrenadeAdd(MEASURE_GRENADE, station, mode, 0.0, weapons[w]);
            }
        }
        for (int i = 0; i < MEASURE_GRENADE_CANCEL_TRIES; i++)
        {
            GrenadeAdd(MEASURE_GRENADE_CANCEL, station, MEASURE_GRENADE_SWITCH, 0.0, weapons[w]);
        }
        for (int i = 0; i < MEASURE_GRENADE_DEATH_TRIES; i++)
        {
            GrenadeAdd(MEASURE_GRENADE_DEATH, station, 0, 0.0, weapons[w]);
        }
    }
}

// Clears the running grenade try; called when a try starts to act.
void GrenadeReset()
{
    g_grenadePinAt = -1.0;
    g_grenadeReleaseAt = -1.0;
    g_grenadeDetonateAt = -1.0;
    g_grenadePointKnown = false;
    g_grenadeInputAt = -1.0;
    g_grenadeReserve = -1;
    g_grenadeOtherReadyAt = -1.0;
    g_grenadeDeathAt = -1.0;
    g_grenadeTeammate = 0;
    g_grenadeDamage = 0;
    g_grenadeDropped = false;
    g_grenadeFiresBefore = 0;
}

// Gives the puppet MEASURE_GRENADE_RESERVE of the given throwable's ammo type; false when the
// throwable has no ammo type. A throwable has no clip: how many the player carries is its reserve in
// m_iAmmo (tug2's bm2_respawn.sp spends a healthkit the same way), and the game removes a throwable
// whose reserve is 0 before it is drawn. The strip leaves m_iAmmo as it was, so without this only a
// throwable the class kit carried could be drawn, and only until the kit's count was thrown.
bool GrenadeFillReserve(int client, int weapon)
{
    int type = MeasureAmmoType(client, weapon);
    if (type < 0)
    {
        return false;
    }
    SetEntProp(client, Prop_Send, "m_iAmmo", MEASURE_GRENADE_RESERVE, _, type);
    return true;
}

// Gives a cancel try the weapon it switches to: the weapon the puppet began the run with. Called after
// the strip and before the throwable is given; false when there is none.
bool GrenadeGiveOther(int client)
{
    g_grenadeOther = INVALID_ENT_REFERENCE;
    if (g_measureFirst[0] == '\0' || StrEqual(g_measureFirst, "none"))
    {
        return false;
    }
    int weapon = GivePlayerItem(client, g_measureFirst);
    MeasureLogStep(client, g_measureFirst, "give_other", weapon);
    if (weapon == -1)
    {
        return false;
    }
    if (GetEntPropEnt(weapon, Prop_Send, "m_hOwnerEntity") != client)
    {
        EquipPlayerWeapon(client, weapon);
    }
    g_grenadeOther = EntIndexToEntRef(weapon);
    return true;
}

// The measuring puppet's grenade_thrown event: the release of the running try.
void GrenadeThrown(int client)
{
    ReloadPressThrown(client);
    DropThrown(client);
    if (client == 0 || client != g_measureClient || g_measureState != MEASURE_ACT || !GrenadeKind(g_tryKind[g_measureTry]))
    {
        return;
    }
    if (g_grenadeReleaseAt < 0.0)
    {
        g_grenadeReleaseAt = GetGameTime();
        GetClientAbsOrigin(client, g_grenadeReleaseOrigin);
    }
}

// The measuring puppet's grenade_detonate event: the first detonation of the running try. Some
// throwables (the flashbang) send the event with x, y and z all 0, the map's origin, wherever they
// went off. For those the point is the origin of the puppet's grenade entity, and it stays unknown
// when the game has already removed that entity, so no distance is made up from the map's origin.
void GrenadeDetonated(int client, float x, float y, float z)
{
    if (client == 0 || client != g_measureClient || g_measureState != MEASURE_ACT || !GrenadeKind(g_tryKind[g_measureTry]))
    {
        return;
    }
    if (g_grenadeDetonateAt < 0.0)
    {
        g_grenadeDetonateAt = GetGameTime();
        g_grenadePoint[0] = x;
        g_grenadePoint[1] = y;
        g_grenadePoint[2] = z;
        g_grenadePointKnown = true;
        if (x == 0.0 && y == 0.0 && z == 0.0)
        {
            int grenade = GrenadeOwned(client);
            g_grenadePointKnown = grenade != -1;
            if (g_grenadePointKnown)
            {
                GetEntPropVector(grenade, Prop_Send, "m_vecOrigin", g_grenadePoint);
            }
        }
    }
}

// A player_hurt event: the damage the teammate of a death try takes after the death.
void GrenadeHurt(int victim, int damage)
{
    if (victim == 0 || victim != g_grenadeTeammate || g_grenadeDeathAt < 0.0 || g_measureState != MEASURE_ACT)
    {
        return;
    }
    g_grenadeDamage += damage;
}

// Whether `weapon` is in the comma-separated list of `convar`.
bool GrenadeListed(ConVar convar, const char[] weapon)
{
    char list[512];
    char names[MEASURE_MAX_WEAPONS][64];
    convar.GetString(list, sizeof(list));
    int count = ExplodeString(list, ",", names, MEASURE_MAX_WEAPONS, sizeof(names[]));
    for (int i = 0; i < count; i++)
    {
        TrimString(names[i]);
        if (StrEqual(names[i], weapon))
        {
            return true;
        }
    }
    return false;
}

// Whether a classname names a fire.
bool GrenadeFireName(const char[] name)
{
    return StrContains(name, "fire", false) != -1 || StrContains(name, "flame", false) != -1 || StrContains(name, "inferno", false) != -1;
}

// The entities whose classname names a fire.
int GrenadeFires()
{
    int count = 0;
    char name[64];
    for (int entity = MaxClients + 1; entity < GetMaxEntities(); entity++)
    {
        if (!IsValidEntity(entity) || !GetEntityClassname(entity, name, sizeof(name)))
        {
            continue;
        }
        if (GrenadeFireName(name))
        {
            count++;
        }
    }
    return count;
}

// Whether a grenade (a classname that starts with "grenade_", whoever owns it), or a fire unless
// `grenadesOnly`, is within `radius` units of `point`.
bool GrenadeNear(const float point[3], bool grenadesOnly = false, float radius = MEASURE_GRENADE_CLEAR)
{
    char name[64];
    float origin[3];
    for (int entity = MaxClients + 1; entity < GetMaxEntities(); entity++)
    {
        if (!IsValidEntity(entity) || !GetEntityClassname(entity, name, sizeof(name)))
        {
            continue;
        }
        if (StrContains(name, "grenade_") != 0 && (grenadesOnly || !GrenadeFireName(name)))
        {
            continue;
        }
        if (!HasEntProp(entity, Prop_Send, "m_vecOrigin"))
        {
            continue;
        }
        GetEntPropVector(entity, Prop_Send, "m_vecOrigin", origin);
        if (GetVectorDistance(origin, point) <= radius)
        {
            return true;
        }
    }
    return false;
}

// Whether a grenade try, or a reload-press try that throws, must wait before it goes to its station: a
// grenade or a fire of a try before is still near it. A reload-press throw try counts the whole stretch
// its puppet can run (RELOAD_PRESS_CLEAR) as near, so a grenade of the try before cannot kill it. The wait ends when the station is clear or after MEASURE_GRENADE_CLEAR_LIMIT game
// seconds, and a wait that ran writes measure_clear with how long it took, so the burn time is
// measured, not assumed. A puppet that still dies at the station ends its step with the reason died.
bool GrenadeWaitClear(int client, float now)
{
    int t = g_measureTry;
    if (!GrenadeKind(g_tryKind[t]) && !ReloadPressThrows(t))
    {
        return false;
    }
    if (g_grenadeClearSince >= 0.0 && now < g_grenadeClearNext)
    {
        return true;
    }
    bool near = GrenadeNear(g_tryStation[t], false, ReloadPressThrows(t) ? RELOAD_PRESS_CLEAR : MEASURE_GRENADE_CLEAR);
    if (g_grenadeClearSince < 0.0)
    {
        if (!near)
        {
            return false;
        }
        g_grenadeClearSince = now;
    }
    float waited = now - g_grenadeClearSince;
    if (near && waited < MEASURE_GRENADE_CLEAR_LIMIT)
    {
        g_grenadeClearNext = now + MEASURE_GRENADE_CLEAR_POLL;
        return true;
    }
    LogToGame("mapgen_puppet measure_clear uid=%d weapon=%s seconds=%.4f clear=%d",
        GetClientUserId(client), g_tryWeapon[t], waited, !near);
    g_grenadeClearSince = -1.0;
    return false;
}

// An entity whose classname starts with "grenade_" and that belongs to `client`, -1 when there is none.
int GrenadeOwned(int client)
{
    char name[64];
    for (int entity = MaxClients + 1; entity < GetMaxEntities(); entity++)
    {
        if (!IsValidEntity(entity) || !GetEntityClassname(entity, name, sizeof(name)) || StrContains(name, "grenade_") != 0)
        {
            continue;
        }
        if (HasEntProp(entity, Prop_Send, "m_hOwnerEntity") && GetEntPropEnt(entity, Prop_Send, "m_hOwnerEntity") == client
            && HasEntProp(entity, Prop_Send, "m_vecOrigin"))
        {
            return entity;
        }
    }
    return -1;
}

// Whether a live grenade belongs to `client`.
bool GrenadeLive(int client)
{
    return GrenadeOwned(client) != -1;
}

// A living puppet on the team of `client`, other than it; 0 when there is none.
int GrenadeTeammate(int client)
{
    int team = PuppetTeam(client);
    for (int i = 0; i < g_puppetCount; i++)
    {
        int other = g_puppets[i];
        if (other != client && g_puppetTeam[i] == team && IsClientInGame(other) && IsPlayerAlive(other))
        {
            return other;
        }
    }
    return 0;
}

// Seconds for a line: -1 for a time that did not come.
void GrenadeSeconds(float seconds, char[] out, int size)
{
    if (seconds < 0.0)
    {
        strcopy(out, size, "-1");
        return;
    }
    Format(out, size, "%.4f", seconds);
}

// One command of a grenade try that acts.
void GrenadeAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int kind = g_tryKind[g_measureTry];
    if (kind == MEASURE_GRENADE)
    {
        GrenadeThrowAct(client, buttons, now, map, uid);
    }
    else if (kind == MEASURE_GRENADE_CANCEL)
    {
        GrenadeCancelAct(client, buttons, now, map, uid);
    }
    else
    {
        GrenadeDeathAct(client, buttons, now);
    }
}

// The input that makes the throw `mode` (MEASURE_GRENADE_*).
int GrenadeInput(int mode)
{
    if (mode == MEASURE_GRENADE_OVERHAND)
    {
        return INS_ATTACK1;
    }
    return mode == MEASURE_GRENADE_OVERHAND_AIM ? INS_AIM : INS_BIPOD;
}

void GrenadeThrowAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    int input = GrenadeInput(g_tryVariant[t]);
    buttons &= ~(INS_ATTACK1 | INS_AIM | INS_BIPOD);
    if (g_measureStep == 0)
    {
        // The settle sent no throw input, so this press is a rising edge: the pin pull.
        g_grenadePinAt = now;
        // An underhand frag lands near enough to hurt: without full health, the third one kills.
        SetEntityHealth(client, 100);
        buttons |= input;
        g_measureStep = 1;
        return;
    }
    if (g_measureStep == 1)
    {
        if (now - g_grenadePinAt < g_tryCook[t] && g_grenadeReleaseAt < 0.0)
        {
            buttons |= input;
            return;
        }
        // Let go: the game throws.
        g_measureStep = 2;
        g_measureSince = now;
        return;
    }
    if (g_grenadeReleaseAt < 0.0 && now - g_measureSince >= MEASURE_GRENADE_RELEASE_SECONDS)
    {
        MeasureFail(client, "no_release");
        return;
    }
    float watchFrom = g_grenadeReleaseAt >= 0.0 ? g_grenadeReleaseAt : g_measureSince;
    if (g_grenadeDetonateAt < 0.0 && now - watchFrom < MEASURE_GRENADE_WATCH)
    {
        return;
    }
    char release[16], detonate[16], distance[16];
    GrenadeSeconds(g_grenadeReleaseAt < 0.0 ? -1.0 : g_grenadeReleaseAt - g_grenadePinAt, release, sizeof(release));
    GrenadeSeconds(g_grenadeDetonateAt < 0.0 ? -1.0 : g_grenadeDetonateAt - g_grenadePinAt, detonate, sizeof(detonate));
    strcopy(distance, sizeof(distance), "-1");
    if (g_grenadeDetonateAt >= 0.0 && g_grenadePointKnown && g_grenadeReleaseAt >= 0.0)
    {
        float dx = g_grenadePoint[0] - g_grenadeReleaseOrigin[0];
        float dy = g_grenadePoint[1] - g_grenadeReleaseOrigin[1];
        Format(distance, sizeof(distance), "%.1f", SquareRoot(dx * dx + dy * dy));
    }
    LogToGame("mapgen_puppet measure grenade map=%s uid=%d weapon=%s mode=%s cook=%.1f release=%s detonate=%s distance=%s",
        map, uid, g_tryWeapon[t], MEASURE_GRENADE_MODES[g_tryVariant[t]], g_tryCook[t], release, detonate, distance);
    MeasureNext(client);
}

void GrenadeCancelAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    buttons &= ~(INS_ATTACK1 | INS_AIM);
    int other = EntRefToEntIndex(g_grenadeOther);
    if (g_measureStep == 0)
    {
        g_grenadePinAt = now;
        buttons |= INS_ATTACK1;
        g_measureStep = 1;
        return;
    }
    if (g_measureStep == 1)
    {
        // The input keeps the pin out until the switch: letting go would throw.
        buttons |= INS_ATTACK1;
        if (now - g_grenadePinAt < MEASURE_GRENADE_HOLD)
        {
            return;
        }
        int grenade = EntRefToEntIndex(g_measureWeapon);
        g_grenadeReserve = grenade == INVALID_ENT_REFERENCE ? -1 : MeasureReserve(client, grenade);
        g_grenadeInputAt = now;
        MeasureLogStep(client, g_tryWeapon[t], "cancel_switch", MeasureSwitch(client, other));
        g_measureStep = 2;
        return;
    }
    if (g_measureStep == 2)
    {
        buttons |= INS_ATTACK1;
        if (other != INVALID_ENT_REFERENCE && g_grenadeOtherReadyAt < 0.0 && MeasureRackReady(client, other))
        {
            g_grenadeOtherReadyAt = now;
        }
        if (now - g_grenadeInputAt < MEASURE_GRENADE_WATCH && (g_grenadeDetonateAt < 0.0 || g_grenadeOtherReadyAt < 0.0))
        {
            return;
        }
    }
    int grenade = EntRefToEntIndex(g_measureWeapon);
    bool kept = grenade != INVALID_ENT_REFERENCE && GetEntPropEnt(grenade, Prop_Send, "m_hOwnerEntity") == client
        && MeasureReserve(client, grenade) >= g_grenadeReserve;
    char seconds[16];
    GrenadeSeconds(g_grenadeOtherReadyAt < 0.0 ? -1.0 : g_grenadeOtherReadyAt - g_grenadeInputAt, seconds, sizeof(seconds));
    LogToGame("mapgen_puppet measure grenade_cancel map=%s uid=%d weapon=%s input=%s held=%.4f detonated=%d kept=%d seconds=%s",
        map, uid, g_tryWeapon[t], MEASURE_GRENADE_INPUTS[g_tryVariant[t]], g_grenadeInputAt - g_grenadePinAt,
        g_grenadeDetonateAt >= 0.0, kept, seconds);
    MeasureDropOther(client);
    MeasureNext(client);
}

// Removes the other weapon of a cancel try, so the restore gives back a clean one.
void MeasureDropOther(int client)
{
    int other = EntRefToEntIndex(g_grenadeOther);
    g_grenadeOther = INVALID_ENT_REFERENCE;
    if (other != INVALID_ENT_REFERENCE && other > 0)
    {
        RemovePlayerItem(client, other);
        AcceptEntityInput(other, "Kill");
    }
}

void GrenadeDeathAct(int client, int &buttons, float now)
{
    int t = g_measureTry;
    buttons &= ~(INS_ATTACK1 | INS_AIM);
    if (g_measureStep == 0)
    {
        g_grenadeTeammate = GrenadeTeammate(client);
        if (g_grenadeTeammate == 0)
        {
            MeasureFail(client, "no_teammate");
            return;
        }
        float place[3];
        place = g_tryStation[t];
        place[1] += MEASURE_GRENADE_TEAMMATE;
        float still[3] = {0.0, 0.0, 0.0};
        TeleportEntity(g_grenadeTeammate, place, NULL_VECTOR, still);
        g_grenadeTeammateHealth = GetClientHealth(g_grenadeTeammate);
        SetEntityHealth(g_grenadeTeammate, MEASURE_GRENADE_HEALTH);
        g_grenadeFiresBefore = GrenadeFires();
        g_grenadePinAt = now;
        buttons |= INS_ATTACK1;
        g_measureStep = 1;
        return;
    }
    if (g_measureStep != 1)
    {
        return;
    }
    buttons |= INS_ATTACK1;
    if (now - g_grenadePinAt < MEASURE_GRENADE_HOLD)
    {
        return;
    }
    GetClientAbsOrigin(client, g_grenadeBody);
    g_grenadeDeathAt = now;
    g_measureStep = 2;
    ForcePlayerSuicide(client);
    CreateTimer(MEASURE_GRENADE_DROP_SECONDS, Timer_GrenadeDropped, GetClientUserId(client), TIMER_FLAG_NO_MAPCHANGE);
    CreateTimer(MEASURE_GRENADE_WATCH, Timer_GrenadeDeathEnd, GetClientUserId(client), TIMER_FLAG_NO_MAPCHANGE);
}

public Action Timer_GrenadeDropped(Handle timer, int userid)
{
    int client = GetClientOfUserId(userid);
    if (client != 0 && client == g_measureClient && g_grenadeDeathAt >= 0.0 && GrenadeLive(client))
    {
        g_grenadeDropped = true;
    }
    return Plugin_Stop;
}

// The end of a death try: logs its line, puts the teammate's health back and respawns the puppet,
// which then goes on with the next try.
public Action Timer_GrenadeDeathEnd(Handle timer, int userid)
{
    int client = GetClientOfUserId(userid);
    if (client == 0 || client != g_measureClient || g_measureState != MEASURE_ACT || g_tryKind[g_measureTry] != MEASURE_GRENADE_DEATH)
    {
        return Plugin_Stop;
    }
    int t = g_measureTry;
    char map[64];
    GetCurrentMap(map, sizeof(map));
    bool detonated = g_grenadeDetonateAt >= 0.0;
    char offset[16], detonate[16];
    strcopy(offset, sizeof(offset), "-1");
    GrenadeSeconds(detonated ? g_grenadeDetonateAt - g_grenadeDeathAt : -1.0, detonate, sizeof(detonate));
    if (detonated && g_grenadePointKnown)
    {
        float dx = g_grenadePoint[0] - g_grenadeBody[0];
        float dy = g_grenadePoint[1] - g_grenadeBody[1];
        float dz = g_grenadePoint[2] - g_grenadeBody[2];
        Format(offset, sizeof(offset), "%.1f", SquareRoot(dx * dx + dy * dy + dz * dz));
    }
    int fire = -1;
    if (GrenadeListed(g_measureFire, g_tryWeapon[t]))
    {
        // The game's incendiary burns as its own grenade entity, which stays after its detonation
        // (a frag's goes at once), and makes no entity whose classname names a fire.
        bool burning = detonated && GrenadeNear(g_grenadePointKnown ? g_grenadePoint : g_grenadeBody, true);
        fire = GrenadeFires() > g_grenadeFiresBefore || burning ? 1 : 0;
    }
    int damage = -1;
    int teammate = g_grenadeTeammate;
    if (teammate != 0 && IsClientInGame(teammate))
    {
        damage = g_grenadeDamage > MEASURE_GRENADE_HEALTH ? MEASURE_GRENADE_HEALTH : g_grenadeDamage;
        if (IsPlayerAlive(teammate))
        {
            SetEntityHealth(teammate, g_grenadeTeammateHealth);
        }
    }
    LogToGame("mapgen_puppet measure grenade_death map=%s uid=%d weapon=%s held=%.4f dropped=%d offset=%s detonate=%s fire=%d damage=%d",
        map, userid, g_tryWeapon[t], g_grenadeDeathAt - g_grenadePinAt, g_grenadeDropped || detonated, offset, detonate, fire, damage);
    g_grenadeTeammate = 0;
    g_grenadeDeathAt = -1.0;
    if (!IsPlayerAlive(client))
    {
        ForceRespawnPuppet(client);
    }
    MeasureNext(client);
    return Plugin_Stop;
}

// The measuring puppet died, and not by the kill of a death try (a death try kills it once it held the
// armed throwable, and ends from its own timer). For example a cancel try whose switch the game
// refused, so the puppet kept holding the armed throwable, or a fire still burning at the station
// while the next try equips the puppet.
// A dead puppet sends no commands, so neither the try nor its timeout would end and the run would stall.
// The measure_died line names the game's cause, the seconds since the pin pull (a grenade try that
// acts) or since the try began, and whether the throwable went off; then a timer respawns the puppet
// and fails the try with the reason died. The rest of the step is dropped too, except in a step that goes on
// (MeasureGoesOnAfterDeath).
void MeasurePuppetDied(int client, const char[] cause)
{
    if (client == 0 || client != g_measureClient || g_measureState == MEASURE_DONE
        || (g_tryKind[g_measureTry] == MEASURE_GRENADE_DEATH && g_grenadeDeathAt >= 0.0))
    {
        return;
    }
    int t = g_measureTry;
    bool armed = g_measureState == MEASURE_ACT && GrenadeKind(g_tryKind[t]);
    float since = armed && g_grenadePinAt >= 0.0 ? g_grenadePinAt : g_measureSince;
    LogToGame("mapgen_puppet measure_died uid=%d kind=%d weapon=%s cause=%s seconds=%.4f detonated=%d",
        GetClientUserId(client), g_tryKind[t], g_tryWeapon[t], cause, GetGameTime() - since,
        armed && g_grenadeDetonateAt >= 0.0);
    CreateTimer(MEASURE_DEATH_RESPAWN_SECONDS, Timer_MeasureDied, GetClientUserId(client), TIMER_FLAG_NO_MAPCHANGE);
}

// Whether a step of this kind plays its next try after the puppet died in one: its tries do not depend on each
// other, and a stock bot shoots at the puppet in all of them.
bool MeasureGoesOnAfterDeath(int kind)
{
    return kind == MEASURE_STOCK_FIRE || kind == MEASURE_BOT_FIRE;
}

public Action Timer_MeasureDied(Handle timer, int userid)
{
    int client = GetClientOfUserId(userid);
    if (client == 0 || client != g_measureClient || g_measureState == MEASURE_DONE)
    {
        return Plugin_Stop;
    }
    if (!IsPlayerAlive(client))
    {
        ForceRespawnPuppet(client);
    }
    g_stepAbort = !MeasureGoesOnAfterDeath(g_tryKind[g_measureTry]);
    MeasureFail(client, "died");
    return Plugin_Stop;
}
