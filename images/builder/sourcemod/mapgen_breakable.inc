// The breakable tries of the measurement mode (mapgen_measure.inc). The line format is the contract with
// mapgen.build.measure (docs/dev/puppet-protocol.md, "Measurement lines").
//
// The breakables are the func_breakable and func_breakable_surf entities of the map that have stations
// measure_<name>_<n> facing them (fixture_measure, tests/fixtures/src). Each name is tried
// MEASURE_BREAK_TRIES times with each cause, bullets first, and every try has its own copy of the
// breakable: try n of the name (counted from 1 over both causes) stands at station measure_<name>_<n> and
// breaks the copy of that name nearest the station. A try without its station does not run. The map
// holds one copy per try because the game's server exits when a point_template spawns a breakable
// again ("ForceSpawn"). The try reads the copy's health (m_iHealth) when it settles.
//
// - bullet: the puppet holds the run's first weapon at the station, aims at the centre of the breakable
//   and taps the trigger each time the weapon can fire, MEASURE_BREAK_ROUNDS shots at most.
// - explosive: the plugin deals the breakable blast damage (DMG_BLAST, the damage of a grenade's
//   explosion, through SDKHooks_TakeDamage as mapgen_cache.inc does for a cache, but without its default
//   bypass of the damage hooks, so the try sees the damage) in steps of MEASURE_BREAK_BLAST_STEP, one
//   step per command, up to MEASURE_BREAK_BLAST_LIMIT. The steps find
//   the damage at which it breaks, which one thrown grenade, whose damage depends on where it lands,
//   would not. Its line names the weapon MEASURE_BREAK_BLAST_WEAPON.
//
// The damage is the sum of the damage of the try's cause that the puppet dealt the breakable, read before
// the game applies it: the hit that breaks a func_breakable never reaches OnTakeDamagePost. Bullet damage
// is read where a bullet hits, in TraceAttackPost, because a func_breakable_surf breaks its pane in
// TraceAttack and passes no damage on to OnTakeDamage. Blast damage is read in OnTakeDamage. The game can
// take less health than the damage dealt: a bullet of 98 takes 48 health from the fixture's crate. The
// breakable broke when it is gone, its health is 0 or less, or it is
// a func_breakable_surf whose m_bIsBroken is set. The try ends when it broke, at the limit of its cause,
// or after MEASURE_BREAK_SECONDS, and writes its breakable line.
//
// tug2 has no plugin that breaks or measures breakables: nothing here is taken from it.

#define MEASURE_BREAK_BULLET 0
#define MEASURE_BREAK_EXPLOSIVE 1
#define MEASURE_BREAK_TRIES 2
#define MEASURE_BREAK_ROUNDS 10
#define MEASURE_BREAK_BLAST_STEP 1.0
#define MEASURE_BREAK_BLAST_LIMIT 1000.0
// The longest a try watches: the blast limit is about 1,000 commands, 15 game seconds at 66 a second.
#define MEASURE_BREAK_SECONDS 25.0
#define MEASURE_BREAK_BLAST_WEAPON "blast"

// In MEASURE_BREAK_BULLET, MEASURE_BREAK_EXPLOSIVE order.
char MEASURE_BREAK_CAUSES[][] = {"bullet", "explosive"};
// The breakable classes, in the order the tries take them.
char MEASURE_BREAK_CLASSES[][] = {"func_breakable", "func_breakable_surf"};

// The breakable of each breakable try and its class.
char g_tryBreak[MEASURE_MAX_TRIES][64];
char g_tryBreakClass[MEASURE_MAX_TRIES][32];
// The running breakable try: the breakable once found, its health then (-1 without one), the damage it
// took and the point the puppet aims at.
int g_break = INVALID_ENT_REFERENCE;
int g_breakHealth = -1;
float g_breakDamage = 0.0;
float g_breakAim[3];

// Whether `kind` is a breakable try.
bool BreakKind(int kind)
{
    return kind == MEASURE_BREAK;
}

// Whether try `t` is a breakable try that the puppet fires a weapon in.
bool BreakGivesWeapon(int t)
{
    return g_tryKind[t] == MEASURE_BREAK && g_tryVariant[t] == MEASURE_BREAK_BULLET;
}

// The breakable tries of every breakable name with stations: the bullet tries with `weapon` (none when it
// is empty), then the explosive tries.
void BreakAddTries(const char[] weapon)
{
    char name[64];
    char station[96];
    float origin[3];
    for (int cause = MEASURE_BREAK_BULLET; cause <= MEASURE_BREAK_EXPLOSIVE; cause++)
    {
        if (cause == MEASURE_BREAK_BULLET && weapon[0] == '\0')
        {
            continue;
        }
        for (int c = 0; c < sizeof(MEASURE_BREAK_CLASSES); c++)
        {
            int entity = -1;
            while ((entity = FindEntityByClassname(entity, MEASURE_BREAK_CLASSES[c])) != -1)
            {
                GetEntPropString(entity, Prop_Data, "m_iName", name, sizeof(name));
                if (name[0] == '\0' || BreakNameBefore(MEASURE_BREAK_CLASSES[c], name, entity))
                {
                    continue;
                }
                for (int i = 0; i < MEASURE_BREAK_TRIES; i++)
                {
                    Format(station, sizeof(station), "measure_%s_%d", name, cause * MEASURE_BREAK_TRIES + i + 1);
                    if (!MeasureStation(station, origin))
                    {
                        continue;
                    }
                    int before = g_measureTries;
                    MeasureAdd(MEASURE_BREAK, origin, 0, cause, cause == MEASURE_BREAK_BULLET ? weapon : MEASURE_BREAK_BLAST_WEAPON);
                    if (g_measureTries > before)
                    {
                        strcopy(g_tryBreak[before], sizeof(g_tryBreak[]), name);
                        strcopy(g_tryBreakClass[before], sizeof(g_tryBreakClass[]), MEASURE_BREAK_CLASSES[c]);
                    }
                }
            }
        }
    }
}

// Whether an entity of `classname` named `name` comes before `entity`, so the name's tries are added once.
bool BreakNameBefore(const char[] classname, const char[] name, int entity)
{
    int other = -1;
    char found[64];
    while ((other = FindEntityByClassname(other, classname)) != -1 && other < entity)
    {
        GetEntPropString(other, Prop_Data, "m_iName", found, sizeof(found));
        if (StrEqual(found, name))
        {
            return true;
        }
    }
    return false;
}

// Clears the running breakable try, whose copy the settle finds.
void BreakPrepare()
{
    g_break = INVALID_ENT_REFERENCE;
    g_breakHealth = -1;
    g_breakDamage = 0.0;
}

// The copy of the running try's breakable nearest its station; -1 when none stands.
int BreakNearest()
{
    int t = g_measureTry;
    int best = -1;
    float bestDistance = 0.0;
    int entity = -1;
    char name[64];
    float origin[3];
    float mins[3];
    float maxs[3];
    float centre[3];
    while ((entity = FindEntityByClassname(entity, g_tryBreakClass[t])) != -1)
    {
        GetEntPropString(entity, Prop_Data, "m_iName", name, sizeof(name));
        if (!StrEqual(name, g_tryBreak[t]))
        {
            continue;
        }
        GetEntPropVector(entity, Prop_Data, "m_vecAbsOrigin", origin);
        GetEntPropVector(entity, Prop_Send, "m_vecMins", mins);
        GetEntPropVector(entity, Prop_Send, "m_vecMaxs", maxs);
        for (int i = 0; i < 3; i++)
        {
            centre[i] = origin[i] + (mins[i] + maxs[i]) / 2.0;
        }
        float distance = GetVectorDistance(centre, g_tryStation[t]);
        if (best == -1 || distance < bestDistance)
        {
            best = entity;
            bestDistance = distance;
        }
    }
    return best;
}

// Whether the copy of the running try stands; the first time it is found, the plugin reads its health and
// centre and hooks its damage.
bool BreakFound()
{
    if (EntRefToEntIndex(g_break) != INVALID_ENT_REFERENCE)
    {
        return true;
    }
    int entity = BreakNearest();
    if (entity == -1)
    {
        return false;
    }
    float origin[3];
    float mins[3];
    float maxs[3];
    GetEntPropVector(entity, Prop_Data, "m_vecAbsOrigin", origin);
    GetEntPropVector(entity, Prop_Send, "m_vecMins", mins);
    GetEntPropVector(entity, Prop_Send, "m_vecMaxs", maxs);
    for (int i = 0; i < 3; i++)
    {
        g_breakAim[i] = origin[i] + (mins[i] + maxs[i]) / 2.0;
    }
    g_breakHealth = HasEntProp(entity, Prop_Data, "m_iHealth") ? GetEntProp(entity, Prop_Data, "m_iHealth") : -1;
    g_break = EntIndexToEntRef(entity);
    SDKUnhook(entity, SDKHook_TraceAttackPost, BreakBulletDamage);
    SDKHook(entity, SDKHook_TraceAttackPost, BreakBulletDamage);
    SDKUnhook(entity, SDKHook_OnTakeDamage, BreakBlastDamage);
    SDKHook(entity, SDKHook_OnTakeDamage, BreakBlastDamage);
    return true;
}

// Whether the running try's breakable broke.
bool BreakBroken()
{
    int entity = EntRefToEntIndex(g_break);
    if (entity == INVALID_ENT_REFERENCE)
    {
        return true;
    }
    if (HasEntProp(entity, Prop_Send, "m_bIsBroken") && GetEntProp(entity, Prop_Send, "m_bIsBroken") != 0)
    {
        return true;
    }
    return HasEntProp(entity, Prop_Data, "m_iHealth") && GetEntProp(entity, Prop_Data, "m_iHealth") <= 0;
}

// The view of a command of a breakable try: from the eye toward the centre of the breakable, once found.
void BreakView(int client, float angles[3])
{
    if (EntRefToEntIndex(g_break) == INVALID_ENT_REFERENCE)
    {
        return;
    }
    float eye[3];
    float toward[3];
    float view[3];
    GetClientEyePosition(client, eye);
    SubtractVectors(g_breakAim, eye, toward);
    GetVectorAngles(toward, view);
    if (view[0] > 180.0)
    {
        view[0] -= 360.0;
    }
    angles[0] = view[0];
    angles[1] = view[1];
}

// One command of a breakable try.
void BreakAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    if (BreakBroken())
    {
        BreakLog(map, uid, true);
        MeasureNext(client);
        return;
    }
    if (now - g_measureSince >= MEASURE_BREAK_SECONDS)
    {
        BreakLog(map, uid, false);
        MeasureNext(client);
        return;
    }
    if (g_tryVariant[t] == MEASURE_BREAK_EXPLOSIVE)
    {
        if (g_breakDamage >= MEASURE_BREAK_BLAST_LIMIT)
        {
            BreakLog(map, uid, false);
            MeasureNext(client);
            return;
        }
        SDKHooks_TakeDamage(EntRefToEntIndex(g_break), client, client, MEASURE_BREAK_BLAST_STEP, DMG_BLAST, -1,
            NULL_VECTOR, NULL_VECTOR, false);
        return;
    }
    int weapon = EntRefToEntIndex(g_measureWeapon);
    if (weapon == INVALID_ENT_REFERENCE)
    {
        MeasureFail(client, "weapon_gone");
        return;
    }
    int clip = MeasureClip(weapon);
    if (clip >= 0 && clip < g_measureLastClip)
    {
        g_measureShots += g_measureLastClip - clip;
    }
    g_measureLastClip = clip;
    if (g_measureShots >= MEASURE_BREAK_ROUNDS || clip == 0)
    {
        BreakLog(map, uid, false);
        MeasureNext(client);
        return;
    }
    // Each press is a rising edge: the trigger is let go for a command after each tap.
    bool triggerDown = g_measureTriggerDown;
    g_measureTriggerDown = false;
    if (!triggerDown && WeaponReady(weapon) && !InReload(weapon))
    {
        buttons |= INS_ATTACK1;
        g_measureTriggerDown = true;
    }
}

void BreakLog(const char[] map, int uid, bool broke)
{
    int t = g_measureTry;
    LogToGame("mapgen_puppet measure breakable map=%s uid=%d target=%s class=%s cause=%s weapon=%s health=%d damage=%d broke=%d",
        map, uid, g_tryBreak[t], g_tryBreakClass[t], MEASURE_BREAK_CAUSES[g_tryVariant[t]], g_tryWeapon[t], g_breakHealth,
        RoundToNearest(g_breakDamage), broke ? 1 : 0);
}

// Bullet damage of a bullet try that the measuring puppet dealt to the running try's breakable.
public void BreakBulletDamage(int victim, int attacker, int inflictor, float damage, int damagetype, int ammotype,
    int hitbox, int hitgroup)
{
    BreakCount(victim, attacker, damage, damagetype, MEASURE_BREAK_BULLET, MEASURE_BULLET_DAMAGE);
}

// Blast damage of an explosive try that the measuring puppet dealt to the running try's breakable.
public Action BreakBlastDamage(int victim, int &attacker, int &inflictor, float &damage, int &damagetype)
{
    BreakCount(victim, attacker, damage, damagetype, MEASURE_BREAK_EXPLOSIVE, DMG_BLAST);
    return Plugin_Continue;
}

// Adds `damage` to the running try when the puppet dealt it to the try's breakable, the try's cause is
// `cause` and the damage is of type `wanted`.
void BreakCount(int victim, int attacker, float damage, int damagetype, int cause, int wanted)
{
    if (attacker != g_measureClient || g_measureState != MEASURE_ACT)
    {
        return;
    }
    int t = g_measureTry;
    if (!BreakKind(g_tryKind[t]) || g_tryVariant[t] != cause || EntRefToEntIndex(g_break) != victim)
    {
        return;
    }
    if ((damagetype & wanted) == 0)
    {
        return;
    }
    g_breakDamage += damage;
}
