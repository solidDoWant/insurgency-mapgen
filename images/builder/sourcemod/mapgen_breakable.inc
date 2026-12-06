// The breakable tries of the measurement mode (mapgen_measure.inc). The line format is the contract with
// mapgen.build.measure (docs/dev/puppet-protocol.md, "Measurement lines").
//
// The breakables are the func_breakable and func_breakable_surf entities of the map that have a station
// measure_<name> facing them and a point_template <name>_template that keeps them (fixture_measure,
// tests/fixtures/src). Each breakable is tried MEASURE_BREAK_TRIES times with each cause, bullets first.
// Every try begins at a new breakable: the plugin kills every entity of that name and sends the template
// "ForceSpawn", so a breakable that broke in the try before stands again. The try settles only once the
// new breakable is found, and reads its health (m_iHealth) then.
//
// - bullet: the puppet holds the run's first weapon at the station, aims at the centre of the breakable
//   and taps the trigger each time the weapon can fire, MEASURE_BREAK_ROUNDS shots at most.
// - explosive: the plugin deals the breakable blast damage (DMG_BLAST, the damage of a grenade's
//   explosion, through SDKHooks_TakeDamage as mapgen_cache.inc does for a cache) in steps of
//   MEASURE_BREAK_BLAST_STEP, one step per command, up to MEASURE_BREAK_BLAST_LIMIT. The steps find
//   the damage at which it breaks, which one thrown grenade, whose damage depends on where it lands,
//   would not. Its line names the weapon MEASURE_BREAK_BLAST_WEAPON.
//
// The damage is the sum of what the breakable took of the try's cause from the puppet, as SDKHooks
// passes it to OnTakeDamagePost. The breakable broke when it is gone, its health is 0 or less, or it is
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

// The breakable tries of every breakable with a station and a template: the bullet tries with `weapon`
// (none when it is empty), then the explosive tries.
void BreakAddTries(const char[] weapon)
{
    char name[64];
    char station[96];
    char template[96];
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
                Format(station, sizeof(station), "measure_%s", name);
                Format(template, sizeof(template), "%s_template", name);
                if (name[0] == '\0' || !MeasureStation(station, origin) || DoorFind("point_template", template) == -1)
                {
                    continue;
                }
                for (int i = 0; i < MEASURE_BREAK_TRIES; i++)
                {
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

// Kills the breakable of try `t` and spawns it again from its template; false (and the try failed)
// without the template.
bool BreakPrepare(int client, int t)
{
    char template[96];
    Format(template, sizeof(template), "%s_template", g_tryBreak[t]);
    int spawner = DoorFind("point_template", template);
    if (spawner == -1)
    {
        MeasureFail(client, "no_template");
        return false;
    }
    int entity = -1;
    char name[64];
    while ((entity = FindEntityByClassname(entity, g_tryBreakClass[t])) != -1)
    {
        GetEntPropString(entity, Prop_Data, "m_iName", name, sizeof(name));
        if (StrEqual(name, g_tryBreak[t]))
        {
            AcceptEntityInput(entity, "Kill");
        }
    }
    AcceptEntityInput(spawner, "ForceSpawn");
    g_break = INVALID_ENT_REFERENCE;
    g_breakHealth = -1;
    g_breakDamage = 0.0;
    return true;
}

// Whether the new breakable of the running try stands; the first time it is found, the plugin reads its
// health and centre and hooks its damage. The killed one is gone once the frame of the kill ended, long
// before the settle ends.
bool BreakFound()
{
    if (EntRefToEntIndex(g_break) != INVALID_ENT_REFERENCE)
    {
        return true;
    }
    int t = g_measureTry;
    int entity = DoorFind(g_tryBreakClass[t], g_tryBreak[t]);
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
    SDKUnhook(entity, SDKHook_OnTakeDamagePost, BreakDamage);
    SDKHook(entity, SDKHook_OnTakeDamagePost, BreakDamage);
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
        SDKHooks_TakeDamage(EntRefToEntIndex(g_break), client, client, MEASURE_BREAK_BLAST_STEP, DMG_BLAST);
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

// Damage of the try's cause that the measuring puppet dealt to the running try's breakable.
public void BreakDamage(int victim, int attacker, int inflictor, float damage, int damagetype, int weapon,
    const float damageForce[3], const float damagePosition[3], int damagecustom)
{
    if (attacker != g_measureClient || g_measureState != MEASURE_ACT)
    {
        return;
    }
    int t = g_measureTry;
    if (!BreakKind(g_tryKind[t]) || EntRefToEntIndex(g_break) != victim)
    {
        return;
    }
    int wanted = g_tryVariant[t] == MEASURE_BREAK_BULLET ? MEASURE_BULLET_DAMAGE : DMG_BLAST;
    if ((damagetype & wanted) == 0)
    {
        return;
    }
    g_breakDamage += damage;
}
