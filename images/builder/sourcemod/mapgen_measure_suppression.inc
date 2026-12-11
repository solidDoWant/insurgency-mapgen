// The suppression tries of the measurement mode (mapgen_measure.inc): the rise of a player's suppression
// level from one bullet that passes it, how the level falls again, and the spread of a shot at a held
// level, and the sway of a puppet at a held level. The line format is the contract with mapgen.build.measure_suppression
// (docs/dev/puppet-protocol.md, "Measurement lines"). The step is apart from the cache step and uses
// none of its state.
//
// mapgen_puppet_measure_suppression names the weapon that the puppet fires; empty (the default) means no
// suppression tries. One try fires one bullet or, for a spread try, MEASURE_SUPPRESSION_SPREAD_SHOTS
// bullets:
//
// - Rise (path=open): the target, a second living puppet, stands still at measure_damage_target of
//   fixture_measure and faces the shooter. The shooter stands at measure_damage_300 moved east by the
//   try's miss distance and fires one bullet due north, level at the target's eye height. So the bullet's
//   path passes the target's eye at the miss distance (the weapon's spread at 300 units moves it by a few
//   units at most). The line gives the target's level at the press and at the first command after the
//   bullet left. The tries at MEASURE_SUPPRESSION_DECAY_DISTANCE also log a suppress_level line at every
//   command of the target after the bullet until the level is 0 or MEASURE_SUPPRESSION_DECAY_WATCH
//   seconds passed: those are the decay tries.
// - Rise (path=wall): the shooter stands at measure_fire_shooter and fires due east through the
//   fire-control wall. The target stands MEASURE_SUPPRESSION_WALL_BEYOND units east of the wall's far face
//   and MEASURE_SUPPRESSION_WALL_MISS units to the side, so the path after the wall passes its eye at that
//   distance, and the path up to the wall stays more than 64 units (the game's near-miss radius) away.
//   A rise shows that the game tests a bullet again after it passes through a wall.
// - Spread: the shooter stands at measure_reload with the view due east, at the aim wall around it. The
//   plugin holds the shooter's own level at the try's level at each command, and the shooter fires one
//   bullet each MEASURE_SUPPRESSION_SPREAD_GAP seconds, so the recoil of the last one is gone. Each bullet
//   that strikes the aim wall gives one suppress_spread line: the angle between the view and the line
//   from the eye to the point where the bullet struck (the wall's damage position, as in mapgen_bullet.inc).
// - Sway: the shooter stands at measure_reload as in a spread try, with its sights up and its level held
//   at the try's level, and fires nothing. After MEASURE_SUPPRESSION_SIGHTS seconds, each command for
//   MEASURE_SUPPRESSION_SWAY_WATCH seconds gives one suppress_sway line: the sway angle (pitch and yaw)
//   that the game's breathing simulation wrote for the shooter. A puppet's bullets leave along the aim
//   direction that the plugin writes into its user command, so its shots never show the sway; the angle
//   is read from the player instead. The game runs the same breathing code for every player.
//
// - Enemy: the game adds suppression only to players of the other team. The target is the shooter's
//   teammate puppet, so a try sets the target's m_iTeamNum to the other team while it runs and puts it
//   back after (SuppressionRestore); a measure_suppress_setup line gives both teams. The target's health
//   is raised, as in the damage tries, so a bullet that hits it does not kill it.
// - Level: the game keeps the level as a float in the player with no send prop or datamap name. The
//   plugin reads and writes it at SUPPRESSION_LEVEL_OFFSET. Before the first try of the step, it writes
//   MEASURE_SUPPRESSION_PROBE_LEVEL there with no hold time and waits until the value falls, as the
//   game's update does to the level. Another float at that place would not fall by itself, so the try then
//   fails with level_field instead of logging wrong values. Each try first sets the target's level to 0
//   and clears its hold time (SUPPRESSION_HOLD_OFFSET), which other sources than bullets raise.
//
// tug2 has no plugin that reads or sets a player's suppression level: its suppression code
// (gg2_bot_smoke_suppress.sp, gamedata/tug2.games.txt) is about when bots fire to suppress.
//
// server_srv.so, sha256 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483:
// CINSPlayer::GetSuppression 0x2853d0 reads the level at 0x1da8; CINSPlayer::IncrementSuppression
// 0x286b20 writes it at 0x286c24 and adds to the hold time at 0x1db0 (0x286be8 to 0x286bf8);
// CINSPlayer::ResetSuppression 0x2853e0 clears both. CINSPlayer::SimulateBreathing 0x2941d0, which
// CINSPlayer::PreThink calls at 0x684ec3 before UpdateSuppression, reads the level (0x294514) and writes
// the sway angle (pitch, yaw, roll) at SWAY_ANGLE_OFFSET (0x29493c to 0x29494c), with the roll always 0;
// CINSPlayer::GetBreathingAdjust 0x285b30 returns that address. tug2 has no code that reads the sway.

#define SUPPRESSION_LEVEL_OFFSET 0x1da8
#define SUPPRESSION_HOLD_OFFSET 0x1db0
#define SWAY_ANGLE_OFFSET 0x1be8
#define MEASURE_SUPPRESSION_MAX_LEVEL 100.0
#define MEASURE_SUPPRESSION_PROBE_LEVEL 50.0
#define MEASURE_SUPPRESSION_PROBE_SECONDS 2.0
#define MEASURE_SUPPRESSION_HEALTH 10000
#define MEASURE_SUPPRESSION_RISE_TRIES 3
#define MEASURE_SUPPRESSION_DECAY_DISTANCE 16
#define MEASURE_SUPPRESSION_DECAY_WATCH 10.0
#define MEASURE_SUPPRESSION_WALL_MISS 16
#define MEASURE_SUPPRESSION_WALL_BEYOND 64.0
// The far (east) face of the fire-control wall of fixture_measure.
#define MEASURE_SUPPRESSION_WALL_FACE_X -240.0
#define MEASURE_SUPPRESSION_SPREAD_SHOTS 10
#define MEASURE_SUPPRESSION_SPREAD_GAP 0.5
// The seconds of sway that a sway try logs, after its sights come up.
#define MEASURE_SUPPRESSION_SWAY_WATCH 6.0
// A sway angle past this many degrees, or a roll that is not 0, shows that the offset holds another value.
#define MEASURE_SUPPRESSION_SWAY_LIMIT 45.0
// Seconds from the start of a try to its first bullet: the sights come up and the target stands still.
#define MEASURE_SUPPRESSION_SIGHTS 1.0
// The longest wait for a pressed shot to leave the weapon.
#define MEASURE_SUPPRESSION_SHOT_WAIT 2.0
#define MEASURE_SUPPRESSION_SHOOTER "measure_damage_300"
#define MEASURE_SUPPRESSION_TARGET "measure_damage_target"
#define MEASURE_SUPPRESSION_WALL_SHOOTER "measure_fire_shooter"
#define MEASURE_SUPPRESSION_SPREAD_STATION "measure_reload"

// The kinds of try: a rise in the open, a rise through the wall, a spread try and a sway try.
#define MEASURE_SUPPRESSION_OPEN 0
#define MEASURE_SUPPRESSION_WALL 1
#define MEASURE_SUPPRESSION_SPREAD 2
#define MEASURE_SUPPRESSION_SWAY 3
char MEASURE_SUPPRESSION_PATHS[][] = {"open", "wall"};

int MEASURE_SUPPRESSION_DISTANCES[] = {16, 32, 48, 64, 128, 256};
int MEASURE_SUPPRESSION_LEVELS[] = {0, 50, 100};

ConVar g_measureSuppression;
// The running try: its target and the target's own team, the press of its bullet and the clip then,
// the target's level at the press, and when the decay watch began.
int g_suppressionTarget = 0;
int g_suppressionTeam = -1;
float g_suppressionShotAt = -1.0;
int g_suppressionClip = -1;
float g_suppressionBefore = 0.0;
float g_suppressionDecayAt = -1.0;
int g_suppressionShots = 0;
// When the running try's target stood (or the spread try began).
float g_suppressionSince = -1.0;
// Whether the level field passed its probe in this round, and when the probe began.
bool g_suppressionProbed = false;
float g_suppressionProbeAt = -1.0;
// The point that the target stands on in the running try.
float g_suppressionTargetPoint[3];
// The view and the eye of the shooter at the press of the running spread try's last bullet.
float g_suppressionView[3];
float g_suppressionEye[3];
int g_suppressionWall = INVALID_ENT_REFERENCE;

void SuppressionCreateConVars()
{
    g_measureSuppression = CreateConVar("mapgen_puppet_measure_suppression", "",
        "Weapon that the suppression tries fire (empty: no suppression tries)");
}

bool SuppressionKind(int kind)
{
    return kind == MEASURE_SUPPRESSION;
}

// The suppression level of `client`.
float SuppressionLevel(int client)
{
    return GetEntDataFloat(client, SUPPRESSION_LEVEL_OFFSET);
}

// Sets the suppression level of `client` and clears its hold time, so the level falls from there.
void SuppressionSetLevel(int client, float level)
{
    SetEntDataFloat(client, SUPPRESSION_LEVEL_OFFSET, level);
    SetEntDataFloat(client, SUPPRESSION_HOLD_OFFSET, 0.0);
}

// The tries: for each miss distance, MEASURE_SUPPRESSION_RISE_TRIES open tries; the same through the
// wall at MEASURE_SUPPRESSION_WALL_MISS; one spread try and one sway try for each level. A map without the stations has
// none of the tries that need them.
void SuppressionAddTries()
{
    char weapon[64];
    g_measureSuppression.GetString(weapon, sizeof(weapon));
    TrimString(weapon);
    if (weapon[0] == '\0')
    {
        return;
    }
    float station[3];
    float target[3];
    if (MeasureStation(MEASURE_SUPPRESSION_SHOOTER, station) && MeasureStation(MEASURE_SUPPRESSION_TARGET, target))
    {
        for (int d = 0; d < sizeof(MEASURE_SUPPRESSION_DISTANCES); d++)
        {
            float moved[3];
            for (int i = 0; i < 3; i++)
            {
                moved[i] = station[i];
            }
            moved[0] += float(MEASURE_SUPPRESSION_DISTANCES[d]);
            for (int i = 0; i < MEASURE_SUPPRESSION_RISE_TRIES; i++)
            {
                MeasureAdd(MEASURE_SUPPRESSION, moved, MEASURE_SUPPRESSION_DISTANCES[d], MEASURE_SUPPRESSION_OPEN, weapon);
            }
        }
    }
    if (MeasureStation(MEASURE_SUPPRESSION_WALL_SHOOTER, station))
    {
        for (int i = 0; i < MEASURE_SUPPRESSION_RISE_TRIES; i++)
        {
            MeasureAdd(MEASURE_SUPPRESSION, station, MEASURE_SUPPRESSION_WALL_MISS, MEASURE_SUPPRESSION_WALL, weapon);
        }
    }
    if (MeasureStation(MEASURE_SUPPRESSION_SPREAD_STATION, station))
    {
        for (int l = 0; l < sizeof(MEASURE_SUPPRESSION_LEVELS); l++)
        {
            MeasureAdd(MEASURE_SUPPRESSION, station, MEASURE_SUPPRESSION_LEVELS[l], MEASURE_SUPPRESSION_SPREAD, weapon);
        }
        for (int l = 0; l < sizeof(MEASURE_SUPPRESSION_LEVELS); l++)
        {
            MeasureAdd(MEASURE_SUPPRESSION, station, MEASURE_SUPPRESSION_LEVELS[l], MEASURE_SUPPRESSION_SWAY, weapon);
        }
    }
}

// Where the target of try `t` stands: at measure_damage_target for an open try, past the wall and to the
// side of the shooter's line for a wall try. False when the map has no such point.
bool SuppressionTargetPoint(int t, float point[3])
{
    if (g_tryVariant[t] == MEASURE_SUPPRESSION_OPEN)
    {
        return MeasureStation(MEASURE_SUPPRESSION_TARGET, point);
    }
    for (int i = 0; i < 3; i++)
    {
        point[i] = g_tryStation[t][i];
    }
    point[0] = MEASURE_SUPPRESSION_WALL_FACE_X + MEASURE_SUPPRESSION_WALL_BEYOND;
    point[1] += float(g_tryHeight[t]);
    return true;
}

// Stands the target at its point, facing the shooter's station, with no speed.
void SuppressionPlaceTarget()
{
    float toward[3];
    float view[3];
    SubtractVectors(g_tryStation[g_measureTry], g_suppressionTargetPoint, toward);
    toward[2] = 0.0;
    GetVectorAngles(toward, view);
    view[0] = 0.0;
    float still[3] = {0.0, 0.0, 0.0};
    TeleportEntity(g_suppressionTarget, g_suppressionTargetPoint, view, still);
}

// The view of the target in a rise try: toward the shooter. True when `client` is that target.
bool SuppressionTargetView(int client, float angles[3])
{
    if (g_measureState != MEASURE_ACT || !SuppressionKind(g_tryKind[g_measureTry]) || g_suppressionTarget == 0
        || client != g_suppressionTarget)
    {
        return false;
    }
    float toward[3];
    float view[3];
    SubtractVectors(g_tryStation[g_measureTry], g_suppressionTargetPoint, toward);
    toward[2] = 0.0;
    GetVectorAngles(toward, view);
    angles[0] = 0.0;
    angles[1] = view[1];
    return true;
}

// The view of the shooter: level at the target's eye height, due north in an open try and due east in a
// wall or spread try, so a rise try's path runs beside the target at the miss distance.
void SuppressionView(int client, float angles[3])
{
    int t = g_measureTry;
    angles[1] = g_tryVariant[t] == MEASURE_SUPPRESSION_OPEN ? 90.0 : 0.0;
    angles[0] = 0.0;
    if (g_tryVariant[t] == MEASURE_SUPPRESSION_SPREAD || g_tryVariant[t] == MEASURE_SUPPRESSION_SWAY
        || g_suppressionTarget == 0)
    {
        return;
    }
    float eye[3];
    float aim[3];
    GetClientEyePosition(client, eye);
    GetClientEyePosition(g_suppressionTarget, aim);
    float run = g_tryVariant[t] == MEASURE_SUPPRESSION_OPEN ? aim[1] - eye[1] : aim[0] - eye[0];
    if (run > 1.0)
    {
        angles[0] = -RadToDeg(ArcTangent((aim[2] - eye[2]) / run));
    }
}

// Puts the target's team back and its health at a spawn's, after a try.
void SuppressionRestore()
{
    if (g_suppressionTarget != 0 && IsClientInGame(g_suppressionTarget) && g_suppressionTeam != -1)
    {
        SetEntProp(g_suppressionTarget, Prop_Send, "m_iTeamNum", g_suppressionTeam);
        if (IsPlayerAlive(g_suppressionTarget))
        {
            SetEntProp(g_suppressionTarget, Prop_Data, "m_iMaxHealth", 100);
            SetEntityHealth(g_suppressionTarget, 100);
        }
    }
    g_suppressionTarget = 0;
    g_suppressionTeam = -1;
}

// A new round makes the player again: the level field is probed again.
void SuppressionForgetRound()
{
    SuppressionRestore();
    g_suppressionProbed = false;
    g_suppressionProbeAt = -1.0;
    g_suppressionTarget = 0;
    g_suppressionTeam = -1;
}

// Finds the target of a rise try, makes it an enemy of the shooter and stands it at its point. False
// (and the try fails) without one.
bool SuppressionSetTarget(int client, int t)
{
    g_suppressionTarget = GrenadeTeammate(client);
    if (g_suppressionTarget == 0)
    {
        MeasureFail(client, "no_teammate");
        return false;
    }
    if (!SuppressionTargetPoint(t, g_suppressionTargetPoint))
    {
        g_suppressionTarget = 0;
        MeasureFail(client, "no_station");
        return false;
    }
    g_suppressionTeam = GetEntProp(g_suppressionTarget, Prop_Send, "m_iTeamNum");
    int enemy = GetClientTeam(client) == SECURITY_TEAM ? INSURGENT_TEAM : SECURITY_TEAM;
    SetEntProp(g_suppressionTarget, Prop_Send, "m_iTeamNum", enemy);
    SetEntProp(g_suppressionTarget, Prop_Data, "m_iMaxHealth", MEASURE_SUPPRESSION_HEALTH);
    SetEntityHealth(g_suppressionTarget, MEASURE_SUPPRESSION_HEALTH);
    LogToGame("mapgen_puppet measure_suppress_setup uid=%d target=%d shooter_team=%d target_team=%d",
        GetClientUserId(client), GetClientUserId(g_suppressionTarget), GetClientTeam(client),
        GetEntProp(g_suppressionTarget, Prop_Send, "m_iTeamNum"));
    SuppressionPlaceTarget();
    SuppressionSetLevel(g_suppressionTarget, 0.0);
    return true;
}

// Hooks the aim wall's bullet damage for the spread tries, once.
void SuppressionHookWall()
{
    if (EntRefToEntIndex(g_suppressionWall) != INVALID_ENT_REFERENCE)
    {
        return;
    }
    int entity = -1;
    char name[64];
    while ((entity = FindEntityByClassname(entity, "func_breakable")) != -1)
    {
        GetEntPropString(entity, Prop_Data, "m_iName", name, sizeof(name));
        if (StrEqual(name, BULLET_AIM_WALL))
        {
            SDKUnhook(entity, SDKHook_OnTakeDamagePost, SuppressionWallDamage);
            SDKHook(entity, SDKHook_OnTakeDamagePost, SuppressionWallDamage);
            g_suppressionWall = EntIndexToEntRef(entity);
        }
    }
}

// The probe of the level field: false while it runs; fails the try when the value does not fall.
bool SuppressionProbe(int client, float now)
{
    if (g_suppressionProbed)
    {
        return true;
    }
    if (g_suppressionProbeAt < 0.0)
    {
        SuppressionSetLevel(client, MEASURE_SUPPRESSION_PROBE_LEVEL);
        g_suppressionProbeAt = now;
        return false;
    }
    float level = SuppressionLevel(client);
    if (level < 0.0 || level > MEASURE_SUPPRESSION_MAX_LEVEL || now - g_suppressionProbeAt > MEASURE_SUPPRESSION_PROBE_SECONDS)
    {
        LogToGame("mapgen_puppet measure_suppress_probe uid=%d level=%.3f seconds=%.3f", GetClientUserId(client),
            level, now - g_suppressionProbeAt);
        g_suppressionProbeAt = -1.0;
        MeasureFail(client, "level_field");
        return false;
    }
    if (level < MEASURE_SUPPRESSION_PROBE_LEVEL)
    {
        g_suppressionProbed = true;
        SuppressionSetLevel(client, 0.0);
        return true;
    }
    return false;
}

// Clears the running try.
void SuppressionReset()
{
    g_suppressionShotAt = -1.0;
    g_suppressionClip = -1;
    g_suppressionBefore = 0.0;
    g_suppressionDecayAt = -1.0;
    g_suppressionShots = 0;
}

// Presses fire once when the weapon can fire; true when it pressed.
bool SuppressionPress(int &buttons, int weapon, float now)
{
    bool triggerDown = g_measureTriggerDown;
    g_measureTriggerDown = false;
    if (triggerDown || !WeaponReady(weapon) || InReload(weapon))
    {
        return false;
    }
    int clip = MeasureClip(weapon);
    if (clip == 0)
    {
        int size = MeasureMaxClip(weapon);
        if (size > 0)
        {
            SetEntProp(weapon, Prop_Send, "m_iClip1", size);
        }
        return false;
    }
    buttons |= INS_ATTACK1;
    g_measureTriggerDown = true;
    g_suppressionShotAt = now;
    g_suppressionClip = clip;
    return true;
}

// One command of a suppression try.
void SuppressionAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    buttons |= INS_AIM;
    if (!SuppressionProbe(client, now))
    {
        return;
    }
    int weapon = EntRefToEntIndex(g_measureWeapon);
    if (weapon == INVALID_ENT_REFERENCE)
    {
        MeasureFail(client, "weapon_gone");
        return;
    }
    if (g_tryVariant[t] == MEASURE_SUPPRESSION_SPREAD)
    {
        SuppressionSpreadAct(client, buttons, weapon, now);
        return;
    }
    if (g_tryVariant[t] == MEASURE_SUPPRESSION_SWAY)
    {
        SuppressionSwayAct(client, now, map, uid);
        return;
    }
    if (g_measureStep == 0)
    {
        SuppressionReset();
        if (!SuppressionSetTarget(client, t))
        {
            return;
        }
        g_suppressionSince = now;
        g_measureStep = 1;
        return;
    }
    if (!IsClientInGame(g_suppressionTarget) || !IsPlayerAlive(g_suppressionTarget))
    {
        MeasureFail(client, "target_gone");
        return;
    }
    SuppressionPlaceTarget();
    if (g_measureStep == 1)
    {
        // The target waits at level 0 until the press.
        SuppressionSetLevel(g_suppressionTarget, 0.0);
        if (now - g_suppressionSince < MEASURE_SUPPRESSION_SIGHTS)
        {
            return;
        }
        g_suppressionBefore = SuppressionLevel(g_suppressionTarget);
        if (SuppressionPress(buttons, weapon, now))
        {
            g_measureStep = 2;
        }
        return;
    }
    if (g_measureStep == 2)
    {
        if (MeasureClip(weapon) >= g_suppressionClip)
        {
            if (now - g_suppressionShotAt > MEASURE_SUPPRESSION_SHOT_WAIT)
            {
                MeasureFail(client, "not_fired");
            }
            return;
        }
        float after = SuppressionLevel(g_suppressionTarget);
        LogToGame("mapgen_puppet measure suppress map=%s uid=%d weapon=%s path=%s distance=%d before=%.3f after=%.3f",
            map, uid, g_tryWeapon[t], MEASURE_SUPPRESSION_PATHS[g_tryVariant[t]], g_tryHeight[t], g_suppressionBefore, after);
        if (g_tryVariant[t] != MEASURE_SUPPRESSION_OPEN || g_tryHeight[t] != MEASURE_SUPPRESSION_DECAY_DISTANCE)
        {
            SuppressionRestore();
            MeasureNext(client);
            return;
        }
        g_suppressionDecayAt = g_suppressionShotAt;
        g_measureStep = 3;
    }
    // A decay try: the target's level at each command after the bullet, until it is 0.
    float level = SuppressionLevel(g_suppressionTarget);
    LogToGame("mapgen_puppet measure suppress_level map=%s uid=%d try=%d seconds=%.4f level=%.3f", map, uid, t,
        now - g_suppressionDecayAt, level);
    if (level <= 0.0 || now - g_suppressionDecayAt >= MEASURE_SUPPRESSION_DECAY_WATCH)
    {
        SuppressionRestore();
        MeasureNext(client);
    }
}

// One command of a spread try: hold the shooter's level, and fire one bullet each gap.
void SuppressionSpreadAct(int client, int &buttons, int weapon, float now)
{
    int t = g_measureTry;
    SuppressionSetLevel(client, float(g_tryHeight[t]));
    if (g_measureStep == 0)
    {
        SuppressionReset();
        SuppressionHookWall();
        if (EntRefToEntIndex(g_suppressionWall) == INVALID_ENT_REFERENCE)
        {
            MeasureFail(client, "no_aim_wall");
            return;
        }
        g_suppressionSince = now;
        g_measureStep = 1;
        return;
    }
    if (g_suppressionShots >= MEASURE_SUPPRESSION_SPREAD_SHOTS)
    {
        if (now - g_suppressionShotAt >= MEASURE_SUPPRESSION_SPREAD_GAP)
        {
            MeasureNext(client);
        }
        return;
    }
    if (now - g_suppressionSince < MEASURE_SUPPRESSION_SIGHTS
        || (g_suppressionShotAt >= 0.0 && now - g_suppressionShotAt < MEASURE_SUPPRESSION_SPREAD_GAP))
    {
        return;
    }
    GetClientEyePosition(client, g_suppressionEye);
    GetClientEyeAngles(client, g_suppressionView);
    if (SuppressionPress(buttons, weapon, now))
    {
        g_suppressionShots++;
    }
}

// One command of a sway try: hold the shooter's level and, after the sights come up, log its sway angle.
void SuppressionSwayAct(int client, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    SuppressionSetLevel(client, float(g_tryHeight[t]));
    if (g_measureStep == 0)
    {
        SuppressionReset();
        g_suppressionSince = now;
        g_measureStep = 1;
        return;
    }
    float seconds = now - g_suppressionSince - MEASURE_SUPPRESSION_SIGHTS;
    if (seconds < 0.0)
    {
        return;
    }
    float pitch = GetEntDataFloat(client, SWAY_ANGLE_OFFSET);
    float yaw = GetEntDataFloat(client, SWAY_ANGLE_OFFSET + 4);
    float roll = GetEntDataFloat(client, SWAY_ANGLE_OFFSET + 8);
    // A NaN fails every comparison, so the bounds are written to pass only a number inside them.
    if (!(FloatAbs(pitch) <= MEASURE_SUPPRESSION_SWAY_LIMIT) || !(FloatAbs(yaw) <= MEASURE_SUPPRESSION_SWAY_LIMIT)
        || roll != 0.0)
    {
        LogToGame("mapgen_puppet measure_sway_probe uid=%d pitch=%.4f yaw=%.4f roll=%.4f", uid, pitch, yaw, roll);
        MeasureFail(client, "sway_field");
        return;
    }
    LogToGame("mapgen_puppet measure suppress_sway map=%s uid=%d weapon=%s level=%d try=%d seconds=%.4f pitch=%.4f yaw=%.4f",
        map, uid, g_tryWeapon[t], g_tryHeight[t], t, seconds, pitch, yaw);
    if (seconds >= MEASURE_SUPPRESSION_SWAY_WATCH)
    {
        MeasureNext(client);
    }
}

// A bullet of the measuring puppet on the aim wall in a spread try: one suppress_spread line with the
// angle between the view at the press and the line from the eye to the point where it struck.
public void SuppressionWallDamage(int victim, int attacker, int inflictor, float damage, int damagetype, int weapon,
    const float damageForce[3], const float damagePosition[3], int damagecustom)
{
    if ((damagetype & MEASURE_BULLET_DAMAGE) == 0 || attacker != g_measureClient || g_measureState != MEASURE_ACT
        || !SuppressionKind(g_tryKind[g_measureTry]) || g_tryVariant[g_measureTry] != MEASURE_SUPPRESSION_SPREAD
        || g_suppressionShots == 0)
    {
        return;
    }
    float aim[3];
    float struck[3];
    GetAngleVectors(g_suppressionView, aim, NULL_VECTOR, NULL_VECTOR);
    SubtractVectors(damagePosition, g_suppressionEye, struck);
    if (GetVectorLength(struck) < 1.0)
    {
        return;
    }
    NormalizeVector(struck, struck);
    float cosine = GetVectorDotProduct(aim, struck);
    if (cosine > 1.0)
    {
        cosine = 1.0;
    }
    float angle = RadToDeg(ArcCosine(cosine));
    char map[64];
    GetCurrentMap(map, sizeof(map));
    int t = g_measureTry;
    LogToGame("mapgen_puppet measure suppress_spread map=%s uid=%d weapon=%s level=%d angle=%.4f", map,
        GetClientUserId(attacker), g_tryWeapon[t], g_tryHeight[t], angle);
}
