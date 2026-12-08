// The lean tries of the measurement mode (mapgen_measure.inc). The line format is the contract with
// mapgen.build.measure_lean (docs/dev/puppet-protocol.md, "Measurement lines").
//
// The stock bot controller never leans, so these tries check whether a lean pressed in a puppet's user
// command moves the player at all. At measure_jump, facing +x (so +y is to the left), for each stance
// (STANCE_NAMES) and each lean (MEASURE_LEAN_NAMES), the puppet settles in the stance, reads where it is,
// holds the lean button for MEASURE_LEAN_HOLD seconds and reads again. The "none" lean holds no button:
// its changes are the noise of standing still. Each try logs the changes of:
//
// - the eye (GetClientEyePosition);
// - the shot origin: the start that CINSWeapon::FindMuzzle gives with useEyeData false, the call the
//   plugin's line-of-fire check makes (mapgen_bullet.inc); 0 changes and shot=0 without the call or a
//   weapon;
// - the hull centre: the origin plus the middle of the collision mins and maxs;
// - the hitboxes: a ray at eye height from MEASURE_LEAN_REACH units to the left of the eye, toward it,
//   that hits only the puppet (MASK_SHOT reaches the hitboxes); head_dy is the change of the y where it
//   hits, head_hit is 1 when both rays hit, and group the hit group of the second ray (-1 on a miss);
//
// and the lean send props after the hold: m_iLeanType, m_iDesiredLeanType and m_flLean (-1 when the
// player has no such prop). A prone try that cannot take its stance fails with "stance", as the crouch
// and wall tries do, so these tries also check prone pressed from a user command.

#define MEASURE_LEAN_NONE 0
#define MEASURE_LEAN_HOLD 1.5
#define MEASURE_LEAN_REACH 64.0

char MEASURE_LEAN_NAMES[][] = {"none", "left", "right"};

// The readings at the start of the running lean try: eye, shot origin, hull centre and the y where the
// side ray hit the puppet (whether a reading exists is in the flags).
float g_leanEye[3];
float g_leanShot[3];
float g_leanHull[3];
float g_leanHeadY = 0.0;
bool g_leanShotRead = false;
bool g_leanHeadRead = false;

// One lean try for each stance and each lean, at measure_jump.
void LeanAddTries()
{
    float station[3];
    bool found = MeasureStation("measure_jump", station);
    int before = g_measureTries;
    if (found)
    {
        for (int stance = 0; stance < sizeof(STANCE_NAMES); stance++)
        {
            for (int lean = 0; lean < sizeof(MEASURE_LEAN_NAMES); lean++)
            {
                // The stance rides in the try's height, the lean in its input.
                MeasureAdd(MEASURE_LEAN, station, stance, lean, "");
            }
        }
    }
    // Says why a run that names the lean step plans no lean try: no station, or the step not chosen.
    char steps[256];
    g_measureSteps.GetString(steps, sizeof(steps));
    LogToGame("mapgen_puppet lean_plan station=%d chosen=%d added=%d steps=%s", found,
        MeasureStepChosen(MEASURE_STEP_LEAN), g_measureTries - before, steps);
}

// The lean buttons of try `t`.
int LeanButtons(int t)
{
    if (g_tryVariant[t] == 1)
    {
        return INS_LEAN_LEFT;
    }
    if (g_tryVariant[t] == 2)
    {
        return INS_LEAN_RIGHT;
    }
    return 0;
}

bool LeanOnlyPuppet(int entity, int contentsMask, any data)
{
    return entity == data;
}

// The y where a ray at eye height, from the left of the eye toward it, hits the puppet's hitboxes, and
// the hit group it hit; false on a miss.
bool LeanHead(int client, const float eye[3], float &y, int &group)
{
    float start[3];
    start = eye;
    start[1] += MEASURE_LEAN_REACH;
    float end[3];
    end = eye;
    end[1] -= MEASURE_LEAN_REACH;
    TR_TraceRayFilter(start, end, MASK_SHOT, RayType_EndPoint, LeanOnlyPuppet, client);
    if (!TR_DidHit() || TR_GetEntityIndex() != client)
    {
        group = -1;
        return false;
    }
    float hit[3];
    TR_GetEndPosition(hit);
    y = hit[1];
    group = TR_GetHitGroup();
    return true;
}

// The start of the shot from CINSWeapon::FindMuzzle without eye data; false without the call or a weapon.
bool LeanShot(int client, float start[3])
{
    int weapon = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (g_findMuzzle == null || weapon <= MaxClients || !IsValidEntity(weapon))
    {
        return false;
    }
    float direction[3];
    SDKCall(g_findMuzzle, weapon, start, direction, false);
    return true;
}

void LeanHull(int client, float centre[3])
{
    float origin[3];
    float mins[3];
    float maxs[3];
    GetClientAbsOrigin(client, origin);
    GetClientMins(client, mins);
    GetClientMaxs(client, maxs);
    for (int i = 0; i < 3; i++)
    {
        centre[i] = origin[i] + (mins[i] + maxs[i]) / 2.0;
    }
}

// An integer send prop of the player, -1 when it has none.
int LeanIntProp(int client, const char[] name)
{
    return HasEntProp(client, Prop_Send, name) ? GetEntProp(client, Prop_Send, name) : -1;
}

// A lean try: reads the player at the start, holds the lean, and reads and logs the changes.
void LeanAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    int stance = g_tryHeight[t];
    buttons |= LadderStanceButtons(client, t);
    if (GetEntProp(client, Prop_Send, "m_iCurrentStance") != stance)
    {
        MeasureFail(client, "stance");
        return;
    }
    int group = -1;
    if (g_measureStep == 0)
    {
        GetClientEyePosition(client, g_leanEye);
        g_leanShotRead = LeanShot(client, g_leanShot);
        LeanHull(client, g_leanHull);
        g_leanHeadRead = LeanHead(client, g_leanEye, g_leanHeadY, group);
        g_measureSince = now;
        g_measureStep = 1;
    }
    buttons |= LeanButtons(t);
    if (now - g_measureSince < MEASURE_LEAN_HOLD)
    {
        return;
    }
    float eye[3];
    float shot[3];
    float hull[3];
    float headY = 0.0;
    GetClientEyePosition(client, eye);
    bool shotRead = g_leanShotRead && LeanShot(client, shot);
    LeanHull(client, hull);
    bool headRead = LeanHead(client, eye, headY, group) && g_leanHeadRead;
    float lean = HasEntProp(client, Prop_Send, "m_flLean") ? GetEntPropFloat(client, Prop_Send, "m_flLean") : -1.0;
    LogToGame("mapgen_puppet measure lean map=%s uid=%d stance=%d lean=%s eye_dx=%.2f eye_dy=%.2f eye_dz=%.2f shot=%d shot_dx=%.2f shot_dy=%.2f shot_dz=%.2f hull_dx=%.2f hull_dy=%.2f head_hit=%d head_dy=%.2f group=%d lean_type=%d desired=%d amount=%.3f",
        map, uid, stance, MEASURE_LEAN_NAMES[g_tryVariant[t]],
        eye[0] - g_leanEye[0], eye[1] - g_leanEye[1], eye[2] - g_leanEye[2],
        shotRead ? 1 : 0, shotRead ? shot[0] - g_leanShot[0] : 0.0, shotRead ? shot[1] - g_leanShot[1] : 0.0,
        shotRead ? shot[2] - g_leanShot[2] : 0.0,
        hull[0] - g_leanHull[0], hull[1] - g_leanHull[1],
        headRead ? 1 : 0, headRead ? headY - g_leanHeadY : 0.0, group,
        LeanIntProp(client, "m_iLeanType"), LeanIntProp(client, "m_iDesiredLeanType"), lean);
    MeasureNext(client);
}
