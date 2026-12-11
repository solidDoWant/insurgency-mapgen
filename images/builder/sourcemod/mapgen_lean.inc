// The lean tries of the measurement mode (mapgen_measure.inc). The line format is the contract with
// mapgen.build.measure_lean (docs/dev/puppet-protocol.md, "Measurement lines").
//
// The stock bot controller never leans, so these tries check whether a lean pressed in a puppet's user
// command moves the player at all. At measure_jump, facing +x (so +y is to the left), for each stance
// (STANCE_NAMES) and each lean (MEASURE_LEAN_NAMES), the puppet settles in the stance, reads where it is,
// holds the lean button until m_flLean reaches a full lean (at most MEASURE_LEAN_HOLD seconds), holds it
// MEASURE_LEAN_AFTER seconds more so the model's pose follows, and reads again. The "none" lean holds no
// button for MEASURE_LEAN_HOLD seconds: its changes are the noise of standing still. Each try logs the
// changes of:
//
// - the eye (GetClientEyePosition). CINSPlayer::EyePosition adds no lean, so this stays put while the
//   player leans; it is the base the leaned positions are measured from;
// - the shot origin: the start that CINSWeapon::FindMuzzle gives with useEyeData true. That path is
//   CINSPlayer::CalculateMuzzleEyeData, the eye plus CINSPlayer::CalcPlayerLean, the same lean that
//   CINSWeaponBallistic::FireBullet adds to a bullet's start through CalcThirdPersonMuzzleData
//   (server_srv.so, sha256 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483: FindMuzzle
//   0x2f8120, CalculateMuzzleEyeData 0x290ab0, CalcThirdPersonMuzzleData 0x2909b0, CalcPlayerLean
//   0x290130). With useEyeData false FindMuzzle reads the model's muzzle, which a lean does not move.
//   0 changes and shot=0 without the call or a weapon;
// - the hull centre: the origin plus the middle of the collision mins and maxs;
// - the head hitbox: a grid of rays across the player's head height (LeanHead) that hit only the puppet
//   (MASK_SHOT reaches the hitboxes) and count only head hits; head_dy is the change of the middle of the
//   head's extent in y, head_hit is 1 when both readings found the head, and group is the hit group the
//   readings counted (HITGROUP_HEAD) or -1 when the second reading found no head;
//
// and the lean send props at the reading: m_iLeanType, m_iDesiredLeanType and m_flLean (-1 when the
// player has no such prop). A lean_held line before it gives the seconds from the first lean press to the
// reading, and a lean_ticks line the game ticks from the press until m_flLean last changed, which is how
// long a full lean takes (-1 without the prop). A prone try
// that cannot take its stance fails with "stance", as the crouch and wall tries do, so these tries also
// check prone pressed from a user command. A prone player that shows no lean state while the button is
// held is a result (the game does not lean prone), not a failure.

#define MEASURE_LEAN_NONE 0
#define MEASURE_LEAN_HOLD 3.0
#define MEASURE_LEAN_AFTER 0.25
#define MEASURE_LEAN_FULL 0.999
#define MEASURE_LEAN_REACH 64.0
// The head scan: rays along y from MEASURE_LEAN_REACH to either side, every MEASURE_LEAN_STEP units
// from MEASURE_LEAN_SCAN_X behind to in front of the eye and from MEASURE_LEAN_SCAN_LOW below to
// MEASURE_LEAN_SCAN_HIGH above it.
#define MEASURE_LEAN_STEP 2.0
#define MEASURE_LEAN_SCAN_X 12.0
#define MEASURE_LEAN_SCAN_LOW 16.0
#define MEASURE_LEAN_SCAN_HIGH 8.0
// As in the Source SDK's shareddefs.h.
#define LEAN_HITGROUP_HEAD 1

char MEASURE_LEAN_NAMES[][] = {"none", "left", "right"};

// The readings at the start of the running lean try: eye, shot origin, hull centre and the y where the
// side ray hit the puppet (whether a reading exists is in the flags).
float g_leanEye[3];
float g_leanShot[3];
float g_leanHull[3];
float g_leanHeadY = 0.0;
bool g_leanShotRead = false;
bool g_leanHeadRead = false;
// When the lean reached its full amount in the running try, or -1.0 before.
float g_leanFullAt = -1.0;
// The game tick of the lean press in the running try, the m_flLean of the last command and the tick of the
// last command that saw m_flLean change.
int g_leanPressTick = 0;
float g_leanLast = 0.0;
int g_leanChangeTick = 0;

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

// Where a ray along y from `from` toward the other side first hits the puppet, when it hits the head.
bool LeanHeadRay(int client, const float from[3], float side, float &y)
{
    float start[3];
    start = from;
    start[1] += side * MEASURE_LEAN_REACH;
    float end[3];
    end = from;
    end[1] -= side * MEASURE_LEAN_REACH;
    TR_TraceRayFilter(start, end, MASK_SHOT, RayType_EndPoint, LeanOnlyPuppet, client);
    if (!TR_DidHit() || TR_GetEntityIndex() != client || TR_GetHitGroup() != LEAN_HITGROUP_HEAD)
    {
        return false;
    }
    float hit[3];
    TR_GetEndPosition(hit);
    y = hit[1];
    return true;
}

// The middle in y of the puppet's head hitbox: over a grid of rays around the eye, the mean of the
// middles between where a ray from the left and a ray from the right first hit the head. A single ray
// at eye height misses the head, which sits off the eye. False when no pair of rays hit the head;
// `group` is then -1, else LEAN_HITGROUP_HEAD.
bool LeanHead(int client, const float eye[3], float &y, int &group)
{
    float sum = 0.0;
    int hits = 0;
    float from[3];
    for (float dx = -MEASURE_LEAN_SCAN_X; dx <= MEASURE_LEAN_SCAN_X; dx += MEASURE_LEAN_STEP)
    {
        for (float dz = -MEASURE_LEAN_SCAN_LOW; dz <= MEASURE_LEAN_SCAN_HIGH; dz += MEASURE_LEAN_STEP)
        {
            from[0] = eye[0] + dx;
            from[1] = eye[1];
            from[2] = eye[2] + dz;
            float left = 0.0;
            float right = 0.0;
            if (LeanHeadRay(client, from, 1.0, left) && LeanHeadRay(client, from, -1.0, right))
            {
                sum += (left + right) / 2.0;
                hits++;
            }
        }
    }
    if (hits == 0)
    {
        group = -1;
        return false;
    }
    y = sum / float(hits);
    group = LEAN_HITGROUP_HEAD;
    return true;
}

// The start of the shot from CINSWeapon::FindMuzzle with eye data, which adds the lean; false without
// the call or a weapon.
bool LeanShot(int client, float start[3])
{
    int weapon = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (g_findMuzzle == null || weapon <= MaxClients || !IsValidEntity(weapon))
    {
        return false;
    }
    float direction[3];
    SDKCall(g_findMuzzle, weapon, start, direction, true);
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
        g_leanFullAt = -1.0;
        g_measureStep = 1;
        g_leanPressTick = GetGameTickCount();
        g_leanChangeTick = g_leanPressTick;
        g_leanLast = HasEntProp(client, Prop_Send, "m_flLean") ? GetEntPropFloat(client, Prop_Send, "m_flLean") : -1.0;
    }
    buttons |= LeanButtons(t);
    bool timed = HasEntProp(client, Prop_Send, "m_flLean");
    float lean = timed ? GetEntPropFloat(client, Prop_Send, "m_flLean") : -1.0;
    // A command sees the state the commands before it left, so the change seen here happened by this tick.
    if (lean != g_leanLast)
    {
        g_leanLast = lean;
        g_leanChangeTick = GetGameTickCount();
    }
    if (LeanButtons(t) != 0 && g_leanFullAt < 0.0 && FloatAbs(lean) >= MEASURE_LEAN_FULL)
    {
        g_leanFullAt = now;
    }
    bool settled = g_leanFullAt >= 0.0 && now - g_leanFullAt >= MEASURE_LEAN_AFTER;
    if (!settled && now - g_measureSince < MEASURE_LEAN_HOLD)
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
    bool headRead = LeanHead(client, g_leanEye, headY, group) && g_leanHeadRead;
    // The time held and the ticks are their own lines: the lean line's fields are a contract with the
    // reader of the deployed build worker, which rejects a field it does not know. The reader takes the
    // ticks from the lean_ticks line before a lean line; an older reader skips that line.
    LogToGame("mapgen_puppet lean_held map=%s uid=%d stance=%d lean=%s held=%.3f", map, uid, stance,
        MEASURE_LEAN_NAMES[g_tryVariant[t]], now - g_measureSince);
    LogToGame("mapgen_puppet lean_ticks map=%s uid=%d stance=%d lean=%s ticks=%d", map, uid, stance,
        MEASURE_LEAN_NAMES[g_tryVariant[t]], timed ? g_leanChangeTick - g_leanPressTick : -1);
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
