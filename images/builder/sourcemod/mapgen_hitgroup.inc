// The hit-group tries of the measurement mode (mapgen_measure.inc). The line format is the contract with
// mapgen.build.measure_hitgroup (docs/dev/puppet-protocol.md, "Measurement lines").
//
// The sim needs to know which hit group a bullet meets on a player in each stance. Hitboxes move with the
// stance animation and no player model is on the build machine, so the plugin measures the layout on the
// live puppet. At measure_jump, facing +x (so +y is to its left), for each stance (STANCE_NAMES) the
// puppet settles in the stance and holds it MEASURE_HITGROUP_POSE seconds more, so the model's pose
// follows the stance. Then it casts a grid of rays at itself from two views, one view per command:
//
// - front: rays along -x, from MEASURE_HITGROUP_REACH in front of the origin to as far behind it; the
//   grid's axis across the view is y;
// - side: rays along -y, from MEASURE_HITGROUP_REACH to the puppet's left to as far to its right; the
//   grid's axis across the view is x.
//
// The rays use MASK_SHOT, which reaches the hitboxes, and hit only the puppet (HitGroupOnlyPuppet). Each
// row of the grid, a height z above the origin, logs one line: the hit group (TR_GetHitGroup) of each ray
// along the row's axis from `from` in steps of MEASURE_HITGROUP_STEP, as one hexadecimal digit, or '.'
// when the ray missed the puppet. The positions are relative to the puppet's origin.
//
// The step is 2 units: a player's head hitbox is about 8 to 10 units across, so a 2-unit grid puts at
// least four rays across the head in each direction, the step the lean tries' head scan already uses. A
// finer grid quadruples the rays per halving for an aim error that is many units wide at any range a
// fight happens at.

#define MEASURE_HITGROUP_VIEW_FRONT 0
#define MEASURE_HITGROUP_VIEW_SIDE 1
#define MEASURE_HITGROUP_POSE 1.0
#define MEASURE_HITGROUP_REACH 128.0
#define MEASURE_HITGROUP_STEP 2.0
// The grid, relative to the origin: across y from -MEASURE_HITGROUP_FRONT_SPAN to +span for the front
// view, across x from -MEASURE_HITGROUP_SIDE_SPAN to +span for the side view (a prone body lies along x),
// and from MEASURE_HITGROUP_LOW to MEASURE_HITGROUP_HIGH in z (a standing player is 72 units tall).
#define MEASURE_HITGROUP_FRONT_SPAN 32.0
#define MEASURE_HITGROUP_SIDE_SPAN 56.0
#define MEASURE_HITGROUP_LOW -8.0
#define MEASURE_HITGROUP_HIGH 80.0
// The most cells of a row: 2 * MEASURE_HITGROUP_SIDE_SPAN / MEASURE_HITGROUP_STEP + 1, and the string's end.
#define MEASURE_HITGROUP_CELLS 64

char MEASURE_HITGROUP_VIEWS[][] = {"front", "side"};
char MEASURE_HITGROUP_DIGITS[] = "0123456789abcdef";

// When the running hit-group try reached its stance, or -1.0 before.
float g_hitGroupPosedAt = -1.0;

// One hit-group try for each stance, at measure_jump.
void HitGroupAddTries()
{
    float station[3];
    if (!MeasureStation("measure_jump", station))
    {
        return;
    }
    for (int stance = 0; stance < sizeof(STANCE_NAMES); stance++)
    {
        // The stance rides in the try's height, as for the lean tries.
        MeasureAdd(MEASURE_HITGROUP, station, stance, 0, "");
    }
}

bool HitGroupOnlyPuppet(int entity, int contentsMask, any data)
{
    return entity == data;
}

// The hit group of a ray through `at` along the view, or -1 when it missed the puppet.
int HitGroupRay(int client, const float at[3], int view)
{
    int axis = view == MEASURE_HITGROUP_VIEW_FRONT ? 0 : 1;
    float start[3];
    start = at;
    start[axis] += MEASURE_HITGROUP_REACH;
    float end[3];
    end = at;
    end[axis] -= MEASURE_HITGROUP_REACH;
    TR_TraceRayFilter(start, end, MASK_SHOT, RayType_EndPoint, HitGroupOnlyPuppet, client);
    if (!TR_DidHit() || TR_GetEntityIndex() != client)
    {
        return -1;
    }
    return TR_GetHitGroup();
}

// Casts the grid of one view at the puppet and logs one line per row.
void HitGroupScan(int client, int view, const char[] map, int uid, int stance)
{
    float origin[3];
    GetClientAbsOrigin(client, origin);
    float angles[3];
    GetEntPropVector(client, Prop_Data, "m_angAbsRotation", angles);
    char weapon[64];
    MeasureActiveWeapon(client, weapon, sizeof(weapon));
    // The axis across the view: y for the front view, x for the side view.
    int across = view == MEASURE_HITGROUP_VIEW_FRONT ? 1 : 0;
    float span = view == MEASURE_HITGROUP_VIEW_FRONT ? MEASURE_HITGROUP_FRONT_SPAN : MEASURE_HITGROUP_SIDE_SPAN;
    int count = RoundToFloor(2.0 * span / MEASURE_HITGROUP_STEP) + 1;
    char cells[MEASURE_HITGROUP_CELLS + 1];
    float at[3];
    for (float dz = MEASURE_HITGROUP_LOW; dz <= MEASURE_HITGROUP_HIGH; dz += MEASURE_HITGROUP_STEP)
    {
        for (int i = 0; i < count; i++)
        {
            at = origin;
            at[2] += dz;
            at[across] += -span + float(i) * MEASURE_HITGROUP_STEP;
            int group = HitGroupRay(client, at, view);
            cells[i] = '.';
            if (group >= 0 && group <= 15)
            {
                cells[i] = MEASURE_HITGROUP_DIGITS[group];
            }
        }
        cells[count] = '\0';
        LogToGame("mapgen_puppet measure hitgroup map=%s uid=%d stance=%d view=%s weapon=%s yaw=%.1f z=%.1f from=%.1f step=%.1f cells=%s",
            map, uid, stance, MEASURE_HITGROUP_VIEWS[view], weapon, angles[1], dz, -span, MEASURE_HITGROUP_STEP,
            cells);
    }
}

// A hit-group try: settles in the stance, holds it until the pose follows, then scans the front view in
// one command and the side view in the next.
void HitGroupAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    int stance = g_tryHeight[t];
    buttons |= LadderStanceButtons(client, t);
    if (GetEntProp(client, Prop_Send, "m_iCurrentStance") != stance)
    {
        MeasureFail(client, "stance");
        return;
    }
    if (g_measureStep == 0)
    {
        g_hitGroupPosedAt = now;
        g_measureStep = 1;
    }
    if (now - g_hitGroupPosedAt < MEASURE_HITGROUP_POSE)
    {
        return;
    }
    if (g_measureStep == 1)
    {
        HitGroupScan(client, MEASURE_HITGROUP_VIEW_FRONT, map, uid, stance);
        g_measureStep = 2;
        return;
    }
    HitGroupScan(client, MEASURE_HITGROUP_VIEW_SIDE, map, uid, stance);
    MeasureNext(client);
}
