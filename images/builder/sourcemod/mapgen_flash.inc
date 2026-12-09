// The flashbang tries of the measurement mode (mapgen_measure.inc): the flash a flashbang sets on a
// player, by distance, view angle and line of sight. The line format is the contract with
// mapgen.build.measure_light (docs/dev/puppet-protocol.md, "Measurement lines").
//
// fixture_measure has a flashbang point, measure_flash_bang, at the eye height of a standing puppet, and
// stations measure_flash_<distance> in sight of it and measure_flash_<distance>_blocked behind a wall
// (MEASURE_FLASH_DISTANCES). At each station and each angle of MEASURE_FLASH_ANGLES the puppet stands,
// turns its view that many degrees away from the point, and the plugin sets off one flashbang there:
//
// - The flashbang is the explosive entity that mapgen_puppet_measure_flash names (the operator takes it
//   from the theater, so none is written here). It is created at the point with the puppet as its owner,
//   as tug2's FireSupport.sp creates a smoke grenade, and held there (MOVETYPE_NONE) so it does not fall.
//   CBaseGrenade::Spawn starts the fuse think from CBaseDetonator::GetFuseTime, so it goes off by itself.
// - Before the flashbang, the plugin sets m_flFlashDuration and m_flFlashMaxAlpha of the puppet to 0.
//   CINSPlayer::Blind keeps the larger of the old and the new flash in one of its branches, so a flash
//   left from the try before would show in the next one.
// - CFlashBangGrenade::RadiusFlash calls CINSPlayer::Blind for each player before the flashbang's
//   grenade_detonate event, in the same call. So the plugin reads both props in that event. The line
//   gives the distance from the eye to the flashbang and the angle between the view and the direction
//   to it as measured then, rounded to whole units and degrees, so that each station and angle reads
//   as one row. The sight is that of the station (the fixture's test checks it).
//
// server_srv.so, sha256 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483:
// CINSPlayer::Blind 0x690fb0, CFlashBangGrenade::RadiusFlash 0x6589d0, CBaseGrenade::Spawn 0x21c0e0.
// The plugin uses no offset: it reads the props by name.

#define MEASURE_FLASH_SECONDS 10.0

int MEASURE_FLASH_DISTANCES[] = {200, 600, 1200};
float MEASURE_FLASH_ANGLES[] = {0.0, 45.0, 90.0, 180.0};

ConVar g_measureFlash;
// The flashbang point of the map.
float g_flashBang[3];
// The running flash try: its flashbang, when it was set off, whether it went off, and what the event saw.
int g_flashGrenade = INVALID_ENT_REFERENCE;
float g_flashSetAt = -1.0;
bool g_flashDetonated = false;
float g_flashDistance = 0.0;
float g_flashAngle = 0.0;
float g_flashDuration = 0.0;
float g_flashAlpha = 0.0;

void FlashCreateConVars()
{
    g_measureFlash = CreateConVar("mapgen_puppet_measure_flash", "", "The classname of the flashbang explosive the flash tries set off; empty plans no flash try");
}

// The flash tries: for each station in sight of the flashbang point and behind its wall, one try at each
// angle. The sight rides in the try's height, the angle's index in its input.
void FlashAddTries()
{
    char flashbang[64];
    g_measureFlash.GetString(flashbang, sizeof(flashbang));
    TrimString(flashbang);
    if (flashbang[0] == '\0' || !MeasureStation("measure_flash_bang", g_flashBang))
    {
        return;
    }
    char name[64];
    float station[3];
    for (int d = 0; d < sizeof(MEASURE_FLASH_DISTANCES); d++)
    {
        for (int sight = 1; sight >= 0; sight--)
        {
            Format(name, sizeof(name), "measure_flash_%d%s", MEASURE_FLASH_DISTANCES[d], sight == 1 ? "" : "_blocked");
            if (!MeasureStation(name, station))
            {
                continue;
            }
            for (int a = 0; a < sizeof(MEASURE_FLASH_ANGLES); a++)
            {
                MeasureAdd(MEASURE_FLASH, station, sight, a, "");
            }
        }
    }
}

// The view of a flash try: the direction from the eye to the flashbang point, turned by the try's angle
// about the axis that is upright and square to that direction, so the angle to the point is exactly the
// try's angle.
void FlashView(int client, float angles[3])
{
    float eye[3], dir[3], up[3] = {0.0, 0.0, 1.0}, axis[3], side[3], view[3];
    GetClientEyePosition(client, eye);
    SubtractVectors(g_flashBang, eye, dir);
    if (NormalizeVector(dir, dir) <= 0.0)
    {
        return;
    }
    float along = GetVectorDotProduct(up, dir);
    for (int i = 0; i < 3; i++)
    {
        axis[i] = up[i] - along * dir[i];
    }
    NormalizeVector(axis, axis);
    GetVectorCrossProduct(axis, dir, side);
    float turn = DegToRad(MEASURE_FLASH_ANGLES[g_tryVariant[g_measureTry]]);
    for (int i = 0; i < 3; i++)
    {
        view[i] = dir[i] * Cosine(turn) + side[i] * Sine(turn);
    }
    GetVectorAngles(view, angles);
    angles[2] = 0.0;
}

// The measuring puppet's view and the flashbang read in the grenade_detonate event of the running try's
// flashbang; the props were set in the same call, just before it.
void FlashDetonated()
{
    if (g_measureClient == 0 || g_measureState != MEASURE_ACT || g_tryKind[g_measureTry] != MEASURE_FLASH
        || g_flashSetAt < 0.0 || g_flashDetonated)
    {
        return;
    }
    int grenade = EntRefToEntIndex(g_flashGrenade);
    if (grenade == INVALID_ENT_REFERENCE)
    {
        return;
    }
    int client = g_measureClient;
    float point[3], eye[3], eyeAngles[3], facing[3], dir[3];
    GetEntPropVector(grenade, Prop_Send, "m_vecOrigin", point);
    GetClientEyePosition(client, eye);
    GetClientEyeAngles(client, eyeAngles);
    GetAngleVectors(eyeAngles, facing, NULL_VECTOR, NULL_VECTOR);
    SubtractVectors(point, eye, dir);
    g_flashDistance = GetVectorLength(dir);
    NormalizeVector(dir, dir);
    float cosine = GetVectorDotProduct(facing, dir);
    cosine = cosine > 1.0 ? 1.0 : (cosine < -1.0 ? -1.0 : cosine);
    g_flashAngle = RadToDeg(ArcCosine(cosine));
    g_flashDuration = GetEntPropFloat(client, Prop_Send, "m_flFlashDuration");
    g_flashAlpha = GetEntPropFloat(client, Prop_Send, "m_flFlashMaxAlpha");
    g_flashDetonated = true;
}

// One command of a flash try that acts: clear the flash, set off the flashbang, then log what it did.
void FlashAct(int client, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    if (g_measureStep == 0)
    {
        g_flashGrenade = INVALID_ENT_REFERENCE;
        g_flashSetAt = -1.0;
        g_flashDetonated = false;
        if (!HasEntProp(client, Prop_Send, "m_flFlashDuration") || !HasEntProp(client, Prop_Send, "m_flFlashMaxAlpha"))
        {
            MeasureFail(client, "no_flash_prop");
            return;
        }
        SetEntPropFloat(client, Prop_Send, "m_flFlashDuration", 0.0);
        SetEntPropFloat(client, Prop_Send, "m_flFlashMaxAlpha", 0.0);
        char flashbang[64];
        g_measureFlash.GetString(flashbang, sizeof(flashbang));
        TrimString(flashbang);
        int grenade = CreateEntityByName(flashbang);
        if (grenade == -1)
        {
            MeasureFail(client, "no_flashbang");
            return;
        }
        SetEntPropEnt(grenade, Prop_Data, "m_hOwnerEntity", client);
        if (!DispatchSpawn(grenade))
        {
            AcceptEntityInput(grenade, "Kill");
            MeasureFail(client, "no_flashbang");
            return;
        }
        ActivateEntity(grenade);
        float still[3] = {0.0, 0.0, 0.0};
        TeleportEntity(grenade, g_flashBang, NULL_VECTOR, still);
        SetEntityMoveType(grenade, MOVETYPE_NONE);
        g_flashGrenade = EntIndexToEntRef(grenade);
        g_flashSetAt = now;
        g_measureStep = 1;
        return;
    }
    if (!g_flashDetonated)
    {
        if (now - g_flashSetAt >= MEASURE_FLASH_SECONDS)
        {
            int grenade = EntRefToEntIndex(g_flashGrenade);
            if (grenade != INVALID_ENT_REFERENCE)
            {
                AcceptEntityInput(grenade, "Kill");
            }
            g_flashSetAt = -1.0;
            MeasureFail(client, "no_detonation");
        }
        return;
    }
    LogToGame("mapgen_puppet measure flash map=%s uid=%d distance=%.0f angle=%.0f sight=%d duration=%.4f alpha=%.1f",
        map, uid, g_flashDistance, g_flashAngle, g_tryHeight[t], g_flashDuration, g_flashAlpha);
    g_flashSetAt = -1.0;
    MeasureNext(client);
}
