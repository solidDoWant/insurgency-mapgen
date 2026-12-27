// What a request says of the puppet's own body, in the units of the simulator's core: included by mapgen_puppet.sp.
//
// Each value comes from the game itself, not from the orders: the game refuses some. A value that the game's library does not
// give is left out of the request, and the brain then names it. All of it was compared with what the puppet did in the game:
// - `velocity`: units a second along the map's axes, after the last user command.
// - `stance`: 0 standing, 1 crouched, 2 prone. It changes when the move to the new stance starts. From prone to standing the
//   game goes through the crouch.
// - `crouch_share`: 0 standing to 1 in the crouch, by the part of the change that is over. Prone counts as down.
// - `lean`: the game counts to the left, the simulator to the right.
// - `stamina`: the share of the full bar, which depends on the carried weight.
// - `blind`: the seconds that a flash still lasts, 0 without one. The game's own sum: a CountdownTimer starts with each
//   flash, and m_flFlashDuration is how long it lasts (server_srv.so, CINSPlayer::Blind). The server sets that to 0 when
//   the timer ends, so a flash from far away ends with the timer, before its duration is over.
// - `deaf`: the seconds that a flash or a blast still deafens the player. The server only asks the player's game for a sound
//   preset and keeps no time, so the plugin takes the time of the preset. A flash has one by the distance that the server
//   gives (CINSPlayer::Deafen). A blast has the same one for each player that it damages, a moment later
//   (CINSPlayer::QueueDeafnessEffect, which only CINSRules::RadiusDamage calls, and not for a fire).
// - `deaf_share`: the share of its hearing range that the player has left meanwhile, by the gain of the preset. 1 when it is
//   not deaf.
// - `suppression`: the share of the game's highest level.
// - `sights`: 0 at the hip to 1 with the sights up, by the part of the change that is over.

// The bit of m_iPlayerFlags that says that the sights are up or on their way up.
#define BODY_SIGHTS_FLAG (1 << 0)
// A CountdownTimer: the seconds that it runs, and the game time at which it ends (server_srv.so,
// CINSPlayerShared::GetIronsightTransitionRemainingRatio and GetStanceTransitionFraction).
#define BODY_TIMER_DURATION 4
#define BODY_TIMER_END 8

// The timer of a flash stands before m_flFlashDuration (CINSPlayer::Blind: 0x1818 and 0x1828).
#define BODY_FLASH_TIMER -0x10
// Nearer than this: for how many seconds a flash deafens, and the share of the hearing range that is left. The table of
// mapgen.sim.deafness.
float BODY_DEAF[][3] = {{600.0, 1.6, 0.0}, {800.0, 1.0, 0.5}, {1000.0, 1.5, 0.5}};
// The same for a blast, and the seconds from the damage to its preset.
#define BODY_BLAST_DELAY 0.3
#define BODY_BLAST_SECONDS 3.0
#define BODY_BLAST_SHARE 0.5

// A stock bot sees through smoke up to this distance (server_srv.so, CINSBotVision::IsLineOfSightClear).
#define BODY_SMOKE_NEAR 64.0

Handle g_bodyStaminaMax;
Handle g_bodySmokeBlocks;
// Where the game keeps the pointer to its list of clouds.
Address g_bodySmokePointer = Address_Null;
bool g_bodyCacheMissing;
bool g_bodyDeafens;
float g_bodyDeafUntil[MAXPLAYERS + 1];
float g_bodyDeafShare[MAXPLAYERS + 1];
// When the preset of the last blast starts. 0: none waits.
float g_bodyBlastAt[MAXPLAYERS + 1];
int g_bodyFlash = -1;
int g_bodySightsTimer = -1;
int g_bodyStanceTimer = -1;
bool g_bodyCaptureMissing;

void BodyPrepare(GameData conf)
{
    StartPrepSDKCall(SDKCall_Player);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSPlayer::GetStaminaMax"))
    {
        PrepSDKCall_SetReturnInfo(SDKType_Float, SDKPass_Plain);
        g_bodyStaminaMax = EndPrepSDKCall();
    }
    StartPrepSDKCall(SDKCall_Raw);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CVisibilityBlockers::DoesLineIntersectBlocker"))
    {
        PrepSDKCall_AddParameter(SDKType_Vector, SDKPass_ByRef);
        PrepSDKCall_AddParameter(SDKType_Vector, SDKPass_ByRef);
        PrepSDKCall_SetReturnInfo(SDKType_Bool, SDKPass_Plain);
        g_bodySmokeBlocks = EndPrepSDKCall();
    }
    g_bodySmokePointer = conf.GetMemSig("g_VisibilityBlockers");
    if (g_bodySmokeBlocks == null || g_bodySmokePointer == Address_Null)
    {
        LogError("mapgen_puppet body: smoke_test=%d smoke_list=%d: a puppet sees through smoke", g_bodySmokeBlocks != null,
            g_bodySmokePointer != Address_Null);
    }
    DynamicDetour deafen = DynamicDetour.FromConf(conf, "CINSPlayer::Deafen");
    DynamicDetour blast = DynamicDetour.FromConf(conf, "CINSPlayer::QueueDeafnessEffect");
    // Without one of the two, a 0 would be no news of the player's ears.
    g_bodyDeafens = deafen != null && deafen.Enable(Hook_Pre, BodyDeafen) && blast != null
        && blast.Enable(Hook_Pre, BodyBlast);
    g_bodyFlash = FindSendPropInfo("CINSPlayer", "m_flFlashDuration");
    if (!g_bodyDeafens || g_bodyFlash <= 0)
    {
        LogError("mapgen_puppet body: deafens=%d flash=%d: a request lacks what needs them", g_bodyDeafens, g_bodyFlash);
    }
    g_bodySightsTimer = FindSendPropInfo("CINSPlayer", "m_IronsightTransitionTimer");
    g_bodyStanceTimer = FindSendPropInfo("CINSPlayer", "m_StanceTransitionTimer");
    if (g_bodyStaminaMax == null || g_bodySightsTimer <= 0 || g_bodyStanceTimer <= 0)
    {
        LogError("mapgen_puppet body: stamina_max=%d sights_timer=%d stance_timer=%d: a request lacks what needs them",
            g_bodyStaminaMax != null, g_bodySightsTimer, g_bodyStanceTimer);
    }
}

// The part of a change that is over, from 0 to 1, by the timer at `offset` of the player; 1 when none runs.
float BodyChanged(int client, int offset)
{
    float duration = GetEntDataFloat(client, offset + BODY_TIMER_DURATION);
    float end = GetEntDataFloat(client, offset + BODY_TIMER_END);
    if (end <= 0.0 || duration <= 0.0)
    {
        return 1.0;
    }
    return 1.0 - Clamp((end - GetGameTime()) / duration, 0.0, 1.0);
}

// The preset of a blast starts once its time has come.
void BodyBlastStarts(int client)
{
    if (g_bodyBlastAt[client] > 0.0 && g_bodyBlastAt[client] <= GetGameTime())
    {
        g_bodyDeafUntil[client] = g_bodyBlastAt[client] + BODY_BLAST_SECONDS;
        g_bodyDeafShare[client] = BODY_BLAST_SHARE;
        g_bodyBlastAt[client] = 0.0;
    }
}

// A blast damaged `client`. The game keeps one waiting preset: another blast before it starts puts it off.
public MRESReturn BodyBlast(int client)
{
    if (client > 0 && client <= MaxClients)
    {
        BodyBlastStarts(client);
        g_bodyBlastAt[client] = GetGameTime() + BODY_BLAST_DELAY;
    }
    return MRES_Ignored;
}

// The game deafens `client`, `distance` from a flashbang. A new preset takes the place of the one before, also of a longer
// one. The preset of a blast that still waits comes after it.
public MRESReturn BodyDeafen(int client, DHookParam params)
{
    if (client > 0 && client <= MaxClients)
    {
        BodyBlastStarts(client);
    }
    float distance = params.Get(1);
    for (int i = 0; client > 0 && client <= MaxClients && i < sizeof(BODY_DEAF); i++)
    {
        if (distance < BODY_DEAF[i][0])
        {
            g_bodyDeafUntil[client] = GetGameTime() + BODY_DEAF[i][1];
            g_bodyDeafShare[client] = BODY_DEAF[i][2];
            break;
        }
    }
    return MRES_Ignored;
}

void BodyForget(int client)
{
    g_bodyDeafUntil[client] = 0.0;
    g_bodyBlastAt[client] = 0.0;
}

// The seconds that the last flash still blinds `client`.
float BodyBlind(int client)
{
    float length = GetEntDataFloat(client, g_bodyFlash + BODY_FLASH_TIMER + BODY_TIMER_DURATION);
    float end = GetEntDataFloat(client, g_bodyFlash + BODY_FLASH_TIMER + BODY_TIMER_END);
    if (end <= 0.0)
    {
        return 0.0;
    }
    float over = end - length + GetEntDataFloat(client, g_bodyFlash);
    if (over > end)
    {
        over = end;
    }
    float left = over - GetGameTime();
    return left > 0.0 ? left : 0.0;
}

void AddSenses(JSONObject body, int client)
{
    if (g_bodyFlash > 0)
    {
        body.SetFloat("blind", BodyBlind(client));
    }
    if (g_bodyDeafens)
    {
        BodyBlastStarts(client);
        float left = g_bodyDeafUntil[client] - GetGameTime();
        body.SetFloat("deaf", left > 0.0 ? left : 0.0);
        body.SetFloat("deaf_share", left > 0.0 ? g_bodyDeafShare[client] : 1.0);
    }
    // The level has no name in the game. Another build of the game can have something else at its place.
    float level = SuppressionLevel(client);
    if (level >= 0.0 && level <= MEASURE_SUPPRESSION_MAX_LEVEL)
    {
        body.SetFloat("suppression", level / MEASURE_SUPPRESSION_MAX_LEVEL);
    }
}

void AddBody(JSONObject observation, int client)
{
    JSONObject body = new JSONObject();
    float velocity[3];
    GetEntPropVector(client, Prop_Data, "m_vecAbsVelocity", velocity);
    JSONArray v = Vector(velocity);
    body.Set("velocity", v);
    delete v;
    body.SetBool("on_ground", (GetEntityFlags(client) & FL_ONGROUND) != 0);
    int stance = GetEntProp(client, Prop_Send, "m_iCurrentStance");
    if (stance >= 0 && stance <= STANCE_PRONE)
    {
        body.SetInt("stance", stance);
        if (g_bodyStanceTimer > 0 && HasEntProp(client, Prop_Send, "m_iLastStance"))
        {
            float now = stance == 0 ? 0.0 : 1.0;
            int last = GetEntProp(client, Prop_Send, "m_iLastStance");
            // Before its first change a player has no last stance.
            float before = last < 0 ? now : last == 0 ? 0.0 : 1.0;
            body.SetFloat("crouch_share", before + (now - before) * BodyChanged(client, g_bodyStanceTimer));
        }
    }
    if (HasEntProp(client, Prop_Send, "m_flLean"))
    {
        body.SetFloat("lean", Clamp(-GetEntPropFloat(client, Prop_Send, "m_flLean"), -1.0, 1.0));
    }
    if (g_bodyStaminaMax != null && HasEntProp(client, Prop_Send, "m_flStamina"))
    {
        float full = SDKCall(g_bodyStaminaMax, client);
        if (full > 0.0)
        {
            body.SetFloat("stamina", Clamp(GetEntPropFloat(client, Prop_Send, "m_flStamina") / full, 0.0, 1.0));
        }
    }
    if (g_bodySightsTimer > 0)
    {
        float changed = BodyChanged(client, g_bodySightsTimer);
        bool up = (GetEntProp(client, Prop_Send, "m_iPlayerFlags") & BODY_SIGHTS_FLAG) != 0;
        body.SetFloat("sights", up ? changed : 1.0 - changed);
    }
    ThrowAddBody(body, client);
    AddSenses(body, client);
    observation.Set("body", body);
    delete body;
}

// How far the attackers' capture of the point `active` is, from 0 to 1.
float BodyCapture(int resource, int active)
{
    if (HasEntProp(resource, Prop_Send, "m_flLazyCapPerc") && active < GetEntPropArraySize(resource, Prop_Send, "m_flLazyCapPerc"))
    {
        return Clamp(GetEntPropFloat(resource, Prop_Send, "m_flLazyCapPerc", active), 0.0, 1.0);
    }
    if (!g_bodyCaptureMissing)
    {
        g_bodyCaptureMissing = true;
        LogError("mapgen_puppet body: the game gives no progress of a capture: each request says 0");
    }
    return 0.0;
}

// Whether smoke hides `to` from an eye at `from`, by the game's own test for its bots: the line meets a cloud of the game's
// list. The list holds the smoke of grenades and, for a short time, the dust of blasts.
bool BodySmoke(const float from[3], const float to[3])
{
    if (g_bodySmokeBlocks == null || g_bodySmokePointer == Address_Null || GetVectorDistance(from, to) <= BODY_SMOKE_NEAR)
    {
        return false;
    }
    // Read at each call, so a list that the game made anew is no dead address.
    Address clouds = LoadFromAddress(g_bodySmokePointer, NumberType_Int32);
    return clouds != Address_Null && SDKCall(g_bodySmokeBlocks, clouds, from, to);
}

// The share of its first health that the cache at `objective` has left. 1 for an objective without a cache, as in the
// simulator's core. -1 when the cache's layout is not the one that CacheField knows.
float BodyCacheHealth(const float objective[3])
{
    int cache = NearEntity("obj_weapon_cache", objective, CACHE_XY, CACHE_Z);
    if (cache == -1)
    {
        return 1.0;
    }
    float left = CacheField(cache);
    int full = CacheInitialHealth(cache);
    if (left >= 0.0 && full > 0)
    {
        return Clamp(left / float(full), 0.0, 1.0);
    }
    if (!g_bodyCacheMissing)
    {
        g_bodyCacheMissing = true;
        LogError("mapgen_puppet body: the health of a cache is not where it was: no request has it");
    }
    return -1.0;
}
