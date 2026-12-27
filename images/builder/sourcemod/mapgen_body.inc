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
// - `sights`: 0 at the hip to 1 with the sights up, by the part of the change that is over.

// The bit of m_iPlayerFlags that says that the sights are up or on their way up.
#define BODY_SIGHTS_FLAG (1 << 0)
// A CountdownTimer: the seconds that it runs, and the game time at which it ends (server_srv.so,
// CINSPlayerShared::GetIronsightTransitionRemainingRatio and GetStanceTransitionFraction).
#define BODY_TIMER_DURATION 4
#define BODY_TIMER_END 8

Handle g_bodyStaminaMax;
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
