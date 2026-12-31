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
// - `on_ladder`: the move type.
// - `stance_changing`: the timer of the stance change still runs, the comparison of CINSPlayerShared::InStanceTransition.
// - `gun_lowered`: the idle state of the weapon is not 0. The game sets it for a gun at a wall, a sprint, a crawl, a change
//   to or from prone and a jump (CINSWeapon::GetDesiredIdleState), and refuses a shot meanwhile (CINSWeapon::CanAttack).
// - `fire_left`: worked out, the longest of four: the next primary attack of the weapon, the next attack of the player, the
//   draw, and a stance change to or from prone. A wall and a crawl have no end that is known, so they count 0. In a switch
//   the old weapon is put away first: the new one is already the held one, its own times are old, and only the player's next
//   attack says that the hands are busy. The draw of the new weapon starts after that, so the value then rises once.
// - `draw_next`, `draw_first`: only while the old weapon is still put away (the player's netprop m_bWeaponSwitch): the
//   classname of the held weapon, whose draw is still to come, and whether that is its first draw, with the longer ready
//   animation (m_bFirstDeploy, which DefaultDeploy clears). The brain adds the time of that draw to `fire_left`.
// - `drawing`: the draw timer of the held weapon runs. The idle state does not change meanwhile (only ItemPostFrame writes
//   it), so `gun_lowered` alone does not say it.
// - `reload_time`: worked out, the seconds since a step first saw the reload. The game keeps no start of it.
// - `crawl_blocks_reload`: the two tests of CINSWeapon::CanReload for a crawl, by calls of the game's own functions.
// - `in_zone`: the capture zone that the game says the player touches is the one of the active point. The game writes it to
//   its player resource every 0.1 seconds.
// - `has_light`: the gun in the hands has a flashlight, by the game's own CINSWeapon::HasFlashlight: an upgrade of the gun,
//   or the gun itself, gives it that ability in the theater. A laser is another ability and no light.
// - `light_on`: that light is switched on (CINSWeapon::IsFlashlightOn). False without a light.
// - `has_laser`, `laser_on`: the same for a laser sight (CINSWeapon::HasLasersights and IsLasersightsOn).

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
int g_bodyDrawTimer = -1;
Handle g_bodyFullyCrawls;
Handle g_bodyReloadsCrawling;
// The weapon that reloads (an entity reference) and when a step first saw it. INVALID_ENT_REFERENCE: none.
int g_bodyReloadGun[MAXPLAYERS + 1] = {INVALID_ENT_REFERENCE, ...};
float g_bodyReloadAt[MAXPLAYERS + 1];
// What one request says to all its puppets, read once a step (BodyStep).
int g_bodyResource = -1;
int g_bodyPlayers = -1;
int g_bodyActive = -1;
int g_bodyAlive[4];
int g_bodySize[4];
// The seconds that the clock of the game's rules has left.
float g_bodyClock;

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
    StartPrepSDKCall(SDKCall_Player);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSPlayer::IsFullyCrawling"))
    {
        PrepSDKCall_SetReturnInfo(SDKType_Bool, SDKPass_Plain);
        g_bodyFullyCrawls = EndPrepSDKCall();
    }
    StartPrepSDKCall(SDKCall_Entity);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSWeapon::CanReloadCrawl"))
    {
        PrepSDKCall_SetReturnInfo(SDKType_Bool, SDKPass_Plain);
        g_bodyReloadsCrawling = EndPrepSDKCall();
    }
    g_bodyDrawTimer = FindSendPropInfo("CINSWeapon", "m_DeployTimer");
    if (g_bodyFullyCrawls == null || g_bodyReloadsCrawling == null || g_bodyDrawTimer <= 0)
    {
        LogError("mapgen_puppet body: fully_crawls=%d reloads_crawling=%d draw_timer=%d: a request lacks what needs them",
            g_bodyFullyCrawls != null, g_bodyReloadsCrawling != null, g_bodyDrawTimer);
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
    g_bodyReloadGun[client] = INVALID_ENT_REFERENCE;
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

// Where each client was last seen alive, or where it died: a dead player's origin can move with its spectator camera.
float g_teamPos[MAXPLAYERS + 1][3];
bool g_teamPosKnown[MAXPLAYERS + 1];

void TeamForget(int client)
{
    g_teamPosKnown[client] = false;
}

void TeamDied(int client)
{
    if (IsClientInGame(client))
    {
        GetClientAbsOrigin(client, g_teamPos[client]);
        g_teamPosKnown[client] = true;
    }
}

// Every client of the puppets' team, puppets and humans, living and dead, by client index. With puppets on both teams,
// this is the team of the request (Security).
void AddTeamMembers(JSONObject request)
{
    int team = INSURGENT_TEAM;
    for (int i = 0; i < g_puppetCount; i++)
    {
        if (g_puppetTeam[i] == SECURITY_TEAM)
        {
            team = SECURITY_TEAM;
            break;
        }
    }
    JSONArray members = new JSONArray();
    for (int client = 1; client <= MaxClients; client++)
    {
        if (!IsClientInGame(client) || GetClientTeam(client) != team)
        {
            continue;
        }
        bool alive = IsPlayerAlive(client);
        float position[3];
        GetClientAbsOrigin(client, position);
        if (alive)
        {
            g_teamPos[client] = position;
            g_teamPosKnown[client] = true;
        }
        else if (g_teamPosKnown[client])
        {
            position = g_teamPos[client];
        }
        JSONObject member = new JSONObject();
        member.SetInt("id", GetClientUserId(client));
        member.SetBool("puppet", IsPuppet(client));
        member.SetBool("alive", alive);
        member.SetInt("health", alive ? GetClientHealth(client) : 0);
        JSONArray v = Vector(position);
        member.Set("position", v);
        delete v;
        members.Push(member);
        delete member;
    }
    request.Set("team_members", members);
    delete members;
}

// Reads what is the same for all puppets of one request.
void BodyStep()
{
    g_bodyResource = FindEntityByClassname(-1, "ins_objective_resource");
    g_bodyActive = g_bodyResource != -1 && HasEntProp(g_bodyResource, Prop_Send, "m_nActivePushPointIndex")
        ? GetEntProp(g_bodyResource, Prop_Send, "m_nActivePushPointIndex") : -1;
    g_bodyPlayers = GetPlayerResourceEntity();
    if (g_bodyPlayers != -1 && !HasEntProp(g_bodyPlayers, Prop_Send, "m_iActiveControlPoint"))
    {
        g_bodyPlayers = -1;
    }
    for (int team = 0; team < sizeof(g_bodyAlive); team++)
    {
        g_bodyAlive[team] = 0;
        g_bodySize[team] = 0;
    }
    for (int client = 1; client <= MaxClients; client++)
    {
        if (IsClientInGame(client))
        {
            int team = GetClientTeam(client);
            if (team >= 0 && team < sizeof(g_bodyAlive))
            {
                g_bodySize[team]++;
                g_bodyAlive[team] += IsPlayerAlive(client) ? 1 : 0;
            }
        }
    }
    // CINSRules::GetRoundRemainingTime. A paused clock stands at the time of the pause.
    float now = GameRules_GetProp("m_bTimerPaused") != 0 ? GameRules_GetPropFloat("m_flLastPauseTime") : GetGameTime();
    float left = GameRules_GetPropFloat("m_flRoundStartTime") + GameRules_GetPropFloat("m_flRoundLength") - now;
    g_bodyClock = left > 0.0 ? left : 0.0;
}

// The game has one clock. It starts anew with each counterattack and after it, so only one of the two values runs. In the
// freeze before the round it counts the freeze, which is neither.
void BodyAddClocks(JSONObject objective, bool counterattack)
{
    float left = GameRules_GetProp("m_iGameState") == RR_GAME_RUNNING ? g_bodyClock : 0.0;
    objective.SetFloat("round_left", counterattack ? 0.0 : left);
    objective.SetFloat("counterattack_left", counterattack ? left : 0.0);
}

// Whether living players of both teams stand in the capture zone of the point `active`, by the game's own counts. The
// zone counts them itself (CTrigger_CaptureZone::ZoneThink).
bool BodyContested(int resource, int active)
{
    return HasEntProp(resource, Prop_Send, "m_nSecurityCount") && HasEntProp(resource, Prop_Send, "m_nInsurgentCount")
        && active < GetEntPropArraySize(resource, Prop_Send, "m_nSecurityCount")
        && GetEntProp(resource, Prop_Send, "m_nSecurityCount", _, active) > 0
        && GetEntProp(resource, Prop_Send, "m_nInsurgentCount", _, active) > 0;
}

// The seconds since a step first saw the held `weapon` reload, 0 without a reload. Another gun starts anew.
float BodyReloadTime(int client, int weapon)
{
    if (weapon == -1 || !InReload(weapon))
    {
        g_bodyReloadGun[client] = INVALID_ENT_REFERENCE;
        return 0.0;
    }
    int gun = EntIndexToEntRef(weapon);
    if (g_bodyReloadGun[client] != gun)
    {
        g_bodyReloadGun[client] = gun;
        g_bodyReloadAt[client] = GetGameTime();
    }
    return GetGameTime() - g_bodyReloadAt[client];
}

// What the hands of `client` can do now. `prone` is true while it is prone or on its way up from there.
void BodyAddHands(JSONObject body, int client, bool prone)
{
    int clip;
    int weapon = ActiveWeapon(client, clip);
    float now = GetGameTime();
    body.SetFloat("reload_time", BodyReloadTime(client, weapon));
    if (g_orderHasFlashlight != null && g_orderFlashlightOn != null)
    {
        // With a launcher under a barrel in the hands, both functions answer for its gun.
        bool light = weapon != -1 && HasEntProp(weapon, Prop_Send, "m_bFlashlightOn") && SDKCall(g_orderHasFlashlight, weapon);
        body.SetBool("has_light", light);
        body.SetBool("light_on", light && SDKCall(g_orderFlashlightOn, weapon));
    }
    if (g_orderHasLaser != null && g_orderLaserOn != null && g_orderParentWeapon != null)
    {
        // The game reads the laser of the entity it is asked about: with a launcher in the hands that must be the gun.
        int gun = -1;
        if (weapon != -1 && HasEntProp(weapon, Prop_Send, "m_bFlashlightOn"))
        {
            int parent = SDKCall(g_orderParentWeapon, weapon);
            gun = parent > 0 ? parent : weapon;
        }
        bool laser = gun != -1 && SDKCall(g_orderHasLaser, gun);
        body.SetBool("has_laser", laser);
        body.SetBool("laser_on", laser && SDKCall(g_orderLaserOn, gun));
    }
    if (weapon == -1)
    {
        return;
    }
    bool firearm = HasEntProp(weapon, Prop_Send, "m_iIdleState");
    if (firearm)
    {
        body.SetBool("gun_lowered", GetEntProp(weapon, Prop_Send, "m_iIdleState") != 0);
    }
    if (firearm && g_bodyDrawTimer > 0 && g_bodyStanceTimer > 0)
    {
        float ready = GetEntPropFloat(weapon, Prop_Send, "m_flNextPrimaryAttack");
        float drawn = GetEntDataFloat(weapon, g_bodyDrawTimer + BODY_TIMER_END);
        float attack = GetEntPropFloat(client, Prop_Send, "m_flNextAttack");
        float changed = prone ? GetEntDataFloat(client, g_bodyStanceTimer + BODY_TIMER_END) : 0.0;
        ready = attack > ready ? attack : ready;
        ready = drawn > ready ? drawn : ready;
        ready = changed > ready ? changed : ready;
        body.SetFloat("fire_left", ready > now ? ready - now : 0.0);
        body.SetBool("drawing", drawn > now);
    }
    if (firearm && HasEntProp(client, Prop_Send, "m_bWeaponSwitch") && GetEntProp(client, Prop_Send, "m_bWeaponSwitch"))
    {
        char name[64];
        GetEntityClassname(weapon, name, sizeof(name));
        body.SetString("draw_next", name);
        body.SetBool("draw_first", GetEntProp(weapon, Prop_Send, "m_bFirstDeploy") != 0);
    }
    if (firearm && g_bodyFullyCrawls != null && g_bodyReloadsCrawling != null)
    {
        // Only a prone player crawls, so the others need no call.
        body.SetBool("crawl_blocks_reload", prone && SDKCall(g_bodyFullyCrawls, client)
            && !SDKCall(g_bodyReloadsCrawling, weapon));
    }
}

void AddBody(JSONObject observation, int client)
{
    JSONObject body = new JSONObject();
    bool prone = false;
    body.SetBool("on_ladder", GetEntityMoveType(client) == MOVETYPE_LADDER);
    if (g_bodyStanceTimer > 0)
    {
        body.SetBool("stance_changing", GetEntDataFloat(client, g_bodyStanceTimer + BODY_TIMER_END) >= GetGameTime());
    }
    if (g_bodyPlayers != -1)
    {
        body.SetBool("in_zone", g_bodyActive >= 0
            && GetEntProp(g_bodyPlayers, Prop_Send, "m_iActiveControlPoint", _, client) == g_bodyActive);
    }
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
        prone = stance == STANCE_PRONE || (HasEntProp(client, Prop_Send, "m_iLastStance")
            && GetEntProp(client, Prop_Send, "m_iLastStance") == STANCE_PRONE);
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
    BodyAddHands(body, client, prone);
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
// simulator's core. -1 when the cache's layout is not the one that CacheField knows. `isCache`: a cache stands there.
float BodyCacheHealth(const float objective[3], bool &isCache)
{
    int cache = NearEntity("obj_weapon_cache", objective, CACHE_XY, CACHE_Z);
    isCache = cache != -1;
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
