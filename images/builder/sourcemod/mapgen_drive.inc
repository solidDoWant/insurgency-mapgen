// Per-tick drive of mapgen_puppet: the user command queued each game frame, the weapon state read
// back after it ran, and OnPlayerRunCmd, which turns the held command or level-0 intent into move
// input, view angles and buttons (barrel steering, the line-of-fire gate, stuck recovery). Included
// at the end of mapgen_puppet.sp, so it sees every global and include above it.

// Writes `value` little-endian at byte `offset` of the user command.
void WriteCommandInt(int offset, int value)
{
    for (int b = 0; b < 4; b++)
    {
        g_userCmd[offset + b] = (value >> (8 * b)) & 0xFF;
    }
}

// The random seed of the user command numbered `commandNumber`: the one a network client's command of
// that number gets (USERCMD_RANDOM_SEED), or the number itself without MD5_PseudoRandom. Either way two
// commands get different seeds, so their shots draw different spreads. Only the aim-distance tries
// (MeasureAimRangeSeeds) and the counterattack-start tries (CounterattackOn) take it; every other command
// keeps the seed 0, the one the other measurements and their golden values were taken with.
int CommandSeed(int commandNumber)
{
    if (g_md5PseudoRandom == null)
    {
        return commandNumber & 0x7fffffff;
    }
    return SDKCall(g_md5PseudoRandom, commandNumber) & 0x7fffffff;
}

bool g_serverKickFailed = false;
bool g_serverKickHeld[MAXPLAYERS + 1];

// Turns weapon prediction off for a puppet while a command runs its weapon, so the server turns its view with each
// shot as a client does for a person. ReleaseServerKick turns it on again after the command: the game also reads it
// before a command, in CBasePlayer::AdjustPlayerTimeBase, and a puppet without it fires and racks two ticks off
// the times of a person. Lag compensation stays as it is. Other bytes than 0 and 1 mean that this is not the server
// library the offsets are from: then nothing is written.
void HoldServerKick(int client)
{
    int predict = GetEntData(client, PLAYER_PREDICT_WEAPONS, 1);
    if (predict == 0 || g_serverKickFailed)
    {
        return;
    }
    if (predict != 1 || GetEntData(client, PLAYER_LAG_COMPENSATION, 1) > 1)
    {
        g_serverKickFailed = true;
        LogError("the weapon prediction setting of a player is not at offset %d: puppets get no view kick", PLAYER_PREDICT_WEAPONS);
        return;
    }
    SetEntData(client, PLAYER_PREDICT_WEAPONS, 0, 1);
    g_serverKickHeld[client] = true;
}

void ReleaseServerKick(int client)
{
    if (g_serverKickHeld[client])
    {
        g_serverKickHeld[client] = false;
        SetEntData(client, PLAYER_PREDICT_WEAPONS, 1, 1);
    }
}

// Queues one user command for each living puppet in a live round. The game runs it through
// PlayerRunCommand, where OnPlayerRunCmd fills it from the puppet's command.
public void OnGameFrame()
{
    g_costProfiler[COST_GAME_FRAME].Start();
    if (!g_roundLive || g_processUsercmds == null)
    {
        StopCost(COST_GAME_FRAME);
        return;
    }
    RecordEyeHistory();
    WatchFrame();
    for (int i = 0; i < g_puppetCount; i++)
    {
        int client = g_puppets[i];
        if (IsClientInGame(client) && IsPlayerAlive(client))
        {
            g_commandNumber++;
            WriteCommandInt(USERCMD_COMMAND_NUMBER, g_commandNumber);
            WriteCommandInt(USERCMD_TICK_COUNT, GetGameTickCount());
            WriteCommandInt(USERCMD_RANDOM_SEED, MeasureAimRangeSeeds(client) || CounterattackOn() ? CommandSeed(g_commandNumber) : 0);
            // The view the puppet holds now, which OnPlayerRunCmd set in the last command: the
            // command's aim direction is copied before OnPlayerRunCmd runs, so it cannot take the
            // view of this command's turn.
            float aim[3];
            GetClientEyeAngles(client, aim);
            aim[2] = 0.0;
            g_cmdAim[client] = aim;
            float heading[3];
            GetAngleVectors(aim, heading, NULL_VECTOR, NULL_VECTOR);
            for (int axis = 0; axis < 3; axis++)
            {
                WriteCommandInt(USERCMD_AIM_DIRECTION + 4 * axis, view_as<int>(heading[axis]));
                WriteCommandInt(USERCMD_MUZZLE_ANGLES + 4 * axis, view_as<int>(aim[axis]));
            }
            SDKCall(g_processUsercmds, client, g_userCmd, 1, 1, 0, false);
            g_userCmds[client]++;
        }
    }
    StopCost(COST_GAME_FRAME);
}

// The velocity and view the game gave a puppet once a user command ran.
public void OnPlayerRunCmdPost(int client, int buttons)
{
    ReleaseServerKick(client);
    if (!IsPuppet(client) || !IsPlayerAlive(client))
    {
        return;
    }
    if (Measuring() && !RoundRulesOn())
    {
        MeasureRunCmdPost(client);
        FireControlRunCmdPost(client);
    }
    else if (g_roundLive)
    {
        NoteShot(client, buttons);
    }
    GetEntPropVector(client, Prop_Data, "m_vecAbsVelocity", g_readVel[client]);
    GetClientEyeAngles(client, g_readAngles[client]);
}

// The active weapon of `client`, or -1, and its clip in `clip`: -1 when the weapon has none.
// The netprops are the ones tug2's gg2_mstats2.sp reads to check its shot counts.
int ActiveWeapon(int client, int &clip)
{
    clip = -1;
    int weapon = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (weapon == -1 || !IsValidEntity(weapon))
    {
        return -1;
    }
    if (HasEntProp(weapon, Prop_Send, "m_iClip1"))
    {
        clip = GetEntProp(weapon, Prop_Send, "m_iClip1");
    }
    return weapon;
}

// True when `weapon` can fire again: its next primary attack time has come.
bool WeaponReady(int weapon)
{
    if (!HasEntProp(weapon, Prop_Send, "m_flNextPrimaryAttack"))
    {
        return true;
    }
    return GetEntPropFloat(weapon, Prop_Send, "m_flNextPrimaryAttack") <= GetGameTime();
}

// True when a trigger press in this command fires `weapon`. The game compares its next primary attack time with the
// player's own clock (m_nTickBase), which runs 2 ticks ahead of the server's for a player with weapon prediction.
// WeaponReady reads the server's clock, so a trigger that waits for it loses those 2 ticks with every round.
bool CanFire(int client, int weapon)
{
    if (!HasEntProp(weapon, Prop_Send, "m_flNextPrimaryAttack"))
    {
        return true;
    }
    float clock = float(GetEntProp(client, Prop_Send, "m_nTickBase")) * GetTickInterval();
    return GetEntPropFloat(weapon, Prop_Send, "m_flNextPrimaryAttack") <= clock;
}

// True while `weapon` reloads (smlib's Weapon_IsReloading reads the same netprop).
bool InReload(int weapon)
{
    return HasEntProp(weapon, Prop_Data, "m_bInReload") && GetEntProp(weapon, Prop_Data, "m_bInReload") != 0;
}

// The rounds `weapon` can fire without a reload: the clip and the round in the chamber. -1 without a clip.
int LoadedRounds(int weapon, int clip)
{
    return clip < 0 ? -1 : clip + (MagazineChambered(weapon) == 1 ? 1 : 0);
}

// Whether the plugin reloads an empty gun of `client` by itself: only for a measurement that shoots through the normal
// command path and orders no reload.
bool ReloadsByItself(int client)
{
    return g_autoReload.BoolValue || FireControlShooting(client);
}

// Whether this command presses reload: once for each order that came in, at the first command with the button up.
// An order that comes while the gun reloads is dropped, as the simulator does.
bool ReloadPress(int client, int weapon, int rounds)
{
    if (InReload(weapon))
    {
        g_reloadOrder[client] = false;
        return false;
    }
    if (g_reloadDown[client] || (!g_reloadOrder[client] && (rounds != 0 || !ReloadsByItself(client))))
    {
        return false;
    }
    g_reloadOrder[client] = false;
    return true;
}

// Whether `client` lies still to fire. The game stops a prone player while the attack key is down, and it lowers the gun
// of one that crawls. The puppet taps the key, so without this it would crawl on between two shots and never fire. With an
// empty gun, or while it reloads, its key is up and it may crawl.
bool FiresProne(int client, bool fire)
{
    if (!fire || GetEntProp(client, Prop_Send, "m_iCurrentStance") != STANCE_PRONE)
    {
        return false;
    }
    int clip;
    int weapon = ActiveWeapon(client, clip);
    return weapon != -1 && LoadedRounds(weapon, clip) != 0 && !InReload(weapon);
}

// Whether the trigger that the last command of a prone puppet pressed stays down: until the gun has fired a round.
// Not with an empty chamber: the game works the pump of a gun only while the attack key is up.
bool ProneTriggerHeld(int client, int weapon, int rounds)
{
    return g_triggerDown[client] && g_roundsSincePress[client] == 0 && rounds > 0 && !InReload(weapon)
        && MagazineChambered(weapon) != 0 && GetEntProp(client, Prop_Send, "m_iCurrentStance") == STANCE_PRONE;
}

// The trigger and reload buttons of one user command. A held trigger fires a semi-automatic or pump
// weapon only once, so the trigger goes down only when it was up in the previous command and the
// weapon can fire again: every weapon then fires at its own cycle rate, an automatic one too. An
// order to reload comes before the trigger. The rounds read here are the ones NoteShot compares. A prone
// puppet keeps the trigger down until its gun has fired: after a crawl the gun is lowered at first.
int TriggerButtons(int client, bool fire)
{
    int clip;
    int weapon = ActiveWeapon(client, clip);
    g_clipWeapon[client] = weapon == -1 ? INVALID_ENT_REFERENCE : EntIndexToEntRef(weapon);
    g_clipBefore[client] = clip;
    int rounds = weapon == -1 ? -1 : LoadedRounds(weapon, clip);
    g_roundsBefore[client] = rounds;
    int buttons = 0;
    if (weapon != -1)
    {
        // Before anything here can change it.
        OrderNoteMode(weapon);
        if (ReloadPress(client, weapon, rounds))
        {
            buttons |= INS_RELOAD;
        }
        else if (rounds == 0)
        {
            // An empty gun: no trigger, and no reload without an order.
        }
        else if (OrderModeStep(client, weapon, buttons))
        {
            // The gun changes to the ordered fire mode first.
        }
        else if (g_orderMode[client] == ORDER_MODE_NONE && g_switchMode[client] == g_clipWeapon[client])
        {
            // The weapon fired more than one round for a press: a burst. Tap the fire-mode button,
            // in place of the trigger, once the burst is over, until it fires one round per press.
            if (!g_fireModeDown[client] && WeaponReady(weapon) && !InReload(weapon))
            {
                buttons |= INS_FIREMODE;
                g_switchMode[client] = INVALID_ENT_REFERENCE;
                char name[64];
                GetClientWeapon(client, name, sizeof(name));
                LogToGame("mapgen_puppet fire_mode uid=%d weapon=%s t=%.2f", GetClientUserId(client), name, RoundTime());
            }
        }
        else if (fire && ProneTriggerHeld(client, weapon, rounds))
        {
            buttons |= INS_ATTACK1;
        }
        else if (fire && !g_triggerDown[client] && CanFire(client, weapon))
        {
            buttons |= INS_ATTACK1;
            g_roundsSincePress[client] = 0;
        }
    }
    g_triggerDown[client] = (buttons & INS_ATTACK1) != 0;
    g_fireModeDown[client] = (buttons & INS_FIREMODE) != 0;
    g_reloadDown[client] = (buttons & INS_RELOAD) != 0;
    return buttons;
}

// A drop of the active weapon's clip over one user command is a shot that left the gun. `buttons` are
// the buttons the command ran with.
void NoteShot(int client, int buttons)
{
    int clip;
    int weapon = ActiveWeapon(client, clip);
    int ref = weapon == -1 ? INVALID_ENT_REFERENCE : EntIndexToEntRef(weapon);
    g_clipAfter[client] = clip;
    g_sprinting[client] = (buttons & INS_SPRINT) != 0;
    // A pump gun fires the round in its chamber and takes the next one from the clip later, so both count.
    int fired = weapon == -1 ? 0 : g_roundsBefore[client] - LoadedRounds(weapon, clip);
    if (ref != g_clipWeapon[client] || clip < 0 || fired <= 0)
    {
        return;
    }
    g_shots[client] += fired;
    g_roundsSincePress[client] += fired;
    if (g_roundsSincePress[client] > 1)
    {
        g_switchMode[client] = ref;
    }
    char name[64];
    GetClientWeapon(client, name, sizeof(name));
    // Both FindMuzzle results, read once the command fired, so a reader can compare them with where the
    // bullets of the same command struck (the bullet_hit and wall_hit lines).
    char muzzleFalse[96];
    char muzzleTrue[96];
    BulletMuzzles(client, muzzleFalse, muzzleTrue, sizeof(muzzleFalse));
    // `target`, `los`, the muzzle fields and `range` are those of this command's line-of-fire check.
    LogToGame("mapgen_puppet shot uid=%d weapon=%s clip_before=%d clip_after=%d sprint=%d target=%d los=%d muzzle_hit=%d muzzle_offset=%.1f muzzle_err=%.1f range=%.1f find_muzzle_false=%s find_muzzle_true=%s t=%.2f",
        GetClientUserId(client), name, g_clipBefore[client], clip, (buttons & INS_SPRINT) != 0, g_targetUser[client],
        g_los[client], g_muzzleHit[client], g_muzzleOffset[client], g_muzzleErr[client], g_range[client], muzzleFalse,
        muzzleTrue, RoundTime());
}

// Turns `current` toward `wanted` by at most `step` degrees, the short way round.
// The most `client`'s view turns in a tick of `tick` game seconds, in degrees on each axis: the smaller of
// mapgen_puppet_turn_rate and the theater's turn limit for its state, as the simulator's motor turns. A prone
// puppet that moves crawls; a standing one sprints when it holds sprint or moves faster than
// mapgen_puppet_sprint_speed, as the simulator counts a step above the run speed. mapgen.build.puppet_level0.turn_state is the Python form.
float TurnStep(int client, float tick)
{
    float velocity[3];
    GetEntPropVector(client, Prop_Data, "m_vecVelocity", velocity);
    float speed = SquareRoot(velocity[0] * velocity[0] + velocity[1] * velocity[1]);
    int stance = GetEntProp(client, Prop_Send, "m_iCurrentStance");
    int state = TURN_STAND;
    if (stance == STANCE_PRONE)
    {
        state = speed > CRAWL_SPEED ? TURN_CRAWL : TURN_PRONE;
    }
    else if (stance == 1)
    {
        state = TURN_CROUCH;
    }
    else if (g_sprinting[client] || speed > g_sprintSpeed.FloatValue)
    {
        state = TURN_SPRINT;
    }
    float rate = g_turnRate.FloatValue;
    float limit = g_turnLimit[state].FloatValue;
    return (limit < rate ? limit : rate) * tick;
}

// Draws how many decision steps decision noise holds `client`'s aim back by for the next decision step, as
// the simulator's level-0 environment holds back its scripted aim: a whole number of steps from 0 to
// mapgen_puppet_decision_noise over DECISION_STEP, never going back to an older decision than the step
// before, so it grows by one step at most. mapgen.build.puppet_level0.DecisionLag is the Python form.
void DrawDecisionLag(int client)
{
    int most = RoundToFloor(g_decisionNoise.FloatValue / DECISION_STEP + 0.000001);
    int drawn = RoundToFloor(GetURandomFloat() * float(most + 1));
    if (drawn > most)
    {
        drawn = most;
    }
    int next = g_heldSteps[client] + 1;
    g_heldSteps[client] = drawn < next ? drawn : next;
}

float TurnToward(float current, float wanted, float step)
{
    float delta = wanted - current;
    while (delta > 180.0)
    {
        delta -= 360.0;
    }
    while (delta < -180.0)
    {
        delta += 360.0;
    }
    if (delta > step)
    {
        delta = step;
    }
    else if (delta < -step)
    {
        delta = -step;
    }
    return current + delta;
}

float Clamp(float value, float low, float high)
{
    return value < low ? low : (value > high ? high : value);
}

// The angle in degrees in (-180, 180].
float WrapAngle(float angle)
{
    while (angle > 180.0)
    {
        angle -= 360.0;
    }
    while (angle <= -180.0)
    {
        angle += 360.0;
    }
    return angle;
}

// Turns the view `view` of `client`, the view the engine holds, so that its barrel points at `target`
// turned by the aim error `errorYaw` and `errorPitch` (degrees, pitch upward). The bullets leave along
// the barrel, which free aim and sway hold a few degrees off the view. The view aims at that point less
// an estimate of the barrel's offset from the view (g_barrelOffset), at most `step` degrees per axis.
// The estimate moves OFFSET_GAIN of the way toward the offset read in this tick and stays within
// MAX_BARREL_OFFSET; a barrel more than BARREL_TRUST degrees off the aimed point resets it. The error is
// never added into the view, so a barrel that lags the view cannot wind the view up to the pitch clamp.
// The same steps, in the same order, are mapgen.build.puppet_level0.TickAim.tick. Records in
// g_steerErr the angle from the barrel to the aimed point before the turn.
void SteerBarrel(int client, const float eye[3], const float target[3], float errorYaw, float errorPitch, float step,
    float view[3])
{
    float muzzle[3];
    float barrel[3];
    float barrelAngles[3];
    float direction[3];
    float wanted[3];
    BulletPath(client, eye, muzzle, barrel);
    GetVectorAngles(barrel, barrelAngles);
    SubtractVectors(target, muzzle, direction);
    GetVectorAngles(direction, wanted);
    // Source pitch grows downward; the aim error's pitch is upward, as in the simulator.
    float aimed[3];
    aimed[0] = WrapAngle(wanted[0] - errorPitch);
    aimed[1] = WrapAngle(wanted[1] + errorYaw);
    float aimedDirection[3];
    GetAngleVectors(aimed, aimedDirection, NULL_VECTOR, NULL_VECTOR);
    g_steerErr[client] = AimError(barrelAngles, aimedDirection);
    float readPitch = WrapAngle(barrelAngles[0] - view[0]);
    float readYaw = WrapAngle(barrelAngles[1] - view[1]);
    float missPitch = WrapAngle(aimed[0] - view[0] - readPitch);
    float missYaw = WrapAngle(aimed[1] - view[1] - readYaw);
    if (FloatAbs(missYaw) > BARREL_TRUST || FloatAbs(missPitch) > BARREL_TRUST)
    {
        g_barrelOffset[client][0] = 0.0;
        g_barrelOffset[client][1] = 0.0;
    }
    else
    {
        g_barrelOffset[client][1] = Clamp(g_barrelOffset[client][1] + OFFSET_GAIN * (readYaw - g_barrelOffset[client][1]),
            -MAX_BARREL_OFFSET, MAX_BARREL_OFFSET);
        g_barrelOffset[client][0] = Clamp(g_barrelOffset[client][0] + OFFSET_GAIN * (readPitch - g_barrelOffset[client][0]),
            -MAX_BARREL_OFFSET, MAX_BARREL_OFFSET);
    }
    float goalYaw = aimed[1] - g_barrelOffset[client][1];
    float goalPitch = Clamp(aimed[0] - g_barrelOffset[client][0], -PITCH_LIMIT, PITCH_LIMIT);
    view[1] = WrapAngle(view[1] + Clamp(WrapAngle(goalYaw - view[1]), -step, step));
    view[0] = Clamp(view[0] + Clamp(WrapAngle(goalPitch - view[0]), -step, step), -PITCH_LIMIT, PITCH_LIMIT);
    view[2] = 0.0;
}

// The point a primitive steers to `t` seconds after it started, as mapgen.sim.kinematics places it.
void PrimitivePosition(int client, float speed, float t, float out[3])
{
    float origin[3];
    origin = g_primitiveOrigin[client];
    float point[3];
    point = g_heldPrimitivePoint[client];
    float side = float(g_heldPrimitiveSide[client]);
    out[2] = origin[2];
    if (g_heldPrimitive[client] == PRIMITIVE_PIE_CORNER)
    {
        float start = ArcTangent2(origin[1] - point[1], origin[0] - point[0]);
        float sweep = DegToRad(PIE_SWEEP) * side;
        float angle = start + Clamp(speed * t / (CORNER_RADIUS * FloatAbs(sweep)), -1.0, 1.0) * sweep;
        out[0] = point[0] + CORNER_RADIUS * Cosine(angle);
        out[1] = point[1] + CORNER_RADIUS * Sine(angle);
        return;
    }
    float yaw = ArcTangent2(point[1] - origin[1], point[0] - origin[0]);
    float rightX = Sine(yaw);
    float rightY = -Cosine(yaw);
    float offset;
    if (g_heldPrimitive[client] == PRIMITIVE_PEEK)
    {
        float outTime = PEEK_OFFSET / (speed > 0.000001 ? speed : 0.000001);
        if (t < outTime)
        {
            offset = speed * t;
        }
        else if (t < outTime + g_heldPeek[client])
        {
            offset = PEEK_OFFSET;
        }
        else
        {
            offset = PEEK_OFFSET - speed * (t - outTime - g_heldPeek[client]);
            if (offset < 0.0)
            {
                offset = 0.0;
            }
        }
        offset *= side;
    }
    else
    {
        float width = speed * STRAFE_SPEED_FACTOR * STRAFE_PERIOD;
        float phase = t / STRAFE_PERIOD;
        phase -= 2.0 * float(RoundToFloor(phase / 2.0));
        offset = side * width * (phase <= 1.0 ? phase : 2.0 - phase);
    }
    out[0] = origin[0] + rightX * offset;
    out[1] = origin[1] + rightY * offset;
}

// Level 0 of an intent for one tick: sets the view in `view`, the wished move on the map plane in
// `dx`, `dy` (a unit vector or zero) with its speed in `input`, and returns whether to fire.
bool RunIntent(int client, const float origin[3], const float eye[3], float view[3], float &dx, float &dy, float &input)
{
    float now = GetGameTime();
    float tick = GetTickInterval();
    int primitive = g_intentPrimitive[client];
    if (primitive != g_heldPrimitive[client] || g_intentPrimitiveSide[client] != g_heldPrimitiveSide[client]
        || GetVectorDistance(g_intentPrimitivePoint[client], g_heldPrimitivePoint[client]) > 0.0
        || (primitive == PRIMITIVE_PEEK && g_orderPeek[client] != g_heldPeek[client]))
    {
        g_heldPeek[client] = g_orderPeek[client];
        g_heldPrimitive[client] = primitive;
        g_heldPrimitivePoint[client] = g_intentPrimitivePoint[client];
        g_heldPrimitiveSide[client] = g_intentPrimitiveSide[client];
        g_primitiveSince[client] = now;
        g_primitiveOrigin[client] = origin;
    }
    float cap = g_intentCrouch[client] ? MAX_CROUCH_SPEED : OrderSprints(client) ? SPRINT_INPUT : MAX_SPEED;
    float speed = g_intentSpeed[client] < 0.0 ? cap : Clamp(g_intentSpeed[client], 0.0, cap);

    dx = 0.0;
    dy = 0.0;
    input = 0.0;
    float goal[3];
    bool moving = false;
    float arrive = ARRIVE_DISTANCE;
    if (primitive != PRIMITIVE_NONE)
    {
        PrimitivePosition(client, speed, now - g_primitiveSince[client] + tick, goal);
        moving = true;
        arrive = PRIMITIVE_ARRIVE;
    }
    else if (g_intentMove[client])
    {
        goal = g_intentMovePoint[client];
        moving = true;
    }
    if (moving)
    {
        float gx = goal[0] - origin[0];
        float gy = goal[1] - origin[1];
        float length = SquareRoot(gx * gx + gy * gy);
        if (length >= arrive)
        {
            dx = gx / length;
            dy = gy / length;
            // A primitive steers to where it is due this tick and no farther.
            input = primitive != PRIMITIVE_NONE && length / tick < speed ? length / tick : speed;
        }
    }

    int kind = g_intentAimKind[client];
    if (kind != g_heldAimKind[client] || (kind == AIM_AGENT && g_intentAimAgent[client] != g_heldAimAgent[client])
        || (kind == AIM_POINT && GetVectorDistance(g_intentAimPoint[client], g_heldAimPoint[client]) > 0.0))
    {
        g_heldAimKind[client] = kind;
        g_heldAimAgent[client] = g_intentAimAgent[client];
        g_heldAimPoint[client] = g_intentAimPoint[client];
        g_aimSince[client] = now;
        g_barrelOffset[client][0] = 0.0;
        g_barrelOffset[client][1] = 0.0;
    }
    float target[3];
    bool aiming = false;
    if (kind == AIM_POINT)
    {
        target = g_intentAimPoint[client];
        aiming = now >= g_aimSince[client] + g_reactionTime.FloatValue - 0.0001;
    }
    else if (kind == AIM_AGENT)
    {
        int other = GetClientOfUserId(g_intentAimAgent[client]);
        if (other != 0 && IsClientInGame(other) && IsPlayerAlive(other))
        {
            LaggedTarget(client, other, target);
            OrderAimHeight(client, other, target);
            aiming = !AimWaits(client, other, now, g_aimSince[client]);
        }
    }
    float step = TurnStep(client, tick);
    OrderErrorOut(client, view);
    OrderErrorForget(client);
    if (g_orderTurns[client])
    {
        // The policy turns the view itself; it holds still while it reacts to a new target.
        if (kind == AIM_NONE || aiming)
        {
            OrderTurnStep(client, step, tick, view);
        }
        if (aiming || g_orderAlongView[client])
        {
            OrderErrorIn(client, g_intentAimError[client][0], g_intentAimError[client][1], view);
        }
        if (g_orderAlongView[client])
        {
            return g_intentFire[client];
        }
        return aiming && g_intentFire[client] && kind == AIM_AGENT && EnemyInSight(client, g_intentAimAgent[client]);
    }
    if (aiming)
    {
        SteerBarrel(client, eye, target, g_intentAimError[client][0], g_intentAimError[client][1], step, view);
        // The fire cone is checked against the barrel the game reads in CheckLineOfFire, not against
        // where this turn should put it: the barrel lags the view inside the free-aim deadzone.
        return g_intentFire[client] && kind == AIM_AGENT && EnemyInSight(client, g_intentAimAgent[client]);
    }
    if (kind == AIM_NONE && input > 0.0)
    {
        // With nothing to aim at, the puppet looks where it goes, so it walks forward at full speed.
        view[1] = TurnToward(view[1], RadToDeg(ArcTangent2(dy, dx)), step);
        view[2] = 0.0;
    }
    return g_orderAlongView[client] && g_intentFire[client];
}

public bool TraceSkipShooter(int entity, int mask, any shooter)
{
    return entity != shooter;
}

// What ends the line of fire along a view: the world and a living enemy of `shooter`. A bullet goes through a window and
// may go through a prop, so a teammate behind one is still in the line.
public bool TraceViewLine(int entity, int mask, any shooter)
{
    if (entity < 1 || entity > MaxClients)
    {
        return entity == 0;
    }
    return IsClientInGame(entity) && IsPlayerAlive(entity) && GetClientTeam(entity) != GetClientTeam(shooter);
}

// Prepares what PelletsOf asks the game.
void PelletsPrepare(GameData conf)
{
    StartPrepSDKCall(SDKCall_Entity);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSWeapon::GetPrimaryAmmoType"))
    {
        PrepSDKCall_SetReturnInfo(SDKType_PlainOldData, SDKPass_Plain);
        g_primaryAmmoType = EndPrepSDKCall();
    }
    StartPrepSDKCall(SDKCall_Static);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "GetAmmoDef"))
    {
        PrepSDKCall_SetReturnInfo(SDKType_PlainOldData, SDKPass_Plain);
        g_ammoTable = EndPrepSDKCall();
    }
    StartPrepSDKCall(SDKCall_Raw);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CAmmoDef::GetAmmoOfIndex"))
    {
        PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
        PrepSDKCall_SetReturnInfo(SDKType_PlainOldData, SDKPass_Plain);
        g_ammoRow = EndPrepSDKCall();
    }
    g_ammoPellets = conf.GetOffset("Ammo_t::bulletcount");
}

bool PelletsKnown()
{
    return g_primaryAmmoType != null && g_ammoTable != null && g_ammoRow != null && g_ammoPellets != -1;
}

// How many pellets one round of `weapon` fires: the `bulletcount` that the theater gives the ammunition the weapon
// loads now, found as CINSWeaponBallistic::FireBullet finds it. 1 for a bullet and for a weapon without ammunition.
int PelletsOf(int weapon)
{
    if (!PelletsKnown() || weapon <= MaxClients || !IsValidEntity(weapon))
    {
        return 1;
    }
    Address table = view_as<Address>(SDKCall(g_ammoTable));
    Address row = view_as<Address>(SDKCall(g_ammoRow, table, SDKCall(g_primaryAmmoType, weapon)));
    int pellets = row == Address_Null ? 1 : LoadFromAddress(row + view_as<Address>(g_ammoPellets), NumberType_Int32);
    return pellets > 1 ? pellets : 1;
}

// The line-of-fire radius of the weapon `client` holds: wider when its round is more than one pellet, as
// mapgen.build.puppet_level0.line_of_fire_radius.
float LineOfFireRadius(int client)
{
    int weapon = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    return PelletsOf(weapon) > 1 ? SHOTGUN_LINE_OF_FIRE_RADIUS : LINE_OF_FIRE_RADIUS;
}

// The distance from `point` to the segment from `start` to `end`, its ends included, as
// mapgen.build.puppet_level0._segment_miss.
float SegmentMiss(const float point[3], const float start[3], const float end[3])
{
    float line[3];
    float offset[3];
    SubtractVectors(end, start, line);
    SubtractVectors(point, start, offset);
    float length2 = GetVectorDotProduct(line, line);
    float along = length2 > 0.0 ? Clamp(GetVectorDotProduct(offset, line) / length2, 0.0, 1.0) : 0.0;
    ScaleVector(line, along);
    return GetVectorDistance(offset, line);
}

// How close the body of `other` comes to the shot from `start` to `end`: the least distance of its
// feet, its eyes and the point between, so a crouched teammate and a low shot through a chest count.
float BodyMiss(int other, const float start[3], const float end[3])
{
    float feet[3];
    float head[3];
    float middle[3];
    GetClientAbsOrigin(other, feet);
    GetClientEyePosition(other, head);
    AddVectors(feet, head, middle);
    ScaleVector(middle, 0.5);
    float miss = SegmentMiss(feet, start, end);
    float m = SegmentMiss(middle, start, end);
    if (m < miss)
    {
        miss = m;
    }
    m = SegmentMiss(head, start, end);
    return m < miss ? m : miss;
}

// The teammate of `client` in its line of fire, or 0. The shot is checked along two segments from
// `eye`: to the eyes of the target (`target`) and along the view the puppet holds (`aimed`, the same
// length), since the aim error turns the view off the target by up to FIRE_CONE degrees. A teammate
// blocks when the engine trace to the target hits it first, or when its body comes closer than
// `radius` to either segment, the ends included: a teammate pressed against the shooter, even a step
// behind its eyes, stands where the bullets leave the gun. Of the blockers, the one nearest the
// shooter is returned; `miss` gets its distance to the shot and `traced` the entity the trace hit
// (-1 for none). mapgen.build.puppet_level0.line_of_fire_blocker is the Python form.
int TeammateInLineOfFire(int client, const float eye[3], const float target[3], const float aimed[3], float radius,
    float &miss, int &traced)
{
    int team = GetClientTeam(client);
    Handle trace = TR_TraceRayFilterEx(eye, target, MASK_SHOT, RayType_EndPoint, TraceSkipShooter, client);
    int hit = TR_DidHit(trace) ? TR_GetEntityIndex(trace) : -1;
    delete trace;
    traced = hit;
    miss = 0.0;
    if (hit > 0 && hit <= MaxClients && IsClientInGame(hit) && GetClientTeam(hit) == team)
    {
        return hit;
    }
    int nearest = 0;
    float nearestDistance = 0.0;
    for (int other = 1; other <= MaxClients; other++)
    {
        if (other == client || !IsClientInGame(other) || !IsPlayerAlive(other) || GetClientTeam(other) != team)
        {
            continue;
        }
        float m = BodyMiss(other, eye, target);
        float viewMiss = BodyMiss(other, eye, aimed);
        if (viewMiss < m)
        {
            m = viewMiss;
        }
        if (m >= radius)
        {
            continue;
        }
        float feet[3];
        GetClientAbsOrigin(other, feet);
        float distance = GetVectorDistance(feet, eye);
        if (nearest == 0 || distance < nearestDistance)
        {
            nearest = other;
            nearestDistance = distance;
            miss = m;
        }
    }
    return nearest;
}

// The unit move on the map plane across the line from `eye` to `target`, to the side away from
// `blocker`, as mapgen.build.puppet_level0.sidestep.
void Sidestep(const float eye[3], const float target[3], const float blocker[3], float &dx, float &dy)
{
    float lx = target[0] - eye[0];
    float ly = target[1] - eye[1];
    float length = SquareRoot(lx * lx + ly * ly);
    dx = 0.0;
    dy = 0.0;
    if (length <= 0.0)
    {
        return;
    }
    float cross = lx * (blocker[1] - eye[1]) - ly * (blocker[0] - eye[0]);
    // The blocker on the left (or on the line) sends the puppet right.
    float side = cross >= 0.0 ? 1.0 : -1.0;
    dx = side * ly / length;
    dy = -side * lx / length;
}

// Moves `point` on the body of `other` by one tick of its velocity: where it is when the user command
// runs, not where the last tick left it.
void Lead(int other, float point[3])
{
    float velocity[3];
    GetEntPropVector(other, Prop_Data, "m_vecAbsVelocity", velocity);
    ScaleVector(velocity, GetTickInterval());
    AddVectors(point, velocity, point);
}

// Records the eye position of every living player for this game frame (see LaggedTarget).
void RecordEyeHistory()
{
    float now = GetGameTime();
    for (int client = 1; client <= MaxClients; client++)
    {
        if (!IsClientInGame(client) || !IsPlayerAlive(client))
        {
            g_historyCount[client] = 0;
            continue;
        }
        int slot = g_historyNext[client];
        GetClientEyePosition(client, g_historyEye[client][slot]);
        g_historyTime[client][slot] = now;
        g_historyNext[client] = (slot + 1) % HISTORY_TICKS;
        if (g_historyCount[client] < HISTORY_TICKS)
        {
            g_historyCount[client]++;
        }
    }
}

// The point `client`'s view aims at on `other`: its eyes where they were mapgen_puppet_tracking_lag game
// seconds ago, plus the decision steps the decision noise holds `client`'s aim back by, the newest sample
// at or before then, or the oldest sample kept. With no sample yet it is the eyes now.
// mapgen.build.puppet_level0.TargetHistory is the Python form.
void LaggedTarget(int client, int other, float out[3])
{
    int count = g_historyCount[other];
    if (count == 0)
    {
        GetClientEyePosition(other, out);
        return;
    }
    float lag = g_trackingLag.FloatValue + float(g_heldSteps[client]) * DECISION_STEP;
    float cutoff = GetGameTime() - lag + 0.000001;
    int oldest = (g_historyNext[other] - count + HISTORY_TICKS) % HISTORY_TICKS;
    int found = oldest;
    for (int i = 1; i < count; i++)
    {
        int slot = (oldest + i) % HISTORY_TICKS;
        if (g_historyTime[other][slot] > cutoff)
        {
            break;
        }
        found = slot;
    }
    for (int axis = 0; axis < 3; axis++)
    {
        out[axis] = g_historyEye[other][found][axis];
    }
}

// Whether the aim of `client` at `other` waits its reaction time at `now`: `since` is the game time
// the target was first held in sight, -1 while it is out of sight, so the reaction time starts again
// in the first tick it is back in sight.
bool AimWaits(int client, int other, float now, float &since)
{
    if (!Sees(client, other))
    {
        since = -1.0;
        return true;
    }
    if (since < 0.0)
    {
        since = now;
    }
    return now < since + g_reactionTime.FloatValue - 0.0001;
}

// The live aim point on `other`: its eyes, led by its velocity (see Lead). The view and the line of
// fire use it in every tick, so a moving target is never aimed at where the brain last saw it.
void LiveTarget(int other, float out[3])
{
    GetClientEyePosition(other, out);
    Lead(other, out);
}

// Whether a shot of `client` from `eye` reaches the player `other`: a MASK_SHOT trace, the shooter
// skipped, to the eyes or to the chest of `other` (each led by its velocity) hits `other` first. The puppet's own sight check
// (`Sees`) counts only the world, so it sees through props, windows and teammates that stop a bullet.
bool ShotReaches(int client, int other, const float eye[3])
{
    float feet[3];
    float points[2][3];
    GetClientAbsOrigin(other, feet);
    GetClientEyePosition(other, points[0]);
    for (int i = 0; i < 3; i++)
    {
        points[1][i] = feet[i] + (points[0][i] - feet[i]) * CHEST_HEIGHT_SHARE;
    }
    for (int p = 0; p < 2; p++)
    {
        float ray[3];
        float end[3];
        Lead(other, points[p]);
        SubtractVectors(points[p], eye, ray);
        NormalizeVector(ray, ray);
        ScaleVector(ray, SHOT_TRACE_OVERSHOOT);
        AddVectors(points[p], ray, end);
        Handle trace = TR_TraceRayFilterEx(eye, end, MASK_SHOT, RayType_EndPoint, TraceSkipShooter, client);
        int hit = TR_DidHit(trace) ? TR_GetEntityIndex(trace) : -1;
        delete trace;
        if (hit == other)
        {
            return true;
        }
    }
    return false;
}

// Writes the view `view` of `client` to the places mapgen_puppet_fire_angles names, so the weapon fires
// along the view: the eye-angle netprops a network client's commands set, and the view model, whose
// muzzle attachment the weapon may take the bullet's direction from.
void HoldFireAngles(int client, const float view[3])
{
    int mode = g_fireAngles.IntValue;
    if ((mode & FIRE_ANGLES_EYE_PROP) != 0 && HasEntProp(client, Prop_Send, "m_angEyeAngles[0]")
        && HasEntProp(client, Prop_Send, "m_angEyeAngles[1]"))
    {
        SetEntPropFloat(client, Prop_Send, "m_angEyeAngles[0]", view[0]);
        SetEntPropFloat(client, Prop_Send, "m_angEyeAngles[1]", view[1]);
    }
    if ((mode & FIRE_ANGLES_VIEWMODEL) != 0 && HasEntProp(client, Prop_Send, "m_hViewModel"))
    {
        int viewModel = GetEntPropEnt(client, Prop_Send, "m_hViewModel", 0);
        if (viewModel > MaxClients && IsValidEntity(viewModel))
        {
            float eye[3];
            GetClientEyePosition(client, eye);
            TeleportEntity(viewModel, eye, view, NULL_VECTOR);
        }
    }
}

// The path the bullets of `client` take in this command: from the eye along the aim direction that
// OnGameFrame wrote into the command (g_cmdAim). CINSWeapon::FindMuzzle is only logged: for a puppet
// it gave the eye and a direction along +x, and later a direction far off the real bullets.
void BulletPath(int client, const float eye[3], float start[3], float direction[3])
{
    start = eye;
    GetAngleVectors(g_cmdAim[client], direction, NULL_VECTOR, NULL_VECTOR);
}

// What a MASK_SHOT trace of `client`, the shooter skipped, from `start` along the unit `direction` hits
// first within `distance` units plus SHOT_TRACE_OVERSHOOT: an entity index, or -1 for nothing. For a
// point target (`point`) a stop farther than FIRE_CONTROL_TARGET_RADIUS from `target` is -1 too.
int ShotHit(int client, const float start[3], const float direction[3], float distance, bool point, const float target[3])
{
    float end[3];
    end = direction;
    ScaleVector(end, distance + SHOT_TRACE_OVERSHOOT);
    AddVectors(start, end, end);
    Handle trace = TR_TraceRayFilterEx(start, end, MASK_SHOT, RayType_EndPoint, TraceSkipShooter, client);
    int hit = TR_DidHit(trace) ? TR_GetEntityIndex(trace) : -1;
    float stop[3];
    TR_GetEndPosition(stop, trace);
    delete trace;
    if (point && GetVectorDistance(stop, target) > FIRE_CONTROL_TARGET_RADIUS)
    {
        // A point target leaves `other` at 0, the world's entity index, so the bullet reaches it when it
        // stops in the wall at the point; a stop anywhere else is no hit on the target.
        hit = -1;
    }
    return hit;
}

// The aim error the brain drew for the target `client` aims at now (yaw, pitch up, in degrees).
void HeldAimError(int client, float &errorYaw, float &errorPitch)
{
    errorYaw = g_hasIntent[client] ? g_intentAimError[client][0] : g_aimError[client][0];
    errorPitch = g_hasIntent[client] ? g_intentAimError[client][1] : g_aimError[client][1];
}

// The bullet path of `client` (BulletPath) with the drawn aim error taken back out: where the barrel
// points with no error. mapgen.build.puppet_level0.aimed_barrel is the Python form.
void AimedBulletPath(int client, const float eye[3], float start[3], float direction[3])
{
    float errorYaw;
    float errorPitch;
    HeldAimError(client, errorYaw, errorPitch);
    float angles[3];
    angles = g_cmdAim[client];
    // Source pitch grows downward and the error's pitch upward, as SteerBarrel adds them.
    angles[0] = WrapAngle(angles[0] + errorPitch);
    angles[1] = WrapAngle(angles[1] - errorYaw);
    start = eye;
    GetAngleVectors(angles, direction, NULL_VECTOR, NULL_VECTOR);
}

// What the shot of `client` hits first along the bullet path with the aim error taken out (see
// ShotHit). The drawn error is meant to make the bullets miss, as a person's do: a trace along the
// barrel itself goes as wide of the target as the error puts it, and checked on that trace a puppet
// never fired at a far target. With no error this is `muzzleHit`, the trace along the barrel.
int AimedShotHit(int client, const float eye[3], int muzzleHit, float distance, bool point, const float target[3])
{
    float errorYaw;
    float errorPitch;
    HeldAimError(client, errorYaw, errorPitch);
    if (errorYaw == 0.0 && errorPitch == 0.0)
    {
        return muzzleHit;
    }
    float start[3];
    float direction[3];
    AimedBulletPath(client, eye, start, direction);
    return ShotHit(client, start, direction, distance, point, target);
}

// The largest angle in degrees between the barrel and a target `distance` units away that lets the
// puppet fire: the angle half a body covers there, kept between MIN_FIRE_CONE and FIRE_CONE.
float FireCone(float distance)
{
    if (distance <= 0.0)
    {
        return FIRE_CONE;
    }
    float size = RadToDeg(ArcTangent2(TARGET_HALF_WIDTH, distance));
    return Clamp(size, MIN_FIRE_CONE, FIRE_CONE);
}

// One line per tick for STEER_LOG_SECONDS after `client` starts to aim at the player of user id
// `userid`: the barrel error the game reads in this tick and the fire cone it must reach.
void LogSteer(int client, int userid)
{
    float now = GetGameTime();
    if (g_steerTarget[client] != userid)
    {
        g_steerTarget[client] = userid;
        g_steerSince[client] = now;
    }
    if (now - g_steerSince[client] <= STEER_LOG_SECONDS)
    {
        LogToGame("mapgen_puppet steer uid=%d target=%d muzzle_err=%.1f steer_err=%.1f fire_cone=%.1f range=%.1f since=%.3f t=%.2f",
            GetClientUserId(client), userid, g_muzzleErr[client], g_steerErr[client], g_fireCone[client], g_range[client],
            now - g_steerSince[client], RoundTime());
    }
}

// The angle in degrees between the view `view` and the direction `direction`.
float AimError(const float view[3], const float direction[3])
{
    float heading[3];
    float unit[3];
    GetAngleVectors(view, heading, NULL_VECTOR, NULL_VECTOR);
    NormalizeVector(direction, unit);
    return RadToDeg(ArcCosine(Clamp(GetVectorDotProduct(heading, unit), -1.0, 1.0)));
}

// Whether a shot of `client` from `from` reaches the point `target` on a wall: a MASK_SHOT trace, the
// shooter skipped, toward the point stops in the world within FIRE_CONTROL_TARGET_RADIUS of it.
bool PointReached(int client, const float from[3], const float target[3])
{
    float ray[3];
    float end[3];
    float stop[3];
    SubtractVectors(target, from, ray);
    NormalizeVector(ray, ray);
    ScaleVector(ray, SHOT_TRACE_OVERSHOOT);
    AddVectors(target, ray, end);
    Handle trace = TR_TraceRayFilterEx(from, end, MASK_SHOT, RayType_EndPoint, TraceSkipShooter, client);
    int hit = TR_DidHit(trace) ? TR_GetEntityIndex(trace) : -1;
    TR_GetEndPosition(stop, trace);
    delete trace;
    return hit == 0 && GetVectorDistance(stop, target) <= FIRE_CONTROL_TARGET_RADIUS;
}

// The end of the line of fire of `client` from `eye` along the view `angles` (see TraceViewLine).
void ViewLineEnd(int client, const float eye[3], const float angles[3], float end[3])
{
    float heading[3];
    GetAngleVectors(angles, heading, NULL_VECTOR, NULL_VECTOR);
    ScaleVector(heading, VIEW_LINE_LENGTH);
    AddVectors(eye, heading, end);
    Handle trace = TR_TraceRayFilterEx(eye, end, MASK_SHOT, RayType_EndPoint, TraceViewLine, client);
    TR_GetEndPosition(end, trace);
    delete trace;
}

// Holds the shot of a puppet that fires along its view while a teammate stands in the line: along the bullets of this
// command (g_cmdAim) and along the view it turns to. There is no target, so nothing else holds the shot.
void CheckViewLine(int client, const float eye[3], const float view[3], bool &fire)
{
    if (!fire)
    {
        return;
    }
    float barrel[3];
    float aimed[3];
    ViewLineEnd(client, eye, g_cmdAim[client], barrel);
    ViewLineEnd(client, eye, view, aimed);
    g_range[client] = GetVectorDistance(eye, barrel);
    float start[3];
    float direction[3];
    BulletPath(client, eye, start, direction);
    int hit = ShotHit(client, start, direction, g_range[client], false, barrel);
    if (hit > 0 && hit <= MaxClients && IsClientInGame(hit))
    {
        g_muzzleHit[client] = GetClientUserId(hit);
    }
    float miss;
    int traced;
    int blocker = TeammateInLineOfFire(client, eye, barrel, aimed, HeldFireRadius(client), miss, traced);
    if (blocker == 0)
    {
        g_lastBlocker[client] = 0;
        return;
    }
    fire = false;
    NoteBlocker(client, blocker, 0, miss, traced);
}

// The line-of-fire radius of `client`, wider while a teammate blocked its shot in the last tick: the shot waits until the
// teammates clear the margin too.
float HeldFireRadius(int client)
{
    float radius = LineOfFireRadius(client);
    return g_lastBlocker[client] == 0 ? radius : radius + LINE_OF_FIRE_RELEASE_MARGIN;
}

// Keeps the teammate that blocks the shot of `client` at the player of user id `userid` (0 along the view), with one line
// each time a new teammate starts to block, not one per tick.
void NoteBlocker(int client, int blocker, int userid, float miss, int traced)
{
    g_blockedBy[client] = GetClientUserId(blocker);
    if (g_lastBlocker[client] != g_blockedBy[client])
    {
        g_lastBlocker[client] = g_blockedBy[client];
        LogToGame("mapgen_puppet line_of_fire uid=%d blocker=%d team=%d target=%d miss=%.1f trace=%d t=%.2f",
            GetClientUserId(client), g_blockedBy[client], GetClientTeam(blocker), userid, miss, traced, RoundTime());
    }
}

// Records the agent `client` aims at for the diagnostic line, and holds the shot while a teammate
// stands in the line of fire: `fire` turns false. With `mapgen_puppet_movement_helpers` the wished move
// (`dx`, `dy`, `scale`) also steps sideways out of the line.
void CheckLineOfFire(int client, const float eye[3], const float view[3], bool &fire, float &dx, float &dy, float &scale)
{
    int userid = 0;
    if (g_hasIntent[client] ? g_intentAimKind[client] == AIM_AGENT : g_aimKind[client] == AIM_AGENT)
    {
        userid = g_hasIntent[client] ? g_intentAimAgent[client] : g_aimAgent[client];
    }
    g_targetUser[client] = 0;
    g_targetTeam[client] = 0;
    g_blockedBy[client] = 0;
    g_los[client] = 0;
    g_muzzleHit[client] = 0;
    g_muzzleOffset[client] = -1.0;
    g_muzzleErr[client] = -1.0;
    g_fireCone[client] = -1.0;
    g_range[client] = -1.0;
    if (g_hasIntent[client] && g_orderAlongView[client])
    {
        g_steerTarget[client] = 0;
        CheckViewLine(client, eye, view, fire);
        return;
    }
    int other = userid != 0 ? GetClientOfUserId(userid) : 0;
    float target[3];
    float direction[3];
    // The fire-control test's shooter aims at a point on a wall: the same checks run against it, with
    // the wall in place of the target player.
    bool point = FireControlTarget(client, target);
    if (!point)
    {
        if (other == 0 || !IsClientInGame(other) || !IsPlayerAlive(other))
        {
            g_steerTarget[client] = 0;
            return;
        }
        LiveTarget(other, target);
        if (g_brainSeen[client][other])
        {
            float feet[3];
            GetClientAbsOrigin(other, feet);
            g_brainShift[client] = GetVectorDistance(g_brainPos[client][other], feet);
            Format(g_targetBrain[client], sizeof(g_targetBrain[]), "%.1f,%.1f,%.1f", g_brainPos[client][other][0],
                g_brainPos[client][other][1], g_brainPos[client][other][2]);
        }
        else
        {
            g_brainShift[client] = -1.0;
            strcopy(g_targetBrain[client], sizeof(g_targetBrain[]), "none");
        }
        g_targetUser[client] = userid;
        g_targetTeam[client] = GetClientTeam(other);
    }
    g_range[client] = GetVectorDistance(eye, target);
    g_targetPos[client] = target;
    SubtractVectors(target, eye, direction);
    GetVectorAngles(direction, g_targetAngles[client]);
    g_targetAngles[client][0] = WrapAngle(g_targetAngles[client][0]);
    g_targetAngles[client][1] = WrapAngle(g_targetAngles[client][1]);
    g_aimErr[client] = AimError(view, direction);
    if (point)
    {
        g_los[client] = PointReached(client, eye, target) ? 1 : 0;
    }
    else
    {
        g_los[client] = ShotReaches(client, other, eye) ? 1 : 0;
    }
    // The bullet's own path: from the eye along the command's aim direction, as far as the target and
    // the overshoot past it that ShotReaches uses.
    float muzzle[3];
    float muzzleDirection[3];
    float muzzleAngles[3];
    float muzzleEnd[3];
    float toTarget[3];
    BulletPath(client, eye, muzzle, muzzleDirection);
    SubtractVectors(target, muzzle, toTarget);
    GetVectorAngles(muzzleDirection, muzzleAngles);
    g_muzzleOffset[client] = GetVectorDistance(eye, muzzle);
    g_muzzleErr[client] = AimError(muzzleAngles, toTarget);
    g_fireCone[client] = FireCone(GetVectorLength(toTarget));
    LogSteer(client, userid);
    muzzleEnd = muzzleDirection;
    ScaleVector(muzzleEnd, GetVectorLength(toTarget) + SHOT_TRACE_OVERSHOOT);
    AddVectors(muzzle, muzzleEnd, muzzleEnd);
    int muzzleHit = ShotHit(client, muzzle, muzzleDirection, GetVectorLength(toTarget), point, target);
    if (muzzleHit > 0 && muzzleHit <= MaxClients && IsClientInGame(muzzleHit))
    {
        g_muzzleHit[client] = GetClientUserId(muzzleHit);
    }
    if (!fire)
    {
        return;
    }
    if (g_steerErr[client] < 0.0 || g_steerErr[client] > g_fireCone[client])
    {
        // The barrel the game reads in this tick is still off the aimed point: keep turning, hold the shot.
        fire = false;
        return;
    }
    if (g_los[client] == 0)
    {
        // The shot would stop in a wall, a prop or a teammate before the target.
        fire = false;
        return;
    }
    // The shot along the view the puppet holds, as far as the target.
    float heading[3];
    float aimed[3];
    GetAngleVectors(view, heading, NULL_VECTOR, NULL_VECTOR);
    ScaleVector(heading, GetVectorLength(direction));
    AddVectors(eye, heading, aimed);
    float miss;
    int traced;
    float radius = HeldFireRadius(client);
    int blocker = TeammateInLineOfFire(client, eye, target, aimed, radius, miss, traced);
    if (blocker == 0)
    {
        // The bullet leaves from the muzzle: a teammate between the muzzle and the target, or near
        // that path, blocks it too.
        blocker = TeammateInLineOfFire(client, muzzle, target, muzzleEnd, radius, miss, traced);
    }
    if (blocker == 0 && AimedShotHit(client, eye, muzzleHit, GetVectorLength(toTarget), point, target) != other)
    {
        // The bullet, with the aim error taken out, would stop in a wall or a prop before the target.
        g_lastBlocker[client] = 0;
        fire = false;
        return;
    }
    if (blocker == 0)
    {
        g_lastBlocker[client] = 0;
        return;
    }
    float at[3];
    GetClientEyePosition(blocker, at);
    fire = false;
    NoteBlocker(client, blocker, userid, miss, traced);
    if (g_movementHelpers.BoolValue)
    {
        Sidestep(eye, target, at, dx, dy);
        scale = 1.0;
    }
}

// Whether `client` may fire at the player of user id `userid`: a living player of the other team
// whose eyes it sees.
bool EnemyInSight(int client, int userid)
{
    int other = GetClientOfUserId(userid);
    return other != 0 && other != client && IsClientInGame(other) && IsPlayerAlive(other)
        && GetClientTeam(other) != GetClientTeam(client) && Sees(client, other);
}

// Stuck detection for one user command: a wished move whose read speed stayed below STUCK_SPEED
// for STUCK_SECONDS starts a recovery of RECOVER_SECONDS, each to the other side. Turns the wished
// move (`dx`, `dy`) half aside while the puppet recovers, and returns whether to jump: on the first
// tick of a recovery only. mapgen.build.puppet_level0.StuckGuard is the Python form.
bool GuardStuck(int client, float wished, float &dx, float &dy)
{
    float now = GetGameTime();
    bool jump = false;
    if (now >= g_recoverUntil[client])
    {
        float read = SquareRoot(g_readVel[client][0] * g_readVel[client][0] + g_readVel[client][1] * g_readVel[client][1]);
        if (wished <= 0.0 || read >= STUCK_SPEED)
        {
            g_blockedSince[client] = -1.0;
            return false;
        }
        if (g_blockedSince[client] < 0.0)
        {
            g_blockedSince[client] = now;
            return false;
        }
        if (now - g_blockedSince[client] < STUCK_SECONDS - 0.000001)
        {
            return false;
        }
        g_blockedSince[client] = -1.0;
        g_recoverSide[client] = -g_recoverSide[client];
        g_recoverUntil[client] = now + RECOVER_SECONDS;
        // A policy that can jump decides itself when to.
        jump = !g_hasIntent[client] || !g_orderJumps[client];
        float origin[3];
        GetClientAbsOrigin(client, origin);
        LogToGame("mapgen_puppet stuck uid=%d side=%d x=%.1f y=%.1f z=%.1f t=%.2f", GetClientUserId(client),
            g_recoverSide[client], origin[0], origin[1], origin[2], RoundTime());
    }
    float side = float(g_recoverSide[client]);
    float x = dx + dy * side;
    float y = dy - dx * side;
    float length = SquareRoot(x * x + y * y);
    if (length > 0.0)
    {
        dx = x / length;
        dy = y / length;
    }
    return jump;
}

// Racking. The first draw of a weapon that a spawn or a resupply gave racks it, and the weapon cannot
// fire until the rack ends; pressing fire neither starts nor shortens it (the Racking values in
// docs/design/game-mechanics.md, measured by the rack tries of mapgen_measure.inc). So after a spawn,
// and after the puppet sends inventory_resupply, a puppet with mapgen_puppet_rack on draws each
// firearm in turn (the active one first) and waits until it can fire, then switches back to the
// weapon it held. Meanwhile it stands still and holds fire. Each racked firearm gives one line:
//   mapgen_puppet rack uid=U weapon=W t=S
// A firearm that is not ready RACK_WEAPON_SECONDS after its draw is left unracked and gives no line.
// The game refuses to lie down while the player looks more than this many degrees up, and up is a negative pitch
// (CINSGameMovement::CanChangeStance, server_srv.so 0x227680: it refuses below -10.0). A player who lies may look higher.
// The simulator's core has the same limit under the same name.
#define MAX_PRONE_ENTER_PITCH 10.0

#define RACK_WEAPONS 8
// The longest measured rack is under 3 s (m40a1: 2.97 s from the draw).
#define RACK_WEAPON_SECONDS 6.0
// A spawn whose firearms are not in hand this long after it racks nothing.
#define RACK_START_SECONDS 2.0

ConVar g_puppetRack;
bool g_rackArmed[MAXPLAYERS + 1];
float g_rackArmedAt[MAXPLAYERS + 1];
// Entity references of the firearms to rack, in order, and the one being racked.
int g_rackList[MAXPLAYERS + 1][RACK_WEAPONS];
int g_rackCount[MAXPLAYERS + 1];
int g_rackIndex[MAXPLAYERS + 1];
float g_rackDrawnAt[MAXPLAYERS + 1];
float g_rackSwitchAt[MAXPLAYERS + 1];

void RackCreateConVars()
{
    g_autoReload = CreateConVar("mapgen_puppet_auto_reload", "0", "1: a puppet with an empty gun presses reload without an order", _, true, 0.0, true, 1.0);
    g_puppetRack = CreateConVar("mapgen_puppet_rack", "1", "1: each puppet racks its firearms after a spawn or a resupply before it moves on", _, true, 0.0, true, 1.0);
    AddCommandListener(Command_Resupply, "inventory_resupply");
}

// Starts a rack for `client` at its next user command; the measurement runs its own draws.
void ArmRack(int client)
{
    g_rackArmed[client] = false;
    if (g_puppetRack == null || !g_puppetRack.BoolValue || Measuring() || !IsPuppet(client))
    {
        return;
    }
    g_rackArmed[client] = true;
    g_rackArmedAt[client] = GetGameTime();
    g_rackCount[client] = 0;
    g_rackIndex[client] = 0;
}

void DisarmRack(int client)
{
    g_rackArmed[client] = false;
}

// A puppet's resupply refills its kit, and the refilled firearms rack again. The listener runs before
// the command, so the rack lists the weapons at the next user command, after the resupply.
public Action Command_Resupply(int client, const char[] command, int argc)
{
    if (client > 0 && client <= MaxClients && IsClientInGame(client))
    {
        ArmRack(client);
    }
    return Plugin_Continue;
}

// Lists the puppet's firearms (weapons with a magazine), the active one first. Returns how many.
int ListRackWeapons(int client)
{
    int count = 0;
    int active = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (active > 0 && IsValidEntity(active) && MeasureMaxClip(active) > 0)
    {
        g_rackList[client][count++] = EntIndexToEntRef(active);
    }
    int slots = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
    for (int i = 0; i < slots && count < RACK_WEAPONS; i++)
    {
        int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", i);
        if (weapon > 0 && weapon != active && IsValidEntity(weapon) && MeasureMaxClip(weapon) > 0)
        {
            g_rackList[client][count++] = EntIndexToEntRef(weapon);
        }
    }
    return count;
}

void DrawRackWeapon(int client, float now)
{
    g_rackDrawnAt[client] = now;
    g_rackSwitchAt[client] = now;
}

// One user command of a rack. Returns true while the puppet racks: it then stands still and holds fire.
bool RackStep(int client)
{
    if (!g_rackArmed[client])
    {
        return false;
    }
    float now = GetGameTime();
    if (g_rackCount[client] == 0)
    {
        g_rackCount[client] = ListRackWeapons(client);
        if (g_rackCount[client] == 0)
        {
            g_rackArmed[client] = now - g_rackArmedAt[client] < RACK_START_SECONDS;
            return g_rackArmed[client];
        }
        g_rackIndex[client] = 0;
        // The active firearm's draw came with the spawn or the resupply.
        g_rackDrawnAt[client] = now;
        g_rackSwitchAt[client] = now + MEASURE_SWITCH_SECONDS;
    }
    int index = g_rackIndex[client];
    int weapon = EntRefToEntIndex(g_rackList[client][index]);
    if (weapon != INVALID_ENT_REFERENCE && MeasureRackReady(client, weapon))
    {
        char name[64];
        GetEntityClassname(weapon, name, sizeof(name));
        LogToGame("mapgen_puppet rack uid=%d weapon=%s t=%.2f", GetClientUserId(client), name, RoundTime());
        index = ++g_rackIndex[client];
        DrawRackWeapon(client, now);
    }
    else if (weapon == INVALID_ENT_REFERENCE || now - g_rackDrawnAt[client] >= RACK_WEAPON_SECONDS)
    {
        index = ++g_rackIndex[client];
        DrawRackWeapon(client, now);
    }
    if (index >= g_rackCount[client])
    {
        // Back to the weapon the puppet held when the rack started.
        MeasureSwitch(client, EntRefToEntIndex(g_rackList[client][0]));
        g_rackArmed[client] = false;
        return false;
    }
    weapon = EntRefToEntIndex(g_rackList[client][index]);
    if (weapon != INVALID_ENT_REFERENCE && GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") != weapon
        && now >= g_rackSwitchAt[client])
    {
        MeasureSwitch(client, weapon);
        g_rackSwitchAt[client] = now + MEASURE_SWITCH_SECONDS;
    }
    return true;
}

public Action OnPlayerRunCmd(int client, int &buttons, int &impulse, float vel[3], float angles[3], int &weapon)
{
    // The stock bot of a stock-fire try stays where the try put it.
    if (StockFireHold(client, buttons, vel))
    {
        return Plugin_Changed;
    }
    // A bot-fire try holds the game's own bot in place.
    if (g_roundLive && Measuring() && BotFireRunCmd(client, buttons, vel))
    {
        return Plugin_Changed;
    }
    if (!g_roundLive || !IsPuppet(client) || !IsPlayerAlive(client))
    {
        return Plugin_Continue;
    }
    HoldServerKick(client);
    g_costProfiler[COST_RUN_CMD].Start();
    // The shooter of the fire-control test runs the normal command path, so the real fire gate decides.
    bool fireControl = FireControlShooting(client);
    // A round-rules try presses no key: the plugin places its players.
    if (RoundRulesOn())
    {
        StopCost(COST_RUN_CMD);
        return Plugin_Continue;
    }
    if (Measuring() && !fireControl)
    {
        Action measured = MeasureRunCmd(client, buttons, vel, angles);
        StopCost(COST_RUN_CMD);
        return measured;
    }
    float eye[3];
    float origin[3];
    float view[3];
    GetClientEyePosition(client, eye);
    GetClientAbsOrigin(client, origin);
    GetClientEyeAngles(client, view);
    float seen[3];
    seen = view;

    float dx = 0.0;
    float dy = 0.0;
    // The move input as a share of MOVE_INPUT; an intent asks for its own speed.
    float scale = 1.0;
    bool fire = g_fire[client];
    g_steerErr[client] = -1.0;
    if (g_hasIntent[client])
    {
        float input;
        fire = RunIntent(client, origin, eye, view, dx, dy, input);
        scale = input / MOVE_INPUT;
    }
    else
    {
        HeldCommandMove(client, origin, dx, dy);
        HeldCommandView(client, eye, dx, dy, view);
        fire = fire && g_aimKind[client] == AIM_AGENT && EnemyInSight(client, g_aimAgent[client]);
        if (fireControl)
        {
            // The fire-control test's shooter aims at a point, not at an enemy: the line of fire alone decides.
            fire = g_fire[client];
        }
    }
    if (RackStep(client))
    {
        // A racking puppet moves out only when each firearm can fire.
        dx = 0.0;
        dy = 0.0;
        fire = false;
    }
    int throwButtons = 0;
    bool throwing = ThrowStep(client, eye, seen, throwButtons);
    // Only the hands and, near the release, the view: a throw of a model of the simulator's core.
    bool walks = throwing && ThrowWalks(client);
    if (walks)
    {
        if (ThrowAims(client))
        {
            OrderErrorForget(client);
            view = seen;
        }
        fire = false;
    }
    else if (throwing)
    {
        // The throw has the hands, the feet and the view.
        OrderErrorForget(client);
        view = seen;
        dx = 0.0;
        dy = 0.0;
        fire = false;
    }
    // The trigger of a charge has the hands, but the puppet walks on.
    bool triggering = !throwing && (ChargeStep(client, throwButtons) || PlantStep(client, throwButtons));
    fire = fire && !triggering;
    CheckLineOfFire(client, eye, view, fire, dx, dy, scale);
    if (FiresProne(client, fire))
    {
        dx = 0.0;
        dy = 0.0;
    }
    if (fireControl)
    {
        // The test's shooter keeps its station: a sidestep would clear the line it tests.
        dx = 0.0;
        dy = 0.0;
    }
    bool jump = false;
    if (g_movementHelpers.BoolValue)
    {
        jump = GuardStuck(client, (dx != 0.0 || dy != 0.0) ? scale * MOVE_INPUT : 0.0, dx, dy);
    }
    bool prone = GetEntProp(client, Prop_Send, "m_iCurrentStance") == STANCE_PRONE;
    bool wantProne = g_stance[client] == STANCE_PRONE;
    bool pressProne = PressProne(client, prone, wantProne, view[0]);
    bool pressCrouch = PressCrouch(client, prone);
    // While a prone player presses the trigger, the game drops its crouch key.
    fire = fire && !pressCrouch;
    // A fake client's view is the engine's own: after a spawn its fix-angle flag stays set, as no
    // network client confirms it, and PlayerRunCommand then copies the player's old view over the
    // command's angles, so the puppet would keep walking and shooting along its spawn view. Writing
    // the view to the player too makes the command's angles hold.
    TeleportEntity(client, NULL_VECTOR, view, NULL_VECTOR);
    HoldFireAngles(client, view);
    angles = view;

    // World direction to the view's frame: ahead along the yaw, side positive to the right.
    float yaw = DegToRad(view[1]);
    float ahead = dx * Cosine(yaw) + dy * Sine(yaw);
    float side = dx * Sine(yaw) - dy * Cosine(yaw);
    vel[0] = ahead * MOVE_INPUT;
    vel[1] = side * MOVE_INPUT;
    vel[2] = 0.0;
    ScaleVector(vel, scale);
    if (scale <= 0.0)
    {
        ahead = 0.0;
        side = 0.0;
    }
    buttons &= ~(INS_FORWARD | INS_BACKWARD | INS_LEFT | INS_RIGHT | INS_DUCK | INS_PRONE | INS_ATTACK1 | INS_JUMP
        | INS_RELOAD | INS_SPRINT | INS_FIREMODE | INS_USE | INS_LEAN_LEFT | INS_LEAN_RIGHT | INS_BIPOD | INS_AIM
        | INS_SIDERAIL | INS_NIGHT_VISION);
    if (jump)
    {
        buttons |= INS_JUMP;
    }
    if (ahead > 0.1)
    {
        buttons |= INS_FORWARD;
    }
    else if (ahead < -0.1)
    {
        buttons |= INS_BACKWARD;
    }
    if (side > 0.1)
    {
        buttons |= INS_RIGHT;
    }
    else if (side < -0.1)
    {
        buttons |= INS_LEFT;
    }

    if (!throwing)
    {
        // A sprinting player cannot fire, so a puppet sprints only by order (`OrderSprints`).
        buttons |= OrderRunButtons(client, (buttons & INS_FORWARD) != 0);
    }

    if (pressProne)
    {
        buttons |= INS_PRONE;
    }
    if (pressCrouch)
    {
        buttons |= INS_DUCK;
    }
    if (g_stance[client] == 1 && !prone && (!throwing || walks))
    {
        buttons |= INS_DUCK;
    }
    if (!throwing || walks)
    {
        buttons |= OrderJumpKey(client, prone || wantProne);
        buttons |= OrderLeanKey(client, prone || wantProne);
    }
    if (!throwing)
    {
        buttons |= OrderBipodKey(client);
        buttons |= OrderAimKey(client, buttons);
        buttons |= OrderLightKey(client);
        buttons |= OrderGogglesKey(client);
    }
    // Also without busy hands: the use key that takes a charge back.
    buttons |= throwButtons;
    if (throwing || triggering)
    {
        g_triggerDown[client] = false;
        g_fireModeDown[client] = false;
        g_reloadDown[client] = false;
    }
    else
    {
        buttons |= TriggerButtons(client, fire);
    }
    buttons |= UseButtons(client, origin);
    OrderLogKeys(client, buttons);
    g_runCmds[client]++;
    g_setButtons[client] = buttons;
    g_setVel[client] = vel;
    g_setAngles[client] = angles;
    StopCost(COST_RUN_CMD);
    return Plugin_Changed;
}

// Whether this command presses the prone key. Prone is a toggle: one command presses it, the next releases it, while the
// stance is wrong. A puppet on its way down (it crouches first) needs no other press. A puppet that is not prone and whose
// view (`pitch`, of this command) is too high for the game to let it lie down waits until it looks lower. A prone puppet
// that should crouch does not press it: the prone key takes it all the way up (see PressCrouch).
bool PressProne(int client, bool prone, bool wantProne, float pitch)
{
    bool goesDown = wantProne && MeasureDesiredStance(client) == STANCE_PRONE;
    bool looksTooHigh = wantProne && pitch < -MAX_PRONE_ENTER_PITCH;
    bool crouchesUp = prone && g_stance[client] == STANCE_CROUCH;
    g_pronePressed[client] = prone != wantProne && !crouchesUp && !goesDown && !looksTooHigh && !g_pronePressed[client];
    return g_pronePressed[client];
}

// Whether this command presses the crouch key to get a prone puppet up into the crouch. The game takes only a new press,
// and it refuses one for a short time after the puppet lay down, so one command presses the key and the next releases it.
bool PressCrouch(int client, bool prone)
{
    g_crouchPressed[client] = prone && g_stance[client] == STANCE_CROUCH && !g_crouchPressed[client];
    return g_crouchPressed[client];
}

// The view of a held command without an intent, with the same aim rules as an intent: after the
// reaction time, turned at the turn rate so that the barrel points at the lagged aim target plus the
// command's aim error, or with no aim target toward its wished move (`dx`, `dy`). While the reaction
// time runs the view holds.
void HeldCommandView(int client, const float eye[3], float dx, float dy, float view[3])
{
    float now = GetGameTime();
    float target[3];
    bool aiming = false;
    bool waits = false;
    if (g_aimKind[client] == AIM_POINT)
    {
        target = g_aimPoint[client];
        aiming = true;
        waits = now < g_commandAimSince[client] + g_reactionTime.FloatValue - 0.0001;
    }
    else if (g_aimKind[client] == AIM_AGENT)
    {
        int other = GetClientOfUserId(g_aimAgent[client]);
        if (other != 0 && IsClientInGame(other) && IsPlayerAlive(other))
        {
            LaggedTarget(client, other, target);
            aiming = true;
            waits = AimWaits(client, other, now, g_commandAimSince[client]);
        }
    }
    if (aiming && !waits)
    {
        float step = TurnStep(client, GetTickInterval());
        SteerBarrel(client, eye, target, g_aimError[client][0], g_aimError[client][1], step, view);
    }
    else if (g_aimKind[client] == AIM_NONE && (dx != 0.0 || dy != 0.0))
    {
        view[1] = TurnToward(view[1], RadToDeg(ArcTangent2(dy, dx)), TurnStep(client, GetTickInterval()));
        view[2] = 0.0;
    }
}

// The wished move on the map plane of a held command without an intent: a unit vector or zero.
void HeldCommandMove(int client, const float origin[3], float &dx, float &dy)
{
    if (g_move[client] == MOVE_POINT)
    {
        dx = g_movePoint[client][0] - origin[0];
        dy = g_movePoint[client][1] - origin[1];
        float length = SquareRoot(dx * dx + dy * dy);
        if (length < ARRIVE_DISTANCE)
        {
            dx = 0.0;
            dy = 0.0;
        }
        else
        {
            dx /= length;
            dy /= length;
        }
    }
    else
    {
        dx = DIRECTION_X[g_move[client]];
        dy = DIRECTION_Y[g_move[client]];
    }
}
