// Bullet path logging of mapgen_puppet: where a puppet's bullets really land, for comparison with the
// eye ray and the view the plugin aims with.
//
// The game's CINSWeaponBallistic::FireBullet picks each bullet's start, direction and spread. The
// plugin does not detour it: no gamedata the project trusts names its symbol or its arguments (tug2's
// gamedata names only CINSWeapon::FindMuzzle, which FireBullet calls), and the agents have no server
// binary to read them from. A wrong DHooks signature crashes the round server. So the plugin logs
// what the game shows of each bullet instead, from the damage it deals, which needs no gamedata:
//
// - bullet_hit: the damage position SDKHooks passes to OnTakeDamagePost for bullet damage a puppet
//   deals to a player, with the shooter's eye and view in the same tick.
// - wall_hit: the same for bullet damage a puppet deals to the aim wall of fixture_measure, a
//   func_breakable named measure_aim_wall whose health is too high to break. The wall test hooks it
//   when it begins, so each of its bullets gives one point where it struck the wall.
//
// The engine's "Impact" effect (the EffectDispatch temp entity) is no source: the round server never
// dispatched one in a bots-only round, while the damage hooks fire there.
//
// Both lines carry the eye and the view of the shooter, so a reader compares the real path with the
// eye ray without a second line.

// As in sdkhooks.inc's DMG_BULLET, the damage type of a bullet.
#define BULLET_DAMAGE (1 << 1)
#define BULLET_AIM_WALL "measure_aim_wall"

void BulletHookClient(int client)
{
    SDKHook(client, SDKHook_OnTakeDamagePost, BulletDamage);
}

// Hooks the bullet damage of every aim wall of the map, once each: the wall test calls it when it
// begins, after the round has made the map's entities again.
void BulletHookAimWall()
{
    int entity = -1;
    char name[64];
    while ((entity = FindEntityByClassname(entity, "func_breakable")) != -1)
    {
        GetEntPropString(entity, Prop_Data, "m_iName", name, sizeof(name));
        if (!StrEqual(name, BULLET_AIM_WALL))
        {
            continue;
        }
        SDKUnhook(entity, SDKHook_OnTakeDamagePost, BulletWallDamage);
        SDKHook(entity, SDKHook_OnTakeDamagePost, BulletWallDamage);
    }
}

// The eye and the view (pitch, yaw) of `client`, as "x,y,z" and "p,y".
void BulletEyeText(int client, char[] eyeText, int eyeSize, char[] viewText, int viewSize)
{
    float eye[3];
    float view[3];
    GetClientEyePosition(client, eye);
    GetClientEyeAngles(client, view);
    Format(eyeText, eyeSize, "%.1f,%.1f,%.1f", eye[0], eye[1], eye[2]);
    Format(viewText, viewSize, "%.2f,%.2f", view[0], view[1]);
}

public void BulletDamage(int victim, int attacker, int inflictor, float damage, int damagetype, int weapon,
    const float damageForce[3], const float damagePosition[3], int damagecustom)
{
    if ((damagetype & BULLET_DAMAGE) != 0)
    {
        StockFireHit(victim, attacker, damage);
        BotFireHit(victim, attacker);
    }
    if ((damagetype & BULLET_DAMAGE) == 0 || attacker < 1 || attacker > MaxClients || !IsPuppet(attacker)
        || !IsClientInGame(victim))
    {
        return;
    }
    FireControlHit(victim, attacker);
    char name[64];
    GetClientWeapon(attacker, name, sizeof(name));
    char eyeText[64];
    char viewText[32];
    BulletEyeText(attacker, eyeText, sizeof(eyeText), viewText, sizeof(viewText));
    LogToGame("mapgen_puppet bullet_hit uid=%d weapon=%s victim=%d victim_team=%d damage=%.1f pos=%.1f,%.1f,%.1f eye=%s view=%s t=%.2f",
        GetClientUserId(attacker), name, GetClientUserId(victim), GetClientTeam(victim), damage, damagePosition[0],
        damagePosition[1], damagePosition[2], eyeText, viewText, RoundTime());
}

public void BulletWallDamage(int victim, int attacker, int inflictor, float damage, int damagetype, int weapon,
    const float damageForce[3], const float damagePosition[3], int damagecustom)
{
    if ((damagetype & BULLET_DAMAGE) == 0 || attacker < 1 || attacker > MaxClients || !IsPuppet(attacker))
    {
        return;
    }
    char name[64];
    GetClientWeapon(attacker, name, sizeof(name));
    float eye[3];
    float view[3];
    GetClientEyePosition(attacker, eye);
    GetClientEyeAngles(attacker, view);
    LogToGame("mapgen_puppet wall_hit uid=%d weapon=%s pos=%.2f,%.2f,%.2f eye=%.2f,%.2f,%.2f view=%.2f,%.2f t=%.2f",
        GetClientUserId(attacker), name, damagePosition[0], damagePosition[1], damagePosition[2], eye[0], eye[1],
        eye[2], view[0], view[1], RoundTime());
}

// Both results of CINSWeapon::FindMuzzle for the active weapon of `client`, the last argument false
// and then true, each as "x,y,z/dx,dy,dz" (start, then direction), or "none" without the call or a
// weapon.
void BulletMuzzles(int client, char[] eyeFalse, char[] eyeTrue, int size)
{
    strcopy(eyeFalse, size, "none");
    strcopy(eyeTrue, size, "none");
    int weapon = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
    if (g_findMuzzle == null || weapon <= MaxClients || !IsValidEntity(weapon))
    {
        return;
    }
    float start[3];
    float direction[3];
    SDKCall(g_findMuzzle, weapon, start, direction, false);
    Format(eyeFalse, size, "%.1f,%.1f,%.1f/%.4f,%.4f,%.4f", start[0], start[1], start[2], direction[0], direction[1], direction[2]);
    SDKCall(g_findMuzzle, weapon, start, direction, true);
    Format(eyeTrue, size, "%.1f,%.1f,%.1f/%.4f,%.4f,%.4f", start[0], start[1], start[2], direction[0], direction[1], direction[2]);
}
