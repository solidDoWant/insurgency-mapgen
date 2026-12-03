// Bullet path logging of mapgen_puppet: where a puppet's bullets really go, for comparison with the
// eye ray and the view the plugin aims with.
//
// The game's CINSWeaponBallistic::FireBullet picks each bullet's start, direction and spread. The
// plugin does not detour it: no gamedata the project trusts names its symbol or its arguments (tug2's
// gamedata names only CINSWeapon::FindMuzzle, which FireBullet calls), and the agents have no server
// binary to read them from. A wrong DHooks signature crashes the round server. So the plugin logs
// what the game shows of each bullet instead, from two sources that need no gamedata:
//
// - bullet_impact: the "Impact" effect the Source engine dispatches where a bullet trace ends
//   (UTIL_ImpactTrace, the EffectDispatch temp entity). Its m_vStart is where the trace began and
//   m_vOrigin where it ended, on a wall as on a player, so it gives a bullet's real start, direction
//   and impact point. The plugin keys it to the puppet whose user command is running, so it logs only
//   a puppet's own bullets, at most BULLET_LINES_PER_COMMAND per command (a shotgun fires several
//   pellets).
// - bullet_hit: the damage position SDKHooks passes to OnTakeDamagePost for bullet damage a puppet
//   deals, with the shooter's eye and view in the same tick.
//
// Both lines carry the eye and the view of the shooter, so a reader compares the real path with the
// eye ray without a second line. An engine that dispatches no "Impact" effect logs no bullet_impact
// line; bullet_hit still shows where hits land.

#define BULLET_LINES_PER_COMMAND 16
// As in sdkhooks.inc's DMG_BULLET, the damage type of a bullet.
#define BULLET_DAMAGE (1 << 1)

// The puppet whose user command is running, 0 outside one, and how many bullet_impact lines that
// command logged.
int g_bulletShooter = 0;
int g_bulletLines = 0;
// The EffectDispatch string table, which holds the effect names m_iEffectName indexes.
int g_effectTable = INVALID_STRING_TABLE;

void BulletStart()
{
    AddTempEntHook("EffectDispatch", BulletEffect);
}

void BulletMapStart()
{
    g_effectTable = FindStringTable("EffectDispatch");
}

void BulletHookClient(int client)
{
    SDKHook(client, SDKHook_OnTakeDamagePost, BulletDamage);
}

// Called before and after each user command of a puppet runs: the bullets it fires belong to it.
void BulletCommandStart(int client)
{
    g_bulletShooter = client;
    g_bulletLines = 0;
}

void BulletCommandEnd()
{
    g_bulletShooter = 0;
}

// Reads the vector prop `name` of the temp entity being sent, whichever way the game names its parts.
bool BulletReadVector(const char[] name, float value[3])
{
    char part[64];
    Format(part, sizeof(part), "%s[0]", name);
    if (TE_IsValidProp(part))
    {
        for (int i = 0; i < 3; i++)
        {
            Format(part, sizeof(part), "%s[%d]", name, i);
            value[i] = TE_ReadFloat(part);
        }
        return true;
    }
    Format(part, sizeof(part), "%s.x", name);
    if (TE_IsValidProp(part))
    {
        value[0] = TE_ReadFloat(part);
        Format(part, sizeof(part), "%s.y", name);
        value[1] = TE_ReadFloat(part);
        Format(part, sizeof(part), "%s.z", name);
        value[2] = TE_ReadFloat(part);
        return true;
    }
    if (TE_IsValidProp(name))
    {
        TE_ReadVector(name, value);
        return true;
    }
    return false;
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

public Action BulletEffect(const char[] name, const int[] clients, int numClients, float delay)
{
    int client = g_bulletShooter;
    if (client == 0 || g_bulletLines >= BULLET_LINES_PER_COMMAND || g_effectTable == INVALID_STRING_TABLE)
    {
        return Plugin_Continue;
    }
    if (!TE_IsValidProp("m_iEffectName"))
    {
        return Plugin_Continue;
    }
    int index = TE_ReadNum("m_iEffectName");
    if (index < 0 || index >= GetStringTableNumStrings(g_effectTable))
    {
        return Plugin_Continue;
    }
    char effect[32];
    ReadStringTable(g_effectTable, index, effect, sizeof(effect));
    if (!StrEqual(effect, "Impact"))
    {
        return Plugin_Continue;
    }
    float start[3];
    float end[3];
    if (!BulletReadVector("m_vStart", start) || !BulletReadVector("m_vOrigin", end))
    {
        return Plugin_Continue;
    }
    g_bulletLines++;
    float direction[3];
    SubtractVectors(end, start, direction);
    float length = GetVectorLength(direction);
    if (length > 0.0)
    {
        ScaleVector(direction, 1.0 / length);
    }
    char weapon[64];
    GetClientWeapon(client, weapon, sizeof(weapon));
    char eyeText[64];
    char viewText[32];
    BulletEyeText(client, eyeText, sizeof(eyeText), viewText, sizeof(viewText));
    LogToGame("mapgen_puppet bullet_impact uid=%d weapon=%s start=%.1f,%.1f,%.1f dir=%.4f,%.4f,%.4f end=%.1f,%.1f,%.1f eye=%s view=%s t=%.2f",
        GetClientUserId(client), weapon, start[0], start[1], start[2], direction[0], direction[1], direction[2],
        end[0], end[1], end[2], eyeText, viewText, RoundTime());
    return Plugin_Continue;
}

public void BulletDamage(int victim, int attacker, int inflictor, float damage, int damagetype, int weapon,
    const float damageForce[3], const float damagePosition[3], int damagecustom)
{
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
