// The shots and the steps that a request tells the brain, once for all puppets: included by mapgen_puppet.sp.
//
// The brain gives a model of the simulator's core only the direction and the loudness of the loudest one, by core's own rule.
// So this file says what makes a sound and where, not who hears it:
// - A shot is a weapon_fire event of a gun. `new` says that no earlier request told it, so none is lost between two requests.
// - Core hears the steps of everyone who moves on the ground, by the speed alone. The game's own step sounds are not read:
//   they are softer in a crouch.

// How long a request repeats a shot. The brain hears it until the gun can fire again, which takes less than this.
#define SOUND_SHOT_SECONDS 2.0

Handle g_soundSilencer;
float g_soundShotAt[MAXPLAYERS + 1] = {-1000.0, ...};
float g_soundShotFrom[MAXPLAYERS + 1][3];
char g_soundShotWeapon[MAXPLAYERS + 1][64];
bool g_soundShotSilenced[MAXPLAYERS + 1];
bool g_soundShotNew[MAXPLAYERS + 1];
int g_soundShotTeam[MAXPLAYERS + 1];

void SoundPrepare(GameData conf)
{
    StartPrepSDKCall(SDKCall_Entity);
    if (PrepSDKCall_SetFromConf(conf, SDKConf_Signature, "CINSWeapon::HasSilencer"))
    {
        PrepSDKCall_SetReturnInfo(SDKType_Bool, SDKPass_Plain);
        g_soundSilencer = EndPrepSDKCall();
    }
    if (g_soundSilencer == null)
    {
        LogError("mapgen_puppet sound: the game does not tell which gun has a silencer: each shot counts as loud");
    }
}

void SoundForget(int client)
{
    g_soundShotAt[client] = -1000.0;
    g_soundShotNew[client] = false;
}

// A weapon_fire event. A knife and a grenade have no clip.
void SoundWeaponFire(int client)
{
    int clip;
    int weapon = client == 0 || !IsClientInGame(client) ? -1 : ActiveWeapon(client, clip);
    if (weapon == -1 || MeasureMaxClip(weapon) <= 0)
    {
        return;
    }
    g_soundShotAt[client] = GetGameTime();
    g_soundShotNew[client] = true;
    g_soundShotTeam[client] = GetClientTeam(client);
    g_soundShotSilenced[client] = g_soundSilencer != null && SDKCall(g_soundSilencer, weapon);
    GetEntityClassname(weapon, g_soundShotWeapon[client], sizeof(g_soundShotWeapon[]));
    GetClientAbsOrigin(client, g_soundShotFrom[client]);
}

// The list `sounds`: each enemy of a puppet that shot or moves on the ground. It is there also when it is empty, so that
// silence is not taken for a plugin that reports no sounds.
void AddSounds(JSONObject request)
{
    bool heard[INSURGENT_TEAM + 1];  // by the team that makes the sound
    for (int i = 0; i < g_puppetCount; i++)
    {
        heard[PuppetTeam(g_puppets[i]) == SECURITY_TEAM ? INSURGENT_TEAM : SECURITY_TEAM] = true;
    }
    JSONArray sounds = new JSONArray();
    for (int client = 1; client <= MaxClients; client++)
    {
        float age = GetGameTime() - g_soundShotAt[client];
        bool fresh = g_soundShotNew[client];
        g_soundShotNew[client] = false;
        if (!IsClientInGame(client))
        {
            continue;
        }
        bool alive = IsPlayerAlive(client);
        // Who died after a shot is heard once more, at the place of the shot.
        bool shot = fresh || (alive && age < SOUND_SHOT_SECONDS);
        int team = alive ? GetClientTeam(client) : g_soundShotTeam[client];
        float speed = 0.0;
        if (alive && (GetEntityFlags(client) & FL_ONGROUND) != 0)
        {
            float velocity[3];
            GetEntPropVector(client, Prop_Data, "m_vecAbsVelocity", velocity);
            velocity[2] = 0.0;
            speed = GetVectorLength(velocity);
        }
        if ((!shot && speed < 1.0) || (team != SECURITY_TEAM && team != INSURGENT_TEAM) || !heard[team])
        {
            continue;
        }
        float position[3];
        position = g_soundShotFrom[client];
        if (alive)
        {
            GetClientAbsOrigin(client, position);
        }
        JSONObject sound = new JSONObject();
        sound.SetInt("team", team);
        JSONArray v = Vector(position);
        sound.Set("position", v);
        delete v;
        sound.SetFloat("speed", speed);
        if (shot)
        {
            JSONObject gun = new JSONObject();
            gun.SetString("weapon", g_soundShotWeapon[client]);
            // The time in a user command can be one tick ahead of the time here.
            gun.SetFloat("age", age > 0.0 ? age : 0.0);
            gun.SetBool("new", fresh);
            gun.SetBool("silenced", g_soundShotSilenced[client]);
            sound.Set("shot", gun);
            delete gun;
        }
        sounds.Push(sound);
        delete sound;
    }
    request.Set("sounds", sounds);
    delete sounds;
}
