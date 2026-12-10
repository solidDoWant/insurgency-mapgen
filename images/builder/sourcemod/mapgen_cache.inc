// The cache blast shared by mapgen_telemetry (the mapgen_damage_cache command) and
// mapgen_director (a Security bot's planted charge).
//
// An obj_weapon_cache ignores bullets and melee, and env_explosion and inputs do not destroy it. Fire
// does take its health (the cache tries of the measurement puppet burn it down with a molotov), but
// blast damage through SDKHooks is the one type its OnTakeDamage always accepts. Its health is
// the float cvar ins_cache_health, not m_iHealth (which stays 0), so the damage is twice that, at
// least 10000. The attacker must be a player whose team may take the cache (Security), or the world.

#if defined _mapgen_cache_included
  #endinput
#endif
#define _mapgen_cache_included

#include <sdkhooks>

#define CACHE_MIN_DAMAGE 10000.0

// The cvar ins_cache_health; 0 when the server has none.
float CacheHealth()
{
    ConVar cvar = FindConVar("ins_cache_health");
    return cvar == null ? 0.0 : cvar.FloatValue;
}

// Blast damage that destroys a cache: 2 x ins_cache_health, at least CACHE_MIN_DAMAGE.
float CacheBlastDamage()
{
    float damage = CacheHealth() * 2.0;
    return damage < CACHE_MIN_DAMAGE ? CACHE_MIN_DAMAGE : damage;
}

// Applies the blast to `cache` with `attacker` (a client index, 0 for the world) as attacker and
// inflictor.
void BlastCache(int cache, int attacker)
{
    SDKHooks_TakeDamage(cache, attacker, attacker, CacheBlastDamage(), DMG_BLAST);
}
