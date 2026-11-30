# Running the stock dedicated server in the cluster

Findings from getting a stock Insurgency server to boot in a pod (2026-11-30).

## Files must be on a filesystem with 32-bit inode numbers

`srcds_linux` is a 32-bit binary. When its files live on a filesystem that hands out inode numbers
above 2^32, it aborts at startup with:

```
***** OUT OF MEMORY! attempted allocation size: 4294777722 ****
```

The size differs on every run, which made it look like a memory or address-layout problem. It is not:

| Tried | Result |
| --- | --- |
| Fake `/proc/meminfo` showing 3 GB (mounted at `/proc/meminfo`) | Still crashes |
| `LD_PRELOAD` shim overriding `sysinfo()` / `sysconf()` | Never called; still crashes |
| `ulimit -n 4096` | Still crashes |
| Kata runtime | Can't run 32-bit binaries at all ("Exec format error") |
| Copy to an overlay `/tmp` (inodes happened to be < 2^32) | **Boots** |
| Copy to a node-local XFS `emptyDir` (inode 5100294479) | Crashes |
| CephFS volume (inodes ~1.1e12) | Crashes |
| Ceph RBD volume, ext4 (inode ~1e6) | **Boots** |

So: run from ext4. `server-golden.yaml` holds the stock install on an ext4 RBD volume, and each
server pod gets a copy-on-write clone of it (a generic ephemeral volume with the golden PVC as its
`dataSource`). Clones are instant, isolated, and deleted with the pod, which is also what a bot
farm needs.

The CephFS volume (`server-files`) is only the download target for steamcmd.

## Other gotchas

- `srcds_run` sets `LD_LIBRARY_PATH`; calling `srcds_linux` directly needs `LD_LIBRARY_PATH=<root>/bin:<root>`.
- Without players the server hibernates. `+sv_hibernate_when_empty 0` keeps it (and bots) running.
- Copying 9 GB onto RBD with a 512 MiB memory limit was OOM-killed: dirty page cache counts against
  the limit and drains slowly. 4 GiB was fine.
- steamcmd needs plain-HTTP (port 80) access to Steam's CDNs, including `*.steamstatic.com` and
  `*.akamai.steamstatic.com`, beyond what the game server itself needs.
- The namespace enforces the Pod Security "baseline" level, so `seccompProfile: Unconfined` is refused.
  ptrace (strace/gdb) and `setarch -R` are blocked by the default seccomp profile.
