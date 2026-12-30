# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
# The build service: the Temporal worker and the HTTP gateway (the same image runs both), with
# Wine and Xvfb for Insurgency's map compilers and its x64 dedicated server (nav generation), and
# the 32-bit runtime of the Linux dedicated server (srcds_linux), which plays the bot rounds.
# Build it from the repository root: `docker buildx build -f images/builder/Dockerfile .`.
#
# No game files and no Steam login are in the image. The cluster mounts the Windows client and
# the dedicated server as volumes, and the Steam login lives only on the cluster's volume.
# Private registry only, like the other images in this repository.
ARG BASE_IMAGE=public.ecr.aws/docker/library/ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b
FROM ${BASE_IMAGE} AS base

# Ubuntu packages come from the main archive (a fast CDN) over HTTP; apt verifies every package
# against the archive signing key. The dated snapshot host (snapshot.ubuntu.com) was too slow and
# unreliable to rebuild this stage: a base rebuild took over an hour and failed on 503s.

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

RUN <<EOT
dpkg --add-architecture i386
printf '%s\n' 'Types: deb' 'URIs: http://archive.ubuntu.com/ubuntu' \
  'Suites: noble noble-updates noble-backports noble-security' \
  'Components: main universe restricted multiverse' \
  'Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg' > /etc/apt/sources.list.d/ubuntu.sources
# Mirrors answer 5xx now and then: retry each download, and retry the download step as a whole. apt keeps finished downloads in /var/cache/apt/archives,
# so each retry only fetches what is still missing.
printf '%s\n' 'Acquire::Retries "10";' 'Acquire::Retries::Delay::Maximum "60";' > /etc/apt/apt.conf.d/80retries
retry() { for i in $(seq 3); do "$@" && return 0; echo "retry $i/3: $*" >&2; sleep 60; done; return 1; }
export DEBIAN_FRONTEND=noninteractive
pkgs=(wine wine32:i386 wine64 xvfb xauth python3 ca-certificates curl tini
  lib32gcc-s1 lib32stdc++6 libc6-i386 lib32z1)
retry apt-get update
# Also upgrade what the base image ships (libc6, libdbus, ...). Harbor refuses images with
# High CVEs, and nothing else updates the base image's own packages.
retry apt-get upgrade -y --no-install-recommends --download-only
apt-get upgrade -y --no-install-recommends
# The shadow packages (login, passwd) carry a High CVE that the fixed version closes. A cached
# layer from before the fix would keep the old ones, so name them: editing this line rebuilds the layer.
apt-get install -y --no-install-recommends --only-upgrade login passwd
retry apt-get install -y --no-install-recommends --download-only "${pkgs[@]}"
apt-get install -y --no-install-recommends "${pkgs[@]}"
apt-get clean
rm -rf /var/lib/apt/lists/*
EOT

# MetaMod:Source and SourceMod for the round server, from alliedmods.net, checked against the sums
# in the repository, and the project plugin compiled with the spcomp from the SourceMod archive.
FROM base AS sourcemod

ARG MMSOURCE_BUILD=1.12.0-git1231
ARG SOURCEMOD_BUILD=1.12.0-git7264
# sm-ripext gives SourcePawn an HTTP client and JSON, which mapgen_puppet uses to talk to the brain.
# Version and sum as tug2's Dockerfile pins them (stage sourcemod-extensions-ripext).
ARG RIPEXT_VERSION=1.3.2
ARG RIPEXT_DIGEST=c3afa6173b2d5210110e139b00cfb03f04c5615f44840d83be46aa60fc497624

WORKDIR /build
COPY images/builder/sourcemod/SHA256SUMS images/builder/sourcemod/mapgen_telemetry.sp \
     images/builder/sourcemod/mapgen_director.sp images/builder/sourcemod/mapgen_director.games.txt \
     images/builder/sourcemod/mapgen_cache.inc images/builder/sourcemod/mapgen_puppet.sp \
     images/builder/sourcemod/mapgen_measure.inc images/builder/sourcemod/mapgen_bullet.inc \
     images/builder/sourcemod/mapgen_fire_control.inc images/builder/sourcemod/mapgen_seating.inc \
     images/builder/sourcemod/mapgen_drive.inc images/builder/sourcemod/mapgen_grenade.inc \
     images/builder/sourcemod/mapgen_flash.inc images/builder/sourcemod/mapgen_light.inc \
     images/builder/sourcemod/mapgen_measure_cache.inc images/builder/sourcemod/mapgen_measure_suppression.inc \
     images/builder/sourcemod/mapgen_door.inc images/builder/sourcemod/mapgen_breakable.inc \
     images/builder/sourcemod/mapgen_door_state.inc images/builder/sourcemod/mapgen_pickup.inc \
     images/builder/sourcemod/mapgen_damage.inc images/builder/sourcemod/mapgen_ladder.inc \
     images/builder/sourcemod/mapgen_body.inc images/builder/sourcemod/mapgen_sound.inc \
     images/builder/sourcemod/mapgen_lean.inc images/builder/sourcemod/mapgen_hitgroup.inc \
     images/builder/sourcemod/mapgen_magazine.inc images/builder/sourcemod/mapgen_bounce.inc \
     images/builder/sourcemod/mapgen_ammo.inc images/builder/sourcemod/mapgen_combat.inc \
     images/builder/sourcemod/mapgen_stock_fire.inc images/builder/sourcemod/mapgen_view_kick.inc \
     images/builder/sourcemod/mapgen_movement.inc images/builder/sourcemod/mapgen_throw.inc \
     images/builder/sourcemod/mapgen_orders.inc \
     images/builder/sourcemod/mapgen_bot_fire.inc images/builder/sourcemod/mapgen_round_rules.inc \
     images/builder/sourcemod/mapgen_counterattack.inc images/builder/sourcemod/mapgen_loadout.inc ./
RUN <<EOT
curl -fsSLO "https://mms.alliedmods.net/mmsdrop/${MMSOURCE_BUILD%.*}/mmsource-${MMSOURCE_BUILD}-linux.tar.gz"
curl -fsSLO "https://sm.alliedmods.net/smdrop/${SOURCEMOD_BUILD%.*}/sourcemod-${SOURCEMOD_BUILD}-linux.tar.gz"
sha256sum --check --strict SHA256SUMS
mkdir -p /opt/sourcemod
tar -xzf "mmsource-${MMSOURCE_BUILD}-linux.tar.gz" -C /opt/sourcemod
tar -xzf "sourcemod-${SOURCEMOD_BUILD}-linux.tar.gz" -C /opt/sourcemod
curl -fsSL -o ripext.zip "https://github.com/ErikMinekus/sm-ripext/releases/download/${RIPEXT_VERSION}/sm-ripext-${RIPEXT_VERSION}-linux.zip"
echo "${RIPEXT_DIGEST}  ripext.zip" | sha256sum --check --strict -
# The base image has no unzip; Python's zipfile module extracts the archive.
python3 -I -m zipfile -e ripext.zip /opt/sourcemod
# The round server is 32-bit; the archive also carries a 64-bit build of the extension.
rm /opt/sourcemod/addons/sourcemod/extensions/x64/rip.ext.so
cd /opt/sourcemod/addons/sourcemod/scripting
./spcomp64 -i/build -o /opt/sourcemod/addons/sourcemod/plugins/mapgen_telemetry.smx /build/mapgen_telemetry.sp
# SourceMod never loads plugins/disabled; the worker copies the director up only when a round asks.
mkdir -p /opt/sourcemod/addons/sourcemod/plugins/disabled
./spcomp64 -i/build -o /opt/sourcemod/addons/sourcemod/plugins/disabled/mapgen_director.smx /build/mapgen_director.sp
./spcomp64 -i/build -o /opt/sourcemod/addons/sourcemod/plugins/disabled/mapgen_puppet.smx /build/mapgen_puppet.sp
cp /build/mapgen_director.games.txt /opt/sourcemod/addons/sourcemod/gamedata/
EOT

FROM base AS deps

ARG UV_VERSION=0.8.22

RUN <<EOT
retry() { for i in $(seq 3); do "$@" && return 0; echo "retry $i/3: $*" >&2; sleep 60; done; return 1; }
retry apt-get update
retry env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends --download-only python3-venv python3-pip
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3-venv python3-pip
python3 -m venv /opt/uv
/opt/uv/bin/pip install --no-cache-dir "uv==${UV_VERSION}"
EOT

# Only the files that decide which dependencies are installed are copied here, so a change to the
# sources leaves this layer, and the download of every wheel, cached.
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY packages/mapgen-trace/pyproject.toml packages/mapgen-trace/pyproject.toml
# The locked, runtime-only environment; the system Python, so it matches the final stage. It is
# built where it lives in the final image, because the console scripts' shebangs hold its path.
ENV UV_PROJECT_ENVIRONMENT=/opt/mapgen
RUN /opt/uv/bin/uv sync --frozen --no-dev --no-editable --no-install-project --no-install-workspace \
      --python /usr/bin/python3
# temporalio ships its Rust sources, with their Cargo.lock files, next to the compiled bridge. The
# worker never reads them, and vulnerability scanners match the crate versions in those lock files
# as if they were running code, so they are removed.
RUN rm -rf /opt/mapgen/lib/python3.12/site-packages/temporalio/bridge/sdk-core \
           /opt/mapgen/lib/python3.12/site-packages/temporalio/bridge/src \
           /opt/mapgen/lib/python3.12/site-packages/temporalio/bridge/Cargo.toml \
           /opt/mapgen/lib/python3.12/site-packages/temporalio/bridge/Cargo.lock
# flax ships the Rust sources of its optional flaxlib extension (flaxlib_src/) with a Cargo.lock
# that pins an old pyo3 crate. Scanners report that crate as if it were running code. Flax does not
# import the folder, so it is removed; the import check proves flax still loads.
RUN rm -rf /opt/mapgen/lib/python3.12/site-packages/flaxlib_src \
 && /opt/mapgen/bin/python -c "import flax.linen, flax.serialization"

FROM deps AS install

COPY src/ src/
COPY packages/ packages/
COPY tests/fixtures/engine_golden.json tests/fixtures/engine_golden.json
RUN /opt/uv/bin/uv sync --frozen --no-dev --no-editable --python /usr/bin/python3
# Only what the project install added goes to the final image, as a small layer on top of the
# cached dependency layer.
RUN <<EOT
cd /opt/mapgen
mkdir /overlay
cp -a --parents bin/mapgen bin/mapgen-trace \
  lib/python3.12/site-packages/mapgen lib/python3.12/site-packages/mapgen-*.dist-info \
  lib/python3.12/site-packages/mapgen_trace lib/python3.12/site-packages/mapgen_trace-*.dist-info /overlay/
EOT

FROM base

COPY --from=deps /opt/mapgen /opt/mapgen
COPY --from=install /overlay/ /opt/mapgen/
COPY images/compile/bin/ /usr/local/bin/
COPY --from=sourcemod /opt/sourcemod /opt/sourcemod

ENV PATH=/opt/mapgen/bin:$PATH \
    WINEDEBUG=-all \
    WINEPREFIX=/var/lib/wine/prefix

# Fails the build when a console script's shebang points to a Python that is not in the image.
RUN mapgen --help >/dev/null && mapgen-trace --help >/dev/null

# The worker is the default command; the gateway pod passes `gateway` as its argument. Both read
# their settings from the chart's environment. The Wine prefix is created by each activity that runs Wine, not at
# build time.
ENTRYPOINT ["tini", "--", "python", "-m", "mapgen.build.worker"]
CMD ["worker"]
