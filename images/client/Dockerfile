# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
# The Linux Insurgency client's runtime: Valve's Steam client (the game won't start without a
# logged-in one), 32-bit Mesa, VirtualGL for GPU rendering on a virtual display, a VNC view for
# the one-time Steam login, and the helper scripts that drive the game. The game itself is not
# in the image: it lives on a volume (an ext4 RBD clone; the 32-bit binaries break on 64-bit
# inode numbers). Private registry only: the image contains Valve's Steam client.
ARG BASE_IMAGE=public.ecr.aws/docker/library/ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b
FROM ${BASE_IMAGE}

ARG STEAM_LAUNCHER_VERSION=1.0.0.87
ARG STEAM_LAUNCHER_SHA256=765aba9a0ed339a50226ceb614fcc9879a991ba184098bc8de920efb12c714a4
ARG VIRTUALGL_VERSION=3.1.5
ARG VIRTUALGL_SHA256=df3f7788ce41b182a47c0d298e5cd6d2d63579522cb41825970b7726e825485e
ARG VIRTUALGL32_SHA256=7dc63ecb47d7ab9cb486bb21a9a968dee853380da760cc7f36f616d09ec62b9e

# Ubuntu packages come from the main archive (a fast CDN) over HTTP; apt verifies every package
# against the archive signing key. The dated snapshot host was too slow and unreliable.

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

# A new revision runs the package step again instead of taking it from the layer cache.
ARG IMAGE_REVISION

RUN <<EOT
dpkg --add-architecture i386
printf '%s\n' 'Types: deb' 'URIs: http://archive.ubuntu.com/ubuntu' \
  'Suites: noble noble-updates noble-backports noble-security' \
  'Components: main universe restricted multiverse' \
  'Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg' > /etc/apt/sources.list.d/ubuntu.sources
# Mirrors answer 5xx now and then: retry each download, and retry the download step as a whole.
# apt keeps finished downloads in /var/cache/apt/archives, so each retry only fetches what is missing.
printf '%s\n' 'Acquire::Retries "10";' 'Acquire::Retries::Delay::Maximum "60";' > /etc/apt/apt.conf.d/80retries
retry() { for i in $(seq 30); do "$@" && return 0; echo "retry $i/30: $*" >&2; sleep 60; done; return 1; }
export DEBIAN_FRONTEND=noninteractive
retry apt-get update
# Also upgrade what the base image ships (libc6, libdbus, ...). Harbor refuses images with
# High CVEs, and nothing else updates the base image's own packages.
retry apt-get upgrade -y --no-install-recommends --download-only
apt-get upgrade -y --no-install-recommends
apt-get install -y --no-install-recommends ca-certificates curl
cd /tmp
curl -fsSLo steam.deb "https://repo.steampowered.com/steam/archive/stable/steam-launcher_${STEAM_LAUNCHER_VERSION}_amd64.deb"
vgl="https://github.com/VirtualGL/virtualgl/releases/download/${VIRTUALGL_VERSION}"
curl -fsSLo vgl.deb "${vgl}/virtualgl_${VIRTUALGL_VERSION}_amd64.deb"
curl -fsSLo vgl32.deb "${vgl}/virtualgl32_${VIRTUALGL_VERSION}_amd64.deb"
sha256sum -c - <<SUMS
${STEAM_LAUNCHER_SHA256}  steam.deb
${VIRTUALGL_SHA256}  vgl.deb
${VIRTUALGL32_SHA256}  vgl32.deb
SUMS
# Everything the game's 32-bit binaries load, plus the virtual display, VNC and screenshot tools.
# The desktop-portal packages stop Steam's dependency check from opening an interactive prompt.
pkgs=(
  ./steam.deb ./vgl.deb ./vgl32.deb \
  xvfb x11vnc novnc websockify xdotool x11-utils mesa-utils imagemagick locales dbus-x11 \
  xdg-desktop-portal xdg-desktop-portal-gtk \
  libgl1 libgl1-mesa-dri libgbm1 libegl1 \
  libgl1:i386 libglx-mesa0:i386 libgl1-mesa-dri:i386 libegl1:i386 libgbm1:i386 \
  libx11-6:i386 libxext6:i386 libxrandr2:i386 libxinerama1:i386 libxcursor1:i386 \
  libxi6:i386 libxss1:i386 libxxf86vm1:i386 libopenal1:i386 libfontconfig1:i386 \
  libfreetype6:i386 libpulse0:i386 libasound2t64:i386 libudev1:i386 libdbus-1-3:i386 \
  libcurl4t64:i386 libnss3:i386 libuuid1:i386)
retry apt-get install -y --no-install-recommends --download-only "${pkgs[@]}"
apt-get install -y --no-install-recommends "${pkgs[@]}"
# Steam's own runtime libraries come from Valve's apt repository, which steam.deb adds.
retry apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  steam-libs-amd64:amd64 steam-libs-i386:i386
# The base image has no locale archive. The game still shows a SetLocale warning at startup
# (client-launch clicks it away), but other tools need the locale.
sed -i 's/^# *en_US.UTF-8 UTF-8/en_US.UTF-8 UTF-8/' /etc/locale.gen
locale-gen
# Steam refuses to run as root. The game and Steam run as this user; its home is a volume
# holding Steam's install and saved login.
useradd --uid 1001 --no-create-home --home-dir /home/player --shell /bin/bash player
apt-get clean
# Keep the package lists of Valve's repository: Steam's launcher runs steamdeps at every start,
# which opens an interactive "packages cache seems to be out of date" prompt (and Steam waits on
# it) unless `apt-cache policy` lists repo.steampowered.com.
find /var/lib/apt/lists -type f ! -name '*steampowered*' ! -name lock -delete
rm -f /tmp/*.deb
EOT

ENV LANG=en_US.UTF-8 \
    DISPLAY=:99

COPY bin/ /usr/local/bin/
ENTRYPOINT ["client-entrypoint"]
