# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
# Runs Insurgency's Windows map compilers (vbsp, vvis, vrad from the Windows client's bin/)
# under Ubuntu's Wine. The tools and game content are not in the image: mount the Windows client
# at /srv/client. Private registry only, like the other images in this repository.
ARG BASE_IMAGE=public.ecr.aws/docker/library/ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b
FROM ${BASE_IMAGE}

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
pkgs=(wine wine32:i386 wine64 ca-certificates)
retry apt-get install -y --no-install-recommends --download-only "${pkgs[@]}"
apt-get install -y --no-install-recommends "${pkgs[@]}"
apt-get clean
rm -rf /var/lib/apt/lists/*
EOT

# The Wine prefix is created on first use (compile-map), not at build time: CI builds in a Kata
# VM, which can't run the 32-bit parts of wineboot.
ENV WINEDEBUG=-all \
    WINEPREFIX=/var/lib/wine/prefix

COPY bin/ /usr/local/bin/
ENTRYPOINT ["compile-map"]
