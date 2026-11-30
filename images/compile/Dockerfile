# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
# Runs Insurgency's Windows map compilers (vbsp, vvis, vrad from the Windows client's bin/)
# under Ubuntu's Wine. The tools and game content are not in the image: mount the Windows client
# at /srv/client. Private registry only, like the other images in this repository.
ARG BASE_IMAGE=public.ecr.aws/docker/library/ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

RUN <<EOT
dpkg --add-architecture i386
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  wine wine32:i386 wine64 ca-certificates
apt-get clean
rm -rf /var/lib/apt/lists/*
EOT

# The Wine prefix is created on first use (compile-map), not at build time: CI builds in a Kata
# VM, which can't run the 32-bit parts of wineboot.
ENV WINEDEBUG=-all \
    WINEPREFIX=/var/lib/wine/prefix

COPY bin/ /usr/local/bin/
ENTRYPOINT ["compile-map"]
