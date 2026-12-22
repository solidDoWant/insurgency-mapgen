IMAGE_NAME = compile
# Bump on any change to this directory: the tag is how the cluster picks up a new build.
IMAGE_REVISION ?= 5
# Part of the package step's cache key, so a new revision installs the current Ubuntu packages.
EXTRA_DOCKER_ARGS = --build-arg IMAGE_REVISION=$(IMAGE_REVISION)
include ../image.mk
