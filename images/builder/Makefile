IMAGE_NAME = builder
# The tag follows the commit, so every merged change to the service gets a new image. CI passes
# IMAGE_TAG from the revision it cloned; locally it comes from git.
IMAGE_TAG ?= sha-$(shell git rev-parse --short=12 HEAD)
# The Dockerfile copies the package and its lock file, so it builds from the repository root.
BUILD_CONTEXT = $(abspath ../..)
EXTRA_DOCKER_ARGS = --file "$(CURDIR)/Dockerfile"
include ../image.mk
