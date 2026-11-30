# Shared build rules for the images under images/. Each image's Makefile sets IMAGE_NAME and
# IMAGE_REVISION, then includes this file.
#
# Every image here holds Valve software (Steam, the game's tools) or is only useful with it, so
# push only to the private registry: CONTAINER_REGISTRY=harbor.<domain>/insurgency-mapgen.
MAKEFLAGS += --no-print-directory

CONTAINER_REGISTRY ?= insurgency-mapgen
IMAGE = $(CONTAINER_REGISTRY)/$(IMAGE_NAME):r$(IMAGE_REVISION)

PUSH ?= false
# zstd rather than BuildKit's default gzip, which compresses on a single core.
LAYER_COMPRESSION ?= zstd
OUTPUT_ARG = --output type=image,name=$(IMAGE),push=$(if $(findstring t,$(PUSH)),true,false),compression=$(LAYER_COMPRESSION),force-compression=true

.PHONY: image
image:	## Build the image.
	docker buildx build $(OUTPUT_ARG) $(EXTRA_DOCKER_ARGS) "$(CURDIR)"

.PHONY: push
push:	## Build and push the image (private registry only).
	@$(MAKE) image PUSH=true

.PHONY: print-image-name
print-image-name:	## Print the full image name.
	@echo "$(IMAGE)"
