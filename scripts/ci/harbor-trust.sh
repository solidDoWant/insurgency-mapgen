# shellcheck shell=sh
# Sourced by the chart publish step. In CI, Harbor's host resolves to the registrygate
# proxy, so clients see registrygate's certificate, not Harbor's. Go clients (docker buildx
# imagetools, helm) replace the system roots with SSL_CERT_FILE, so build a bundle of the
# system roots plus the registrygate CA and point SSL_CERT_FILE at it. TLS verification
# stays on; a missing CA is an error, never a fallback.
# Usage: . scripts/ci/harbor-trust.sh <harbor host> <registrygate ca.crt> [bundle path]
# SYSTEM_CA_FILE overrides the system roots file (for tests).
host="$1"
gate_ca="$2"
bundle="${3:-${TMPDIR:-/tmp}/harbor-ca-bundle.crt}"
system_ca="${SYSTEM_CA_FILE:-/etc/ssl/certs/ca-certificates.crt}"
[ -s "$gate_ca" ] || { echo "ERROR: registrygate CA '$gate_ca' is missing or empty; cannot trust $host" >&2; return 1; }
[ -s "$system_ca" ] || { echo "ERROR: system CA bundle '$system_ca' is missing or empty" >&2; return 1; }
cat "$system_ca" "$gate_ca" >"$bundle" || return 1
export SSL_CERT_FILE="$bundle"
echo "trusting $bundle (system roots plus $gate_ca) for $host"
