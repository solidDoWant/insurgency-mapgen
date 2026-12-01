# shellcheck shell=sh
# Sourced by the chart publish step. Points Go clients (docker buildx imagetools, helm) at
# the cluster root CA that signs Harbor's certificate, the CA the shared docker task's
# daemon already trusts for image pushes. TLS verification stays on.
# Usage: . scripts/ci/harbor-trust.sh <harbor host>
host="$1"
ca=""
for candidate in "${HARBOR_CA_FILE:-}" "/etc/docker/certs.d/$host/ca.crt" \
  "/etc/docker/certs.d/$host/ca.pem" /etc/ssl/certs/root-ca.pem /etc/ssl/certs/ca.pem \
  /etc/ssl/certs/ca-certificates.crt; do
  if [ -n "$candidate" ] && [ -s "$candidate" ]; then
    ca=$candidate
    break
  fi
done
[ -n "$ca" ] || { echo "ERROR: no CA bundle found to trust $host" >&2; return 1; }
export SSL_CERT_FILE="$ca"
echo "trusting $ca for $host"
