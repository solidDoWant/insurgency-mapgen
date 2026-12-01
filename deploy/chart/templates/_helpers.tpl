{{/* The fixed names the operator's cluster configuration depends on. */}}
{{- define "mapgen.name" -}}insurgency-mapgen{{- end -}}

{{- define "mapgen.image" -}}
{{- $i := .Values.image -}}
{{- $i.repository -}}{{- if $i.tag }}:{{ $i.tag }}{{- end -}}{{- if $i.digest }}@{{ $i.digest }}{{- end -}}
{{- end -}}

{{- define "mapgen.selector" -}}
app.kubernetes.io/name: insurgency-mapgen
app.kubernetes.io/instance: insurgency-mapgen
app.kubernetes.io/controller: {{ . }}
{{- end -}}

{{- define "mapgen.labels" -}}
{{ include "mapgen.selector" . }}
{{- end -}}

{{/* Environment shared by both controllers. */}}
{{- define "mapgen.env" -}}
{{- $t := .Values.config.temporal -}}
- name: TEMPORAL_ADDRESS
  value: {{ $t.address | quote }}
- name: TEMPORAL_NAMESPACE
  value: {{ $t.namespace | quote }}
- name: TEMPORAL_TASK_QUEUE
  value: {{ $t.taskQueue | quote }}
- name: TEMPORAL_API_KEY
  value: {{ $t.apiKey.value | quote }}
- name: TEMPORAL_TLS
  value: {{ $t.tls.enabled | quote }}
{{- if $t.tls.enabled }}
- name: TEMPORAL_TLS_CA_CERT
  valueFrom:
    secretKeyRef:
      name: {{ $t.tls.caCert.secretKeyRef.name }}
      key: {{ $t.tls.caCert.secretKeyRef.key }}
{{- end }}
{{- end -}}

{{/* The ports every pod serves besides the gateway's HTTP port. */}}
{{- define "mapgen.ports" -}}
- name: health
  containerPort: 8081
- name: metrics
  containerPort: 9090
{{- end -}}

{{/* tbot runs as a native sidecar, so the app starts after the JWT exists. */}}
{{- define "mapgen.tbot" -}}
- name: tbot
  image: {{ .Values.tbot.image | quote }}
  restartPolicy: Always
  args: ["start", "--config", "/etc/tbot/tbot.yaml", "--diag-addr", ":4444", "--log-format=json"]
  env:
    - name: KUBERNETES_TOKEN_PATH
      value: /var/run/secrets/tokens/token
    - name: TBOT_USE_PROXY_ADDR
      value: "yes"
  ports:
    - name: tbot-diag
      containerPort: 4444
  livenessProbe:
    httpGet:
      path: /livez
      port: tbot-diag
  readinessProbe:
    httpGet:
      path: /readyz
      port: tbot-diag
  resources:
    requests:
      cpu: 25m
      memory: 64Mi
    limits:
      cpu: 25m
      memory: 64Mi
  securityContext:
    readOnlyRootFilesystem: true
    allowPrivilegeEscalation: false
    capabilities:
      drop: [ALL]
  volumeMounts:
    - name: tbot-config
      mountPath: /etc/tbot
      readOnly: true
    - name: teleport-jwt
      mountPath: /var/run/teleport/jwt
    - name: tbot-token
      mountPath: /var/run/secrets/tokens
      readOnly: true
    - name: root-ca
      mountPath: /etc/ssl/certs/root-ca.pem
      subPath: root-ca.pem
      readOnly: true
{{- end -}}

{{/* Both app containers take their resources from values. */}}
{{- define "mapgen.resources" -}}
requests:
  cpu: {{ .cpu | quote }}
  memory: {{ .memory | quote }}
limits:
  memory: {{ .memory | quote }}
{{- end -}}

{{- define "mapgen.podCommon" -}}
serviceAccountName: insurgency-mapgen
dnsConfig:
  options:
    - name: ndots
      value: "1"
{{- with .Values.imagePullSecrets }}
imagePullSecrets:
  {{- range . }}
  - name: {{ . }}
  {{- end }}
{{- end }}
{{- end -}}

{{/* The pod labels the Temporal frontend and Teleport proxy network policies admit. */}}
{{- define "mapgen.podLabels" -}}
{{ include "mapgen.labels" . }}
endpoints.netpols.home.arpa/temporal-frontend-client: "true"
endpoints.netpols.home.arpa/teleport-bot-client: "true"
{{- end -}}

{{- define "mapgen.podVolumes" -}}
- name: tbot-config
  configMap:
    name: {{ .Values.tbot.configMap }}
- name: teleport-jwt
  emptyDir: {}
- name: tbot-token
  projected:
    sources:
      - serviceAccountToken:
          path: token
          expirationSeconds: 600
          audience: {{ required "tbot.tokenAudience is required" .Values.tbot.tokenAudience | quote }}
- name: root-ca
  secret:
    secretName: root-ca-pub-cert
    items:
      - key: ca.pem
        path: root-ca.pem
- name: artifacts
  persistentVolumeClaim:
    claimName: {{ .Values.volumes.artifacts }}
{{- end -}}
