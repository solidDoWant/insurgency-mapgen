{{/* The fixed labels of a controller's objects, for the objects common doesn't render. */}}
{{- define "mapgen.labels" -}}
app.kubernetes.io/name: insurgency-mapgen
app.kubernetes.io/instance: {{ .root.Release.Name }}
app.kubernetes.io/controller: {{ .controller }}
{{- end -}}

{{- define "mapgen.image" -}}
repository: {{ required "image.repository is required" .Values.image.repository | quote }}
tag: {{ .Values.image.tag | quote }}
digest: {{ .Values.image.digest | quote }}
{{- end -}}

{{/* Environment shared by both app containers. */}}
{{- define "mapgen.env" -}}
{{- $t := .Values.config.temporal -}}
- name: TEMPORAL_ADDRESS
  value: {{ $t.address | quote }}
- name: TEMPORAL_NAMESPACE
  value: {{ $t.namespace | quote }}
- name: TEMPORAL_TASK_QUEUE
  value: {{ $t.taskQueue | quote }}
- name: MAPGEN_BUILDER_TAG
  value: {{ .Values.image.tag | quote }}
{{- if $t.apiKey.secretKeyRef }}
- name: TEMPORAL_API_KEY
  valueFrom:
    secretKeyRef:
      name: {{ $t.apiKey.secretKeyRef.name }}
      key: {{ $t.apiKey.secretKeyRef.key }}
{{- else if $t.apiKey.value }}
- name: TEMPORAL_API_KEY
  value: {{ $t.apiKey.value | quote }}
{{- end }}
- name: TEMPORAL_TLS
  value: {{ $t.tls.enabled | quote }}
{{- if and $t.tls.enabled $t.tls.caCert.secretKeyRef }}
- name: TEMPORAL_TLS_CA_CERT
  valueFrom:
    secretKeyRef:
      name: {{ $t.tls.caCert.secretKeyRef.name }}
      key: {{ $t.tls.caCert.secretKeyRef.key }}
{{- end }}
{{- end -}}

{{/* The trace ingest settings of the worker pods; nothing without a bucket. */}}
{{- define "mapgen.traceEnv" -}}
{{- $tr := .Values.traces -}}
{{- if $tr.bucket }}
- name: MAPGEN_TRACE_BUCKET
  value: {{ $tr.bucket | quote }}
{{- if $tr.endpoint }}
- name: MAPGEN_TRACE_ENDPOINT
  value: {{ $tr.endpoint | quote }}
{{- end }}
{{- if $tr.credentialsSecret }}
- name: AWS_ACCESS_KEY_ID
  valueFrom:
    secretKeyRef:
      name: {{ $tr.credentialsSecret | quote }}
      key: AWS_ACCESS_KEY_ID
- name: AWS_SECRET_ACCESS_KEY
  valueFrom:
    secretKeyRef:
      name: {{ $tr.credentialsSecret | quote }}
      key: AWS_SECRET_ACCESS_KEY
{{- end }}
{{- if $tr.prefix }}
- name: MAPGEN_TRACE_PREFIX
  value: {{ $tr.prefix | quote }}
{{- end }}
{{- if not (kindIs "invalid" $tr.ingestMinutes) }}
- name: MAPGEN_TRACE_INGEST_MINUTES
  value: {{ $tr.ingestMinutes | quote }}
{{- end }}
{{- end }}
{{- end -}}

{{/* The ports every app container serves besides the gateway's HTTP port. */}}
{{- define "mapgen.ports" -}}
- name: health
  containerPort: 8081
- name: metrics
  containerPort: 9090
{{- end -}}

{{/* Memory request equals the limit; there is no CPU limit. */}}
{{- define "mapgen.resources" -}}
requests:
  cpu: {{ .cpu | quote }}
  memory: {{ .memory | quote }}
limits:
  memory: {{ .memory | quote }}
{{- end -}}

{{/* The labels and annotations the release adds to both pods. */}}
{{- define "mapgen.podMetadata" -}}
labels: {{ .Values.podLabels | toJson }}
annotations: {{ .Values.podAnnotations | toJson }}
{{- end -}}

{{/*
tbot runs as a native sidecar. Kubernetes starts the app once the sidecar's
startup probe passes, not once its container starts. tbot answers /readyz only
after it has written its outputs, so the startup probe holds the app back
until the JWT exists.
*/}}
{{- define "mapgen.tbot" -}}
tbot:
  {{- /* tbot.image is one pinned reference; common takes it in two parts. */}}
  {{- $ref := splitn "@" 2 (required "tbot.image is required" .Values.tbot.image) }}
  image:
    repository: {{ $ref._0 | quote }}
    digest: {{ $ref._1 | default "" | quote }}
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
  probes:
    startup:
      enabled: true
      custom: true
      spec:
        httpGet:
          path: /readyz
          port: tbot-diag
        periodSeconds: 2
        failureThreshold: 150
    liveness:
      enabled: true
      custom: true
      spec:
        httpGet:
          path: /livez
          port: tbot-diag
    readiness:
      enabled: true
      custom: true
      spec:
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
{{- end -}}

{{/* The bjw-s common values, built from this chart's values. */}}
{{- define "mapgen.commonValues" -}}
global:
  # Fixed object names: the cluster's configuration refers to them.
  nameOverride: insurgency-mapgen
  fullnameOverride: insurgency-mapgen
  createDefaultServiceAccount: false
defaultPodOptions:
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
serviceAccount:
  insurgency-mapgen:
    forceRename: insurgency-mapgen
controllers:
  gateway:
    type: deployment
    # One replica, never scaled to zero.
    replicas: 1
    # The gateway keeps no state (artifacts live on the shared volume), so the
    # new pod starts and turns ready before the old one stops.
    strategy: RollingUpdate
    rollingUpdate:
      maxUnavailable: 0
      maxSurge: 1
    serviceAccount:
      identifier: insurgency-mapgen
    pod:
      {{- include "mapgen.podMetadata" . | nindent 6 }}
    {{- if .Values.tbot.enabled }}
    initContainers:
      {{- include "mapgen.tbot" . | nindent 6 }}
    {{- end }}
    containers:
      gateway:
        image:
          {{- include "mapgen.image" . | nindent 10 }}
        args: ["gateway"]
        env:
          {{- include "mapgen.env" . | nindent 10 }}
          - name: MAPGEN_GATEWAY_PORT
            value: {{ .Values.gateway.port | quote }}
          - name: MAPGEN_GATEWAY_TOKEN_FILE
            value: /var/run/mapgen/token/token
          {{- if not .Values.worker.keda.enabled }}
          # One Deployment serves every workflow, so they all start on its queue.
          - name: MAPGEN_SINGLE_QUEUE
            value: "1"
          {{- end }}
        resources:
          {{- include "mapgen.resources" .Values.gateway.resources | nindent 10 }}
        ports:
          - name: http
            containerPort: {{ .Values.gateway.port }}
          {{- include "mapgen.ports" . | nindent 10 }}
        # On stop the pod leaves the Service endpoints while it still serves, so
        # requests in flight and the last routed ones finish before it stops.
        lifecycle:
          preStop:
            sleep:
              seconds: 10
        probes:
          readiness:
            enabled: true
            custom: true
            spec:
              httpGet:
                path: /healthz
                port: http
  worker:
    # With KEDA on, the pod is rendered as a Job and common.yaml wraps its
    # template in a ScaledJob; the library has no ScaledJob type.
    {{- if .Values.worker.keda.enabled }}
    type: job
    {{- else }}
    type: deployment
    replicas: {{ .Values.worker.replicas }}
    strategy: RollingUpdate
    {{- end }}
    serviceAccount:
      identifier: insurgency-mapgen
    pod:
      {{- include "mapgen.podMetadata" . | nindent 6 }}
      # Longer than the longest playtest; the worker finishes its running
      # activity after SIGTERM.
      terminationGracePeriodSeconds: {{ .Values.worker.terminationGracePeriodSeconds }}
    {{- if .Values.tbot.enabled }}
    initContainers:
      {{- include "mapgen.tbot" . | nindent 6 }}
    {{- end }}
    containers:
      worker:
        image:
          {{- include "mapgen.image" . | nindent 10 }}
        args: ["worker"]
        env:
          {{- include "mapgen.env" . | nindent 10 }}
          {{- include "mapgen.traceEnv" . | nindent 10 }}
          {{- if not .Values.worker.keda.enabled }}
          # A fixed Deployment never scales in, so the worker must not exit when idle.
          - name: MAPGEN_WORKER_IDLE_EXIT_AFTER
            value: "0"
          {{- end }}
        resources:
          {{- include "mapgen.resources" .Values.worker.resources | nindent 10 }}
        ports:
          {{- include "mapgen.ports" . | nindent 10 }}
        probes:
          readiness:
            enabled: true
            custom: true
            spec:
              tcpSocket:
                port: health
service:
  gateway:
    controller: gateway
    forceRename: insurgency-mapgen-gateway
    labels:
      app.kubernetes.io/controller: gateway
    ports:
      http:
        port: {{ .Values.gateway.port }}
        targetPort: http
{{- if .Values.route.enabled }}
route:
  gateway:
    kind: HTTPRoute
    forceRename: insurgency-mapgen-gateway
    parentRefs: {{ .Values.route.parentRefs | toJson }}
    hostnames: {{ .Values.route.hostnames | toJson }}
    rules:
      - backendRefs:
          - identifier: gateway
            port: {{ .Values.gateway.port }}
{{- end }}
{{- if .Values.metrics.podMonitor.enabled }}
podMonitor:
  insurgency-mapgen:
    forceRename: insurgency-mapgen
    # Both controllers serve metrics on the same port.
    selector:
      matchLabels:
        app.kubernetes.io/name: insurgency-mapgen
        app.kubernetes.io/instance: {{ .Release.Name }}
    podMetricsEndpoints:
      - port: metrics
{{- end }}
persistence:
  {{- if .Values.tbot.enabled }}
  tbot-config:
    type: configMap
    name: {{ required "tbot.configMap is required" .Values.tbot.configMap }}
    advancedMounts:
      gateway: &tbotConfig
        tbot:
          - path: /etc/tbot
            readOnly: true
      worker: *tbotConfig
  teleport-jwt:
    type: emptyDir
    advancedMounts:
      gateway:
        tbot:
          - path: /var/run/teleport/jwt
        gateway:
          - path: /var/run/teleport/jwt
            readOnly: true
      worker:
        tbot:
          - path: /var/run/teleport/jwt
        worker:
          - path: /var/run/teleport/jwt
            readOnly: true
  tbot-token:
    type: custom
    volumeSpec:
      projected:
        sources:
          - serviceAccountToken:
              path: token
              expirationSeconds: 600
              audience: {{ required "tbot.tokenAudience is required" .Values.tbot.tokenAudience | quote }}
    advancedMounts:
      gateway: &tbotToken
        tbot:
          - path: /var/run/secrets/tokens
            readOnly: true
      worker: *tbotToken
  {{- with .Values.config.temporal.tls.caCert.secretKeyRef }}
  {{- if $.Values.config.temporal.tls.enabled }}
  root-ca:
    type: secret
    name: {{ .name }}
    items:
      - key: {{ .key }}
        path: root-ca.pem
    advancedMounts:
      gateway: &rootCa
        tbot:
          - path: /etc/ssl/certs/root-ca.pem
            subPath: root-ca.pem
            readOnly: true
      worker: *rootCa
  {{- end }}
  {{- end }}
  {{- end }}
  artifacts:
    existingClaim: {{ .Values.volumes.artifacts }}
    advancedMounts:
      gateway:
        gateway:
          - path: /artifacts
      worker:
        worker:
          - path: /artifacts
  gateway-token:
    type: secret
    name: {{ .Values.gateway.tokenSecret.name }}
    items:
      - key: {{ .Values.gateway.tokenSecret.key }}
        path: token
    advancedMounts:
      gateway:
        gateway:
          - path: /var/run/mapgen/token
            readOnly: true
  client-windows:
    type: custom
    # Each pod gets its own ext4 clone of the Windows client. A shared
    # ReadWriteOnce volume attaches to one node only, so a second worker on
    # another node could not start. The client is not on CephFS: the game's
    # 32-bit tools break on 64-bit inode numbers.
    volumeSpec:
      ephemeral:
        volumeClaimTemplate:
          spec:
            accessModes: [ReadWriteOnce]
            {{- with .Values.volumes.serverStorageClass }}
            storageClassName: {{ . | quote }}
            {{- end }}
            dataSource:
              kind: PersistentVolumeClaim
              name: {{ .Values.volumes.clientWindows }}
            resources:
              requests:
                storage: 30Gi
    advancedMounts:
      worker:
        worker:
          - path: /game/client
            readOnly: true
  # Each pod gets its own ext4 clone of the golden server volume.
  server:
    type: custom
    volumeSpec:
      ephemeral:
        volumeClaimTemplate:
          spec:
            accessModes: [ReadWriteOnce]
            {{- with .Values.volumes.serverStorageClass }}
            storageClassName: {{ . | quote }}
            {{- end }}
            dataSource:
              kind: PersistentVolumeClaim
              name: {{ .Values.volumes.serverGolden }}
            resources:
              requests:
                storage: 30Gi
    advancedMounts:
      worker:
        worker:
          - path: /game/server
{{- end -}}
