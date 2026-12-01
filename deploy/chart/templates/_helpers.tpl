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

{{/* The pod labels the Temporal frontend and Teleport proxy network policies admit. */}}
{{- define "mapgen.podLabels" -}}
endpoints.netpols.home.arpa/temporal-frontend-client: "true"
endpoints.netpols.home.arpa/teleport-bot-client: "true"
{{- end -}}

{{/* tbot runs as a native sidecar, so the app starts after the JWT exists. */}}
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
    strategy: Recreate
    serviceAccount:
      identifier: insurgency-mapgen
    pod:
      labels:
        {{- include "mapgen.podLabels" . | nindent 8 }}
    initContainers:
      {{- include "mapgen.tbot" . | nindent 6 }}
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
        resources:
          {{- include "mapgen.resources" .Values.gateway.resources | nindent 10 }}
        ports:
          - name: http
            containerPort: {{ .Values.gateway.port }}
          {{- include "mapgen.ports" . | nindent 10 }}
        probes:
          readiness:
            enabled: true
            custom: true
            spec:
              tcpSocket:
                port: http
  worker:
    type: deployment
    # The replica count belongs to the KEDA ScaledObject.
    replicas: null
    strategy: RollingUpdate
    serviceAccount:
      identifier: insurgency-mapgen
    pod:
      labels:
        {{- include "mapgen.podLabels" . | nindent 8 }}
      # Longer than the longest playtest; the worker finishes its running
      # activity after SIGTERM.
      terminationGracePeriodSeconds: {{ .Values.worker.terminationGracePeriodSeconds }}
    initContainers:
      {{- include "mapgen.tbot" . | nindent 6 }}
    containers:
      worker:
        image:
          {{- include "mapgen.image" . | nindent 10 }}
        args: ["worker"]
        env:
          {{- include "mapgen.env" . | nindent 10 }}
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
route:
  gateway:
    kind: HTTPRoute
    forceRename: insurgency-mapgen-gateway
    parentRefs:
      - name: internal-gateway
        namespace: networking
    rules:
      - backendRefs:
          - identifier: gateway
            port: {{ .Values.gateway.port }}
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
persistence:
  tbot-config:
    type: configMap
    name: {{ .Values.tbot.configMap }}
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
  root-ca:
    type: secret
    name: root-ca-pub-cert
    items:
      - key: ca.pem
        path: root-ca.pem
    advancedMounts:
      gateway: &rootCa
        tbot:
          - path: /etc/ssl/certs/root-ca.pem
            subPath: root-ca.pem
            readOnly: true
      worker: *rootCa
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
    volumeSpec:
      persistentVolumeClaim:
        claimName: {{ .Values.volumes.clientWindows }}
        readOnly: true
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
            storageClassName: ssd-replicated-3x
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
