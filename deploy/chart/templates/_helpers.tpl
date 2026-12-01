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

{{- define "mapgen.tbot" -}}
- name: tbot
  image: {{ .Values.tbot.image | quote }}
  args: ["start", "-c", "/etc/tbot/tbot.yaml"]
  volumeMounts:
    - name: tbot-config
      mountPath: /etc/tbot
      readOnly: true
    - name: teleport-jwt
      mountPath: /var/run/teleport/jwt
{{- end -}}

{{- define "mapgen.podCommon" -}}
serviceAccountName: insurgency-mapgen
{{- with .Values.imagePullSecrets }}
imagePullSecrets:
  {{- range . }}
  - name: {{ . }}
  {{- end }}
{{- end }}
{{- end -}}

{{- define "mapgen.podVolumes" -}}
- name: tbot-config
  configMap:
    name: {{ .Values.tbot.configMap }}
- name: teleport-jwt
  emptyDir: {}
- name: artifacts
  persistentVolumeClaim:
    claimName: {{ .Values.volumes.artifacts }}
{{- end -}}
