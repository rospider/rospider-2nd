#!/usr/bin/env bash
# ON THE JETSON, as root: make the Jetson join a WPA2-Enterprise Wi-Fi (PEAP) by itself at every boot,
# and fall back to the vendor hotspot where that Wi-Fi is not found (docs/jetson/JETSON_WIFI.md).
# Run through tools/jetson/wifi_setup.sh from the PC; it copies this file and asks for the passwords.
#
#   sudo bash wifi_client.sh install <ssid> <identity> [phase2: gtc]   asks the Wi-Fi password (not echoed)
#   sudo bash wifi_client.sh run                                       what the boot service does
#   sudo bash wifi_client.sh status
#   sudo bash wifi_client.sh uninstall                                 back to the vendor hotspot only
#
# Adds, changes nothing of the vendor: a NetworkManager connection "rsp-<ssid>" (password inside, root
# only, mode 600), its copy in /etc/rsp-wifi-client.d/, /usr/local/sbin/rsp-wifi-client (this file) and
# rsp-wifi-client.service. The copy is needed because the vendor wifi.py deletes EVERY file in
# /etc/NetworkManager/system-connections/ at boot (found 12/11: the 12/06 profile was gone after the first
# reboot); `run` puts it back before it joins. The vendor's
# wifi.service still makes and starts its hotspot at boot; this service waits for it to finish, then
# switches wlan0 to the Wi-Fi (3 tries), and brings the hotspot back if the Wi-Fi is not there.
set -uo pipefail
NAME_FILE=/etc/rsp-wifi-client.conf
UNIT=/etc/systemd/system/rsp-wifi-client.service
BIN=/usr/local/sbin/rsp-wifi-client
KEEP=/etc/rsp-wifi-client.d          # root only: the profile's copy, out of the vendor's reach
log() { echo "[rsp-wifi] $*"; logger -t rsp-wifi "$*" 2>/dev/null || true; }

ap_profile() {   # the vendor hotspot connection (mode ap on wlan0)
  nmcli -t -f NAME,TYPE con show | awk -F: '$2=="802-11-wireless"{print $1}' | while IFS= read -r c; do
    [ "$(nmcli -g 802-11-wireless.mode con show "$c" 2>/dev/null)" = "ap" ] && { echo "$c"; break; }
  done
}

case "${1:-}" in
install)
  SSID="${2:?ssid}"; IDENT="${3:?identity}"; PHASE2="${4:-gtc}"
  [ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
  CON="rsp-$SSID"
  read -rsp "Wi-Fi password for $IDENT on $SSID: " PW; echo
  [ -n "$PW" ] || { echo "empty password"; exit 1; }
  esc=${PW//\\/\\\\}                                   # keyfile string escaping: backslash, leading space
  [ "${esc:0:1}" = " " ] && esc="\\s${esc:1}"
  F="/etc/NetworkManager/system-connections/$CON.nmconnection"
  umask 077
  cat > "$F" <<EOF
[connection]
id=$CON
type=wifi
interface-name=wlan0
autoconnect=true
autoconnect-priority=10

[wifi]
mode=infrastructure
ssid=$SSID

[wifi-security]
key-mgmt=wpa-eap

[802-1x]
eap=peap;
identity=$IDENT
password=$esc
phase2-auth=$PHASE2

[ipv4]
method=auto

[ipv6]
method=auto
EOF
  unset PW esc
  chmod 600 "$F"; chown root:root "$F"
  install -d -m 700 -o root -g root "$KEEP"
  install -m 600 -o root -g root "$F" "$KEEP/$CON.nmconnection"
  nmcli con reload
  echo "$CON" > "$NAME_FILE"; chmod 644 "$NAME_FILE"      # the name only: readable for status
  install -m 755 "$0" "$BIN"
  cat > "$UNIT" <<EOF
[Unit]
Description=ROSpider: join the Wi-Fi in $NAME_FILE after the vendor hotspot is up; hotspot if not found
After=NetworkManager.service wifi.service
Wants=NetworkManager.service

[Service]
Type=oneshot
ExecStart=$BIN run
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable rsp-wifi-client.service
  log "installed $CON (identity $IDENT, peap/$PHASE2); joining now"
  "$BIN" run
  ;;
run)
  CON="$(cat "$NAME_FILE" 2>/dev/null)"
  [ -n "$CON" ] || { log "no $NAME_FILE"; exit 0; }
  # let the vendor wifi.py bring its hotspot up first (wifi.service itself stays active: its LED thread
  # never ends), at most 90 s
  for _ in $(seq 90); do
    AP="$(ap_profile)"
    [ -n "$AP" ] && nmcli -t -f NAME con show --active | grep -qx "$AP" && break
    systemctl is-active --quiet wifi.service || break
    sleep 1
  done
  sleep 2
  # the vendor wifi.py has just deleted every profile file: put ours back from the copy
  F="/etc/NetworkManager/system-connections/$CON.nmconnection"
  if [ ! -f "$F" ] && [ -f "$KEEP/$CON.nmconnection" ]; then
    install -m 600 -o root -g root "$KEEP/$CON.nmconnection" "$F"
    nmcli con reload
    log "restored $CON from $KEEP"
  fi
  [ -f "$F" ] || log "no profile $F and no copy in $KEEP: run install again"
  for k in 1 2 3; do
    if timeout 60 nmcli --wait 45 con up "$CON" >/dev/null 2>&1; then
      log "connected: $CON, $(ip -4 -br addr show wlan0 | awk '{print $3}')"
      # tailscaled started before there was a network and may stay stuck "logged out" (12/11: its first try
      # went to an IPv6 address with no route); a restart once the Wi-Fi is up brings it back
      if command -v tailscale >/dev/null && ! tailscale status >/dev/null 2>&1; then
        sleep 5; systemctl restart tailscaled && log "restarted tailscaled"
      fi
      exit 0
    fi
    log "try $k: $CON did not come up"
    sleep 5
  done
  AP="$(ap_profile)"
  if [ -n "$AP" ]; then
    nmcli con up "$AP" >/dev/null 2>&1 && log "fallback: hotspot $AP" || log "fallback: hotspot $AP failed"
  fi
  exit 0
  ;;
status)
  CON="$(cat "$NAME_FILE" 2>/dev/null)"
  echo "connection: ${CON:-none}; service: $(systemctl is-enabled rsp-wifi-client.service 2>/dev/null); copy: $([ -d "$KEEP" ] && echo "$KEEP" || echo none)"
  nmcli -t -f NAME,DEVICE con show --active
  ip -4 -br addr show wlan0
  journalctl -t rsp-wifi -n 10 --no-pager 2>/dev/null
  ;;
uninstall)
  [ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
  CON="$(cat "$NAME_FILE" 2>/dev/null)"
  systemctl disable --now rsp-wifi-client.service 2>/dev/null
  rm -f "$UNIT" "$BIN" "$NAME_FILE"
  rm -rf "$KEEP"
  systemctl daemon-reload
  [ -n "$CON" ] && nmcli con delete "$CON"
  AP="$(ap_profile)"; [ -n "$AP" ] && nmcli con up "$AP"
  log "uninstalled; hotspot ${AP:-?}"
  ;;
*)
  sed -n 2,14p "$0"; exit 1 ;;
esac
