#!/usr/bin/env bash
# ON THE PC: set the Jetson up to join the school Wi-Fi by itself and to be reachable from anywhere
# (docs/jetson/JETSON_WIFI.md). Interactive: you type the passwords, nothing is stored on the PC.
#
#   tools/jetson/wifi_setup.sh <identity> [ssid: hansung] [ssh target: ubuntu@192.168.55.1]
#
# 1. this PC's SSH key into the Jetson's ~/.ssh/authorized_keys (asks the Jetson password once; skipped
#    when the key already works)
# 2. tools/jetson/wifi_client.sh to ~/rsp_ws/tools/ and `sudo ... install` (asks the sudo password and the
#    Wi-Fi password): the Jetson joins the Wi-Fi now and at every boot, hotspot where it is not found
# 3. internet check, then (if you say y) Tailscale login: it prints a URL to open in a browser
# Keep the USB-C cable in while this runs: the hotspot goes down when the Wi-Fi comes up.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
IDENT="${1:?usage: tools/jetson/wifi_setup.sh <identity> [ssid] [ssh target]}"
SSID="${2:-hansung}"
J="${3:-ubuntu@192.168.55.1}"

echo "== 1/3 SSH key"
if ssh -o BatchMode=yes -o ConnectTimeout=5 "$J" true 2>/dev/null; then
  echo "key already works"
else
  ssh-copy-id -i ~/.ssh/id_ed25519.pub "$J" || exit 1
fi

echo "== 2/3 Wi-Fi $SSID for $IDENT"
ssh "$J" "mkdir -p ~/rsp_ws/tools" && scp -q tools/jetson/wifi_client.sh "$J:~/rsp_ws/tools/" || exit 1
ssh -t "$J" "sudo bash ~/rsp_ws/tools/wifi_client.sh install '$SSID' '$IDENT' gtc" || exit 1

echo "== 3/3 check"
ssh "$J" 'ip -4 -br addr show wlan0; curl -sS -m 8 -o /dev/null https://pkgs.tailscale.com/ && echo "internet: ok (https; the school network drops ping)" || echo "internet: NO"; tailscale status 2>&1 | head -2'
read -rp "Tailscale login now (opens a URL to approve with your account)? [y/N] " yn
if [ "${yn:-n}" = y ]; then
  ssh -t "$J" "sudo tailscale up --hostname=rospider" && ssh "$J" 'tailscale ip -4'
fi
echo "done. Status later: ssh $J 'bash ~/rsp_ws/tools/wifi_client.sh status'"
