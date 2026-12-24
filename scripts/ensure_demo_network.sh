#!/usr/bin/env bash
# Reconcile the narrowly scoped Prometheus-to-API bridge rules on this WSL host.
# Install as a root-owned file before using the accompanying systemd service.
set -euo pipefail

chain=ELLIPTIC_DEMO

# This is a dedicated chain; never flush DOCKER-USER or another Docker chain.
if ! iptables -w 5 -nL "$chain" >/dev/null 2>&1; then
  iptables -w 5 -N "$chain"
fi
iptables -w 5 -C DOCKER-USER -j "$chain" 2>/dev/null || iptables -w 5 -I DOCKER-USER 1 -j "$chain"

# Remove stale permissions even if either process is gone or ambiguous.
iptables -w 5 -F "$chain"
mapfile -t api_pids < <(pgrep -f '^/usr/local/bin/python /usr/local/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000$' || true)
mapfile -t prom_pids < <(pgrep -f '^/bin/prometheus --config.file=/etc/prometheus/prometheus.yml' || true)
if [[ ${#api_pids[@]} -ne 1 || ${#prom_pids[@]} -ne 1 ]]; then
  echo "Expected one project API and one Prometheus process; no bridge rules installed."
  exit 0
fi

api_ip=$(nsenter -t "${api_pids[0]}" -n ip -o -4 addr show dev eth0 | awk 'NR==1 {split($4,a,"/"); print a[1]}')
prom_ip=$(nsenter -t "${prom_pids[0]}" -n ip -o -4 addr show dev eth0 | awk 'NR==1 {split($4,a,"/"); print a[1]}')
if [[ -z "$api_ip" || -z "$prom_ip" || "$api_ip" == "$prom_ip" ]]; then
  echo "Could not identify distinct container addresses; no bridge rules installed." >&2
  exit 1
fi
bridge=$(ip -4 route get "$api_ip" | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}')
prom_bridge=$(ip -4 route get "$prom_ip" | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}')
if [[ "$bridge" != br-* || "$bridge" != "$prom_bridge" ]]; then
  echo "API and Prometheus are not on the same Docker bridge; no bridge rules installed." >&2
  exit 1
fi

iptables -w 5 -A "$chain" -i "$bridge" -o "$bridge" -s "$prom_ip" -d "$api_ip" -p tcp --dport 8000 -j ACCEPT
iptables -w 5 -A "$chain" -i "$bridge" -o "$bridge" -s "$api_ip" -d "$prom_ip" -p tcp --sport 8000 -m conntrack --ctstate ESTABLISHED -j ACCEPT
echo "Allowed Prometheus $prom_ip to scrape API $api_ip:8000 on $bridge."
