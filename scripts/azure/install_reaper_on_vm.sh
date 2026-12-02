#!/bin/bash
# install_reaper_on_vm.sh: Idempotently install patchbay-reaper.timer (60s) on vm-afriat-control.
# Reuses /etc/afriat/runpod.key (0640) and VM Managed Identity (zero new credentials needed).
# Never touches clean-hands-reaper.timer or any sibling project reaper timer.

set -euo pipefail
export LC_ALL=C

sudo install -d -m 0755 /opt/patchbay /var/lib/patchbay-reaper
sudo install -m 0755 /tmp/pb_reaper_daemon.py /opt/patchbay/reaper_daemon.py
rm -f /tmp/pb_reaper_daemon.py

sudo tee /etc/systemd/system/patchbay-reaper.service >/dev/null <<'EOF'
[Unit]
Description=Patchbay Out-of-Band RunPod Reaper (pb-* pods only) & Azure Heartbeat
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
User=root
Environment=PB_AZURE_STORAGE_ACCOUNT=stafriat5e1ae527
Environment=PB_AZURE_CONTAINER=afriat-runs
Environment=PB_AZURE_PREFIX=patchbay
Environment=PB_RUNPOD_KEY_FILE=/etc/afriat/runpod.key
ExecStart=/usr/bin/python3 /opt/patchbay/reaper_daemon.py
StandardOutput=journal
StandardError=journal
EOF

sudo tee /etc/systemd/system/patchbay-reaper.timer >/dev/null <<'EOF'
[Unit]
Description=Run Patchbay RunPod Reaper every 60 seconds

[Timer]
OnBootSec=15s
OnUnitActiveSec=60s
AccuracySec=5s
Persistent=true

[Install]
WantedBy=timers.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now patchbay-reaper.timer
sudo systemctl start patchbay-reaper.service
echo "[control-vm] READY: patchbay-reaper.timer active"
systemctl list-timers --all '*-reaper.timer' --no-pager
