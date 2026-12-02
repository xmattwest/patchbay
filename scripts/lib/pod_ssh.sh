# pod_ssh.sh: shared SSH settings for talking to a patchbay RunPod pod.
#
# ISOLATION SLOT (config/resource_slot.json):
#   - PB_ environment variables, pb- pod names (reaper-guarded by patchbay-reaper.timer),
#     and dedicated local tunnel ports 19100 + slot (19100..19109) so sibling repos
#     are never disturbed.

PB_ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PB_SSH_KEY="${PB_SSH_KEY:-$HOME/.ssh/id_ed25519}"

pb_set_slot() {
  local s="${1:-0}"
  [[ "$s" =~ ^[0-9]$ ]] || { printf 'slot must be 0..9\n' >&2; return 2; }
  PB_SLOT="$s"; export PB_SLOT
  if [ "$s" = 0 ]; then
    PB_SESSION="$PB_ROOT_DIR/logs/pod_session.env"
    PB_STOPFILE="$PB_ROOT_DIR/logs/pod_session.stop"
  else
    PB_SESSION="$PB_ROOT_DIR/logs/pod_session.$s.env"
    PB_STOPFILE="$PB_ROOT_DIR/logs/pod_session.$s.stop"
  fi
  PB_SLOTFILE="$PB_ROOT_DIR/logs/pod_slot.$s"
  PB_TUNNEL_PORT=$((19100 + s))
}
pb_set_slot "${PB_SLOT:-0}"

pb_load_session() {
  [ -f "$PB_SESSION" ] || return 1
  # shellcheck disable=SC1090
  . "$PB_SESSION"
  [ -n "${SSH_HOST:-}" ] && [ -n "${SSH_PORT:-}" ] && [ -f "${KNOWN_HOSTS:-/nonexistent}" ]
}

pb_ssh_opts() {
  PB_SSH_OPTS=(-F /dev/null -i "$PB_SSH_KEY" -o IdentitiesOnly=yes -o IdentityAgent=none
    -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$KNOWN_HOSTS"
    -o GlobalKnownHostsFile=/dev/null -o ForwardAgent=no -o ForwardX11=no
    -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4
    -o LogLevel=ERROR -p "$SSH_PORT")
}

pb_ssh() {
  pb_ssh_opts
  perl -e 'alarm shift; exec @ARGV' 120 ssh "${PB_SSH_OPTS[@]}" "root@$SSH_HOST" "$@"
}
