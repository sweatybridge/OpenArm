#!/usr/bin/env bash
set -euo pipefail

# Test, cross-compile, and selectively deploy changed reBot edge binaries to a Raspberry Pi.
# Only binaries whose SHA-256 differs from /usr/local/bin/<bin> on the Pi are uploaded and restarted.
# Live systemd units, tokens, and calibration files on the Pi are never overwritten.
# Compatible with Linux, macOS (bash 3.2+), WSL, and Git Bash on Windows.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${REPO_ROOT}/examples/host/.env"

PI_HOST=""
PI_USER="${REBOT_PI_USER:-${PI_USER:-}}"
RUST_TARGET="arm-unknown-linux-musleabihf"
SKIP_TESTS=0
SKIP_BUILD=0
FORCE=0
DRY_RUN=0
TARGETS=()

usage() {
  cat <<'EOF'
Usage: deploy_edge.sh [options] [rebot-edge] [so101-edge]

Build, test, and deploy only edge binaries whose SHA-256 differs from the Pi.

Options:
  --targets <list>      Comma-separated binaries: rebot-edge,so101-edge (default: both)
  --host <host>         Override Pi hostname/IP (default: from examples/host/.env, fallback raspberrypi.local)
  --user <user>         SSH user on the Pi (default: REBOT_PI_USER env/.env, fallback pi)
  --rust-target <t>     Rust musl target triple (default: arm-unknown-linux-musleabihf)
  --env-file <path>     Path to .env with REBOT_EDGE_URL/SO101_EDGE_URL/REBOT_PI_USER (tokens are never read)
  --skip-tests          Skip `docker build --target test`
  --skip-build          Skip `docker build --target bin` and use existing dist/ binaries
  --force               Upload and restart even when SHA-256 already matches the Pi
  --dry-run             Build (unless --skip-build) and compare hashes without changing the Pi
  -h, --help            Show this help message
EOF
}

add_target() {
  local raw="$1"
  local item existing
  local IFS=','
  for item in $raw; do
    item="${item# }"
    item="${item% }"
    case "$item" in
      rebot-edge|so101-edge) ;;
      "") continue ;;
      *)
        echo "error: unknown target '$item' (expected rebot-edge or so101-edge)" >&2
        exit 2
        ;;
    esac
    local seen=0
    if [ "${#TARGETS[@]}" -gt 0 ]; then
      for existing in "${TARGETS[@]}"; do
        if [ "$existing" = "$item" ]; then
          seen=1
          break
        fi
      done
    fi
    if [ "$seen" -eq 0 ]; then
      TARGETS+=("$item")
    fi
  done
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --targets)
      [ "$#" -ge 2 ] || { echo "error: --targets requires a value" >&2; exit 2; }
      add_target "$2"
      shift 2
      ;;
    --targets=*)
      add_target "${1#*=}"
      shift
      ;;
    --host)
      [ "$#" -ge 2 ] || { echo "error: --host requires a value" >&2; exit 2; }
      PI_HOST="$2"
      shift 2
      ;;
    --host=*)
      PI_HOST="${1#*=}"
      shift
      ;;
    --user)
      [ "$#" -ge 2 ] || { echo "error: --user requires a value" >&2; exit 2; }
      PI_USER="$2"
      shift 2
      ;;
    --user=*)
      PI_USER="${1#*=}"
      shift
      ;;
    --rust-target)
      [ "$#" -ge 2 ] || { echo "error: --rust-target requires a value" >&2; exit 2; }
      RUST_TARGET="$2"
      shift 2
      ;;
    --rust-target=*)
      RUST_TARGET="${1#*=}"
      shift
      ;;
    --env-file)
      [ "$#" -ge 2 ] || { echo "error: --env-file requires a value" >&2; exit 2; }
      ENV_FILE="$2"
      shift 2
      ;;
    --env-file=*)
      ENV_FILE="${1#*=}"
      shift
      ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --force) FORCE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*)
      echo "error: unknown option '$1'" >&2
      usage >&2
      exit 2
      ;;
    *)
      add_target "$1"
      shift
      ;;
  esac
done

if [ "${#TARGETS[@]}" -eq 0 ]; then
  TARGETS=("rebot-edge" "so101-edge")
fi

# Metadata lookups (bash 3.2 compatible, no associative arrays)
crate_rel_dir() {
  case "$1" in
    rebot-edge) echo "examples/edge-rust" ;;
    so101-edge) echo "examples/so101-edge" ;;
  esac
}

dist_rel_dir() {
  case "$1" in
    rebot-edge) echo "examples/edge-rust/dist" ;;
    so101-edge) echo "examples/so101-edge/dist" ;;
  esac
}

remote_bin_path() {
  case "$1" in
    rebot-edge) echo "/usr/local/bin/rebot-edge" ;;
    so101-edge) echo "/usr/local/bin/so101-edge" ;;
  esac
}

systemd_unit() {
  case "$1" in
    rebot-edge) echo "rebot-edge.service" ;;
    so101-edge) echo "so101-edge.service" ;;
  esac
}

default_port() {
  case "$1" in
    rebot-edge) echo "8081" ;;
    so101-edge) echo "8082" ;;
  esac
}

env_url_key() {
  case "$1" in
    rebot-edge) echo "REBOT_EDGE_URL" ;;
    so101-edge) echo "SO101_EDGE_URL" ;;
  esac
}

arch_matches_target() {
  local arch="$1"
  local target="$2"
  case "$target" in
    arm-unknown-linux-musleabihf)   [ "$arch" = "armv6l" ] || [ "$arch" = "armv7l" ] ;;
    armv7-unknown-linux-musleabihf) [ "$arch" = "armv7l" ] ;;
    aarch64-unknown-linux-musl)     [ "$arch" = "aarch64" ] || [ "$arch" = "arm64" ] ;;
    x86_64-unknown-linux-musl)      [ "$arch" = "x86_64" ] || [ "$arch" = "amd64" ] ;;
    *) return 0 ;;
  esac
}

expected_arch_label() {
  case "$1" in
    arm-unknown-linux-musleabihf)   echo "armv6l/armv7l" ;;
    armv7-unknown-linux-musleabihf) echo "armv7l" ;;
    aarch64-unknown-linux-musl)     echo "aarch64/arm64" ;;
    x86_64-unknown-linux-musl)      echo "x86_64/amd64" ;;
    *) echo "unknown" ;;
  esac
}

# Read only allowlisted non-secret keys from .env (never reads tokens)
read_env_var() {
  local key="$1"
  [ -f "$ENV_FILE" ] || return 0
  local line val
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    case "$line" in
      "${key}="*)
        val="${line#*=}"
        val="${val#\"}"; val="${val%\"}"
        val="${val#\'}"; val="${val%\'}"
        printf '%s' "$val"
        return 0
        ;;
    esac
  done < "$ENV_FILE"
}

if [ -z "$PI_USER" ]; then
  PI_USER="$(read_env_var "REBOT_PI_USER")"
fi
if [ -z "$PI_USER" ]; then
  PI_USER="pi"
fi

resolve_host_port() {
  local name="$1"
  local host="raspberrypi.local"
  local port
  port="$(default_port "$name")"
  if [ -n "$PI_HOST" ]; then
    host="$PI_HOST"
  else
    local url
    url="$(read_env_var "$(env_url_key "$name")")"
    if [ -n "$url" ]; then
      local stripped="${url#*://}"
      stripped="${stripped%%/*}"
      stripped="${stripped%%\?*}"
      if [[ "$stripped" == *:* ]]; then
        host="${stripped%%:*}"
        local p="${stripped##*:}"
        if [[ "$p" =~ ^[0-9]+$ ]]; then
          port="$p"
        fi
      elif [ -n "$stripped" ]; then
        host="$stripped"
      fi
    fi
  fi
  printf '%s %s' "$host" "$port"
}

sha256_local() {
  local file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$file" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$file" | awk '{print tolower($1)}'
  else
    echo "error: neither sha256sum nor shasum found" >&2
    exit 1
  fi
}

file_size_bytes() {
  wc -c < "$1" | tr -d '[:space:]'
}

short_hash() {
  local h="$1"
  if [ -z "$h" ] || [ "$h" = "MISSING" ]; then
    printf '%s' "MISSING"
  else
    printf '%.12s' "$h"
  fi
}

ssh_cmd() {
  local remote="$1"
  shift
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$remote" "$@"
}

# Check a single boolean JSON field from /health response without requiring jq
json_bool_field() {
  local body="$1"
  local field="$2"
  local compact
  compact="$(printf '%s' "$body" | tr -d '[:space:]')"
  case "$compact" in
    *"\"${field}\":true"*) echo "true" ;;
    *"\"${field}\":false"*) echo "false" ;;
    *) echo "" ;;
  esac
}

json_num_field() {
  local body="$1"
  local field="$2"
  printf '%s' "$body" | tr -d '[:space:]' | sed -n "s/.*\"${field}\":\([0-9][0-9]*\).*/\1/p"
}

fetch_health() {
  local url="$1"
  local timeout="${2:-5}"
  curl -fsS --max-time "$timeout" "$url" 2>/dev/null || true
}

rollback_remote() {
  local remote="$1"
  local name="$2"
  local dest unit bak
  dest="$(remote_bin_path "$name")"
  unit="$(systemd_unit "$name")"
  bak="/tmp/${name}.bak"
  echo "warning: rolling back ${name} from ${bak} and restarting ${unit}..." >&2
  ssh_cmd "$remote" "if [ -f '${bak}' ]; then sudo install -m 755 -o root -g root '${bak}' '${dest}' && rm -f '${bak}' && sudo systemctl start '${unit}'; else echo NO_BACKUP; fi; journalctl -u '${unit}' -n 40 --no-pager" || true
}

cd "$REPO_ROOT"

# 1. Pre-flight checks
if [ "$SKIP_BUILD" -eq 0 ] || [ "$SKIP_TESTS" -eq 0 ]; then
  echo "==> Checking Docker daemon..."
  docker_ver="$(docker version --format '{{.Server.Version}}')"
  echo "    Docker Engine ${docker_ver}"
fi

checked_remotes=""
for name in "${TARGETS[@]}"; do
  read -r host port <<<"$(resolve_host_port "$name")"
  remote="${PI_USER}@${host}"
  case " ${checked_remotes} " in
    *" ${remote} "*) continue ;;
  esac
  checked_remotes="${checked_remotes} ${remote}"

  echo "==> Pre-flight check on ${remote}..."
  probe="$(ssh_cmd "$remote" "uname -m; sudo -n true && echo SUDO_OK || echo SUDO_FAIL")"
  arch="$(printf '%s\n' "$probe" | head -n 1 | tr -d '[:space:]')"
  if [ -z "$arch" ]; then
    echo "error: could not determine architecture on ${remote}" >&2
    exit 1
  fi
  if ! arch_matches_target "$arch" "$RUST_TARGET"; then
    echo "error: rust target '${RUST_TARGET}' expects $(expected_arch_label "$RUST_TARGET"), but ${remote} reports '${arch}'. Pass --rust-target to match." >&2
    exit 1
  fi
  if [ "$DRY_RUN" -eq 0 ] && ! printf '%s\n' "$probe" | grep -q '^SUDO_OK$'; then
    echo "error: passwordless sudo is required on ${remote} (sudo -n failed)." >&2
    exit 1
  fi
  echo "    arch=${arch} target=${RUST_TARGET}"
done

# 2. Test and build (relative paths keep Docker happy across Linux, macOS, WSL, and Git Bash)
for name in "${TARGETS[@]}"; do
  cdir="$(crate_rel_dir "$name")"
  ddir="$(dist_rel_dir "$name")"
  if [ "$SKIP_TESTS" -eq 0 ]; then
    echo "==> Running unit tests for ${name}..."
    MSYS_NO_PATHCONV=1 docker build --target test "$cdir"
  fi
  if [ "$SKIP_BUILD" -eq 0 ]; then
    echo "==> Cross-compiling ${name} (${RUST_TARGET})..."
    mkdir -p "$ddir"
    MSYS_NO_PATHCONV=1 docker build --target bin --build-arg "TARGET=${RUST_TARGET}" --output "$ddir" "$cdir"
  fi
  if [ ! -f "${ddir}/${name}" ]; then
    echo "error: expected binary not found at ${ddir}/${name}" >&2
    exit 1
  fi
done

# 3. Compare local vs remote SHA-256 hashes
SUMMARY_LINES=()
TO_DEPLOY=()

for name in "${TARGETS[@]}"; do
  read -r host port <<<"$(resolve_host_port "$name")"
  remote="${PI_USER}@${host}"
  local_path="$(dist_rel_dir "$name")/${name}"
  dest="$(remote_bin_path "$name")"

  local_hash="$(sha256_local "$local_path")"
  local_size="$(file_size_bytes "$local_path")"
  remote_hash="$(ssh_cmd "$remote" "if [ -f '${dest}' ]; then sha256sum '${dest}' | awk '{print tolower(\$1)}'; else echo MISSING; fi" | tail -n 1 | tr -d '[:space:]')"
  [ -n "$remote_hash" ] || remote_hash="MISSING"

  changed=0
  if [ "$local_hash" != "$remote_hash" ]; then
    changed=1
  fi

  if [ "$changed" -eq 0 ] && [ "$FORCE" -eq 0 ]; then
    echo "==> ${name} is UNCHANGED ($(short_hash "$local_hash")); skipping upload and restart."
    SUMMARY_LINES+=("$(printf '%-12s %-22s %10s %-14s %-14s %-12s %s' "$name" "$remote" "$local_size" "$(short_hash "$local_hash")" "$(short_hash "$remote_hash")" "UNCHANGED" "SKIPPED")")
    continue
  fi

  if [ "$changed" -eq 1 ]; then
    reason="changed ($(short_hash "$remote_hash") -> $(short_hash "$local_hash"))"
    action_dry="WOULD_UPDATE"
  else
    reason="forced redeploy ($(short_hash "$local_hash"))"
    action_dry="WOULD_FORCE"
  fi

  if [ "$DRY_RUN" -eq 1 ]; then
    echo "==> [DRY RUN] ${name} ${action_dry}: ${reason}"
    SUMMARY_LINES+=("$(printf '%-12s %-22s %10s %-14s %-14s %-12s %s' "$name" "$remote" "$local_size" "$(short_hash "$local_hash")" "$(short_hash "$remote_hash")" "$action_dry" "DRY_RUN")")
    continue
  fi

  echo "==> ${name} queued for deploy: ${reason}"
  TO_DEPLOY+=("${name}|${host}|${port}|${local_hash}|${local_size}|${remote_hash}|${changed}")
done

print_summary() {
  echo ""
  printf '%-12s %-22s %10s %-14s %-14s %-12s %s\n' "Binary" "Remote" "SizeBytes" "LocalHash" "RemoteHash" "Action" "Status"
  printf '%-12s %-22s %10s %-14s %-14s %-12s %s\n' "------" "------" "---------" "---------" "----------" "------" "------"
  local row
  for row in "${SUMMARY_LINES[@]}"; do
    printf '%s\n' "$row"
  done
}

if [ "${#TO_DEPLOY[@]}" -eq 0 ]; then
  print_summary
  if [ "$DRY_RUN" -eq 1 ]; then
    echo ""
    echo "Dry run complete; no changes were made on the Pi."
  else
    echo ""
    echo "All selected edge binaries are already up to date."
  fi
  exit 0
fi

# 4. Idle gate for ONLY the targets being deployed
for entry in "${TO_DEPLOY[@]}"; do
  IFS='|' read -r name host port local_hash local_size remote_hash changed <<<"$entry"
  remote="${PI_USER}@${host}"
  unit="$(systemd_unit "$name")"
  health_url="http://${host}:${port}/health"

  unit_state="$(ssh_cmd "$remote" "systemctl is-active '${unit}' || true" | tail -n 1 | tr -d '[:space:]')"
  health_body="$(fetch_health "$health_url" 5)"
  if [ -n "$health_body" ]; then
    if [ "$(json_bool_field "$health_body" "playing")" = "true" ]; then
      echo "error: refusing to deploy ${name}: ${health_url} reports playing=true" >&2
      exit 1
    fi
    if [ "$(json_bool_field "$health_body" "teleop_active")" = "true" ]; then
      echo "error: refusing to deploy ${name}: ${health_url} reports teleop_active=true" >&2
      exit 1
    fi
    echo "==> Idle gate passed for ${name} (playing=false, unit=${unit_state})."
  elif [ "$unit_state" = "active" ] && [ "$FORCE" -eq 0 ]; then
    echo "error: refusing to deploy ${name}: ${unit} is active, but ${health_url} is unreachable (investigate or pass --force)" >&2
    exit 1
  else
    echo "warning: ${name} health endpoint ${health_url} unreachable (unit=${unit_state}); continuing." >&2
  fi
done

# 5. Upload, smoke-test, back up, install, restart, verify (per changed binary)
for entry in "${TO_DEPLOY[@]}"; do
  IFS='|' read -r name host port local_hash local_size remote_hash changed <<<"$entry"
  remote="${PI_USER}@${host}"
  local_path="$(dist_rel_dir "$name")/${name}"
  dest="$(remote_bin_path "$name")"
  unit="$(systemd_unit "$name")"
  staging="/tmp/${name}.new"
  backup="/tmp/${name}.bak"
  health_url="http://${host}:${port}/health"

  echo "==> Uploading ${name} to ${remote}:${staging}..."
  scp -o BatchMode=yes -o ConnectTimeout=5 "$local_path" "${remote}:${staging}"

  echo "==> Smoke-testing ${staging} on ${remote}..."
  if ! ssh_cmd "$remote" "chmod +x '${staging}' && '${staging}' --help > /dev/null && echo SMOKE_OK" | grep -q '^SMOKE_OK$'; then
    ssh_cmd "$remote" "rm -f '${staging}'" || true
    echo "error: smoke test failed for ${name} on ${remote}; live binary untouched." >&2
    exit 1
  fi

  echo "==> Backing up, installing, and restarting ${unit}..."
  install_cmd="if [ -f '${dest}' ]; then cp '${dest}' '${backup}'; else rm -f '${backup}'; fi && sudo systemctl stop '${unit}' && sudo install -m 755 -o root -g root '${staging}' '${dest}' && rm -f '${staging}' && sudo systemctl start '${unit}' && echo DEPLOY_OK"
  if ! ssh_cmd "$remote" "$install_cmd" | grep -q '^DEPLOY_OK$'; then
    rollback_remote "$remote" "$name"
    echo "error: install/restart failed for ${name} on ${remote}." >&2
    exit 1
  fi

  post_hash="$(ssh_cmd "$remote" "sha256sum '${dest}' | awk '{print tolower(\$1)}'" | tail -n 1 | tr -d '[:space:]')"
  if [ "$post_hash" != "$local_hash" ]; then
    rollback_remote "$remote" "$name"
    echo "error: SHA-256 mismatch after install for ${name} (expected ${local_hash}, got ${post_hash})." >&2
    exit 1
  fi

  verified=0
  last_health=""
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    sleep 1
    svc_state="$(ssh_cmd "$remote" "systemctl is-active '${unit}' || true" | tail -n 1 | tr -d '[:space:]')"
    last_health="$(fetch_health "$health_url" 3)"
    if [ "$svc_state" = "active" ] && [ -n "$last_health" ] && [ "$(json_bool_field "$last_health" "ok")" = "true" ]; then
      verified=1
      break
    fi
  done

  if [ "$verified" -eq 0 ]; then
    rollback_remote "$remote" "$name"
    echo "error: post-deploy health check failed for ${name} (${health_url})." >&2
    exit 1
  fi

  ssh_cmd "$remote" "rm -f '${backup}'" || true

  uptime_s="$(json_num_field "$last_health" "uptime_s")"
  extra="ok=true"
  [ -n "$uptime_s" ] && extra="uptime_s=${uptime_s}"
  if [ "$name" = "rebot-edge" ]; then
    can_up="$(json_bool_field "$last_health" "can_up")"
    [ -n "$can_up" ] && extra="${extra}, can_up=${can_up}"
  fi
  echo "    Verified ${name} (${extra}, sha256=$(short_hash "$post_hash"))"

  action="FORCED"
  [ "$changed" -eq 1 ] && action="UPDATED"
  SUMMARY_LINES+=("$(printf '%-12s %-22s %10s %-14s %-14s %-12s %s' "$name" "$remote" "$local_size" "$(short_hash "$local_hash")" "$(short_hash "$remote_hash")" "$action" "OK")")
done

print_summary
