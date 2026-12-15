#!/usr/bin/env bash
# Bootstrap project-local tools without modifying the user's shell environment.
set -Eeuo pipefail

readonly BOOTSTRAP_UV_VERSION='0.13.7'
readonly BOOTSTRAP_UV_SHA256='c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83'
readonly JQ_VERSION='1.8.1'
readonly JQ_SHA256='020468de7539ce70ef1bceaf7cde2e8c4f2ca6c3afb84642aabc5c97d9fc2a0d'
readonly BOOTSTRAP_UV_URL="https://github.com/astral-sh/uv/releases/download/${BOOTSTRAP_UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz"
readonly JQ_URL="https://github.com/jqlang/jq/releases/download/jq-${JQ_VERSION}/jq-linux-amd64"

usage() {
  cat <<'USAGE'
Usage: ./vastarmorai-dev.sh --Setup [--BuildConfig FILE] [--RecreateVenv]
       ./vastarmorai-dev.sh --Check [--BuildConfig FILE]

Prepare this project's Python 3.14 environment on Linux x86_64.
  --BuildConfig FILE  Configuration file (default: scripts/build-config.json).
                      An explicitly relative FILE is resolved from the working directory.
  --Check             Check an existing setup without downloading or writing files.
  --RecreateVenv      Explicitly allow the shared helper to replace an incompatible .venv.
  --Help              Show this help without downloading or writing files.

Normal execution writes .build-tools, .venv, build/cache and build/logs in this project.
Download temporary files under build/bootstrap-* are removed when this script exits.
No system Python, uv or jq is required. No sudo or user PATH/profile changes are made.
USAGE
}

log_file=''
temporary=''
log() {
  printf '%s\n' "$*"
  if [[ -n "$log_file" ]]; then printf '%s\n' "$*" >> "$log_file"; fi
}
fail() { log "Environment setup failed: $*" >&2; exit 1; }

check_only=0
recreate=0
config_argument=''
while (( $# )); do
  case "$1" in
    --config)
      (( $# >= 2 )) && [[ -n "$2" && "$2" != --* ]] || fail '--config requires a file path'
      [[ -z "$config_argument" ]] || fail '--config may only be supplied once'
      config_argument=$2
      shift 2
      ;;
    --check) check_only=1; shift ;;
    --recreate-venv) recreate=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) fail "Unknown argument: $1" ;;
  esac
done
(( ! check_only || ! recreate )) || fail '--check and --recreate-venv cannot be combined'

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || fail 'Only native Linux x86_64 is supported'
for required in dirname realpath sha256sum cat; do
  command -v "$required" >/dev/null 2>&1 || fail "Required system tool is missing: $required"
done
[[ ! -L "${BASH_SOURCE[0]}" ]] || fail 'Run the original setup-dev-environment.sh file, not a symbolic link'
readonly project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
config_file=$(realpath -m -- "${config_argument:-$project_root/scripts/build-config.json}")
[[ -f "$config_file" ]] || fail "Configuration file does not exist: $config_file"

# Check each existing component, including the target, before creating directories.
assert_local_path() {
  local candidate=$1 relative component current=$project_root
  [[ "$candidate" == "$project_root/"* ]] || fail "Path escapes this project: $candidate"
  relative=${candidate#"$project_root/"}
  local -a components
  IFS=/ read -r -a components <<< "$relative"
  for component in "${components[@]}"; do
    [[ -n "$component" && "$component" != . && "$component" != .. ]] || fail "Invalid path: $candidate"
    current="$current/$component"
    [[ ! -L "$current" ]] || fail "Symbolic links are not allowed in managed paths: $current"
  done
}

readonly uv_directory="$project_root/.build-tools/uv/$BOOTSTRAP_UV_VERSION"
readonly uv_executable="$uv_directory/uv"
readonly jq_directory="$project_root/.build-tools/jq/$JQ_VERSION"
readonly jq_executable="$jq_directory/jq"
for managed in "$uv_executable" "$jq_executable" "$project_root/build/logs" "$project_root/build/cache/uv" "$project_root/build/cache/python"; do
  assert_local_path "$managed"
done

cleanup() {
  local status=$?
  trap - EXIT
  if [[ -n "$temporary" ]]; then
    if [[ "$temporary" == "$project_root/build/bootstrap-"* && ! -L "$temporary" && -d "$temporary" ]]; then
      rm -rf -- "$temporary" || status=1
    else
      log "Temporary cleanup refused an unexpected path: $temporary" >&2
      status=1
    fi
  fi
  if [[ -n "$log_file" ]]; then
    log "Environment setup exitCode=$status"
    log "Log: $log_file"
  fi
  exit "$status"
}

run_logged() {
  local display
  printf -v display '%q ' "$@"
  log "Command: $display"
  "$@" 2>&1 | tee -a "$log_file"
}

captured_output=''
capture_command() {
  local status=0
  if (( check_only )); then
    captured_output=$("$@") || status=$?
  else
    captured_output=$("$@" 2> "$temporary/capture.stderr") || status=$?
    if [[ -s "$temporary/capture.stderr" ]]; then
      cat -- "$temporary/capture.stderr" | tee -a "$log_file" >&2
    fi
  fi
  return "$status"
}

download() {
  local url=$1 destination=$2 expected=$3 actual
  if command -v curl >/dev/null 2>&1; then
    run_logged curl --proto '=https' --tlsv1.2 --fail --location --show-error --silent \
      --connect-timeout 30 --max-time 600 --retry 2 --output "$destination" "$url"
  else
    run_logged wget --https-only --timeout=60 --tries=3 --output-document="$destination" "$url"
  fi
  actual=$(sha256sum -- "$destination")
  [[ "${actual%% *}" == "$expected" ]] || fail "SHA256 mismatch for $url"
  log "Verified SHA256: $expected"
}

if (( ! check_only )); then
  for required in mkdir mktemp rm mv chmod date tee tar gzip; do
    command -v "$required" >/dev/null 2>&1 || fail "Required system tool is missing: $required"
  done
  command -v curl >/dev/null 2>&1 || command -v wget >/dev/null 2>&1 || fail 'curl or wget is required'
  log "Preparing project environment under: $project_root"
  log 'Writes: .build-tools, .venv, build/cache, build/logs. Temporary downloads are cleaned on exit.'
  mkdir -p -- "$project_root/build/logs"
  temporary=$(mktemp -d "$project_root/build/bootstrap-XXXXXXXX")
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  log_file=$(mktemp "$project_root/build/logs/build-config-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX.log")
  log "Configuration: $config_file"
fi

if [[ ! -f "$jq_executable" ]]; then
  (( ! check_only )) || fail "Environment is not prepared: missing $jq_executable. Run ./vastarmorai-dev.sh --Setup first."
  download "$JQ_URL" "$temporary/jq" "$JQ_SHA256"
  chmod 755 -- "$temporary/jq"
  mkdir -p -- "$jq_directory"
  mv -T -- "$temporary/jq" "$jq_executable"
fi
[[ -x "$jq_executable" ]] || fail "jq is not executable: $jq_executable"
[[ "$("$jq_executable" --version)" == "jq-$JQ_VERSION" ]] || fail 'Unexpected project jq version'

# fromjson parses the complete file after removing an optional UTF-8 BOM.
allow_legacy=false
if [[ "$config_file" != "$project_root/scripts/build-config.json" ]]; then allow_legacy=true; fi
readonly configuration_filter='
  sub("^\uFEFF"; "") | fromjson |
  if (
    type == "object" and
    ((keys - ["$schema", "configurationVersion", "python", "dependencyGroups"]) | length == 0) and
    ((has("$schema") | not) or .["$schema"] == "./build-config.schema.json" or
     ($allowLegacy and (.["$schema"] == "./buildConfig.schema.json" or .["$schema"] == "./buildconfig.schema.json"))) and
    .configurationVersion == 1 and
    (.python | type == "object") and
    (.python | keys == ["installDirectory", "version"]) and
    (.python.version | type == "string" and test("^3\\.14\\.(0|[1-9][0-9]*)\\z")) and
    (.python.installDirectory | type == "string" and (explode | all(. >= 32 and . != 127))) and
    (.dependencyGroups | type == "array" and length == (unique | length) and all(. == "dev" or . == "build"))
  ) then . else error("Invalid build configuration structure, Python version, or dependency groups") end
'
capture_command "$jq_executable" --argjson allowLegacy "$allow_legacy" --raw-input --slurp --compact-output --exit-status "$configuration_filter" "$config_file" \
  || fail 'Configuration validation failed'
configuration=$captured_output
python_version=$(printf '%s' "$configuration" | "$jq_executable" -r '.python.version')
install_relative=$(printf '%s' "$configuration" | "$jq_executable" -r '.python.installDirectory')
case "$install_relative" in
  *[[:cntrl:]]*|*\\*|*'<'*|*'>'*|*':'*|*'"'*|*'|'*|*'?'*|*'*'*)
    fail 'python.installDirectory contains unsupported characters' ;;
esac
install_relative=${install_relative#./}
[[ "$install_relative" == .build-tools/* && "$install_relative" != */ && "$install_relative" != *//* ]] \
  || fail 'python.installDirectory must be below .build-tools'
IFS=/ read -r -a install_components <<< "$install_relative"
# Separate superscript alternatives also match UTF-8 bytes in the C locale.
readonly device_pattern='^(CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(COM|LPT)([1-9]|¹|²|³)) *$'
for component in "${install_components[@]}"; do
  [[ "$component" != . && "$component" != .. && -n "$component" ]] || fail 'python.installDirectory contains an invalid path component'
  [[ "$component" != *. && "$component" != *' ' ]] || fail 'python.installDirectory components cannot end with a dot or space'
  device_name=${component%%.*}
  if [[ ${device_name^^} =~ $device_pattern ]]; then
    fail 'python.installDirectory contains a reserved device name'
  fi
done
case "${install_components[1],,}" in
  uv|jq|tmp|locks|ui|chat-ui|setup.lock) fail 'python.installDirectory overlaps reserved uv, jq, tmp, locks, ui, chat-ui or setup.lock storage' ;;
esac
readonly install_directory="$project_root/$install_relative"
assert_local_path "$install_directory"

if [[ ! -f "$uv_executable" ]]; then
  (( ! check_only )) || fail "Environment is not prepared: missing $uv_executable. Run ./vastarmorai-dev.sh --Setup first."
  download "$BOOTSTRAP_UV_URL" "$temporary/uv.tar.gz" "$BOOTSTRAP_UV_SHA256"
  run_logged tar -xzf "$temporary/uv.tar.gz" -C "$temporary" -- uv-x86_64-unknown-linux-gnu/uv
  chmod 755 -- "$temporary/uv-x86_64-unknown-linux-gnu/uv"
  mkdir -p -- "$uv_directory"
  mv -T -- "$temporary/uv-x86_64-unknown-linux-gnu/uv" "$uv_executable"
fi
[[ -x "$uv_executable" ]] || fail "uv is not executable: $uv_executable"
uv_identity=$("$uv_executable" --version)
[[ "$uv_identity" == "uv $BOOTSTRAP_UV_VERSION" || "$uv_identity" == "uv $BOOTSTRAP_UV_VERSION "* ]] || fail 'Unexpected project uv version'

# Ignore inherited uv configuration, including package and Python download overrides.
for variable in "${!UV_@}"; do unset "$variable"; done
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
export UV_PYTHON_INSTALL_DIR="$install_directory"
export UV_PYTHON_CACHE_DIR="$project_root/build/cache/python"
export UV_CACHE_DIR="$project_root/build/cache/uv"
export UV_PROJECT_ENVIRONMENT="$project_root/.venv"
export UV_PYTHON_INSTALL_BIN=0 UV_PYTHON_INSTALL_REGISTRY=0 UV_NO_CONFIG=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
if (( check_only )); then
  # Even an offline uv python find initializes its cache on a cold checkout.
  export UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never
  assert_local_path "$UV_PROJECT_ENVIRONMENT/bin"
  python_executable="$UV_PROJECT_ENVIRONMENT/bin/python"
  [[ -x "$python_executable" ]] || fail "Environment is not prepared: missing $python_executable. Run ./vastarmorai-dev.sh --Setup first."
else
  export UV_OFFLINE=0 UV_PYTHON_DOWNLOADS=automatic
  run_logged "$uv_executable" python install --no-config --no-bin --no-registry "$python_version"
  capture_command "$uv_executable" python find --no-config --managed-python --system --no-project --no-python-downloads "$python_version" \
    || fail "Managed Python $python_version is unavailable"
  python_executable=$captured_output
fi
[[ -f "$python_executable" && -x "$python_executable" ]] || fail "Managed Python executable is missing: $python_executable"
resolved_python=$(realpath -e -- "$python_executable")
[[ "$resolved_python" == "$install_directory/"* ]] || fail "Python was found outside the configured installation directory: $resolved_python"
helper_arguments=(-I -B -X utf8 "$project_root/scripts/build-config.py" --config "$config_file" --uv "$uv_executable")
if (( check_only )); then helper_arguments+=(--check); fi
if (( recreate )); then helper_arguments+=(--recreate-venv); fi
if (( check_only )); then
  "$python_executable" "${helper_arguments[@]}"
else
  log "Managed Python: $python_executable"
  run_logged "$python_executable" "${helper_arguments[@]}"
fi
