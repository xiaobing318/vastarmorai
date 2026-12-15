#!/usr/bin/env bash
# The option table also works before Python has been installed.
set -efuo pipefail
fail() { printf '%s\n' "$1" >&2; exit 1; }
usage_error() { printf '%s\n' 'Invalid arguments. Run ./vastarmorai-dev.sh --Help.' >&2; exit 2; }
[[ ! -L ${BASH_SOURCE[0]} ]] || fail 'Use the original checkout entry point.'
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
scripts=$root/scripts
options=$scripts/dev-options.txt
if (( $# == 0 )) || [[ $# == 1 && $1 == --Help ]]; then
  printf '%s\n' 'Usage: ./vastarmorai-dev.sh <one operation> [options]'
  cat "$options"
  printf '%s\n' 'Choose either --BuildConfig or --SkipSync, and either --RuntimeConfig or --InstallDir.'
  exit 0
fi

# Each line starts with the operation. A bracketed modifier is optional.
declare -A syntax=() takes_value=() supplied=()
while read -r op fields; do
  syntax[$op]=" $fields "
  preceding=''
  for word in ${fields//[\[\]]/}; do
    if [[ $word == --* ]]; then preceding=$word; else takes_value[$preceding]=1; fi
  done
done < "$options"
operation=''
forward=()
while (( $# )); do
  key=$1
  shift
  [[ $key =~ ^--[A-Z][a-zA-Z0-9]*$ ]] || usage_error
  [[ ! -v supplied[$key] ]] || usage_error
  supplied[$key]=1
  if [[ -v syntax[$key] ]]; then
    [[ -z $operation ]] || usage_error
    operation=$key
  else
    if [[ $key != --InstallDir ]]; then forward+=("$key"); fi
    if [[ -v takes_value[$key] ]]; then
      (( $# )) && [[ $1 != -* && $1 =~ [^[:space:]] ]] || usage_error
      supplied[$key]=$1
      if [[ $key != --InstallDir ]]; then forward+=("$1"); fi
      shift
    fi
  fi
done
[[ -n $operation && $operation != --Help ]] || usage_error
allowed=${syntax[$operation]//[\[\]]/}
for key in "${!supplied[@]}"; do
  [[ $key == "$operation" || $allowed == *" $key "* ]] || usage_error
done
for word in ${syntax[$operation]}; do
  if [[ $word == --* && ! -v supplied[$word] ]]; then usage_error; fi
done
[[ ! -v supplied[--SkipSync] || ! -v supplied[--BuildConfig] ]] || usage_error
[[ ! -v supplied[--InstallDir] || ! -v supplied[--RuntimeConfig] ]] || usage_error
if [[ -v supplied[--SkipBrowser] && ( ${GITHUB_ACTIONS:-} == true || ${CI:-} =~ ^(1|[Tt][Rr][Uu][Ee])$ ) ]]; then
  usage_error
fi
if [[ -v supplied[--InstallDir] ]]; then
  directory=${supplied[--InstallDir]}
  [[ -d $directory && $(realpath -sm -- "$directory") == "$(realpath -e -- "$directory")" ]] ||
    fail 'Select a real installation directory.'
  for file in "$directory"/{vastarmorai-cli,vastarmorai.json}; do
    [[ ! -L $file && ( ! -e $file || -f $file ) ]] || fail "Unexpected installation file: $file"
  done
  executable=${supplied[--InstallDir]}/vastarmorai-cli
  [[ -f $executable && -x $executable ]] || fail "Missing executable: $executable"
  exec "$executable" "$operation" "${forward[@]}"
fi

python=$root/.venv/bin/python
if [[ $operation != --Setup && $operation != --Check ]]; then
  [[ -x $python ]] || fail 'Run ./vastarmorai-dev.sh --Setup first.'
fi
bootstrap=()
if [[ -v supplied[--BuildConfig] ]]; then bootstrap+=(--config "${supplied[--BuildConfig]}"); fi
if [[ -v supplied[--RecreateVenv] ]]; then bootstrap+=(--recreate-venv); fi
if [[ $operation == --Check || $operation == --Dev ]]; then
  bash "$scripts/setup-dev-environment.sh" --check "${bootstrap[@]}"
  if [[ $operation == --Check ]]; then exit 0; fi
fi
case "$operation" in
  --Setup|--Dev|--BuildUi|--Build)
    command -v flock >/dev/null || fail 'The flock utility is required.'
    locks=$root/.build-tools/locks
    for path in "$root/.build-tools" "$locks" "$locks/build.lock" "$locks/ui.lock"; do
      [[ ! -L $path ]] || fail "Refusing a linked lock path: $path"
    done
    mkdir -p -- "$locks"
    exec 9>>"$locks/build.lock"
    flock -n 9 || fail 'Another build or setup is active.'
    ;;
esac
if [[ $operation == --Setup ]]; then
  # Exclude newly starting services and tests throughout dependency synchronization.
  exec 8>>"$locks/ui.lock"
  flock -n 8 || fail 'Stop source instances and wait for tests before changing dependencies.'
  exec bash "$scripts/setup-dev-environment.sh" "${bootstrap[@]}"
fi
exec "$python" -I -B -X utf8 "$scripts/dev-commands.py" "$operation" "${forward[@]}"
