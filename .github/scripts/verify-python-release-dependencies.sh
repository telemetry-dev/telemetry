#!/usr/bin/env bash
set -euo pipefail

artifact=${1:?wheel path is required}
attempts=${RELEASE_DEPENDENCY_ATTEMPTS-12}
dependency_error=

venv=$(mktemp -d)
trap 'rm -rf "$venv"' EXIT
uv venv --quiet "$venv"

for ((attempt = 1; attempt <= attempts; attempt += 1)); do
  if dependency_error=$(uv pip install --dry-run --no-cache --python "$venv" --no-sources --no-build "$artifact" 2>&1); then
    exit 0
  fi
  if [[ "$dependency_error" != *"was not found in the package registry"* &&
    "$dependency_error" != *"there is no version of "* &&
    ! "$dependency_error" =~ Because\ only\ [^[:space:]]+\ is\ available ]]; then
    printf '%s\n' "$dependency_error" >&2
    exit 1
  fi
  [[ "$attempt" == "$attempts" ]] || sleep 10
done

echo "Cannot release $artifact: published dependencies did not become available" >&2
printf '%s\n' "$dependency_error" >&2
exit 1
