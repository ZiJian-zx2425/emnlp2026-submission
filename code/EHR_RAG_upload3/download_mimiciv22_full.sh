#!/usr/bin/env bash
set -euo pipefail

DEST="${DEST:-/path/to/workspace/mimicIV/mimiciv/2.2}"
BASE_URL="${BASE_URL:-https://physionet.org/files/mimiciv/2.2}"
NETRC="${NETRC:-${HOME}/.netrc}"
MANIFEST="${DEST}/SHA256SUMS.txt"

if [[ ! -f "${NETRC}" ]]; then
  echo "Missing ${NETRC}. Create a PhysioNet .netrc first." >&2
  exit 2
fi
if [[ "$(stat -c '%a' "${NETRC}")" != "600" ]]; then
  echo "Refusing to use ${NETRC}: permissions must be 600." >&2
  exit 2
fi

mkdir -p "${DEST}"

download_one() {
  local rel="$1"
  local out="${DEST}/${rel}"
  local tmp="${out}.tmp"
  mkdir -p "$(dirname "${out}")"
  if [[ -s "${out}" ]]; then
    echo "[skip] ${out}"
    return
  fi
  echo "[download] ${BASE_URL}/${rel} -> ${out}"
  HOME="$(dirname "${NETRC}")" wget --auth-no-challenge --netrc --continue \
    --output-document="${tmp}" "${BASE_URL}/${rel}"
  mv "${tmp}" "${out}"
}

if [[ ! -s "${MANIFEST}" ]]; then
  download_one "SHA256SUMS.txt"
fi

while read -r _hash rel; do
  [[ -z "${rel:-}" ]] && continue
  download_one "${rel}"
done < "${MANIFEST}"

echo "[done] ${DEST}"
