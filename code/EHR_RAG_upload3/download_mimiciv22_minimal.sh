#!/usr/bin/env bash
set -euo pipefail

DEST="${DEST:-/path/to/workspace/mimicIV/mimiciv/2.2}"
BASE_URL="${BASE_URL:-https://physionet.org/files/mimiciv/2.2}"
NETRC="${NETRC:-${HOME}/.netrc}"

if [[ ! -f "${NETRC}" ]]; then
  echo "Missing ${NETRC}. Create a PhysioNet .netrc first." >&2
  exit 2
fi
if [[ "$(stat -c '%a' "${NETRC}")" != "600" ]]; then
  echo "Refusing to use ${NETRC}: permissions must be 600." >&2
  exit 2
fi

mkdir -p "${DEST}/hosp" "${DEST}/icu"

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

download_one "hosp/patients.csv.gz"
download_one "hosp/admissions.csv.gz"
download_one "icu/icustays.csv.gz"
download_one "SHA256SUMS.txt"
download_one "LICENSE.txt"

echo "[done] ${DEST}"
