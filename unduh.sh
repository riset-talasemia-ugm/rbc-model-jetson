#!/bin/bash
# Unduh bobot dari GitHub Release ke bobot/ dan cek SHA256SUMS. Berkas yang sudah ada dan cocok dilewati.
set -e
cd "$(dirname "$0")"
URL="https://github.com/riset-talasemia-ugm/rbc-model-jetson/releases/download/v0.1.0-8dc0123"
mkdir -p bobot
while read -r sum nama; do
    nama=${nama%$'\r'}  # SHA256SUMS bisa ber-CRLF bila di-clone di Windows
    if [ -f "bobot/$nama" ] && echo "$sum  bobot/$nama" | sha256sum -c --quiet 2>/dev/null; then
        echo "ada: $nama"; continue
    fi
    echo "unduh: $nama"
    curl -fL --retry 3 -o "bobot/$nama" "$URL/$nama"
done < SHA256SUMS
(cd bobot && tr -d '\r' < ../SHA256SUMS | sha256sum -c)
