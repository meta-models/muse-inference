#!/usr/bin/env bash
# Build the static libzip the ROCm worker links, from its checksum-pinned release,
# with the codecs and crypto backends off. Usage: build-libzip.sh <install prefix>
set -euo pipefail
version=1.11.4
sha256=8a247f57d1e3e6f6d11413b12a6f28a9d388de110adc0ec608d893180ed7097b
prefix=${1:?usage: build-libzip.sh <install prefix>}
work=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/libzip.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
curl -fsSL --retry 3 -o "$work/libzip.tar.xz" "https://libzip.org/download/libzip-$version.tar.xz"
echo "$sha256  $work/libzip.tar.xz" | sha256sum -c -
tar -xJf "$work/libzip.tar.xz" -C "$work"
cmake -S "$work/libzip-$version" -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib64 \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=OFF \
  -DBUILD_TOOLS=OFF -DBUILD_REGRESS=OFF -DBUILD_OSSFUZZ=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOC=OFF \
  -DENABLE_BZIP2=OFF -DENABLE_LZMA=OFF -DENABLE_ZSTD=OFF \
  -DENABLE_OPENSSL=OFF -DENABLE_GNUTLS=OFF -DENABLE_MBEDTLS=OFF -DENABLE_COMMONCRYPTO=OFF -DENABLE_WINDOWS_CRYPTO=OFF
cmake --build "$work/build" --target install --parallel
install -D -m 0644 "$work/libzip-$version/LICENSE" "$prefix/share/licenses/libzip/LICENSE"
