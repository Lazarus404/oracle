#!/usr/bin/env bash
# Builds jdll/oracle.jdll, the native library, for this machine.
#
# The Jello headers come from $JELLO_ROOT/include, else from beside the `jello` on PATH: the
# include/ of an installed Jello, or vm/src/include in a checkout of Jello's repository. CC
# chooses the C compiler (cc by default; llvm-mingw's clang on Windows), and CFLAGS adds flags.
#
# ONNX Runtime is found, in order, through pkg-config (libonnxruntime); under $ONNXRUNTIME_ROOT,
# a directory holding include/ and lib/ such as an unpacked release from
# https://github.com/microsoft/onnxruntime/releases; in third_party/onnxruntime beside this
# script; or in Homebrew's prefix on macOS (`brew install onnxruntime`). When it is in none of
# them, the release of ONNX Runtime $ORT_VERSION for this system and CC's architecture is
# downloaded with curl, checked against the SHA-256 pinned below, and unpacked into
# third_party/onnxruntime; the archive is kept in build/. The library is linked with its
# directory as a run path, so it need not be on the loader's search path when a program runs; on
# Windows, put onnxruntime.dll beside the program or on PATH.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
ORT_VERSION=1.20.1
ORT_RELEASES=https://github.com/microsoft/onnxruntime/releases/download
CC="${CC:-cc}"

die() {
  echo "build.sh: $*" >&2
  exit 1
}

include_dir() {
  local jello candidate
  if [[ -n "${JELLO_ROOT:-}" ]]; then
    echo "$JELLO_ROOT/include"
    return
  fi
  jello="$(command -v jello)" || die "jello is not on PATH; set JELLO_ROOT to Jello's root"
  for candidate in "$(dirname "$jello")/../include" "$(dirname "$jello")/../src/include"; do
    if [[ -f "$candidate/jello/jdll.h" ]]; then
      echo "$candidate"
      return
    fi
  done
  die "cannot find jello/jdll.h beside $jello; set JELLO_ROOT to Jello's root"
}

# Sets ORT_INCLUDE and ORT_LIB from a prefix holding ONNX Runtime; fails when it holds none.
ort_from_prefix() {
  local prefix="$1" candidate
  ORT_INCLUDE=""
  for candidate in "$prefix/include/onnxruntime" "$prefix/include"; do
    if [[ -f "$candidate/onnxruntime_c_api.h" ]]; then
      ORT_INCLUDE="$candidate"
      break
    fi
  done
  ORT_LIB="$prefix/lib"
  [[ -n "$ORT_INCLUDE" && -d "$ORT_LIB" ]]
}

# Prints the name of the release asset for this system and CC's architecture, or fails.
ort_asset() {
  local arch
  arch="$("$CC" -dumpmachine 2>/dev/null)" || arch="$(uname -m)"
  case "${arch%%-*}" in
    arm64 | aarch64) arch=arm64 ;;
    x86_64 | amd64) arch=x64 ;;
    *) return 1 ;;
  esac
  case "$(uname -s)-$arch" in
    Darwin-arm64) echo "onnxruntime-osx-arm64-$ORT_VERSION.tgz" ;;
    Darwin-x64) echo "onnxruntime-osx-x86_64-$ORT_VERSION.tgz" ;;
    Linux-arm64) echo "onnxruntime-linux-aarch64-$ORT_VERSION.tgz" ;;
    Linux-x64) echo "onnxruntime-linux-x64-$ORT_VERSION.tgz" ;;
    MINGW*-arm64 | MSYS*-arm64 | CYGWIN*-arm64) echo "onnxruntime-win-arm64-$ORT_VERSION.zip" ;;
    MINGW*-x64 | MSYS*-x64 | CYGWIN*-x64) echo "onnxruntime-win-x64-$ORT_VERSION.zip" ;;
    *) return 1 ;;
  esac
}

# The SHA-256 of each release asset, taken from the archives on the releases page.
ort_sha256() {
  case "$1" in
    onnxruntime-osx-arm64-1.20.1.tgz) echo b678fc3c2354c771fea4fba420edeccfba205140088334df801e7fc40e83a57a ;;
    onnxruntime-osx-x86_64-1.20.1.tgz) echo 0f73006813af2a1a5d1723ed7dfb694fc629d15037124081bb61b7bf7d99fc78 ;;
    onnxruntime-linux-aarch64-1.20.1.tgz) echo ae4fedbdc8c18d688c01306b4b50c63de3445cdf2dbd720e01a2fa3810b8106a ;;
    onnxruntime-linux-x64-1.20.1.tgz) echo 67db4dc1561f1e3fd42e619575c82c601ef89849afc7ea85a003abbac1a1a105 ;;
    onnxruntime-win-arm64-1.20.1.zip) echo 21ded41cf725dec14bf138f891438afd06f5363fe8b2477049e7262bd7238ce2 ;;
    onnxruntime-win-x64-1.20.1.zip) echo 78d447051e48bd2e1e778bba378bec4ece11191c9e538cf7b2c4a4565e8f5581 ;;
    *) return 1 ;;
  esac
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

# Downloads the release asset for this system into build/, checks its SHA-256, and unpacks it
# into the directory given.
download_ort() {
  local dest="$1" asset sha archive actual unpack
  asset="$(ort_asset)" ||
    die "no ONNX Runtime $ORT_VERSION release for $(uname -s) on $("$CC" -dumpmachine 2>/dev/null || uname -m); install ONNX Runtime and set ONNXRUNTIME_ROOT to it"
  sha="$(ort_sha256 "$asset")" || die "no SHA-256 pinned for $asset"
  command -v curl >/dev/null 2>&1 || die "curl is needed to download ONNX Runtime"
  mkdir -p "$ROOT/build" "$(dirname "$dest")"
  archive="$ROOT/build/$asset"
  if [[ ! -f "$archive" || "$(sha256_of "$archive")" != "$sha" ]]; then
    echo "build.sh: downloading $asset"
    curl -fsSL --retry 3 -o "$archive.part" "$ORT_RELEASES/v$ORT_VERSION/$asset" ||
      die "cannot download $ORT_RELEASES/v$ORT_VERSION/$asset"
    actual="$(sha256_of "$archive.part")" || die "cannot compute the SHA-256 of $archive.part"
    [[ "$actual" == "$sha" ]] ||
      die "$asset has SHA-256 $actual, not the pinned $sha; it is left in $archive.part"
    mv "$archive.part" "$archive"
  fi
  echo "build.sh: $asset matches its pinned SHA-256; unpacking it into $dest"
  unpack="$(mktemp -d "$ROOT/build/unpack.XXXXXX")" || die "cannot make a directory in build/"
  case "$asset" in
    *.zip)
      command -v unzip >/dev/null 2>&1 || die "unzip is needed to unpack $asset"
      unzip -q "$archive" -d "$unpack" || die "cannot unpack $archive"
      ;;
    *) tar -xzf "$archive" -C "$unpack" || die "cannot unpack $archive" ;;
  esac
  mv "$unpack/${asset%.*}" "$dest" || die "cannot move the unpacked release to $dest"
  rmdir "$unpack"
}

# Sets ORT_INCLUDE and ORT_LIB, downloading ONNX Runtime when it is nowhere to be found.
find_ort() {
  local dir prefix bundled="$ROOT/third_party/onnxruntime"
  if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists libonnxruntime; then
    dir="$(pkg-config --variable=includedir libonnxruntime)"
    ORT_LIB="$(pkg-config --variable=libdir libonnxruntime)"
    for ORT_INCLUDE in "$dir/onnxruntime" "$dir"; do
      if [[ -f "$ORT_INCLUDE/onnxruntime_c_api.h" ]]; then
        echo "build.sh: ONNX Runtime from pkg-config, in $ORT_LIB"
        return
      fi
    done
  fi
  if [[ -n "${ONNXRUNTIME_ROOT:-}" ]]; then
    ort_from_prefix "$ONNXRUNTIME_ROOT" ||
      die "ONNXRUNTIME_ROOT=$ONNXRUNTIME_ROOT holds no include/onnxruntime_c_api.h and lib/"
    echo "build.sh: ONNX Runtime from ONNXRUNTIME_ROOT, $ONNXRUNTIME_ROOT"
    return
  fi
  if ort_from_prefix "$bundled"; then
    echo "build.sh: ONNX Runtime from $bundled"
    return
  fi
  if command -v brew >/dev/null 2>&1 && prefix="$(brew --prefix onnxruntime 2>/dev/null)" &&
    ort_from_prefix "$prefix"; then
    echo "build.sh: ONNX Runtime from Homebrew, $prefix"
    return
  fi
  [[ ! -e "$bundled" ]] ||
    die "$bundled holds no include/onnxruntime_c_api.h and lib/; move it aside to download ONNX Runtime again"
  download_ort "$bundled"
  ort_from_prefix "$bundled" || die "the release unpacked into $bundled holds no ONNX Runtime"
}

INCLUDE="$(include_dir)"
find_ort
case "$(uname -s)" in
  Darwin) SHARED=(-bundle "-Wl,-rpath,$ORT_LIB") ;;
  MINGW* | MSYS* | CYGWIN*) SHARED=(-shared) ;;
  *) SHARED=(-fPIC -shared "-Wl,-rpath,$ORT_LIB") ;;
esac

# ONNX Runtime's headers are its own, so they are included as system headers: their warnings
# are not ours to fix.
# shellcheck disable=SC2086
"$CC" -std=c11 -O2 -Wall -Wextra ${CFLAGS:-} "${SHARED[@]}" -I"$INCLUDE" -isystem "$ORT_INCLUDE" \
  "$ROOT/jdll/oracle.c" -L"$ORT_LIB" -lonnxruntime -o "$ROOT/jdll/oracle.jdll"
echo "built jdll/oracle.jdll"
