#!/usr/bin/env bash
set -euo pipefail

# Build Debian packages for SubRoomDSP:
#   - sub-roomdsp_<ver>-1_<arch>.deb
#   - libsubroomdsp0_<ver>-1_<arch>.deb
#   - libsubroomdsp-dev_<ver>-1_<arch>.deb
#   - SHA256SUMS

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUT_DIR=""
VERSION=""
ARCH=""
MULTIARCH=""
BIN_DIR=""
MAINTAINER="Sub-Net e.U. <info@sub-net.at>"
HOMEPAGE="https://git.exil.es/algo/SubRoomDSP"

usage() {
    cat <<'EOF'
Usage: packaging/build-debs.sh --out-dir <DIR> [options]

Options:
  --out-dir <DIR>       Output directory for .deb packages and SHA256SUMS (required)
  --bin-dir <DIR>       Directory with sub-roomdsp, libsub_roomdsp.so, libsub_roomdsp.a
  --version <VER>       Package upstream version (defaults to Cargo.toml workspace version)
  --arch <ARCH>         Debian architecture
  --multiarch <TUPLE>   Debian multiarch tuple
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --bin-dir) BIN_DIR="$2"; shift 2 ;;
        --version) VERSION="$2"; shift 2 ;;
        --arch) ARCH="$2"; shift 2 ;;
        --multiarch) MULTIARCH="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -n "${OUT_DIR}" ]] || { echo "error: --out-dir is required" >&2; exit 2; }

CARGO_VERSION="$(awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' "${REPO_ROOT}/Cargo.toml")"
HEADER_SRC="${REPO_ROOT}/crates/sub-roomdsp-ffi/include/sub_roomdsp.h"
HEADER_VERSION="$(awk -F'"' '/^#define SUB_ROOMDSP_VERSION_STRING[[:space:]]+"/ { print $2; exit }' "${HEADER_SRC}")"

VERSION="${VERSION:-${CARGO_VERSION}}"
VERSION="${VERSION#v}"
[[ "${VERSION}" == "${CARGO_VERSION}" ]] || { echo "error: version mismatch with Cargo.toml" >&2; exit 1; }
[[ "${VERSION}" == "${HEADER_VERSION}" ]] || { echo "error: version mismatch with sub_roomdsp.h" >&2; exit 1; }

SOVERSION="${VERSION%%.*}"
DEB_VERSION="${VERSION}-1"
ARCH="${ARCH:-$(dpkg-architecture -qDEB_HOST_ARCH 2>/dev/null || dpkg --print-architecture)}"
MULTIARCH="${MULTIARCH:-$(dpkg-architecture -qDEB_HOST_MULTIARCH)}"
BIN_DIR="${BIN_DIR:-${CARGO_TARGET_DIR:-${REPO_ROOT}/target}/release}"

CLI_BIN="${BIN_DIR}/sub-roomdsp"
SO_BIN="${BIN_DIR}/libsub_roomdsp.so"
A_BIN="${BIN_DIR}/libsub_roomdsp.a"
PC_TEMPLATE="${REPO_ROOT}/crates/sub-roomdsp-ffi/sub-roomdsp.pc.in"
LICENSE_SRC="${REPO_ROOT}/LICENSE"
README_SRC="${REPO_ROOT}/README.md"

for req in "${CLI_BIN}" "${SO_BIN}" "${A_BIN}" "${HEADER_SRC}" "${PC_TEMPLATE}" "${LICENSE_SRC}" "${README_SRC}"; do
    [[ -f "${req}" ]] || { echo "error: missing ${req}" >&2; exit 1; }
done

EXPECTED_SONAME="libsub_roomdsp.so.${SOVERSION}"
ACTUAL_SONAME="$(readelf -d "${SO_BIN}" | awk '/\(SONAME\)/ && !s { gsub(/^\[|\]$/, "", $NF); s = $NF } END { print s }')"
[[ "${ACTUAL_SONAME}" == "${EXPECTED_SONAME}" ]] || {
    echo "error: SONAME mismatch: got '${ACTUAL_SONAME}', expected '${EXPECTED_SONAME}'" >&2
    exit 1
}

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "${STAGE}"' EXIT

write_copyright() {
    local dst="$1"
    {
        cat <<'EOF'
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: SubRoomDSP
Upstream-Contact: Sub-Net e.U. <info@sub-net.at>
Source: https://git.exil.es/algo/SubRoomDSP

Files: *
Copyright: 2026 Sub-Net e.U. and SubRoomDSP contributors
License: MITNC-1.1
EOF
        awk '{ if ($0 == "") print " ."; else print " " $0 }' "${LICENSE_SRC}"
    } > "${dst}"
    chmod 0644 "${dst}"
}

compute_shlib_depends() {
    local elf_path="$1"
    local fallback="libc6 (>= 2.34), libgcc-s1"
    if ! command -v dpkg-shlibdeps >/dev/null 2>&1; then
        printf '%s' "${fallback}"
        return 0
    fi
    local work="${STAGE}/shlibdeps"
    mkdir -p "${work}/debian"
    cat > "${work}/debian/control" <<EOF
Source: sub-roomdsp
Maintainer: ${MAINTAINER}

Package: sub-roomdsp
Architecture: ${ARCH}
EOF
    local out
    if out="$(cd "${work}" && dpkg-shlibdeps -O "${elf_path}" 2>/dev/null)"; then
        local deps
        deps="$(printf '%s\n' "${out}" | awk -F'^shlibs:Depends=' 'NF == 2 && !d { d = $2 } END { print d }')"
        if [[ -n "${deps}" ]]; then
            printf '%s' "${deps}"
            return 0
        fi
    fi
    printf '%s' "${fallback}"
}

installed_size_kb() {
    du -sk --apparent-size --exclude=DEBIAN "$1" | awk '{ print $1 }'
}

# 1. sub-roomdsp (CLI)
CLI_ROOT="${STAGE}/sub-roomdsp"
install -d -m 0755 "${CLI_ROOT}/DEBIAN" "${CLI_ROOT}/usr/bin" "${CLI_ROOT}/usr/share/doc/sub-roomdsp"
install -m 0755 "${CLI_BIN}" "${CLI_ROOT}/usr/bin/sub-roomdsp"
write_copyright "${CLI_ROOT}/usr/share/doc/sub-roomdsp/copyright"
install -m 0644 "${README_SRC}" "${CLI_ROOT}/usr/share/doc/sub-roomdsp/README.md"
CLI_DEPENDS="$(compute_shlib_depends "${CLI_ROOT}/usr/bin/sub-roomdsp")"
cat > "${CLI_ROOT}/DEBIAN/control" <<EOF
Package: sub-roomdsp
Version: ${DEB_VERSION}
Architecture: ${ARCH}
Maintainer: ${MAINTAINER}
Installed-Size: $(installed_size_kb "${CLI_ROOT}")
Section: sound
Priority: optional
Homepage: ${HOMEPAGE}
Depends: ${CLI_DEPENDS}
Description: Zero-allocation GFDN reverberator and HOA1-HOA3 spatial audio CLI
 SubRoomDSP provides coupled N-group Feedback Delay Networks, Scattering Delay
 Networks, directional early reflections, HOA1-HOA3 rotation, Masked-MagLS/iMagLS
 binaural rendering, and SRD1 preset verification and analysis.
EOF
CLI_DEB="${OUT_DIR}/sub-roomdsp_${DEB_VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group --build "${CLI_ROOT}" "${CLI_DEB}" >/dev/null

# 2. libsubroomdsp0 (shared library)
LIB_PKG="libsubroomdsp${SOVERSION}"
LIB_ROOT="${STAGE}/${LIB_PKG}"
install -d -m 0755 "${LIB_ROOT}/DEBIAN" "${LIB_ROOT}/usr/lib/${MULTIARCH}" "${LIB_ROOT}/usr/share/doc/${LIB_PKG}"
install -m 0644 "${SO_BIN}" "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_roomdsp.so.${VERSION}"
ln -s "libsub_roomdsp.so.${VERSION}" "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_roomdsp.so.${SOVERSION}"
write_copyright "${LIB_ROOT}/usr/share/doc/${LIB_PKG}/copyright"
printf 'activate-noawait ldconfig\n' > "${LIB_ROOT}/DEBIAN/triggers"
printf 'libsub_roomdsp %s %s (>= %s)\n' "${SOVERSION}" "${LIB_PKG}" "${VERSION}" > "${LIB_ROOT}/DEBIAN/shlibs"
chmod 0644 "${LIB_ROOT}/DEBIAN/triggers" "${LIB_ROOT}/DEBIAN/shlibs"
LIB_DEPENDS="$(compute_shlib_depends "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_roomdsp.so.${VERSION}")"
cat > "${LIB_ROOT}/DEBIAN/control" <<EOF
Package: ${LIB_PKG}
Version: ${DEB_VERSION}
Architecture: ${ARCH}
Multi-Arch: same
Maintainer: ${MAINTAINER}
Installed-Size: $(installed_size_kb "${LIB_ROOT}")
Section: libs
Priority: optional
Homepage: ${HOMEPAGE}
Depends: ${LIB_DEPENDS}
Description: SubRoomDSP C99 spatial audio runtime library
 Zero-allocation coupled GFDN reverberator and HOA1-HOA3 decoder shared library.
EOF
LIB_DEB="${OUT_DIR}/${LIB_PKG}_${DEB_VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group --build "${LIB_ROOT}" "${LIB_DEB}" >/dev/null

# 3. libsubroomdsp-dev
DEV_ROOT="${STAGE}/libsubroomdsp-dev"
install -d -m 0755 "${DEV_ROOT}/DEBIAN" "${DEV_ROOT}/usr/include" "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig" "${DEV_ROOT}/usr/share/doc/libsubroomdsp-dev"
install -m 0644 "${HEADER_SRC}" "${DEV_ROOT}/usr/include/sub_roomdsp.h"
ln -s "libsub_roomdsp.so.${SOVERSION}" "${DEV_ROOT}/usr/lib/${MULTIARCH}/libsub_roomdsp.so"
install -m 0644 "${A_BIN}" "${DEV_ROOT}/usr/lib/${MULTIARCH}/libsub_roomdsp.a"
sed -e "s|@PREFIX@|/usr|g" -e "s|@LIBDIR@|\${exec_prefix}/lib/${MULTIARCH}|g" -e "s|@INCLUDEDIR@|\${prefix}/include|g" -e "s|@VERSION@|${VERSION}|g" "${PC_TEMPLATE}" > "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig/sub-roomdsp.pc"
chmod 0644 "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig/sub-roomdsp.pc"
write_copyright "${DEV_ROOT}/usr/share/doc/libsubroomdsp-dev/copyright"
cat > "${DEV_ROOT}/DEBIAN/control" <<EOF
Package: libsubroomdsp-dev
Version: ${DEB_VERSION}
Architecture: ${ARCH}
Multi-Arch: same
Maintainer: ${MAINTAINER}
Installed-Size: $(installed_size_kb "${DEV_ROOT}")
Section: libdevel
Priority: optional
Homepage: ${HOMEPAGE}
Depends: ${LIB_PKG} (= ${DEB_VERSION})
Description: SubRoomDSP C99 development files
 Header (sub_roomdsp.h), static library, symlink, and pkg-config metadata.
EOF
DEV_DEB="${OUT_DIR}/libsubroomdsp-dev_${DEB_VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group --build "${DEV_ROOT}" "${DEV_DEB}" >/dev/null

(cd "${OUT_DIR}" && sha256sum "$(basename "${CLI_DEB}")" "$(basename "${LIB_DEB}")" "$(basename "${DEV_DEB}")" > SHA256SUMS)
ls -lh "${CLI_DEB}" "${LIB_DEB}" "${DEV_DEB}" "${OUT_DIR}/SHA256SUMS"
