#!/usr/bin/env bash
# Clone upstream Niko1221/Strata at the tested base commit, apply patches/haru-strata.patch,
# and build `strata-haru` (CLI + built-in WebUI) and `libstrata_haru_standalone.so` (zero-PyTorch C ABI).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

UPSTREAM_URL="${STRATA_UPSTREAM_URL:-https://github.com/Niko1221/Strata.git}"
BASE_COMMIT="c6f6427d9de9016fd92d13e29740f65625261df7"
STRATA_DIR="${1:-${REPO_ROOT}/Strata}"
PATCH_FILE="${REPO_ROOT}/patches/haru-strata.patch"

if [[ ! -f "${PATCH_FILE}" ]]; then
    echo "ERROR: patch file not found: ${PATCH_FILE}" >&2
    exit 1
fi

if [[ ! -d "${STRATA_DIR}/.git" ]]; then
    echo "[1/4] Cloning upstream Strata into ${STRATA_DIR} ..."
    git clone --no-checkout "${UPSTREAM_URL}" "${STRATA_DIR}"
    git -C "${STRATA_DIR}" checkout "${BASE_COMMIT}"
else
    echo "[1/4] Using existing Strata repo at ${STRATA_DIR}"
    CUR_HEAD="$(git -C "${STRATA_DIR}" rev-parse HEAD 2>/dev/null || true)"
    if [[ "${CUR_HEAD}" != "${BASE_COMMIT}" ]]; then
        echo "      Checking out expected base commit ${BASE_COMMIT} (was ${CUR_HEAD:-unknown}) ..."
        git -C "${STRATA_DIR}" fetch --tags origin 2>/dev/null || true
        git -C "${STRATA_DIR}" checkout "${BASE_COMMIT}"
    fi
fi

echo "[2/4] Applying patches/haru-strata.patch ..."
if git -C "${STRATA_DIR}" apply --reverse --check "${PATCH_FILE}" 2>/dev/null; then
    echo "      Patch already applied; skipping."
else
    git -C "${STRATA_DIR}" apply --check "${PATCH_FILE}"
    git -C "${STRATA_DIR}" apply --whitespace=nowarn "${PATCH_FILE}"
fi

nvcc_release() {
    "$1" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' || true
}

# Resolve nvcc respecting CUDACXX -> CUDA_HOME/CUDA_PATH -> PATH -> /usr/local/cuda/bin/nvcc
if [[ -z "${CUDACXX:-}" ]]; then
    if [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
        export CUDACXX="${CUDA_HOME}/bin/nvcc"
    elif [[ -n "${CUDA_PATH:-}" && -x "${CUDA_PATH}/bin/nvcc" ]]; then
        export CUDACXX="${CUDA_PATH}/bin/nvcc"
    elif command -v nvcc >/dev/null 2>&1; then
        CUDACXX="$(command -v nvcc)"
        # A distro nvcc on PATH (e.g. Ubuntu's /usr/bin/nvcc 12.0) can shadow a newer /usr/local/cuda toolkit, and
        # CUDA 12.0 fails on upstream Strata's iq_kernels.cu ("incomplete type is not allowed"): take the newer one.
        if [[ -x /usr/local/cuda/bin/nvcc && "$(readlink -f "${CUDACXX}")" != "$(readlink -f /usr/local/cuda/bin/nvcc)" ]]; then
            V_PATH="$(nvcc_release "${CUDACXX}")"
            V_LOCAL="$(nvcc_release /usr/local/cuda/bin/nvcc)"
            if [[ -n "${V_LOCAL}" && "${V_PATH}" != "${V_LOCAL}" &&
                  "$(printf '%s\n%s\n' "${V_PATH:-0}" "${V_LOCAL}" | sort -V | tail -n1)" == "${V_LOCAL}" ]]; then
                echo "NOTE: ${CUDACXX} (CUDA ${V_PATH:-unknown}) is older than /usr/local/cuda (CUDA ${V_LOCAL});" \
                     "using /usr/local/cuda/bin/nvcc. Set CUDACXX to override." >&2
                CUDACXX=/usr/local/cuda/bin/nvcc
            fi
        fi
        export CUDACXX
    elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
        export CUDACXX=/usr/local/cuda/bin/nvcc
    fi
fi
if [[ -n "${CUDACXX:-}" ]]; then
    NVCC_DIR="$(dirname "${CUDACXX}")"
    export PATH="${NVCC_DIR}:${PATH}"
fi

# Detect CUDA version for safe fallback architecture list
CUDA_MAJOR=12
CUDA_MINOR=0
if [[ -n "${CUDACXX:-}" && -x "${CUDACXX}" ]]; then
    NVCC_VER="$("${CUDACXX}" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' || true)"
    if [[ -n "${NVCC_VER}" ]]; then
        CUDA_MAJOR="${NVCC_VER%%.*}"
        CUDA_MINOR="${NVCC_VER#*.}"
    fi
fi

# Auto-detect all unique installed GPU SM architectures unless CUDA_ARCHS is explicitly set
if [[ -z "${CUDA_ARCHS:-}" ]]; then
    DETECTED=""
    if command -v nvidia-smi >/dev/null 2>&1; then
        DETECTED="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d '. ' | sort -u | paste -sd ';' - || true)"
    fi
    if [[ -n "${DETECTED}" ]]; then
        CUDA_ARCHS="${DETECTED}"
    elif (( CUDA_MAJOR >= 13 )); then
        CUDA_ARCHS="80;86;89;90;120"
    elif (( CUDA_MAJOR == 12 && CUDA_MINOR >= 9 )); then
        CUDA_ARCHS="70;80;86;89;90;120"
    else
        CUDA_ARCHS="70;80;86;89;90"
    fi
fi

echo "[3/4] Configuring CMake (CUDA_ARCHS=${CUDA_ARCHS}, CUDACXX=${CUDACXX:-auto}) ..."
cmake -S "${STRATA_DIR}/engine" -B "${STRATA_DIR}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}"

JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
echo "[4/4] Building strata-haru and strata_haru_standalone (-j${JOBS}) ..."
cmake --build "${STRATA_DIR}/build" \
    --target strata-haru strata_haru_standalone \
    -j"${JOBS}"

echo ""
echo "Build complete:"
echo "  CLI + Built-in WebUI : ${STRATA_DIR}/build/strata-haru"
echo "  Zero-PyTorch C ABI   : ${STRATA_DIR}/build/libstrata_haru_standalone.so"
