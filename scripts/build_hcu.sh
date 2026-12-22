#!/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause


### PyTorch HCU/DTK 编译流程
### 说明：
### 1. 运行本脚本前须安装 DTK，默认路径为 /opt/dtk。
### 2. 默认使用脚本所在仓库的当前 checkout；代码仓库地址和分支仅在需要自行拉取时配置。
### 3. 本脚本依赖编译镜像自带 GCC 工具链，无需额外激活。
### 4. 默认通过 git submodule 拉取三方库；--third-party-archive 使用 ZIP 包。
### 5. MAGMA 默认启用；如需跳过 MAGMA（USE_MAGMA=0），请追加参数 --no-magma。
### 6. manylinux 出包请在编译完成后单独执行 scripts/build_hcu_manylinux.sh。

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

### 使用方式
### 默认编译（启用 MAGMA）：
###   RESOURCE_SERVER_URL="资源服务器地址" bash scripts/build_hcu.sh
### 关闭 MAGMA（跳过下载，USE_MAGMA=0）：
###   RESOURCE_SERVER_URL="资源服务器地址" bash scripts/build_hcu.sh --no-magma
### 使用 CI 三方包：
###   RESOURCE_SERVER_URL="资源服务器地址" bash scripts/build_hcu.sh --third-party-archive

MAGMA_ENABLED=1
THIRD_PARTY_ARCHIVE_ENABLED=0
for arg in "$@"; do
    case "$arg" in
        --no-magma)
            MAGMA_ENABLED=0
            ;;
        --third-party-archive)
            THIRD_PARTY_ARCHIVE_ENABLED=1
            ;;
        *)
            echo "ERROR: unknown argument: $arg" >&2
            exit 1
            ;;
    esac
done

### 从代码仓库拉取 PyTorch 代码分支（按需配置）
export PYTORCH_REPO_URL="${PYTORCH_REPO_URL:-}"
export PYTORCH_BRANCH="${PYTORCH_BRANCH:-}"
export PYTORCH_ROOT="${PYTORCH_ROOT:-${REPO_ROOT}}"

### 设置已安装 DTK 路径和 MAGMA 下载地址
export DTK_ROOT="${DTK_ROOT:-/opt/dtk}"
export RESOURCE_SERVER_URL="${RESOURCE_SERVER_URL:-}"
export MAGMA_URL="${MAGMA_URL:-}"
export MAGMA_SHA256="${MAGMA_SHA256:-}"
export THIRD_PARTY_ARCHIVE_SOURCE="${THIRD_PARTY_ARCHIVE_SOURCE:-${RESOURCE_SERVER_URL%/}/thirdparty/pytorch/pytorch2.12/third_party_mayp_0924.zip}"
export FBJNI_ARCHIVE_SOURCE="${FBJNI_ARCHIVE_SOURCE:-${RESOURCE_SERVER_URL%/}/thirdparty/pytorch/pytorch2.12/fbjni.zip}"
export BUILD_PIP_INDEX_URL="${BUILD_PIP_INDEX_URL:-https://mirrors.huaweicloud.com/artifactory/pypi-public/simple}"
export BUILD_PIP_TRUSTED_HOST="${BUILD_PIP_TRUSTED_HOST:-}"

if [ ! -f "${DTK_ROOT}/env.sh" ]; then
    echo "ERROR: DTK is not installed at ${DTK_ROOT}" >&2
    echo "Install DTK first, or set DTK_ROOT to the DTK installation directory." >&2
    exit 1
fi

### 设置 workspace。CI 默认直接使用已经 checkout/合并完成的源码。
if [ -n "${PYTORCH_REPO_URL}" ] || [ -n "${PYTORCH_BRANCH}" ]; then
    if [ -z "${PYTORCH_REPO_URL}" ] || [ -z "${PYTORCH_BRANCH}" ]; then
        echo "ERROR: PYTORCH_REPO_URL and PYTORCH_BRANCH must be set together" >&2
        exit 1
    fi
elif [ ! -d "${PYTORCH_ROOT}/.git" ]; then
    echo "ERROR: existing PyTorch checkout not found at ${PYTORCH_ROOT}" >&2
    exit 1
fi

if [ -n "${PYTORCH_REPO_URL}" ] && [ -d "${PYTORCH_ROOT}/.git" ]; then
    echo ">>>>>>>>>>USE EXISTING PYTORCH SOURCE<<<<<<<<<<"
    cd "${PYTORCH_ROOT}"
    git remote set-url origin "${PYTORCH_REPO_URL}"
    git fetch origin "${PYTORCH_BRANCH}"
    if git show-ref --verify --quiet "refs/heads/${PYTORCH_BRANCH}"; then
        git checkout "${PYTORCH_BRANCH}"
        git merge --ff-only "origin/${PYTORCH_BRANCH}"
    else
        git checkout -b "${PYTORCH_BRANCH}" "origin/${PYTORCH_BRANCH}"
    fi
elif [ -n "${PYTORCH_REPO_URL}" ]; then
    echo ">>>>>>>>>>CLONE PYTORCH SOURCE<<<<<<<<<<"
    mkdir -p "$(dirname "${PYTORCH_ROOT}")"
    git clone --branch "${PYTORCH_BRANCH}" "${PYTORCH_REPO_URL}" "${PYTORCH_ROOT}"
    cd "${PYTORCH_ROOT}"
else
    echo ">>>>>>>>>>USE CURRENT PYTORCH CHECKOUT<<<<<<<<<<"
    cd "${PYTORCH_ROOT}"
fi
WORK_SPACE=$(pwd)
export WORK_SPACE
export DISTDIR=${WORK_SPACE}/dist

### 设置 MKL 路径
### 镜像里这些目录可能存在但不含 MKL 运行库，必须校验库文件再选定。
MKL_LIB_DIR="${MKL_LIB_DIR:-}"
mkl_candidates=(
    "${MKL_LIB_DIR}"
    /opt/intel/oneapi/mkl/2024.2/lib
    /opt/intel/mkl/lib/intel64_lin
    /opt/intel/mkl/lib/intel64
    /opt/intel/oneapi/mkl/latest/lib
    /opt/intel/oneapi/mkl/latest/lib/intel64
)
MKL_LIB_DIR=""
for candidate in "${mkl_candidates[@]}"; do
    if [ -n "${candidate}" ] \
        && { [ -e "${candidate}/libmkl_core.so" ] || [ -e "${candidate}/libmkl_core.so.2" ]; } \
        && { [ -e "${candidate}/libmkl_def.so" ] || [ -e "${candidate}/libmkl_def.so.2" ]; }; then
        MKL_LIB_DIR="${candidate}"
        break
    fi
done
if [ -z "${MKL_LIB_DIR}" ]; then
    echo "ERROR: no usable MKL runtime found in: ${mkl_candidates[*]}" >&2
    exit 1
fi
export MKL_LIB_DIR
echo ">>>>>>>>>>MKL: ${MKL_LIB_DIR}<<<<<<<<<<"

### MKL 可能只提供 .so 或 .so.2；带版本号时额外建 .so 软链接，
### 兼容 PyTorch 与 MAGMA 各自记录的依赖名。
copy_mkl_lib_pair() {
    local base_name="$1"
    local dst_dir="$2"

    mkdir -p "${dst_dir}"
    if [ -e "${MKL_LIB_DIR}/${base_name}.so.2" ]; then
        cp -L -- "${MKL_LIB_DIR}/${base_name}.so.2" "${dst_dir}/${base_name}.so.2"
        ln -sfn "${base_name}.so.2" "${dst_dir}/${base_name}.so"
    elif [ -e "${MKL_LIB_DIR}/${base_name}.so" ]; then
        cp -L -- "${MKL_LIB_DIR}/${base_name}.so" "${dst_dir}/${base_name}.so"
    else
        echo "ERROR: cannot find ${base_name}.so or ${base_name}.so.2 in ${MKL_LIB_DIR}" >&2
        exit 1
    fi
}

### 导入 DTK 内置环境变量
echo ">>>>>>>>>>LOAD INSTALLED DTK<<<<<<<<<<"
set +u
source "${DTK_ROOT}/env.sh"
set -u
: "${AMDGPU_TARGETS:?ERROR: DTK env.sh did not set AMDGPU_TARGETS}"
export AMDGPU_TARGETS

### 根据容器中已安装的 DTK 版本自动选择 MAGMA；显式 MAGMA_URL 优先。
DTK_BUILD_VERSION="$(tr -d '.[:space:]' < "${DTK_ROOT}/.info/rocm_version" 2>/dev/null || true)"
if [ "${MAGMA_ENABLED}" = "1" ] && [ -z "${MAGMA_URL}" ]; then
    case "${DTK_BUILD_VERSION}" in
        2610*)
            if [ -z "${RESOURCE_SERVER_URL}" ]; then
                echo "ERROR: RESOURCE_SERVER_URL is required for DTK ${DTK_BUILD_VERSION}" >&2
                exit 1
            fi
            MAGMA_URL="${RESOURCE_SERVER_URL}/thirdparty/pytorch/magma_v2.8.0-hip_DTK26.10/MAGMA-v2.8.0_hip.dtk26.10-16Oct2026.tar.gz"
            MAGMA_SHA256="${MAGMA_SHA256:-ebd3f355981ee9f7b5405ab53a826c85741ff076821372e3eba6324e09dfd9f5}"
            ;;
        *)
            if [ -z "${RESOURCE_SERVER_URL}" ]; then
                echo "ERROR: RESOURCE_SERVER_URL is required for DTK ${DTK_BUILD_VERSION:-unknown}" >&2
                exit 1
            fi
            MAGMA_URL="${RESOURCE_SERVER_URL}/thirdparty/pytorch/magma-install.tar.gz"
            MAGMA_SHA256="${MAGMA_SHA256:-facbada3e2e8d366a1931627521e16484328abbec91c997500506dc51d59d2d8}"
            ;;
    esac
fi
if [ "${MAGMA_ENABLED}" = "1" ]; then
    echo ">>>>>>>>>>MAGMA FOR DTK ${DTK_BUILD_VERSION:-unknown}: ${MAGMA_URL}<<<<<<<<<<"
fi

### 设置 PyTorch 编译所需的 DTK/ROCm 环境
export ROCM_PATH="${DTK_ROOT}"
export HIP_PATH="${ROCM_PATH}/hip"
export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/llvm/bin:${ROCM_PATH}/hcc/bin:${ROCM_PATH}/hip/bin:${ROCM_PATH}/miopen/bin:${PATH}"
export HIPCC_COMPILE_FLAGS_APPEND="${HIPCC_COMPILE_FLAGS_APPEND:-} --gcc-toolchain=$(dirname "$(dirname "$(readlink -f "$(command -v g++)")")")"
export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64:${ROCM_PATH}/hip/lib:${ROCM_PATH}/llvm/lib:${ROCM_PATH}/opencl/lib/x86_64:${ROCM_PATH}/miopen/lib:${ROCM_PATH}/rocblas/lib:${ROCM_PATH}/magma/lib:${MKL_LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export MIOPEN_SYSTEM_DB_PATH="${ROCM_PATH}/miopen/share/miopen/db/"
export PYTORCH_CUSTOM_SUFFIX=''

### 加载 magma 库
if [ "${MAGMA_ENABLED}" = "1" ]; then
    if [ -z "${MAGMA_URL}" ]; then
        echo "ERROR: MAGMA_URL is not set" >&2
        exit 1
    fi
    echo ">>>>>>>>>>LOAD MAGMA<<<<<<<<<<"
    MAGMA_STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pytorch-magma.XXXXXX")"
    trap 'rm -rf -- "${MAGMA_STAGE_DIR}"' EXIT
    MAGMA_ARCHIVE="${MAGMA_STAGE_DIR}/magma-install.tar.gz"
    wget --quiet --tries=3 --timeout=120 \
        --output-document="${MAGMA_ARCHIVE}" -- "${MAGMA_URL}"
    echo ">>>>>>>>>>MAGMA DOWNLOAD COMPLETE<<<<<<<<<<"
    if [ -n "${MAGMA_SHA256}" ]; then
        echo "${MAGMA_SHA256}  ${MAGMA_ARCHIVE}" | sha256sum -c -
    fi
    tar -zxf "${MAGMA_ARCHIVE}" -C "${MAGMA_STAGE_DIR}"
    rm -f "${MAGMA_ARCHIVE}"

    MAGMA_EXTRACT_DIR="${MAGMA_STAGE_DIR}/magma-install"
    if [ ! -d "${MAGMA_EXTRACT_DIR}" ]; then
        mapfile -t MAGMA_EXTRACT_DIRS < <(
            find "${MAGMA_STAGE_DIR}" -mindepth 1 -maxdepth 1 -type d -print
        )
        if [ "${#MAGMA_EXTRACT_DIRS[@]}" -ne 1 ]; then
            echo "ERROR: expected one extracted MAGMA directory, found ${#MAGMA_EXTRACT_DIRS[@]}" >&2
            exit 1
        fi
        MAGMA_EXTRACT_DIR="${MAGMA_EXTRACT_DIRS[0]}"
    fi

    rm -rf -- "${ROCM_PATH}/magma"
    mv -- "${MAGMA_EXTRACT_DIR}" "${ROCM_PATH}/magma"
    rm -rf -- "${MAGMA_STAGE_DIR}"
    trap - EXIT

    ### 将 MKL 的库文件复制到 magma 库路径下
    cd "${ROCM_PATH}/magma/lib/"
    for name in \
        libmkl_core \
        libmkl_gf_lp64 \
        libmkl_gnu_thread \
        libmkl_def \
        libmkl_vml_def
    do
        copy_mkl_lib_pair "${name}" .
    done
else
    echo ">>>>>>>>>>SKIP MAGMA (USE_MAGMA=0)<<<<<<<<<<"
fi

### 更新第三方库并应用仓库补丁
echo ">>>>>>>>>>third party<<<<<<<<<<"
cd "${WORK_SPACE}"
if [ ! -f tools/third_party/apply_patches.sh ]; then
    echo "ERROR: tools/third_party/apply_patches.sh does not exist" >&2
    exit 1
fi
if [ "${THIRD_PARTY_ARCHIVE_ENABLED}" = "1" ]; then
    command -v unzip >/dev/null 2>&1 || {
        echo "ERROR: unzip is required for --third-party-archive" >&2
        exit 1
    }
    fetch_archive() {
        local source="$1" destination="$2" variable_name="$3"
        case "${source}" in
            http://*|https://*) wget --quiet --output-document="${destination}" -- "${source}" ;;
            *) test -f "${source}" || { echo "ERROR: ${variable_name} does not exist: ${source}" >&2; exit 1; }
               cp -- "${source}" "${destination}" ;;
        esac
    }
    archive_stage="$(mktemp -d "${WORK_SPACE}/.third-party-archive.XXXXXX")"
    fetch_archive "${THIRD_PARTY_ARCHIVE_SOURCE}" "${archive_stage}/third_party.zip" THIRD_PARTY_ARCHIVE_SOURCE
    fetch_archive "${FBJNI_ARCHIVE_SOURCE}" "${archive_stage}/fbjni.zip" FBJNI_ARCHIVE_SOURCE
    mkdir -p "${archive_stage}/source/android/libs"
    unzip -q "${archive_stage}/third_party.zip" -d "${archive_stage}/source"
    unzip -q "${archive_stage}/fbjni.zip" -d "${archive_stage}/source/android/libs"
    test -d "${archive_stage}/source/third_party/kineto/libkineto"
    test -d "${archive_stage}/source/android/libs/fbjni"
    # The CI archive already contains the other third-party patches.
    command -v patch >/dev/null 2>&1 || { echo "ERROR: patch is required for --third-party-archive" >&2; exit 1; }
    kineto_dir="${archive_stage}/source/third_party/kineto"
    sed -i 's/\r$//' "${kineto_dir}/libkineto/CMakeLists.txt"
    tr -d '\r' < "${WORK_SPACE}/tools/third_party/patches/kineto/0003-das-fix-kineto-select-available-profiler.patch" \
        | patch --batch --forward -p1 -d "${kineto_dir}"
    rm -rf -- third_party android/libs/fbjni
    mv "${archive_stage}/source/third_party" third_party
    mv "${archive_stage}/source/android/libs/fbjni" android/libs/fbjni
    rm -rf -- "${archive_stage}"
else
    # Clean stale submodule state before recursively initializing GitHub sources.
    git submodule deinit --force --all || true
    GIT_MODULES_DIR="$(git rev-parse --git-dir)/modules"
    rm -rf -- "${GIT_MODULES_DIR}"
    SUBMODULE_MAX_ATTEMPTS=3
    for ((attempt = 1; attempt <= SUBMODULE_MAX_ATTEMPTS; attempt++)); do
        git submodule sync --recursive
        if git -c http.version=HTTP/1.1 submodule update --init --recursive; then
            missing_submodules="$(git submodule status --recursive | awk '$1 ~ /^-/ { print $2 }')"
            if [[ -z "${missing_submodules}" ]]; then
                break
            fi
        fi
        if (( attempt == SUBMODULE_MAX_ATTEMPTS )); then
            echo "ERROR: submodule initialization failed after ${SUBMODULE_MAX_ATTEMPTS} attempts" >&2
            exit 1
        fi
        sleep "$((attempt * 10))"
    done
    bash tools/third_party/apply_patches.sh
fi

### 返回 PyTorch 目录下
cd "${WORK_SPACE}"

PYTHON_BIN="$(command -v python3)"
PYTHON_BIN="$(readlink -f "${PYTHON_BIN}")"
echo "Build Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" -m pip --version

pip_install_build() {
    local -a pip_args=(
        --index-url "${BUILD_PIP_INDEX_URL}"
        --default-timeout=1000
    )
    if [ -n "${BUILD_PIP_TRUSTED_HOST}" ]; then
        pip_args+=(--trusted-host "${BUILD_PIP_TRUSTED_HOST}")
    fi
    "${PYTHON_BIN}" -m pip install "${pip_args[@]}" "$@"
}

### pip 由基础镜像维护，安装 CI 依赖时跳过 requirements-ci.txt 中的 pip 条目。
CI_REQUIREMENTS_NO_PIP="$(mktemp /tmp/pytorch-requirements-ci.XXXXXX.txt)"
awk '
    !/^[[:space:]]*pip([[:space:]]|[<=>!~])/ { print }
' .ci/docker/requirements-ci.txt > "${CI_REQUIREMENTS_NO_PIP}"

### 安装 .ci/docker/requirements-ci.txt 文件中的依赖
pip_install_build -r "${CI_REQUIREMENTS_NO_PIP}"
rm -f -- "${CI_REQUIREMENTS_NO_PIP}"

### 安装 requirements.txt 文件中的依赖
pip_install_build -r requirements.txt

### 安装其余依赖
pip_install_build xdoctest==1.1.3 \
    pytest==8.1.1 \
    pytest-timeout \
    Pillow==10.0.1 \
    mypy==1.8.0 \
    jmespath==1.0.1 \
    Jinja2==3.1.3 \
    expecttest==0.2.1 \
    tlparse==0.3.5 \
    numba==0.61.2 \
    sympy==1.13.3 \
    MonkeyType \
    build

### 根据 torch 版本判断
IFS='.' read -r MAJOR_ MINOR_ _ < version.txt
if (( MAJOR_ < 2 || (MAJOR_ == 2 && MINOR_ < 4) )); then
    pip_install_build sympy==1.12.1
fi

### 导入环境变量
echo ">>>>>>>export envs >>>>>>>"
export LD_LIBRARY_PATH=${ROCM_PATH}/rocblas/lib:$LD_LIBRARY_PATH
export C_INCLUDE_PATH="${ROCM_PATH}/rocrand/include:${C_INCLUDE_PATH:-}"
export CPLUS_INCLUDE_PATH="${ROCM_PATH}/rocrand/include:${CPLUS_INCLUDE_PATH:-}"
if [ "${MAGMA_ENABLED}" = "1" ]; then
    export LD_LIBRARY_PATH=${ROCM_PATH}/magma/lib:$LD_LIBRARY_PATH
fi
export LDFLAGS="-Wl,--copy-dt-needed-entries"

### 给 hipify 脚本加上权限并转码
if [ -f third_party/gloo/tools/amd_build/build_amd.py ]; then
    chmod 755 third_party/gloo/tools/amd_build/build_amd.py
fi
python3 tools/hcu_build/build_hcu.py

### 复制 MKL / MAGMA 到 torch/lib
mkdir -p "${WORK_SPACE}/torch/lib"
for name in \
    libmkl_core \
    libmkl_gf_lp64 \
    libmkl_gnu_thread \
    libmkl_def \
    libmkl_intel_lp64 \
    libmkl_vml_def
do
    copy_mkl_lib_pair "${name}" "${WORK_SPACE}/torch/lib"
done
if [ "${MAGMA_ENABLED}" = "1" ]; then
    cp "${ROCM_PATH}/magma/lib/libmagma.so" "${WORK_SPACE}/torch/lib/"
fi

### 开始编译
cd "${WORK_SPACE}"
echo ">>>>>>>compile start>>>>>>>"
rm -rf -- build dist ./*.egg-info torch.egg-info
if [ "${MAGMA_ENABLED}" = "1" ]; then
    MAGMA_OPT=ON
else
    MAGMA_OPT=OFF
fi
ROCM_PATH=${ROCM_PATH} \
PYTORCH_ROCM_ARCH="${AMDGPU_TARGETS}" \
USE_AOTRITON_FA=0 \
USE_MEM_EFF_ATTENTION=0 \
USE_FLASH_ATTENTION=1 \
USE_FBGEMM=ON \
USE_MKLDNN="${USE_MKLDNN:-1}" \
USE_CUDA=0 \
USE_KINETO=1 \
USE_MKL=ON \
BUILD_TEST=ON \
USE_MAGMA=${MAGMA_OPT} \
NO_CAFFE2_OPS=1 \
USE_NCCL=1 \
USE_RCCL=1 \
USE_DISTRIBUTED=1 \
USE_GLOO_IBVERBS=1 \
USE_GLOO=1 \
USE_IBVERBS=1 \
USE_C10D_MPI=1 \
USE_MPI=1 \
USE_OPENMP=1 \
USE_MIOPEN=1 \
USE_ROCM=1 \
USE_LMDB=1 \
USE_OPENCV=1 \
USE_NUMPY=1 \
USE_GLOG=1 \
USE_GFLAGS=1 \
USE_ROCM_CK_GEMM=0 \
USE_ROCM_CK_SDPA=0 \
USE_CUFILE=0 \
USE_HIPFILE=0 \
USE_NINJA=ON \
python3 -m build --wheel --no-isolation

shopt -s nullglob
WHEELS=("${DISTDIR}"/*-linux_x86_64.whl)
shopt -u nullglob
if [ "${#WHEELS[@]}" -ne 1 ]; then
    echo "ERROR: expected one Linux wheel under ${DISTDIR}, found ${#WHEELS[@]}" >&2
    exit 1
fi
python3 -m pip install --no-deps --force-reinstall "${WHEELS[0]}"
