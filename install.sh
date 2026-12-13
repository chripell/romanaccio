#!/usr/bin/env bash
set -euo pipefail

# Top-level packager for Roma (EIC7700X) deployment archives.
# Packages RISC-V binaries, libes_runtime.so, compiled models, tokenizer,
# golden/benchmark files, and README.md into install/<MODEL>.tar.gz
# containing <MODEL>/*.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR"
DEEP_ROOT="$(cd "$REPO_ROOT/../deep" 2>/dev/null && pwd || echo "$REPO_ROOT/../deep")"
MODELS_ROOT="${MODELS_ROOT:-$DEEP_ROOT/models}"
ARTIFACTS_ROOT="${ARTIFACTS_ROOT:-$DEEP_ROOT/artifacts}"
OUT_DIR="$REPO_ROOT/install"
GZIP_LEVEL=1
REBUILD=0
NO_BUILD=0
MODEL_DIR=""
CROSS_PREFIX="riscv64-linux-gnu-"

STAGE_ROOT=""
TMP_ARCHIVE=""

cleanup() {
  local rc=$?
  if [[ -n "$STAGE_ROOT" && -d "$STAGE_ROOT" ]]; then
    rm -rf -- "$STAGE_ROOT"
  fi
  if [[ -n "$TMP_ARCHIVE" && -f "$TMP_ARCHIVE" ]]; then
    rm -f -- "$TMP_ARCHIVE"
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

die() {
  echo "Error: $*" >&2
  exit 1
}

warn() {
  echo "Warning: $*" >&2
}

info() {
  echo "==> $*"
}

print_models() {
  cat <<'EOF'
Supported models:
  LFM3            LFM3-1.7B TP=2 INT8 dual-die (default recommended LFM3)
                  Aliases: LFM3-1.7B, LFM3-TP2
  LFM3-PP2        LFM3-1.7B PP=2 INT8 dual-die
                  Alias: LFM3-INT8
  LFM3-FP16       LFM3-1.7B FP16
  LFM3-Heretic    LFM3-1.7B-Heretic ENNP package
  d1-2B           LFM2.5-1.2B-Thinking / d1-2B TP=2 INT8
  LFM3-Audio-2B   LFM2.5-Audio / LFM3-Audio-2B TP=2 INT8
  LFM2.5-8B-A1B   LFM2.5-8B-A1B MoE INT8 dual-die
                  Alias: LFM2.5
  smollm          SmolLM-135M standalone C++/Python chat (dual-NPU LM head)
  smollm_v2       SmolLM-135M on open libes_runtime.so
  qwen2_v2        Qwen2 / DeepSeek-R1-Distill-Qwen-7B on open libes_runtime.so
  lfm3_harness    Board-side Python harness & web UI server
  yolo26          YOLO26 vision_session + web detection bench
EOF
}

usage() {
  cat <<'EOF'
Usage: ./install.sh [OPTIONS] <model-name>

Create a standalone tar.gz deployment package in install/<model-name>.tar.gz
containing <model-name>/* ready to unpack and run on the Roma board.

Options:
  -l, --list             List supported model names and aliases, then exit
  -h, --help             Show this help message and exit
      --rebuild          Force cross-compilation of libes_runtime.so and binaries
      --no-build         Skip automatic make; fail if RISC-V binaries are missing
      --model-dir DIR    Override source directory for compiled model weights
      --models-root DIR  Override models root (default: ../deep/models)
      --out-dir DIR      Override output directory (default: ./install)
      --level N          Gzip compression level 1-9 (default: 1)

Examples:
  ./install.sh LFM3
  ./install.sh LFM2.5-8B-A1B
  ./install.sh smollm
  ./install.sh --model-dir /path/to/yolo26_pkg yolo26

EOF
  print_models
}

is_riscv_elf() {
  local path="$1"
  [[ -f "$path" ]] && file -b "$path" | grep -q "RISC-V"
}

ensure_tool() {
  local tool="$1"
  command -v "$tool" >/dev/null 2>&1 || die "Required tool '$tool' not found in PATH."
}

ensure_runtime_lib() {
  local lib_path="$REPO_ROOT/src/eswin_runtime/build/libes_runtime.so"
  local need_build=0

  if (( REBUILD )); then
    need_build=1
  elif [[ ! -f "$lib_path" ]] || ! is_riscv_elf "$lib_path"; then
    need_build=1
  elif find "$REPO_ROOT/src/eswin_runtime/src" "$REPO_ROOT/src/eswin_runtime/include" \
         -maxdepth 2 -type f \( -name '*.c' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \) \
         -newer "$lib_path" -print -quit 2>/dev/null | grep -q .; then
    need_build=1
  fi

  if (( need_build )); then
    if (( NO_BUILD )); then
      is_riscv_elf "$lib_path" || die "$lib_path is missing or not a RISC-V ELF (cannot build with --no-build)."
      return 0
    fi
    ensure_tool "${CROSS_PREFIX}g++"
    info "Building RISC-V libes_runtime.so..."
    if (( REBUILD )); then
      make -C "$REPO_ROOT/src/eswin_runtime" CROSS_COMPILE="$CROSS_PREFIX" clean >/dev/null
    fi
    make -C "$REPO_ROOT/src/eswin_runtime" CROSS_COMPILE="$CROSS_PREFIX" -j"$(nproc)"
  fi

  is_riscv_elf "$lib_path" || die "$lib_path is not a valid RISC-V ELF binary."
}

ensure_binary() {
  local src_dir="$1"
  local bin_rel="$2"
  local src_dep_rel="$3"
  local make_mode="$4" # "cross_compile" or "cxx"
  local full_dir="$REPO_ROOT/$src_dir"
  local bin_path="$full_dir/$bin_rel"
  local src_dep="$full_dir/$src_dep_rel"
  local rt_lib="$REPO_ROOT/src/eswin_runtime/build/libes_runtime.so"
  local need_build=0

  if (( REBUILD )); then
    need_build=1
  elif [[ ! -f "$bin_path" ]] || ! is_riscv_elf "$bin_path"; then
    need_build=1
  elif [[ -f "$src_dep" && "$src_dep" -nt "$bin_path" ]]; then
    need_build=1
  elif [[ "$make_mode" == "cross_compile" && -f "$rt_lib" && "$rt_lib" -nt "$bin_path" ]]; then
    need_build=1
  fi

  if (( need_build )); then
    if (( NO_BUILD )); then
      is_riscv_elf "$bin_path" || die "$bin_path is missing or not a RISC-V ELF (cannot build with --no-build)."
      return 0
    fi
    ensure_tool "${CROSS_PREFIX}g++"
    info "Cross-compiling $src_dir/$bin_rel for RISC-V..."
    if [[ "$make_mode" == "cxx" ]]; then
      if (( REBUILD )); then
        make -C "$full_dir" CXX="${CROSS_PREFIX}g++" clean >/dev/null
      fi
      make -C "$full_dir" CXX="${CROSS_PREFIX}g++" -j"$(nproc)"
    else
      if (( REBUILD )); then
        make -C "$full_dir" CROSS_COMPILE="$CROSS_PREFIX" clean >/dev/null
      fi
      make -C "$full_dir" CROSS_COMPILE="$CROSS_PREFIX" -j"$(nproc)"
    fi
  fi

  is_riscv_elf "$bin_path" || die "$bin_path is not a valid RISC-V ELF binary."
}

stage_file() {
  local src="$1"
  local rel_dest="$2"
  local resolved
  resolved="$(readlink -f -- "$src" 2>/dev/null || true)"
  [[ -n "$resolved" && -f "$resolved" ]] || die "Required file missing or broken symlink: $src"
  local dest="$STAGE_PKG/$rel_dest"
  mkdir -p -- "$(dirname "$dest")"
  ln -sf -- "$resolved" "$dest"
}

stage_optional_file() {
  local src="$1"
  local rel_dest="$2"
  local resolved
  resolved="$(readlink -f -- "$src" 2>/dev/null || true)"
  if [[ -n "$resolved" && -f "$resolved" ]]; then
    stage_file "$resolved" "$rel_dest"
  fi
}

stage_if_missing() {
  local src="$1"
  local rel_dest="$2"
  if [[ ! -e "$STAGE_PKG/$rel_dest" ]]; then
    stage_file "$src" "$rel_dest"
  fi
}

should_exclude_relpath() {
  local rel="$1"
  local base
  base="$(basename "$rel")"

  case "$rel" in
    __pycache__/*|*/__pycache__/*|.git/*|*/.git/*) return 0 ;;
  esac

  case "$base" in
    *.bak|*.zst|*.ofmap_order.txt|*.pyc|*.pyo) return 0 ;;
    audio_codebook_embed.bin|cpu_weights.npz) return 0 ;;
    lfm3_v2|lfm2_moe|libes_runtime.so|smollm_v2|qwen2_v2|smollm_chat|vision_session) return 0 ;;
  esac

  return 1
}

stage_pkg_dir() {
  local src_dir="$1"
  local rel_prefix="${2:-}"
  local skip_tests="${3:-0}"
  [[ -d "$src_dir" ]] || die "Package directory not found: $src_dir"

  local abs_dir
  abs_dir="$(cd "$src_dir" && pwd)"

  while IFS= read -r -d '' entry; do
    local rel="${entry#"$abs_dir"/}"
    if (( skip_tests )) && [[ "$rel" == tests/* ]]; then
      continue
    fi
    if should_exclude_relpath "$rel"; then
      continue
    fi
    local dest_rel="$rel"
    if [[ -n "$rel_prefix" ]]; then
      dest_rel="$rel_prefix/$rel"
    fi
    stage_file "$entry" "$dest_rel"
  done < <(find "$abs_dir" -mindepth 1 \( -type d \( -name '__pycache__' -o -name '.git' \) -prune \) -o \( \( -type f -o -type l \) -print0 \))
}

# Parse CLI flags
MODEL_ARG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -l|--list)
      print_models
      exit 0
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --rebuild)
      REBUILD=1
      shift
      ;;
    --no-build)
      NO_BUILD=1
      shift
      ;;
    --model-dir)
      [[ $# -ge 2 ]] || die "--model-dir requires an argument."
      MODEL_DIR="$2"
      shift 2
      ;;
    --models-root)
      [[ $# -ge 2 ]] || die "--models-root requires an argument."
      MODELS_ROOT="$2"
      shift 2
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || die "--out-dir requires an argument."
      OUT_DIR="$2"
      shift 2
      ;;
    --level)
      [[ $# -ge 2 ]] || die "--level requires an argument."
      GZIP_LEVEL="$2"
      shift 2
      ;;
    --)
      shift
      break
      ;;
    -*)
      die "Unknown option '$1'. Run ./install.sh --help for usage."
      ;;
    *)
      if [[ -n "$MODEL_ARG" ]]; then
        die "Unexpected extra positional argument '$1'. Only one model name may be given."
      fi
      MODEL_ARG="$1"
      shift
      ;;
  esac
done

if [[ $# -gt 0 ]]; then
  if [[ -n "$MODEL_ARG" ]]; then
    die "Unexpected extra positional argument '$1'. Only one model name may be given."
  fi
  MODEL_ARG="$1"
  shift
  [[ $# -eq 0 ]] || die "Unexpected extra positional argument '$1'."
fi

if [[ -z "$MODEL_ARG" ]]; then
  usage
  exit 1
fi

if ! [[ "$GZIP_LEVEL" =~ ^[1-9]$ ]]; then
  die "Compression level must be an integer 1..9 (got '$GZIP_LEVEL')."
fi

ensure_tool file
ensure_tool tar
ensure_tool readlink

if command -v pigz >/dev/null 2>&1; then
  COMPRESSOR="pigz"
else
  ensure_tool gzip
  COMPRESSOR="gzip"
fi

# Resolve model name & aliases.
# PKG_NAME preserves the canonical/target directory & archive name.
CANONICAL=""
PKG_NAME=""
case "$MODEL_ARG" in
  LFM3|LFM3-1.7B|LFM3-TP2)
    CANONICAL="LFM3"
    PKG_NAME="LFM3"
    ;;
  LFM3-PP2|LFM3-INT8)
    CANONICAL="LFM3-PP2"
    PKG_NAME="$MODEL_ARG"
    ;;
  LFM3-FP16)
    CANONICAL="LFM3-FP16"
    PKG_NAME="LFM3-FP16"
    ;;
  LFM3-Heretic)
    CANONICAL="LFM3-Heretic"
    PKG_NAME="LFM3-Heretic"
    ;;
  d1-2B)
    CANONICAL="d1-2B"
    PKG_NAME="d1-2B"
    ;;
  LFM3-Audio-2B)
    CANONICAL="LFM3-Audio-2B"
    PKG_NAME="LFM3-Audio-2B"
    ;;
  LFM2.5-8B-A1B|LFM2.5)
    CANONICAL="LFM2.5-8B-A1B"
    PKG_NAME="$MODEL_ARG"
    ;;
  smollm)
    CANONICAL="smollm"
    PKG_NAME="smollm"
    ;;
  smollm_v2)
    CANONICAL="smollm_v2"
    PKG_NAME="smollm_v2"
    ;;
  qwen2_v2)
    CANONICAL="qwen2_v2"
    PKG_NAME="qwen2_v2"
    ;;
  lfm3_harness)
    CANONICAL="lfm3_harness"
    PKG_NAME="lfm3_harness"
    ;;
  yolo26)
    CANONICAL="yolo26"
    PKG_NAME="yolo26"
    ;;
  *)
    echo "Error: Unknown model '$MODEL_ARG'." >&2
    echo "Run './install.sh --list' to see supported models." >&2
    exit 1
    ;;
esac

STAGE_ROOT="$(mktemp -d)"
STAGE_PKG="$STAGE_ROOT/$PKG_NAME"
mkdir -p -- "$STAGE_PKG" "$OUT_DIR"

OUT_ARCHIVE="$OUT_DIR/${PKG_NAME}.tar.gz"
TMP_ARCHIVE="$OUT_ARCHIVE.tmp.$$"
QUICKSTART=""

stage_lfm3_extras() {
  stage_file "$REPO_ROOT/src/LFM3/README.md" "README.md"
  stage_optional_file "$ARTIFACTS_ROOT/lfm3_golden/golden_ref.bin" "golden_ref.bin"
  stage_optional_file "$REPO_ROOT/src/LFM3/bench_c_code_4k.c" "bench_c_code_4k.c"
  stage_optional_file "$REPO_ROOT/src/LFM3/bench_c_code_32k.c" "bench_c_code_32k.c"
}

info "Staging package '$PKG_NAME' (profile: $CANONICAL)..."

case "$CANONICAL" in
  LFM3)
    src_pkg="${MODEL_DIR:-$MODELS_ROOT/LFM3-1.7B/eswin_pkg_tp2}"
    ensure_runtime_lib
    ensure_binary "src/LFM3" "lfm3_v2" "lfm3_v2.cpp" "cross_compile"
    stage_pkg_dir "$src_pkg"
    stage_file "$REPO_ROOT/src/LFM3/lfm3_v2" "lfm3_v2"
    stage_file "$REPO_ROOT/src/eswin_runtime/build/libes_runtime.so" "libes_runtime.so"
    stage_lfm3_extras
    QUICKSTART='sudo ./lfm3_v2 --int8 --tp2 --prompt "What is the capital of France?" --max-tokens 64'
    ;;

  LFM3-PP2)
    src_pkg="${MODEL_DIR:-$MODELS_ROOT/LFM3-1.7B/eswin_pkg_int8}"
    ensure_runtime_lib
    ensure_binary "src/LFM3" "lfm3_v2" "lfm3_v2.cpp" "cross_compile"
    stage_pkg_dir "$src_pkg"
    stage_if_missing "$MODELS_ROOT/LFM3-1.7B/eswin_pkg/embedding.bin" "embedding.bin"
    stage_if_missing "$MODELS_ROOT/LFM3-1.7B/tokenizer.json" "tokenizer.json"
    stage_file "$REPO_ROOT/src/LFM3/lfm3_v2" "lfm3_v2"
    stage_file "$REPO_ROOT/src/eswin_runtime/build/libes_runtime.so" "libes_runtime.so"
    stage_lfm3_extras
    QUICKSTART='sudo ./lfm3_v2 --int8 --prompt "What is the capital of France?" --max-tokens 64'
    ;;

  LFM3-FP16)
    src_pkg="${MODEL_DIR:-$MODELS_ROOT/LFM3-1.7B/eswin_pkg}"
    ensure_runtime_lib
    ensure_binary "src/LFM3" "lfm3_v2" "lfm3_v2.cpp" "cross_compile"
    stage_pkg_dir "$src_pkg"
    stage_if_missing "$MODELS_ROOT/LFM3-1.7B/tokenizer.json" "tokenizer.json"
    stage_file "$REPO_ROOT/src/LFM3/lfm3_v2" "lfm3_v2"
    stage_file "$REPO_ROOT/src/eswin_runtime/build/libes_runtime.so" "libes_runtime.so"
    stage_lfm3_extras
    QUICKSTART='sudo ./lfm3_v2 --prompt "What is the capital of France?" --max-tokens 64'
    ;;

  LFM3-Heretic)
    src_pkg="${MODEL_DIR:-$MODELS_ROOT/LFM3-1.7B-Heretic_ENNP}"
    ensure_runtime_lib
    ensure_binary "src/LFM3" "lfm3_v2" "lfm3_v2.cpp" "cross_compile"
    stage_pkg_dir "$src_pkg"
    stage_file "$REPO_ROOT/src/LFM3/lfm3_v2" "lfm3_v2"
    stage_file "$REPO_ROOT/src/eswin_runtime/build/libes_runtime.so" "libes_runtime.so"
    stage_file "$REPO_ROOT/src/LFM3/README.md" "README.md"
    QUICKSTART='sudo ./lfm3_v2 --int8 --tp2 --prompt "Hello!" --max-tokens 64'
    ;;

  d1-2B)
    src_pkg="${MODEL_DIR:-$MODELS_ROOT/d1-2B/eswin_pkg_tp2}"
    ensure_runtime_lib
    ensure_binary "src/LFM3" "lfm3_v2" "lfm3_v2.cpp" "cross_compile"
    stage_pkg_dir "$src_pkg"
    stage_file "$REPO_ROOT/src/LFM3/lfm3_v2" "lfm3_v2"
    stage_file "$REPO_ROOT/src/eswin_runtime/build/libes_runtime.so" "libes_runtime.so"
    stage_file "$REPO_ROOT/src/LFM3/README.md" "README.md"
    stage_optional_file "$REPO_ROOT/src/LFM3/d1_runner.py" "d1_runner.py"
    QUICKSTART='sudo ./lfm3_v2 --int8 --tp2 --prompt "What is 2 + 2?" --max-tokens 64'
    ;;

  LFM3-Audio-2B)
    src_pkg="${MODEL_DIR:-$MODELS_ROOT/LFM3-Audio-2B/eswin_pkg_tp2}"
    ensure_runtime_lib
    ensure_binary "src/LFM3" "lfm3_v2" "lfm3_v2.cpp" "cross_compile"
    stage_pkg_dir "$src_pkg"
    stage_file "$REPO_ROOT/src/LFM3/lfm3_v2" "lfm3_v2"
    stage_file "$REPO_ROOT/src/eswin_runtime/build/libes_runtime.so" "libes_runtime.so"
    stage_file "$REPO_ROOT/src/LFM3/README.md" "README.md"
    QUICKSTART='sudo ./lfm3_v2 --int8 --tp2 --prompt "Hello!" --max-tokens 64'
    ;;

  LFM2.5-8B-A1B)
    src_pkg="${MODEL_DIR:-$MODELS_ROOT/LFM2.5-8B-A1B/eswin_pkg_int8}"
    ensure_runtime_lib
    ensure_binary "src/LFM2.5-8B-A1B" "lfm2_moe" "lfm2_moe.cpp" "cross_compile"
    stage_pkg_dir "$src_pkg"
    stage_file "$REPO_ROOT/src/LFM2.5-8B-A1B/lfm2_moe" "lfm2_moe"
    stage_file "$REPO_ROOT/src/eswin_runtime/build/libes_runtime.so" "libes_runtime.so"
    stage_file "$REPO_ROOT/src/LFM2.5-8B-A1B/README.md" "README.md"
    stage_optional_file "$ARTIFACTS_ROOT/lfm2_moe_golden/golden_ref.bin" "golden_ref.bin"
    stage_optional_file "$REPO_ROOT/src/LFM3/bench_c_code_4k.c" "bench_c_code_4k.c"
    QUICKSTART='sudo ./lfm2_moe --int8 --prompt "What is the capital of France?" --max-tokens 64'
    ;;

  smollm)
    src_models="${MODEL_DIR:-$REPO_ROOT/src/smollm/models}"
    ensure_binary "src/smollm" "smollm_chat" "smollm_chat.cpp" "cxx"
    stage_file "$REPO_ROOT/src/smollm/smollm_chat" "smollm_chat"
    stage_file "$REPO_ROOT/src/smollm/smollm_chat.py" "smollm_chat.py"
    stage_file "$REPO_ROOT/src/smollm/README.md" "README.md"
    stage_optional_file "$REPO_ROOT/src/smollm/SMOLLM_GUIDE.md" "SMOLLM_GUIDE.md"
    stage_pkg_dir "$src_models" "models"
    QUICKSTART='sudo ./smollm_chat --dual-npu -p "The capital of France is"'
    ;;

  smollm_v2)
    ensure_runtime_lib
    ensure_binary "src/smollm_v2" "smollm_v2" "smollm_v2.cpp" "cross_compile"
    stage_file "$REPO_ROOT/src/smollm_v2/smollm_v2" "smollm_v2"
    stage_file "$REPO_ROOT/src/eswin_runtime/build/libes_runtime.so" "libes_runtime.so"
    stage_file "$REPO_ROOT/src/smollm_v2/smollm_v2.py" "smollm_v2.py"
    stage_file "$REPO_ROOT/src/smollm_v2/manifest.json" "manifest.json"
    stage_file "$REPO_ROOT/src/smollm_v2/README.md" "README.md"
    if [[ -n "$MODEL_DIR" ]]; then
      stage_pkg_dir "$MODEL_DIR"
    fi
    stage_if_missing "$MODELS_ROOT/smollm/smollm_135m.bin" "smollm_135m.bin"
    stage_if_missing "$REPO_ROOT/src/smollm_v2/smollm_die0.model" "smollm_die0.model"
    stage_if_missing "$REPO_ROOT/src/smollm_v2/smollm_die1.model" "smollm_die1.model"
    stage_if_missing "$REPO_ROOT/src/smollm_v2/tokenizer.json" "tokenizer.json"
    QUICKSTART='sudo ./smollm_v2 -p "The capital of France is" -n 64'
    ;;

  qwen2_v2)
    ensure_runtime_lib
    ensure_binary "src/qwen2_v2" "qwen2_v2" "qwen2_v2.cpp" "cross_compile"
    stage_file "$REPO_ROOT/src/qwen2_v2/qwen2_v2" "qwen2_v2"
    stage_file "$REPO_ROOT/src/eswin_runtime/build/libes_runtime.so" "libes_runtime.so"
    stage_file "$REPO_ROOT/src/qwen2_v2/qwen2_v2.py" "qwen2_v2.py"
    stage_file "$REPO_ROOT/src/qwen2_v2/manifest.json" "manifest.json"
    stage_file "$REPO_ROOT/src/qwen2_v2/README.md" "README.md"
    stage_file "$REPO_ROOT/src/qwen2_v2/qwen.tiktoken" "qwen.tiktoken"
    if [[ -n "$MODEL_DIR" ]]; then
      stage_pkg_dir "$MODEL_DIR"
    else
      warn "Vendor Qwen2/DeepSeek .model and weight files reside on the Roma board (/home/chri/models or /opt/eswin/data/npu); pass --model-dir DIR if copied locally."
    fi
    QUICKSTART='sudo ./qwen2_v2 --help'
    ;;

  lfm3_harness)
    stage_pkg_dir "$REPO_ROOT/src/lfm3_harness" "" 1
    if [[ -f "$REPO_ROOT/src/lfm3_harness/README.md" ]]; then
      stage_file "$REPO_ROOT/src/lfm3_harness/README.md" "README.md"
    else
      stage_file "$REPO_ROOT/src/LFM3/README.md" "README.md"
    fi
    QUICKSTART='HARNESS_ROOT="$(dirname "$PWD")" ./deploy/start_roma_harness.sh'
    ;;

  yolo26)
    ensure_runtime_lib
    ensure_binary "src/eswin_runtime" "build/vision_session" "src/vision_session.cpp" "cross_compile"
    stage_file "$REPO_ROOT/src/eswin_runtime/build/vision_session" "vision_session"
    stage_file "$REPO_ROOT/src/eswin_runtime/build/libes_runtime.so" "libes_runtime.so"
    stage_file "$REPO_ROOT/src/yolo26/README.md" "README.md"
    stage_file "$REPO_ROOT/src/yolo26/server.py" "server.py"
    stage_file "$REPO_ROOT/src/yolo26/maskgeom.py" "maskgeom.py"
    stage_file "$REPO_ROOT/src/yolo26/yolo26_app.py" "yolo26_app.py"
    stage_pkg_dir "$REPO_ROOT/src/yolo26/web" "web"
    stage_pkg_dir "$REPO_ROOT/src/yolo26/deploy" "deploy"
    if [[ -n "$MODEL_DIR" ]]; then
      stage_pkg_dir "$MODEL_DIR"
    else
      warn "Compiled YOLO26 NPU loadables (vision_manifest.txt, *.model, headw/) are not stored locally; pass --model-dir DIR to bundle them."
    fi
    QUICKSTART='python3 -u server.py --work-dir . --port 8090'
    ;;
esac

FILE_COUNT="$(find "$STAGE_PKG" -mindepth 1 \( -type f -o -type l \) | wc -l)"
info "Creating $OUT_ARCHIVE ($FILE_COUNT files, compressor: $COMPRESSOR -$GZIP_LEVEL)..."

tar -C "$STAGE_ROOT" -chf - "$PKG_NAME" | "$COMPRESSOR" "-$GZIP_LEVEL" > "$TMP_ARCHIVE"
mv -f -- "$TMP_ARCHIVE" "$OUT_ARCHIVE"
TMP_ARCHIVE=""

ARCHIVE_SIZE="$(du -h "$OUT_ARCHIVE" | cut -f1)"

cat <<EOF

Created: $OUT_ARCHIVE ($ARCHIVE_SIZE, $FILE_COUNT files)

Deploy to Roma:
  scp "$OUT_ARCHIVE" roma:~/
  ssh roma 'tar xzf ${PKG_NAME}.tar.gz && cd ${PKG_NAME} && head -n 40 README.md'

Quick start on Roma (inside ~/${PKG_NAME}):
  $QUICKSTART
EOF
