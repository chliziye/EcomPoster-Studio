#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"

echo "=========================================="
echo " EcomGenRender - MI308X (ROCm) 环境自检"
echo "=========================================="
echo "[1] 主机与硬件信息"
hostname
rocm-smi --showproductname --showmeminfo vram 2>/dev/null || echo "rocm-smi unavailable"

echo ""
echo "[2] 磁盘与挂载空间"
df -h . "${ECOM_DATA_ROOT:-./data}" "${ECOM_MODEL_ROOT:-./models}" 2>/dev/null || true

echo ""
echo "[3] Python / PyTorch-ROCm / 核心依赖检查 (${PYTHON_BIN})"
"${PYTHON_BIN}" - << 'EOF'
import torch
print("PyTorch:", torch.__version__)
print("HIP version:", torch.version.hip)
print("CUDA/ROCm available:", torch.cuda.is_available())
print("Visible GPUs:", torch.cuda.device_count())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU[0]: {props.name}, VRAM: {props.total_memory / (1024**3):.1f} GiB")

for pkg in ["diffusers", "transformers", "peft", "accelerate", "datasets", "PIL", "cv2", "yaml", "safetensors", "scipy", "einops", "lpips", "rapidocr_onnxruntime"]:
    try:
        m = __import__(pkg)
        print(f"  [OK] {pkg}: {getattr(m, '__version__', 'installed')}")
    except Exception:
        print(f"  [--] {pkg}: NOT INSTALLED (optional or install via requirements-rocm.txt)")
EOF
