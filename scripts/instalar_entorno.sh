#!/bin/bash
# Instala (o retoma) el entorno del proyecto en WSL / Linux con GPU NVIDIA.
# Se puede ejecutar varias veces: uv reutiliza lo ya descargado (~/.cache/uv).
#
#   bash scripts/instalar_entorno.sh
set -e
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."

# Tolerancia a cortes del servidor de NVIDIA (pypi.nvidia.com)
export UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=3 UV_HTTP_RETRIES=8

command -v uv >/dev/null || { echo "Falta uv: ver docs/04_ejecucion.md"; exit 1; }
[ -d .venv ] || python3 -m venv .venv
PY=.venv/bin/python

echo "== PyTorch con CUDA 12.8 (RTX serie 50) =="
uv pip install --python $PY torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo "== Proyecto y extras =="
uv pip install --python $PY -e ".[segment,public,dev]"

echo "== Verificación =="
$PY -c "import torch,timm,ultralytics; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'sin GPU', '| timm', timm.__version__, '| ultralytics', ultralytics.__version__)"
