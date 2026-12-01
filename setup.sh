#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "======================================"
echo " My AI Avatar Studio - Termux Setup"
echo "======================================"

fail() {
    echo "[خطأ] $1" >&2
    exit 1
}

for cmd in python git; do
    command -v "$cmd" >/dev/null 2>&1 || fail "الأداة غير موجودة: $cmd"
done

echo "[1/5] فحص Python..."
python --version

echo "[2/5] فحص المكتبات..."
python - <<'PY'
import importlib

required = {
    "numpy": "NumPy",
    "PIL": "Pillow",
    "onnxruntime": "ONNX Runtime",
}

missing = []
for module, label in required.items():
    try:
        imported = importlib.import_module(module)
        version = getattr(imported, "__version__", "متوفر")
        print(f"[جاهز] {label}: {version}")
    except Exception as exc:
        print(f"[ناقص] {label}: {exc}")
        missing.append(label)

if missing:
    raise SystemExit(
        "المكتبات الناقصة: " + ", ".join(missing)
        + ". ثبّتها بالطريقة المتوافقة مع Termux ثم أعد التشغيل."
    )
PY

echo "[3/5] فحص مستودع Face Mesh..."
SUBMODULE="$ROOT/tools/mediapipe-face-mesh-onnx"

if [ ! -d "$SUBMODULE/.git" ]; then
    git submodule update --init --recursive
fi

[ -d "$SUBMODULE/models" ] || fail "ملفات Face Mesh غير موجودة"

echo "[4/5] تنزيل والتحقق من النماذج..."
python "$ROOT/scripts/download_face_mesh_models.py"

echo "[5/5] اختبار استيراد Face Mesh..."
PYTHONPATH="$SUBMODULE${PYTHONPATH:+:$PYTHONPATH}" python - <<'PY'
from models import BlazeFace, FaceMesh
print("[جاهز] BlazeFace")
print("[جاهز] FaceMesh")
PY

mkdir -p "$ROOT/outputs" "$ROOT/uploads"

echo
echo "======================================"
echo " اكتمل إعداد المشروع بنجاح"
echo "======================================"
