from pathlib import Path
from urllib.request import urlopen
from hashlib import sha256
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "tools" / "mediapipe-face-mesh-onnx" / "weights"

MODELS = {
    "face_detection_short_range.onnx": {
        "url": "https://github.com/yakhyo/mediapipe-face-mesh-onnx/releases/download/weights/face_detection_short_range.onnx",
        "sha256": "2f2689b040becf555706d2cb978d2f0e3296ea82413734fba9a856c66c5f2b17",
    },
    "face_mesh_Nx3x192x192.onnx": {
        "url": "https://github.com/yakhyo/mediapipe-face-mesh-onnx/releases/download/weights/face_mesh_Nx3x192x192.onnx",
        "sha256": "3ca77cf59c18e4da0eccb46695bf604683fa564253e3385892981a5c274fb10f",
    },
}

def file_hash(path):
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def validate_onnx(path):
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(
            str(path),
            providers=["CPUExecutionProvider"],
        )
        return bool(session.get_inputs() and session.get_outputs())
    except Exception as exc:
        print(f"فشل فحص ONNX: {path.name}: {exc}")
        return False

def download(name, info):
    target = WEIGHTS / name
    expected = info["sha256"]

    if target.exists():
        if file_hash(target) == expected and validate_onnx(target):
            print(f"[جاهز] {name}")
            return True
        print(f"[تنبيه] الملف الموجود غير مطابق، سيُعاد تنزيله: {name}")

    temp = target.with_name(target.name + ".part")

    try:
        print(f"[تنزيل] {name}")
        request = {"User-Agent": "My-AI-Avatar-Studio/1.0"}

        with urlopen(info["url"], timeout=60) as response:
            with temp.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)

        actual = file_hash(temp)
        if actual != expected:
            raise ValueError(
                f"SHA256 غير مطابق للملف {name}: {actual}"
            )

        if not validate_onnx(temp):
            raise ValueError(f"فشل التحقق من نموذج ONNX: {name}")

        os.replace(temp, target)
        print(f"[تم] {name}")
        return True

    except Exception as exc:
        print(f"[خطأ] {name}: {exc}")
        if temp.exists():
            temp.unlink()
        return False

def main():
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    results = [download(name, info) for name, info in MODELS.items()]

    if all(results):
        print("\nنجح التحقق من جميع نماذج Face Mesh.")
        return 0

    print("\nلم يكتمل إعداد جميع النماذج.")
    return 1

if __name__ == "__main__":
    sys.exit(main())
