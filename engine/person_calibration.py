import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROFILE_FILES = {
    "new_person_reference_v1": (
        "outputs/new_person_calibration/person_calibration_v1.json"
    )
}


class CalibrationError(RuntimeError):
    pass


def load_person_calibration(profile_id="new_person_reference_v1"):
    relative_path = PROFILE_FILES.get(profile_id)

    if relative_path is None:
        raise CalibrationError(
            f"معايرة غير معروفة: {profile_id}"
        )

    profile_path = PROJECT_ROOT / relative_path

    if not profile_path.is_file():
        raise CalibrationError(
            f"ملف المعايرة غير موجود: {profile_path}"
        )

    try:
        with profile_path.open("r", encoding="utf-8") as file:
            profile = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationError(
            f"تعذرت قراءة ملف المعايرة: {exc}"
        ) from exc

    if profile.get("profile_id") != profile_id:
        raise CalibrationError("معرّف الملف لا يطابق المعرّف المطلوب.")

    templates = profile.get("reference_templates", [])
    landmarks = profile.get("static_reference", {}).get(
        "landmarks", []
    )

    if len(templates) != 6:
        raise CalibrationError("عدد قوالب الفم غير متوقع.")

    if len(landmarks) != 468:
        raise CalibrationError("شبكة الوجه الثابت غير مكتملة.")

    if len(profile.get("lip_masks", [])) != 6:
        raise CalibrationError("قائمة أقنعة الشفاه غير مكتملة.")

    return profile


def resolve_calibration_asset(profile, relative_path):
    if not isinstance(relative_path, str) or not relative_path:
        raise CalibrationError("مسار الأصل غير صالح.")

    asset_path = (PROJECT_ROOT / relative_path).resolve()

    try:
        asset_path.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise CalibrationError(
            "مسار الأصل خارج مجلد المشروع."
        ) from exc

    if not asset_path.is_file():
        raise CalibrationError(
            f"الأصل غير موجود: {asset_path}"
        )

    return asset_path


def get_calibration_assets(profile):
    paths = []

    static = profile["static_reference"]
    paths.append(static["image"])
    paths.append(static["mesh_file"])
    paths.extend(profile["lip_masks"])
    paths.extend(profile["source_mesh_files"])

    return [
        resolve_calibration_asset(profile, path)
        for path in paths
    ]
