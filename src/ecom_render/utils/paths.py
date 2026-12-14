"""Portable, environment-overridable repository, font, model, data, and output path helpers.

Avoids hardcoded user home directories or internal storage buckets while allowing GPU servers
to point at local NVMe caches via standard environment variables:
  - `ECOM_FONTS_DIR`: custom CJK/Latin font directory (default: `<repo>/assets/fonts`)
  - `ECOM_MODEL_ROOT`: local pretrained model cache root (default: `./models`)
  - `ECOM_DATA_ROOT`: local datasets / manifests root (default: `./data`)
  - `ECOM_OUTPUT_ROOT`: local experiment / inference outputs root (default: `./outputs`)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List


REPO_ROOT: Path = Path(__file__).resolve().parents[3]


def get_fonts_dir() -> Path:
    env_dir = os.environ.get("ECOM_FONTS_DIR", "").strip()
    return Path(env_dir) if env_dir else (REPO_ROOT / "assets" / "fonts")


def get_model_root() -> Path:
    return Path(os.environ.get("ECOM_MODEL_ROOT", "./models"))


def get_data_root() -> Path:
    return Path(os.environ.get("ECOM_DATA_ROOT", "./data"))


def get_output_root() -> Path:
    return Path(os.environ.get("ECOM_OUTPUT_ROOT", "./outputs"))


def default_model_path(rel_path: str) -> str:
    return str(get_model_root() / rel_path)


def default_data_path(rel_path: str) -> str:
    return str(get_data_root() / rel_path)


def default_output_path(rel_path: str) -> str:
    return str(get_output_root() / rel_path)


def default_zh_font_candidates() -> List[str]:
    fdir = get_fonts_dir()
    return [
        str(fdir / "SourceHanSansSC-Bold.otf"),
        str(fdir / "zh_sans_bold.ttc"),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
    ]
