#!/usr/bin/env python3
"""移除 coin11-tb 脚本里的 torch / easyocr，OCR 改用 ddddocr。

为什么需要这个脚本
------------------
上游 utils.py 在模块顶层 `import torch` 并构造 `easyocr.Reader(...)`，所有任务脚本
只要 `from utils import ...` 就会加载 torch 模型（约 540 MB 内存 / 56 线程）。上游
不会去掉这段，所以每次同步上游后都要重新应用本改造。

设计要点
--------
- 幂等：已改造过的文件直接跳过，可安全重复执行；
- 基于函数边界替换，不依赖上游 OCR 函数的具体实现细节；
- 改造失败（例如上游重写了相关代码）时以非零退出，让 workflow 标红报警，
  避免悄悄带着 torch 推上去。

由 .github/workflows/sync-upstream.yml 在上游同步后调用。
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UTILS = ROOT / "utils.py"
REQUIREMENTS = ROOT / "requirements.txt"

HELPERS = '''
# OCR 统一走 ddddocr（ONNXRuntime，不依赖 torch），由 sync-upstream 自动注入。
# 懒加载：不调用 OCR 的脚本完全不付出模型加载成本。
_ddddocr_recognizer = None
_ddddocr_detector = None


def _get_ddddocr():
    global _ddddocr_recognizer
    if _ddddocr_recognizer is None:
        _ddddocr_recognizer = ddddocr.DdddOcr(show_ad=False)
    return _ddddocr_recognizer


def _get_ddddocr_det():
    global _ddddocr_detector
    if _ddddocr_detector is None:
        _ddddocr_detector = ddddocr.DdddOcr(det=True, show_ad=False)
    return _ddddocr_detector


def _to_ocr_bytes(image):
    """把 PIL.Image / numpy.ndarray / bytes 统一转成 ddddocr 可识别的 PNG bytes。"""
    if isinstance(image, bytes):
        return image
    if isinstance(image, Image.Image):
        image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    if isinstance(image, np.ndarray):
        ok, encoded = cv2.imencode(".png", image)
        if ok:
            return encoded.tobytes()
    raise TypeError(f"不支持的 OCR 输入类型: {type(image).__name__}")
'''

NEW_EASY_OCR = '''def easy_ocr(image):
    """识别整图文字（内部使用 ddddocr，不依赖 torch）"""
    return _get_ddddocr().classification(_to_ocr_bytes(image))
'''

NEW_FIND_TEXT = '''def find_text_by_easyocr(screenshot, target_text):
    """按文字内容找中心点（内部使用 ddddocr，不依赖 torch）"""
    data = _to_ocr_bytes(screenshot)
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    for x1, y1, x2, y2 in _get_ddddocr_det().detection(data):
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        crop = image[max(0, y1):y2, max(0, x1):x2]
        if crop.size == 0:
            continue
        ok, encoded = cv2.imencode(".png", crop)
        if not ok:
            continue
        if target_text in _get_ddddocr().classification(encoded.tobytes()):
            return ((x1 + x2) // 2, (y1 + y2) // 2)
    return None
'''

# torch 版本打印块（4 行 print + if/else）在去掉 import 后也必须一起去掉，
# 否则 NameError: torch is not defined。用行级匹配，容忍缩进差异。
_VERSION_PRINT_RE = re.compile(
    r"(?m)^[ \t]*print\([\"']PyTorch 版本.*\n"
    r"(?:[ \t]*print\([\"']CUDA 是否可用.*\n)?"
    r"(?:[ \t]*if hasattr\(torch\.backends, [\"']mps[\"']\):\n"
    r"[ \t]*print\([\"']MPS 是否可用.*\n"
    r"[ \t]*else:\n"
    r"[ \t]*print\([\"']MPS 不受支持.*\n)?"
)


def _replace_function(src: str, name: str, new_src: str) -> tuple[str, bool]:
    """用 new_src 替换顶层函数 name 的整个定义；找不到返回 (src, False)。

    结束位置停在「下一个顶格的非空行」——顶格注释归属下一个代码块，不能连它一起删，
    否则上游写在函数之间的注释（如 `# 判断一个字符是否为中文字符`）会丢失。
    """
    lines = src.splitlines(keepends=True)
    start = None
    for i, line in enumerate(lines):
        if re.match(rf"^def {re.escape(name)}\s*\(", line):
            start = i
            break
    if start is None:
        return src, False
    end = len(lines)
    for j in range(start + 1, len(lines)):
        stripped = lines[j].strip()
        if not stripped or lines[j][0] in (" ", "\t"):
            continue  # 空行 / 函数体缩进行
        end = j
        break
    return "".join(lines[:start] + [new_src.rstrip("\n") + "\n\n\n"] + lines[end:]), True


BLOCKED = {"torch", "easyocr", "torchvision", "torchaudio"}
_BLOCKED_REQUIREMENT = re.compile(
    r"^\s*(?:" + "|".join(sorted(BLOCKED)) + r")(?=[\s<>=!~@;\[(]|$)", re.I
)


def _code_names(src: str, filename: str) -> set[str]:
    """解析 AST，返回代码里真正引用的标识符名（忽略注释与字符串里的同名词）。

    用字符串 grep 会误伤 docstring（如「不依赖 torch」），也会漏掉 `getattr(torch, ...)`
    这类间接引用；AST 两者都能正确处理。
    """
    tree = ast.parse(src, filename=filename)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            names.add(node.value.id)
        elif isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def strip_utils() -> bool:
    src = UTILS.read_text(encoding="utf-8")
    if "_get_ddddocr" in src and not (_code_names(src, UTILS.name) & {"easyocr", "easyocr_reader", "torch"}):
        return False  # 已改造

    original = src
    # 1) 去掉顶层 torch / easyocr 的 import 与 Reader 初始化
    src = re.sub(r"(?m)^import torch[ \t]*(?:#[^\n]*)?$\n?", "", src)
    src = re.sub(r"(?m)^import easyocr[ \t]*(?:#[^\n]*)?$\n?", "", src)
    src = re.sub(r"(?m)^[ \t]*easyocr_reader\s*=\s*easyocr\.Reader\([^\n]*\n", "", src)
    src = _VERSION_PRINT_RE.sub("", src)

    # 2) 保证 ddddocr / cv2 / numpy / PIL 可用（上游一直有，缺失时补）
    if not re.search(r"(?m)^[ \t]*import ddddocr[ \t]*$", src):
        src = re.sub(r"(?m)^(import cv2[ \t]*\n)", r"\1import ddddocr\n", src, count=1)
    if "from PIL import Image" not in src:
        src = re.sub(r"(?m)^(import numpy as np[ \t]*\n)", r"\1from PIL import Image\n", src, count=1)

    # 3) 注入 helper（放在 PIL import 之后；已有则跳过）
    if "_get_ddddocr" not in src:
        anchor = "from PIL import Image\n"
        if anchor not in src:
            raise RuntimeError("utils.py 里找不到 'from PIL import Image'，无法注入 OCR helper")
        src = src.replace(anchor, anchor + HELPERS, 1)

    # 4) 替换两个 OCR 封装函数（存在才替换）
    src, _ = _replace_function(src, "easy_ocr", NEW_EASY_OCR)
    src, _ = _replace_function(src, "find_text_by_easyocr", NEW_FIND_TEXT)

    if src == original:
        return False
    UTILS.write_text(src, encoding="utf-8")
    return True


def strip_requirements() -> bool:
    if not REQUIREMENTS.is_file():
        return False
    lines = REQUIREMENTS.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [ln for ln in lines if not _BLOCKED_REQUIREMENT.match(ln)]
    if len(kept) == len(lines):
        return False
    REQUIREMENTS.write_text("".join(kept), encoding="utf-8")
    return True


def verify() -> None:
    # 即使没有上游更新或 utils.py 已改造，也检查实际要推送的文件。
    for path in ROOT.glob("*.py"):
        names = _code_names(path.read_text(encoding="utf-8-sig"), path.name)
        leftovers = names & (BLOCKED | {"easyocr_reader"})
        if leftovers:
            raise RuntimeError(f"{path.name} 仍引用 {sorted(leftovers)}")
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        if _BLOCKED_REQUIREMENT.match(line):
            raise RuntimeError(f"requirements.txt 仍声明 {line}")


def main() -> int:
    try:
        changed = [strip_utils(), strip_requirements()]
        verify()
    except Exception as exc:  # noqa: BLE001 - 失败必须让 CI 标红
        print(f"[strip-torch] 失败: {exc}", file=sys.stderr)
        return 1
    print("[strip-torch] 已修改" if any(changed) else "[strip-torch] 已是目标状态，无改动")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
