"""准备 JobFlowAgent 便携发行包。

该脚本负责把源码中的配置模板、示例文件、启动脚本和说明同步到
`dist/JobFlowAgent`，并可选生成 zip。这样 PyInstaller 重打包后不需要手工复制。
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = PROJECT_ROOT / "dist" / "JobFlowAgent"
ZIP_PATH = PROJECT_ROOT / "dist" / "JobFlowAgent_Portable_Windows_x64.zip"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", action="store_true", help="同步后生成 zip 压缩包")
    parser.add_argument(
        "--clean-data",
        action="store_true",
        help="清空发行包内的 outputs 和 data/chroma 测试数据",
    )
    args = parser.parse_args()

    if not (PACKAGE_DIR / "JobFlowAgent.exe").exists():
        raise FileNotFoundError("请先运行 PyInstaller 生成 dist/JobFlowAgent/JobFlowAgent.exe")

    sync_portable_files()
    if args.clean_data:
        clean_runtime_data()
    if args.zip:
        create_zip()

    print(f"Portable package ready: {PACKAGE_DIR}")
    if args.zip:
        print(f"Portable zip ready: {ZIP_PATH}")


def sync_portable_files() -> None:
    """同步便携包运行必需文件。"""

    copy_file(".env.example", PACKAGE_DIR / ".env.example")
    if not (PACKAGE_DIR / ".env").exists():
        copy_file(".env.example", PACKAGE_DIR / ".env")
    copy_file("PORTABLE_README.md", PACKAGE_DIR / "PORTABLE_README.md")
    copy_file("Start-Local.bat", PACKAGE_DIR / "Start-Local.bat")
    copy_file("Start-LAN.bat", PACKAGE_DIR / "Start-LAN.bat")

    copy_tree(PROJECT_ROOT / "examples", PACKAGE_DIR / "examples")
    ensure_keep(PACKAGE_DIR / "data" / "chroma")
    ensure_keep(PACKAGE_DIR / "outputs")


def clean_runtime_data() -> None:
    """清理验证产生的数据，保留目录结构。"""

    for folder in [
        PACKAGE_DIR / "outputs",
        PACKAGE_DIR / "data" / "chroma",
        PACKAGE_DIR / "logs",
    ]:
        folder.mkdir(parents=True, exist_ok=True)
        assert_safe_child(folder)
        for child in folder.iterdir():
            if child.name == ".gitkeep":
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        ensure_keep(folder)

    data_dir = PACKAGE_DIR / "data"
    for checkpoint in data_dir.glob("checkpoints.sqlite3*"):
        assert_safe_child(checkpoint)
        checkpoint.unlink()


def create_zip() -> None:
    """生成不包含本机密钥和求职数据的可分发 zip。"""

    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists():
        assert_safe_child(ZIP_PATH)
        ZIP_PATH.unlink()

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in PACKAGE_DIR.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(PACKAGE_DIR)
            if _exclude_from_release_zip(relative):
                continue
            archive.write(path, Path(PACKAGE_DIR.name) / relative)

        # 首次启动可直接使用默认配置，但绝不复制本机已经保存的 .env。
        archive.write(
            PACKAGE_DIR / ".env.example",
            Path(PACKAGE_DIR.name) / ".env",
        )


def _exclude_from_release_zip(relative: Path) -> bool:
    """排除密钥、个人求职数据和二进制替换备份。"""

    if relative == Path(".env"):
        return True
    if any(part.endswith(".previous") for part in relative.parts):
        return True
    if relative.parts and relative.parts[0] in {"data", "logs", "outputs"}:
        return relative.name != ".gitkeep"
    return False


def copy_file(relative_source: str, target: Path) -> None:
    """复制单文件。"""

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT_ROOT / relative_source, target)


def copy_tree(source: Path, target: Path) -> None:
    """复制目录，先清理目标目录。"""

    assert_safe_child(target)
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)


def ensure_keep(folder: Path) -> None:
    """确保空目录在发行包中可见。"""

    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".gitkeep").touch()


def assert_safe_child(path: Path) -> None:
    """防止脚本误删项目外部路径。"""

    resolved = path.resolve()
    package = PACKAGE_DIR.resolve()
    if not str(resolved).lower().startswith(str(package).lower()):
        raise RuntimeError(f"Unsafe path: {resolved}")


if __name__ == "__main__":
    main()
