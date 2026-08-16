# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_all, collect_submodules


block_cipher = None

packages = [
    "gradio",
    "gradio_client",
    "groovy",
    "chromadb",
    "langgraph",
    "aiosqlite",
    "sqlite_vec",
    "langchain_core",
    "openai",
    "pypdf",
    "bs4",
    "dotenv",
    "requests",
    "safehttpx",
    "fastapi",
    "starlette",
    "uvicorn",
    "pydantic_settings",
]

excluded_module_prefixes = (
    "IPython",
    "matplotlib",
    "numba",
    "llvmlite",
    "onnx",
    "onnxruntime",
    "pytest",
    "scipy",
    "sentence_transformers",
    "sklearn",
    "tensorflow",
    "tokenizers",
    "torch",
    "transformers",
    "chromadb.test",
    "numpy.tests",
    "pandas.tests",
)

excluded_data_fragments = (
    ".pytest_cache",
    "__pycache__",
    "\\test\\",
    "\\tests\\",
    "/test/",
    "/tests/",
)


def _keep_module(module_name):
    return not module_name.startswith(excluded_module_prefixes)


def _keep_data(item):
    source = str(item[0])
    if source.endswith(".map"):
        return False
    return not any(fragment in source for fragment in excluded_data_fragments)

datas = [
    (".env.example", "."),
    ("README.md", "."),
    ("examples", "examples"),
    ("data/chroma/.gitkeep", "data/chroma"),
    ("outputs/.gitkeep", "outputs"),
]
binaries = []
hiddenimports = []

for package in packages:
    package_datas, package_binaries, package_hiddenimports = collect_all(package)
    datas += [item for item in package_datas if _keep_data(item)]
    binaries += package_binaries
    hiddenimports += [item for item in package_hiddenimports if _keep_module(item)]

hiddenimports += collect_submodules("job_agent")

a = Analysis(
    ["app.py"],
    pathex=["src"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "matplotlib",
        "numba",
        "llvmlite",
        "notebook",
        "onnx",
        "onnxruntime",
        "pytest",
        "scipy",
        "sentence_transformers",
        "sklearn",
        "tensorflow",
        "tokenizers",
        "tkinter",
        "torch",
        "transformers",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="JobFlowAgent",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="JobFlowAgent",
)
