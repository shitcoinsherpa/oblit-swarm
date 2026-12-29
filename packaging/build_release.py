#!/usr/bin/env python3
"""Single-command clean release builder for OBLITERATUS Swarm.

Produces:
  - Secret-scanned source wheel (oblit_swarm-0.2.0-py3-none-any.whl)
  - Debian/Ubuntu native package (oblit-swarm_0.2.0_amd64.deb) with .oblit MIME + desktop launcher
  - Windows x64 Inno Setup installer script + optional compiled Setup .exe (native Windows CUDA via uv, no WSL2)
  - SHA256SUMS manifest covering every artifact
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SECRET_PATTERNS = [
    ("hf_token", re.compile(rb"hf_[A-Za-z0-9]{20,}")),
    ("github_pat", re.compile(rb"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("aws_key", re.compile(rb"AKIA[0-9A-Z]{16}")),
    ("private_key", re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |)PRIVATE KEY-----")),
]

WINDOWS_LAUNCHER_PS1 = r"""$ErrorActionPreference = "Stop"
$AppRoot = Join-Path $env:LOCALAPPDATA "OBLITERATUS-Swarm"
$Wheel = Get-ChildItem -Path $PSScriptRoot -Filter "oblit_swarm-*.whl" | Select-Object -First 1
if (-not $Wheel) {
    throw "oblit_swarm wheel not found in $PSScriptRoot"
}

if ($env:OBLIT_PYTHON -and (Test-Path $env:OBLIT_PYTHON)) {
    $VenvPy = $env:OBLIT_PYTHON
} else {
    $VenvPy = Join-Path $AppRoot "venv\Scripts\python.exe"
    $StampFile = Join-Path $AppRoot ".wheel.sha256"
    $WheelHash = (Get-FileHash -Algorithm SHA256 -Path $Wheel.FullName).Hash.ToLowerInvariant()
    $InstalledHash = if (Test-Path $StampFile) { (Get-Content -Raw $StampFile).Trim().ToLowerInvariant() } else { "" }

    if (-not (Test-Path $VenvPy)) {
        New-Item -ItemType Directory -Force -Path $AppRoot | Out-Null
        $Uv = Get-Command uv -ErrorAction SilentlyContinue
        if (-not $Uv) {
            throw "uv is required to provision the isolated Python runtime. Install it via 'winget install astral-sh.uv' and retry."
        }
        & uv venv (Join-Path $AppRoot "venv") --python 3.12
        $TorchIdx = "https://download.pytorch.org/whl/cpu"
        $TorchPkg = "torch==2.14.1+cpu"
        $NvSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if ($NvSmi) {
            try {
                $CapRaw = (& nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null | Select-Object -First 1)
                if ($CapRaw) {
                    $Cap = [double]($CapRaw.Trim())
                    if ($Cap -ge 10.0) {
                        $TorchIdx = "https://download.pytorch.org/whl/cu130"
                        $TorchPkg = "torch==2.14.1+cu130"
                    } else {
                        $TorchIdx = "https://download.pytorch.org/whl/cu126"
                        $TorchPkg = "torch==2.14.1+cu126"
                    }
                }
            } catch {
                $TorchIdx = "https://download.pytorch.org/whl/cu126"
                $TorchPkg = "torch==2.14.1+cu126"
            }
        }
        & uv pip install --python $VenvPy --index-url $TorchIdx $TorchPkg
        & uv pip install --python $VenvPy $Wheel.FullName "transformers==5.27.0" "accelerate==1.16.0" "safetensors==0.8.0" "numpy==2.5.5"
        # Strip upstream test modules (prevents test fixture credentials from ever shipping on disk).
        $SitePkgs = Join-Path $AppRoot "venv\Lib\site-packages"
        Get-ChildItem -Path $SitePkgs -Directory -Filter "tests" -Recurse -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
        Set-Content -Path $StampFile -Value $WheelHash
    } elseif ($InstalledHash -ne $WheelHash) {
        $Uv = Get-Command uv -ErrorAction SilentlyContinue
        if ($Uv) {
            & uv pip install --python $VenvPy --reinstall-package oblit-swarm --no-deps $Wheel.FullName
        } else {
            & $VenvPy -m pip install --force-reinstall --no-deps $Wheel.FullName
        }
        Set-Content -Path $StampFile -Value $WheelHash
    }
}

if ($args.Count -eq 0) {
    & $VenvPy -m oblit_swarm.cli gui
} elseif ($args[0] -like "*.oblit" -or $args[0] -like "*.json") {
    & $VenvPy -m oblit_swarm.cli gui @args
} else {
    & $VenvPy -m oblit_swarm.cli @args
}
exit $LASTEXITCODE
"""

WINDOWS_ISS_TEMPLATE = r'''[Setup]
AppName=OBLITERATUS Swarm
AppVersion={version}
DefaultDirName={{autopf}}\OBLITERATUS-Swarm
DefaultGroupName=OBLITERATUS Swarm
OutputDir={out_dir}
OutputBaseFilename=OBLITERATUS-Swarm-Setup-x64
Compression=lzma2
SolidCompression=yes
PrivilegesRequired=lowest
ChangesAssociations=yes
LicenseFile={license_file}

[Files]
Source: "{stage_dir}\*"; DestDir: "{{app}}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{{group}}\OBLITERATUS Swarm"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{{app}}\launch-oblit.ps1"""

[Registry]
Root: HKCU; Subkey: "Software\Classes\.oblit"; ValueType: string; ValueData: "OblitStudyFile"; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\OblitStudyFile"; ValueType: string; ValueData: "OBLITERATUS Swarm Study"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\OblitStudyFile\shell\open\command"; ValueType: string; ValueData: "powershell.exe -NoProfile -ExecutionPolicy Bypass -File ""{{app}}\launch-oblit.ps1"" ""%1"""
'''

LINUX_LAUNCHER_SH = """#!/bin/sh
set -eu
APP_ROOT="${XDG_DATA_HOME:-$HOME/.local/share}/oblit-swarm"
WHEEL_DIR="/usr/share/oblit-swarm"
WHEEL="$(ls "$WHEEL_DIR"/oblit_swarm-*.whl | head -n 1)"

if [ -n "${OBLIT_PYTHON:-}" ] && [ -x "$OBLIT_PYTHON" ]; then
    VENV_PY="$OBLIT_PYTHON"
elif [ -x "/opt/ml/bin/python" ] && /opt/ml/bin/python -c "import oblit_swarm" >/dev/null 2>&1; then
    VENV_PY="/opt/ml/bin/python"
else
    VENV_PY="$APP_ROOT/venv/bin/python"
    STAMP_FILE="$APP_ROOT/.wheel.sha256"
    WHEEL_HASH="$(sha256sum "$WHEEL" | awk '{print $1}')"
    INSTALLED_HASH="$(cat "$STAMP_FILE" 2>/dev/null || true)"
    if [ ! -x "$VENV_PY" ]; then
        mkdir -p "$APP_ROOT"
        if ! command -v uv >/dev/null 2>&1; then
            echo "Error: uv is required to provision the isolated compute runtime (https://docs.astral.sh/uv/)." >&2
            exit 1
        fi
        uv venv "$APP_ROOT/venv" --python 3.12
        TORCH_IDX="https://download.pytorch.org/whl/cpu"
        TORCH_PKG="torch==2.14.1+cpu"
        if command -v nvidia-smi >/dev/null 2>&1; then
            CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | cut -d. -f1 || true)"
            if [ -n "$CAP" ] && [ "$CAP" -ge 10 ] 2>/dev/null; then
                TORCH_IDX="https://download.pytorch.org/whl/cu130"
                TORCH_PKG="torch==2.14.1+cu130"
            else
                TORCH_IDX="https://download.pytorch.org/whl/cu126"
                TORCH_PKG="torch==2.14.1+cu126"
            fi
        fi
        uv pip install --python "$VENV_PY" --index-url "$TORCH_IDX" "$TORCH_PKG"
        uv pip install --python "$VENV_PY" "$WHEEL" "transformers==5.27.0" "accelerate==1.16.0" "safetensors==0.8.0" "numpy==2.5.5"
        find "$APP_ROOT/venv" -type d -name tests -path '*/site-packages/*' -exec rm -rf {} + 2>/dev/null || true
        printf '%s\n' "$WHEEL_HASH" > "$STAMP_FILE"
    elif [ "$INSTALLED_HASH" != "$WHEEL_HASH" ]; then
        if command -v uv >/dev/null 2>&1; then
            uv pip install --python "$VENV_PY" --reinstall-package oblit-swarm --no-deps "$WHEEL"
        else
            "$VENV_PY" -m pip install --force-reinstall --no-deps "$WHEEL"
        fi
        printf '%s\n' "$WHEEL_HASH" > "$STAMP_FILE"
    fi
fi

case "${1:-}" in
    ""|*.oblit|*.json)
        exec "$VENV_PY" -m oblit_swarm.cli gui "$@"
        ;;
    *)
        exec "$VENV_PY" -m oblit_swarm.cli "$@"
        ;;
esac
"""

LINUX_MIME_XML = """<?xml version="1.0" encoding="UTF-8"?>
<mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">
  <mime-type type="application/x-oblit-study">
    <comment>OBLITERATUS Swarm Study</comment>
    <glob pattern="*.oblit"/>
  </mime-type>
</mime-info>
"""

LINUX_DESKTOP = """[Desktop Entry]
Type=Application
Name=OBLITERATUS Swarm
Comment=Open signed .oblit distributed LLM research studies
Exec=/usr/bin/oblit-swarm %f
MimeType=application/x-oblit-study;
Terminal=false
Categories=Science;Development;
"""


def scan_tree_for_secrets(root: Path) -> list[str]:
    """Fail build if any credential pattern appears in staged files."""
    findings: list[str] = []
    for p in root.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts or p.stat().st_size > 20 * 1024 * 1024:
            continue
        if p.name == "build_release.py":
            continue
        data = p.read_bytes()
        for label, pat in SECRET_PATTERNS:
            if pat.search(data):
                findings.append(f"{label} in {p}")
    return findings


def sha256_hex(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def build_wheel(repo_root: Path, out_dir: Path, python_bin: str) -> Path:
    cmd = [python_bin, "-m", "pip", "wheel", "--no-deps", "-w", str(out_dir), str(repo_root)]
    uv_bin = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    if Path(uv_bin).exists():
        cmd = [uv_bin, "build", "--wheel", "--out-dir", str(out_dir), str(repo_root)]
    subprocess.run(cmd, check=True)
    wheels = sorted(out_dir.glob("oblit_swarm-*.whl"))
    if not wheels:
        raise RuntimeError("wheel build produced no artifact")
    return wheels[-1]


def build_deb(wheel: Path, out_dir: Path, version: str, *, repo_root: Path | None = None) -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        pkg = Path(tmp) / f"oblit-swarm_{version}_amd64"
        (pkg / "DEBIAN").mkdir(parents=True)
        (pkg / "usr/bin").mkdir(parents=True)
        (pkg / "usr/share/oblit-swarm").mkdir(parents=True)
        (pkg / "usr/share/doc/oblit-swarm").mkdir(parents=True)
        (pkg / "usr/share/applications").mkdir(parents=True)
        (pkg / "usr/share/mime/packages").mkdir(parents=True)

        shutil.copy2(wheel, pkg / "usr/share/oblit-swarm" / wheel.name)
        if repo_root is not None:
            for src_name, dst_name in (("LICENSE", "copyright"), ("NOTICE", "NOTICE")):
                src_doc = repo_root / src_name
                if src_doc.is_file():
                    shutil.copy2(src_doc, pkg / "usr/share/doc/oblit-swarm" / dst_name)
        launcher = pkg / "usr/bin/oblit-swarm"
        launcher.write_text(LINUX_LAUNCHER_SH, encoding="utf-8")
        os.chmod(launcher, 0o755)
        (pkg / "usr/share/mime/packages/oblit-swarm.xml").write_text(LINUX_MIME_XML, encoding="utf-8")
        (pkg / "usr/share/applications/oblit-swarm.desktop").write_text(LINUX_DESKTOP, encoding="utf-8")
        (pkg / "DEBIAN/control").write_text(
            f"Package: oblit-swarm\nVersion: {version}\nSection: science\nPriority: optional\n"
            "Architecture: amd64\nMaintainer: oblit-swarm Maintainers <44278268+shitcoinsherpa@users.noreply.github.com>\n"
            "Description: OBLITERATUS Swarm researcher client and organizer\n",
            encoding="utf-8",
        )
        postinst = pkg / "DEBIAN/postinst"
        postinst.write_text(
            "#!/bin/sh\nset -e\ncommand -v update-mime-database >/dev/null 2>&1 && update-mime-database /usr/share/mime || true\n"
            "command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database /usr/share/applications || true\n",
            encoding="utf-8",
        )
        os.chmod(postinst, 0o755)

        deb_path = out_dir / f"oblit-swarm_{version}_amd64.deb"
        subprocess.run(["dpkg-deb", "--build", "--root-owner-group", str(pkg), str(deb_path)], check=True)
        return deb_path


def _win_path(path: Path) -> str:
    try:
        return subprocess.check_output(["wslpath", "-w", str(path)], text=True).strip()
    except Exception:
        return str(path)


def stage_windows_installer(
    wheel: Path, out_dir: Path, version: str, *, repo_root: Path | None = None, iscc: Path | None = None
) -> list[Path]:
    stage = out_dir / "windows-stage"
    stage.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wheel, stage / wheel.name)
    (stage / "launch-oblit.ps1").write_text(WINDOWS_LAUNCHER_PS1, encoding="utf-8")
    lic_path = stage / "LICENSE"
    if repo_root is not None and (repo_root / "LICENSE").is_file():
        shutil.copy2(repo_root / "LICENSE", lic_path)
    else:
        lic_path.write_text("GNU AGPL-3.0-or-later\n", encoding="utf-8")
    if repo_root is not None and (repo_root / "NOTICE").is_file():
        shutil.copy2(repo_root / "NOTICE", stage / "NOTICE")
    iss = out_dir / "oblit-swarm-windows.iss"
    iss.write_text(
        WINDOWS_ISS_TEMPLATE.format(
            version=version,
            out_dir=_win_path(out_dir) if iscc else str(out_dir),
            stage_dir=_win_path(stage) if iscc else str(stage),
            license_file=_win_path(lic_path) if iscc else str(lic_path),
        ),
        encoding="utf-8",
    )
    produced = [iss]
    if iscc and iscc.is_file():
        subprocess.run([str(iscc), "/Q", _win_path(iss)], stdin=subprocess.DEVNULL, check=True)
        exe = out_dir / "OBLITERATUS-Swarm-Setup-x64.exe"
        if not exe.is_file():
            raise RuntimeError("ISCC completed without producing OBLITERATUS-Swarm-Setup-x64.exe")
        produced.append(exe)
    return produced


def main() -> int:
    parser = argparse.ArgumentParser(description="Build clean OBLITERATUS Swarm release artifacts")
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--out", required=True)
    parser.add_argument("--version", default="0.2.0")
    parser.add_argument("--oblit", default=None, help="Optional signed .oblit study to bundle")
    parser.add_argument("--iscc", default=None, help="Optional path to Inno Setup ISCC.exe to compile Windows Setup")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Gate 1: secret scan source tree before building anything.
    findings = scan_tree_for_secrets(repo / "src")
    if findings:
        raise SystemExit(f"SECRET SCAN FAILED:\n" + "\n".join(findings))

    wheel = build_wheel(repo, out, sys.executable)
    deb = build_deb(wheel, out, args.version, repo_root=repo)
    win_artifacts = stage_windows_installer(
        wheel, out, args.version, repo_root=repo, iscc=Path(args.iscc) if args.iscc else None
    )

    artifacts = [wheel, deb, *win_artifacts]
    if args.oblit:
        ob = Path(args.oblit)
        dst = out / ob.name
        shutil.copy2(ob, dst)
        artifacts.append(dst)

    # Gate 2: scan staged artifacts too.
    stage_findings = scan_tree_for_secrets(out)
    if stage_findings:
        raise SystemExit(f"STAGED ARTIFACT SECRET SCAN FAILED:\n" + "\n".join(stage_findings))

    sums = [f"{sha256_hex(p)}  {p.name}" for p in artifacts]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print("Built release artifacts:")
    for line in sums:
        print(" ", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
