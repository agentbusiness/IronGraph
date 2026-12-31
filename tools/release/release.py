#!/usr/bin/env python3
"""Local-only release driver. Builds never receive publication credentials."""
from __future__ import annotations

import argparse
import base64
import csv
import concurrent.futures
import email.parser
import fcntl
import fnmatch
import hashlib
import http.client
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
TARGETS = {
    "aarch64-apple-darwin": "darwin-arm64",
    "aarch64-unknown-linux-gnu": "linux-arm64-gnu",
    "x86_64-unknown-linux-gnu": "linux-x64-gnu",
}
MOBILE_TARGETS = ("aarch64-apple-ios", "aarch64-apple-ios-sim", "aarch64-linux-android")
NATIVE_TARGETS = (*TARGETS, *MOBILE_TARGETS)
NDK_VERSION = "29.0.14206865"
IOS_MINIMUM = "18.0"
ANDROID_API = "31"
C_API = {"irongraph_abi_version", "irongraph_package_version_v1",
         "irongraph_call_v1", "irongraph_buffer_free_v1"}
SECRETS = ("NPM_TOKEN", "MATURIN_PYPI_TOKEN", "CARGO_REGISTRY_TOKEN", "GITHUB_TOKEN")
CONFIG_KEYS = set(SECRETS) | {
    "IRONGRAPH_BINARY_REPO", "IRONGRAPH_RELEASE_REVIEWED",
    "IRONGRAPH_MANYLINUX_ARM64", "IRONGRAPH_MANYLINUX_AMD64",
    "MACOSX_DEPLOYMENT_TARGET",
    "ANDROID_HOME", "ANDROID_NDK_HOME",
    "IRONGRAPH_PRIVATE_AUDIT_PATTERN",
}
VERSION_RE = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)\Z")
PUBLIC_FILES = {"README.md", "LICENSE.txt", "THIRD_PARTY_NOTICES.txt"}
def private_audit_pattern(config=None):
    """Personal audit values belong in ignored local configuration, never source."""
    pattern = (config or {}).get("IRONGRAPH_PRIVATE_AUDIT_PATTERN", "")
    patterns = [rb"/(?:Users|home)/[^/\s]+/", rb"[A-Za-z]:\\Users\\[^\\\s]+\\",
                rb"/(?:private/)?var/folders/[^\s\x00]+"]
    if pattern:
        patterns.append(pattern.encode())
    for key in SECRETS:
        if value := (config or {}).get(key):
            secret = value.encode()
            patterns.extend(re.escape(encoded) for encoded in (secret, secret.hex().encode(), base64.b64encode(secret)))
    return re.compile(b"|".join(patterns), re.I)


PRIVATE_BYTES = private_audit_pattern()


class ReleaseError(Exception):
    pass


class RegistryPending(ReleaseError):
    """A read-only registry request can be retried without another upload."""


def release_config_path():
    local = ROOT / ".env.publish"
    if local.exists():
        return local
    common = Path(subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, text=True).strip())
    shared = common.parent / ".env.publish"
    return shared if common.name == ".git" and shared.exists() else local


def load_config(path: Path) -> dict[str, str]:
    """A dotenv file is data, never executable shell input."""
    result = {}
    if path.exists():
        if path.is_symlink() or path.stat().st_mode & 0o077:
            raise ReleaseError(f"{path.name}: require an ordinary file with mode 600 (chmod 600).")
        for number, line in enumerate(path.read_text().splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, separator, value = line.partition("=")
            if not separator or key not in CONFIG_KEYS:
                raise ReleaseError(f"{path.name}:{number}: unknown configuration key or invalid assignment.")
            value = value.strip()
            if value.startswith(('"', "'")):
                if len(value) < 2 or value[-1] != value[0]:
                    raise ReleaseError(f"{path.name}:{number}: unclosed quote.")
                value = value[1:-1]
            if key in result or any(c in value for c in ("\x00", "\r", "\n")):
                raise ReleaseError(f"{path.name}:{number}: duplicate key or invalid value.")
            result[key] = value
    for key in CONFIG_KEYS:
        if key in os.environ:
            result[key] = os.environ[key]
    for key, value in result.items():
        if any(c in value for c in ("\x00", "\r", "\n")) or key in SECRETS and any(ord(c) < 33 or ord(c) > 126 for c in value):
            raise ReleaseError(f"{key}: invalid characters in configuration value.")
    return result


def clean_env(extra=None):
    env = {k: v for k, v in os.environ.items()
           if not any(word in k.upper() for word in ("TOKEN", "PASSWORD", "SECRET", "CREDENTIAL"))
           and k not in {"NODE_OPTIONS", "NODE_PATH", "PYTHONPATH", "PYTHONHOME", "BASH_ENV", "ENV", "NPM_CONFIG_USERCONFIG",
                         "CARGO_TARGET_DIR", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "RUSTUP_TOOLCHAIN",
                         "IRONGRAPH_NATIVE_DIR", "NAPI_RS_NATIVE_LIBRARY_PATH", "DOCS_RS", "SDKROOT"}}
    env.update(extra or {})
    return env


def rust_environment(source, env=None):
    execution_env = clean_env(env)
    toolchain_file = Path(source) / "rust-toolchain.toml"
    if not toolchain_file.is_file():
        toolchain_file = ROOT / "rust-toolchain.toml"
    channel = execution_env.get("RUSTUP_TOOLCHAIN") or tomllib.loads(toolchain_file.read_text())["toolchain"]["channel"]
    # Homebrew cargo/rustc bypass rustup's directory overrides. Pin child tools
    # too, including Cargo invoked by npm and rustc invoked by Cargo/notices.
    compiler = Path(subprocess.check_output(["rustup", "which", "--toolchain", channel, "rustc"],
                                           env=clean_env(), text=True).strip())
    execution_env.update({"PATH": str(compiler.parent) + os.pathsep + execution_env.get("PATH", os.defpath),
                          "RUSTC": str(compiler), "RUSTUP_TOOLCHAIN": channel})
    return execution_env


def run(argv, cwd=ROOT, env=None, capture=False, noninteractive=False):
    command = [str(a) for a in argv]
    execution_env = rust_environment(cwd, env)
    print("Running " + " ".join(command[:5]), flush=True)
    result = subprocess.run(command, cwd=cwd, env=execution_env, text=True,
                            stdin=subprocess.DEVNULL if noninteractive else None,
                            stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.PIPE if capture else None)
    if result.returncode:
        # Captured output may contain registry diagnostics; don't print authentication material.
        if capture and not env:
            print((result.stderr or "")[-3000:], file=sys.stderr)
        raise ReleaseError(f"{command[0]} failed with exit {result.returncode}; retry the same staged version.")
    return result.stdout if capture else ""


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def current_version(root=ROOT):
    return tomllib.loads((root / "Cargo.toml").read_text())["package"]["version"]


def next_version(version, bump):
    match = VERSION_RE.fullmatch(version)
    if not match:
        raise ReleaseError("Version must be MAJOR.MINOR.PATCH with no leading zeroes.")
    values = list(map(int, match.groups()))
    index = {"major": 0, "minor": 1, "patch": 2}[bump]
    values[index] += 1
    values[index + 1:] = [0] * (2 - index)
    return ".".join(map(str, values))


def replace_one(text, pattern, replacement, label):
    updated, count = re.subn(pattern, replacement, text, flags=re.M)
    if count != 1:
        raise ReleaseError(f"{label}: expected one version anchor, found {count}.")
    return updated


def version_updates(root, version):
    """Calculate every edit before writing any; never edit by line range."""
    if not VERSION_RE.fullmatch(version):
        raise ReleaseError("Invalid release version.")
    files = {}
    manifests = [root / "Cargo.toml", *root.glob("crates/*/Cargo.toml"),
                 *root.glob("bindings/*/Cargo.toml")]
    own_names = set()
    for path in manifests:
        text = path.read_text()
        package = tomllib.loads(text)["package"]
        own_names.add(package["name"])
        files[path] = replace_one(text, r'^(version\s*=\s*)"[^"\n]+"',
                                  lambda m: m[1] + json.dumps(version), str(path))
    path = root / "bindings/python/pyproject.toml"
    files[path] = replace_one(path.read_text(), r'^(version\s*=\s*)"[^"\n]+"',
                              lambda m: m[1] + json.dumps(version), str(path))
    for path in [*root.glob("bindings/*/package.json"), *root.glob("bindings/node/npm/*/package.json"),
                 *root.glob("bindings/cli/npm/*/package.json"),
                 root / "web/package.json"]:
        data = read_json(path)
        data["version"] = version
        for name in data.get("optionalDependencies", {}):
            if name.startswith("@irongraph/"):
                data["optionalDependencies"][name] = version
        files[path] = json.dumps(data, indent=2) + "\n"
        lock = path.with_name("package-lock.json")
        if lock.exists():
            data = read_json(lock)
            data["version"] = version
            data["packages"][""]["version"] = version
            for name in data["packages"][""].get("optionalDependencies", {}):
                if name.startswith("@irongraph/"):
                    data["packages"][""]["optionalDependencies"][name] = version
            # Platform dependencies are unpublished at build time and intentionally optional.
            for name in list(data.get("packages", {})):
                if name.startswith("node_modules/@irongraph/"):
                    del data["packages"][name]
            files[lock] = json.dumps(data, indent=2) + "\n"
    for lock in (root / "Cargo.lock", root / "bindings/rust/Cargo.lock"):
        if lock.exists():
            sections = lock.read_text().split("[[package]]")
            for i, section in enumerate(sections[1:], 1):
                name = re.search(r'^name = "([^"]+)"', section, re.M)
                if name and name[1] in own_names and not re.search(r'^source = ', section, re.M):
                    sections[i] = replace_one(section, r'^(version = )"[^"\n]+"',
                                             lambda m: m[1] + json.dumps(version), str(lock))
            files[lock] = "[[package]]".join(sections)
    loader = root / "bindings/node/index.js"
    old = current_version(root)
    if loader.exists():
        files[loader] = loader.read_text().replace(f"'{old}'", f"'{version}'").replace(
            f"expected {old} but got", f"expected {version} but got")
    return files


def write_versions(root, version):
    updates = version_updates(root, version)
    for path, text in updates.items():
        path.write_text(text)
    return updates


def source_files(root=ROOT):
    output = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root)
    paths = sorted(set(output.decode().split("\0")) - {""})
    result = []
    for name in paths:
        path = Path(name)
        if any(part in {".git", ".unlazy", "node_modules", "target", "dist", "__pycache__"} for part in path.parts):
            continue
        if any(part.startswith(".env") and not part.endswith(".example") for part in path.parts):
            continue
        if path.suffix in {".whl", ".tgz", ".node", ".pyc"}:
            continue
        if path.parts[:3] == ("bindings", "cli", "npm") and "bin" in path.parts[3:]:
            continue
        if (root / path).is_symlink():
            raise ReleaseError(f"Source staging rejects symlinks: {name}")
        if (root / path).is_file():
            result.append(path)
    return result


def fingerprint(root=ROOT):
    digest = hashlib.sha256()
    for path in source_files(root):
        digest.update(str(path).encode() + b"\0" + (root / path).read_bytes())
    return digest.hexdigest()


def audit_source_privacy(root, config):
    pattern = private_audit_pattern(config)
    paths = source_files(root)
    for path in paths:
        data = (root / path).read_bytes()
        if path.as_posix() == "tools/release/tests/test_npm_privacy.py":
            data = data.replace(b"/home/" + b"private-owner/", b"/anonymous-fixture/")
        if pattern.search(path.as_posix().encode() + b"\0" + data):
            raise ReleaseError(f"Private data in release source: {path}")
    print(f"Source privacy checks passed: {len(paths)} files", flush=True)


def stage_source(destination, version, root=ROOT):
    destination.mkdir(parents=True)
    for path in source_files(root):
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / path, target)
    write_versions(destination, version)


def finish_staging(stage, state):
    if state.get("staged"):
        return
    source = stage / "source"
    partial = stage / "source.partial"
    if not source.exists():
        if partial.exists():
            if partial.is_symlink():
                raise ReleaseError("Refusing symlinked release staging directory.")
            shutil.rmtree(partial)  # Only this release's incomplete generated copy.
        stage_source(partial, state["version"])
        if fingerprint() != state["source_fingerprint"]:
            raise ReleaseError("Source changed while staging; restore the reviewed source before resuming.")
        partial.rename(source)
    state["staged"] = True
    write_json(stage / "state.json", state)


def finalize_versions(stage, state, root=ROOT):
    """Journal before/after text so interruption never strands a partially bumped checkout."""
    journal = stage / "version-journal.json"
    if not journal.exists():
        if fingerprint(root) != state["source_fingerprint"]:
            raise ReleaseError("Packages uploaded, but source changed. Local versions were not overwritten.")
        updates = version_updates(root, state["version"])
        write_json(journal, {str(path.relative_to(root)): {"before": path.read_text(), "after": text}
                             for path, text in updates.items()})
    changes = read_json(journal)
    for name, change in changes.items():
        if (root / name).read_text() not in (change["before"], change["after"]):
            raise ReleaseError(f"Local version file has unrelated changes: {name}. Preserve them before resuming finalization.")
    for name, change in changes.items():
        path = root / name
        temporary = path.with_name(path.name + ".release-tmp")
        temporary.write_text(change["after"])
        temporary.replace(path)
    state["complete"] = True
    write_json(stage / "state.json", state)


def tool_environment(source, target):
    flags = [f"--remap-path-prefix={source}=/irongraph",
             f"--remap-path-prefix={Path.home()}=/build-home", "-C", "debuginfo=0"]
    # Encoded flags override .cargo/config.toml. Preserve procedural-macro symbol tables
    # on macOS even in the isolated release build.
    if "-apple-" in target:
        flags.extend(["-C", "strip=none"])
    env = {"CARGO_TARGET_DIR": str(source.parent / "build" / target),
           "CARGO_ENCODED_RUSTFLAGS": "\x1f".join(flags),
           "RUSTFLAGS": "", "PYO3_PYTHON": sys.executable,
           "CARGO_BUILD_JOBS": "2", "CARGO_INCREMENTAL": "0"}
    if "-apple-" in target:
        env["CARGO_PROFILE_RELEASE_STRIP"] = "none"
        # Mach-O common symbols survive ld -r's export list. Emit tentative
        # C definitions as ordinary BSS so the linker can make them local.
        env["CFLAGS_" + target.replace("-", "_")] = "-fno-common"
    return env


def llvm_objcopy(source):
    sysroots = [Path(run(["rustc", "--print", "sysroot"], source, capture=True).strip())]
    channel = tomllib.loads((source / "rust-toolchain.toml").read_text())["toolchain"]["channel"]
    rustup_sysroot = Path(run(["rustup", "run", channel, "rustc", "--print", "sysroot"],
                              source, capture=True).strip())
    if rustup_sysroot not in sysroots:
        sysroots.append(rustup_sysroot)
    for sysroot in sysroots:
        candidate = sysroot / "lib/rustlib" / host_target() / "bin/llvm-objcopy"
        if candidate.is_file():
            return candidate
    raise ReleaseError("llvm-objcopy is missing; install rustup component llvm-tools-preview for the selected toolchain.")


def android_sdk(config):
    return Path(config.get("ANDROID_HOME") or os.environ.get("ANDROID_HOME")
                or Path.home() / "Library/Android/sdk").expanduser().resolve()


def android_tools(config):
    ndk = Path(config.get("ANDROID_NDK_HOME") or os.environ.get("ANDROID_NDK_HOME")
               or android_sdk(config) / "ndk" / NDK_VERSION).expanduser().resolve()
    properties = ndk / "source.properties"
    if not properties.is_file() or not re.search(
            rf"^Pkg\.Revision\s*=\s*{re.escape(NDK_VERSION)}\s*$", properties.read_text(), re.M):
        raise ReleaseError(f"Install Android NDK {NDK_VERSION} with ./release.sh prepare-mobile.")
    tools = ndk / "toolchains/llvm/prebuilt/darwin-x86_64/bin"
    for name in ("aarch64-linux-android31-clang", "aarch64-linux-android31-clang++",
                 "llvm-ar", "llvm-nm", "llvm-objcopy", "ld.lld"):
        if not (tools / name).is_file():
            raise ReleaseError(f"Incomplete Android NDK {NDK_VERSION}: missing {name}.")
    return ndk, tools


def apple_platform(source, target):
    sdk = "macosx" if target == "aarch64-apple-darwin" else (
        "iphonesimulator" if target.endswith("-sim") else "iphoneos")
    try:
        root = run(["xcrun", "--sdk", sdk, "--show-sdk-path"], source, capture=True).strip()
        version = run(["xcrun", "--sdk", sdk, "--show-sdk-version"], source, capture=True).strip()
    except ReleaseError:
        raise ReleaseError(f"Missing {sdk} SDK. Install full Xcode with iOS platform support, select it "
                           "with xcode-select, then run ./release.sh prepare-mobile.") from None
    minimum = "15.0" if sdk == "macosx" else IOS_MINIMUM
    if tuple(map(int, version.split("."))) < tuple(map(int, minimum.split("."))):
        raise ReleaseError(f"{sdk} SDK must be at least {minimum}; found {version}.")
    platform_name = {"macosx": "macos", "iphoneos": "ios", "iphonesimulator": "ios-simulator"}[sdk]
    return root, version, minimum, platform_name


def prepare_mobile(source, config):
    if host_target() != "aarch64-apple-darwin":
        raise ReleaseError("Prepare mobile libraries on macOS ARM64.")
    # SDKs require full Xcode; Command Line Tools cannot supply them.
    try:
        for target in MOBILE_TARGETS[:2]:
            apple_platform(source, target)
    except ReleaseError:
        try:
            run(["xcodebuild", "-version"], source, capture=True)
        except ReleaseError:
            raise ReleaseError("Install full Xcode with iOS platform support and select its Developer directory "
                               "with xcode-select before running ./release.sh prepare-mobile.") from None
        run(["xcodebuild", "-downloadPlatform", "iOS"], source)
        for target in MOBILE_TARGETS[:2]:
            apple_platform(source, target)
    try:
        android_tools(config)
    except ReleaseError:
        sdk = android_sdk(config)
        manager = shutil.which("sdkmanager")
        if not manager:
            candidate = sdk / "cmdline-tools/latest/bin/sdkmanager"
            if candidate.is_file():
                manager = candidate
        if not manager:
            raise ReleaseError("Install NDK 29.0.14206865 under ANDROID_HOME/ndk, set ANDROID_NDK_HOME, "
                               "or install Android SDK command-line tools so sdkmanager can fetch it.")
        run([manager, f"--sdk_root={sdk}", "--install", "ndk;" + NDK_VERSION], source)
        android_tools(config)
    run(["rustup", "target", "add", *MOBILE_TARGETS], source)
    run(["rustup", "component", "add", "llvm-tools-preview", "rust-docs"], source)


def mobile_environment(source, target, config):
    if host_target() != "aarch64-apple-darwin":
        raise ReleaseError("Cross-build mobile libraries on macOS ARM64.")
    env = tool_environment(source, target)
    if target in MOBILE_TARGETS[:2]:
        root, _, _, _ = apple_platform(source, target)
        # Cargo also compiles macOS build dependencies. A global SDKROOT
        # makes their C compiler use iOS headers. Rust and cc select the SDK
        # from the target triple, and only the target CMake file needs a path.
        env.update({"IRONGRAPH_IOS_SDKROOT": root, "IPHONEOS_DEPLOYMENT_TARGET": IOS_MINIMUM,
                    "CMAKE_TOOLCHAIN_FILE_" + target.replace("-", "_"): str(
                        Path(env["CARGO_TARGET_DIR"]) / "toolchains/ios.cmake")})
    elif target == "aarch64-linux-android":
        ndk, tools = android_tools(config)
        compiler = str(tools / f"aarch64-linux-android{ANDROID_API}-clang")
        env.update({"ANDROID_HOME": str(android_sdk(config)), "ANDROID_NDK_HOME": str(ndk),
                    "CC_aarch64_linux_android": compiler,
                    "CXX_aarch64_linux_android": str(tools / f"aarch64-linux-android{ANDROID_API}-clang++"),
                    "AR_aarch64_linux_android": str(tools / "llvm-ar"),
                    "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER": compiler,
                    "CMAKE_TOOLCHAIN_FILE_aarch64_linux_android": str(
                        Path(env["CARGO_TARGET_DIR"]) / "toolchains/android.toolchain.cmake"),
                    "ANDROID_PLATFORM": "android-" + ANDROID_API})
    else:
        raise ReleaseError(f"Not a mobile target: {target}")
    return env


def verify_native_exports(source, archive, target, config=None):
    if "-apple-" in target:
        command = ["xcrun", "nm", "-g", "-U", "-j", archive]
        prefix = "_"
    else:
        nm = (android_tools(config or {})[1] / "llvm-nm" if target in MOBILE_TARGETS
              else llvm_objcopy(source).with_name("llvm-nm"))
        command = [nm, "--extern-only", "--defined-only", "--just-symbol-name", archive]
        prefix = ""
    output = run(command, source, capture=True)
    symbols = [line.strip() for line in output.splitlines() if line.strip() and not line.endswith(":")]
    expected = {prefix + symbol for symbol in C_API}
    if set(symbols) != expected or len(symbols) != len(expected):
        raise ReleaseError(f"{target}: native exports differ from irongraph.h: "
                           f"missing={sorted(expected - set(symbols))}, extra={sorted(set(symbols) - expected)[:20]}.")


def seal_native_archive(source, original, archive, target, config=None):
    """Resolve archive-internal references before localizing the private runtime."""
    config = config or {}
    with tempfile.TemporaryDirectory(prefix="irongraph-symbols-") as temporary:
        work = Path(temporary)
        combined, private = work / "combined.o", work / "irongraph.o"
        if "-apple-" in target:
            _, sdk_version, minimum, platform_name = apple_platform(source, target)
            exports = work / "exports"
            exports.write_text("".join("_" + name + "\n" for name in sorted(C_API)))
            run(["xcrun", "ld", "-r", "-arch", "arm64", "-platform_version", platform_name,
                 minimum, sdk_version, "-all_load", original, "-exported_symbols_list", exports,
                 "-o", combined], source)
            objcopy = llvm_objcopy(source)
            ar = objcopy.with_name("llvm-ar")
        else:
            if target == "aarch64-linux-android":
                tools = android_tools(config)[1]
                linker, objcopy, ar = tools / "ld.lld", tools / "llvm-objcopy", tools / "llvm-ar"
            else:
                linker, objcopy = "ld", llvm_objcopy(source)
                ar = objcopy.with_name("llvm-ar")
            run([linker, "-r", "--whole-archive", original, "--no-whole-archive", "-o", combined], source)
        run([objcopy, "--strip-debug", "--remove-section=__LLVM,__bitcode", "--remove-section=__LLVM,__cmdline",
             "--remove-section=.llvmbc", "--remove-section=.llvmcmd",
             *([] if "-apple-" in target else ["--keep-global-symbol=" + name for name in sorted(C_API)]),
             combined, private], source)
        sealed = work / "sealed.a"
        run([ar, "rcsD", sealed, private], source)
        verify_native_exports(source, sealed, target, config)
        shutil.copy2(sealed, archive)


def build_mobile(source, output, target, config=None):
    config = config or {}
    if target not in MOBILE_TARGETS:
        raise ReleaseError(f"Not a mobile target: {target}")
    env = mobile_environment(source, target, config)
    output.mkdir(parents=True, exist_ok=True)
    if target.endswith("android"):
        # CMake does not import ANDROID_ABI/ANDROID_PLATFORM from the shell.
        toolchain = Path(env["CMAKE_TOOLCHAIN_FILE_aarch64_linux_android"])
        toolchain.parent.mkdir(parents=True, exist_ok=True)
        toolchain.write_text('set(ANDROID_ABI arm64-v8a CACHE STRING "" FORCE)\n'
                             f'set(ANDROID_PLATFORM android-{ANDROID_API} CACHE STRING "" FORCE)\n'
                             'include("$ENV{ANDROID_NDK_HOME}/build/cmake/android.toolchain.cmake")\n')
    else:
        toolchain = Path(env["CMAKE_TOOLCHAIN_FILE_" + target.replace("-", "_")])
        toolchain.parent.mkdir(parents=True, exist_ok=True)
        toolchain.write_text('set(CMAKE_SYSTEM_NAME iOS)\n'
                             'set(CMAKE_OSX_ARCHITECTURES arm64 CACHE STRING "" FORCE)\n'
                             'set(CMAKE_OSX_SYSROOT "$ENV{IRONGRAPH_IOS_SDKROOT}" CACHE PATH "" FORCE)\n'
                             f'set(CMAKE_OSX_DEPLOYMENT_TARGET {IOS_MINIMUM} CACHE STRING "" FORCE)\n')
    run(["rustup", "target", "add", target], source)
    run(["rustup", "component", "add", "rust-docs", "llvm-tools-preview"], source)
    run(["cargo", "build", "--release", "--locked", "--target", target, "-p", "irongraph-ffi"], source, env)
    archive = output / f"libirongraph_ffi-{target}.a"
    seal_native_archive(source, Path(env["CARGO_TARGET_DIR"]) / target / "release/libirongraph_ffi.a",
                        archive, target, config)
    finish_mobile_build(source, output, target, env)


def finish_mobile_build(source, output, target, env):
    archive = output / f"libirongraph_ffi-{target}.a"
    verify_mobile_link(source, archive, target, env)
    notices, inventory = license_notices(source, env, target)
    (output / "THIRD_PARTY_NOTICES.txt").write_text(notices)
    write_json(output / "licenses-private.json", inventory)
    # Cross builds attest static checks, never claim device execution.
    write_json(output / "mobile-build.json", {
        "target": target, "version": current_version(source), "exports": sorted(C_API),
        "deployment_target": IOS_MINIMUM if "-apple-" in target else ANDROID_API,
        "ndk_version": NDK_VERSION if target.endswith("android") else None,
        "runtime_tests": False,
        "artifacts": {name: sha256(output / name) for name in (archive.name, "THIRD_PARTY_NOTICES.txt")},
    })


def verify_mobile_link(source, archive, target, env):
    # Force a final link against the SDK's real system-library directives. A
    # static archive can pass nm even when a native dependency is unresolved.
    native = Path(env["CARGO_TARGET_DIR"]) / "sdk-link"
    native.mkdir(parents=True, exist_ok=True)
    shutil.copy2(archive, native / "libirongraph_ffi.a")
    run(["cargo", "test", "--locked", "--no-run", "--test", "embedded", "--target", target],
        source / "bindings/rust", {**env, "IRONGRAPH_NATIVE_DIR": str(native)})


def verify_mobile(output, target, version):
    report = read_json(output / "mobile-build.json")
    expected = {f"libirongraph_ffi-{target}.a", "THIRD_PARTY_NOTICES.txt"}
    if (report.get("target") != target or report.get("version") != version
            or report.get("exports") != sorted(C_API) or report.get("runtime_tests") is not False
            or report.get("deployment_target") != (IOS_MINIMUM if "-apple-" in target else ANDROID_API)
            or report.get("ndk_version") != (NDK_VERSION if target.endswith("android") else None)
            or set(report.get("artifacts", {})) != expected):
        raise ReleaseError(f"{target}: incomplete mobile library build report.")
    for name, digest in report["artifacts"].items():
        path = output / name
        if path.is_symlink() or not path.is_file() or sha256(path) != digest:
            raise ReleaseError(f"{target}: mobile artifact changed: {name}.")


def venv_python(directory):
    python = directory / "bin/python"
    if not python.exists():
        run([sys.executable, "-m", "venv", directory])
    return python


def license_notices(source, env, target=None):
    from notices import NoticesError, ROOT_PACKAGES, collect
    env = rust_environment(source, env)
    metadata = json.loads(run(["cargo", "metadata", "--format-version", "1", "--locked",
                               "--filter-platform", target or host_target()], source, env, True))
    try:
        roots = {"irongraph-ffi"} if target in MOBILE_TARGETS else ROOT_PACKAGES
        return collect(metadata, source.parent / "license-cache", env, root_packages=roots)
    except NoticesError as error:
        raise ReleaseError(str(error)) from None


def package_legal(source, notices):
    directories = [source / "bindings" / name for name in ("python", "node", "javascript", "rust", "cli")]
    directories += [source / "bindings" / binding / "npm" / name
                    for binding in ("node", "cli") for name in TARGETS.values()]
    for directory in directories:
        shutil.copy2(source / "LICENSE.txt", directory / "LICENSE.txt")
        (directory / "THIRD_PARTY_NOTICES.txt").write_text(notices)
        if directory.parent.name == "npm":
            shutil.copy2(directory.parent.parent / "README.md", directory / "README.md")


def npm_notices(directory):
    notices = []
    lock = read_json(directory / "package-lock.json")
    # Package artifacts bundle only our emitted JS. React is an external peer dependency.
    # Preserve notices for every installed dependency too, including build-tool outputs.
    for name in sorted(lock.get("packages", {})):
        path = directory / name
        if not name or not path.is_dir():
            continue
        for item in sorted(path.iterdir()):
            if item.is_file() and item.name.upper().startswith(("LICENSE", "LICENCE", "NOTICE", "COPYING")):
                notices.append(f"\n{name}\n{item.read_text(errors='replace')}\n")
    return "\n".join(notices)


def npm_pack(directory, output):
    output.mkdir(parents=True, exist_ok=True)
    result = json.loads(run(["npm", "pack", "--json", "--ignore-scripts", "--pack-destination", output], directory, capture=True))
    return output / result[0]["filename"]


def host_target():
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine == "arm64":
        return "aarch64-apple-darwin"
    if sys.platform == "linux" and machine in {"aarch64", "arm64"}:
        return "aarch64-unknown-linux-gnu"
    if sys.platform == "linux" and machine in {"x86_64", "amd64"}:
        return "x86_64-unknown-linux-gnu"
    raise ReleaseError("Unsupported build host. Use macOS ARM64 for the complete local matrix.")


def ensure_console(source, packaging_only=False):
    if not (source / "web/dist/index.html").exists():
        if packaging_only:
            run(["npm", "ci", "--ignore-scripts"], source / "web")
            run(["npm", "run", "build"], source / "web")
        else:
            run(["bash", "tools/bindings/verify-web.sh"], source)


def standalone_names(target, version):
    return {f"irongraph-{version}.tgz", f"irongraph-cli-{TARGETS[target]}-{version}.tgz",
            f"irongraph-{version}-{target}.tar.gz"}


def public_tar_member(member):
    """Keep executable permissions without publishing host ownership or times."""
    member.uid = member.gid = member.mtime = 0
    member.uname = member.gname = ""
    member.pax_headers = {}
    return member


def build_standalone(source, output, target, config=None):
    """Build the server and MCP executable using the same native build cache as the SDKs."""
    if target != host_target():
        raise ReleaseError("Standalone builds must execute on their target architecture.")
    config = config or {}
    output.mkdir(parents=True, exist_ok=True)
    ensure_console(source, config.get("packaging_only", False))
    env = tool_environment(source, target)
    if sys.platform == "darwin":
        env["MACOSX_DEPLOYMENT_TARGET"] = config.get("MACOSX_DEPLOYMENT_TARGET", "15.0")
    run(["rustup", "component", "add", "rust-docs", "llvm-tools-preview"], source)
    run(["cargo", "build", "--release", "--locked", "--target", target,
         "-p", "irongraph", "--bin", "irongraph", "-p", "irongraph-mcp", "--bin", "irongraph-mcp"], source, env)
    notices, _ = license_notices(source, env)
    package_legal(source, notices)
    cli = source / "bindings/cli"
    native = cli / "npm" / TARGETS[target]
    (native / "bin").mkdir(exist_ok=True)
    objcopy = llvm_objcopy(source)
    for name in ("irongraph", "irongraph-mcp"):
        run([objcopy, "--strip-all", Path(env["CARGO_TARGET_DIR"]) / target / "release" / name,
             native / "bin" / name], source)
        (native / "bin" / name).chmod(0o755)
        # Mach-O stripping changes the bytes covered by Rust's ad-hoc signature.
        if sys.platform == "darwin":
            run(["codesign", "--force", "--sign", "-", native / "bin" / name], source)
    version = current_version(source)
    for package in (npm_pack(native, output), npm_pack(cli, output)):
        audit_archive(package, "npm", version)
    archive = output / f"irongraph-{version}-{target}.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        for name in sorted(PUBLIC_FILES | {"bin/irongraph", "bin/irongraph-mcp"}):
            bundle.add(native / name, arcname=f"irongraph-{version}/{name}", recursive=False,
                       filter=public_tar_member)
    audit_archive(archive, "standalone", version)


def verify_standalone(source, output, target):
    """Exercise the installed launcher, never a checkout-relative executable."""
    if target != host_target():
        raise ReleaseError("Standalone packages must be verified on their target architecture.")
    version = current_version(source)
    names = standalone_names(target, version)
    for name in sorted(names):
        audit_archive(output / name, "npm" if name.endswith(".tgz") else "standalone", version)
    # The direct-download bundle must contain the exact executables exercised through npm.
    native_package = output / f"irongraph-cli-{TARGETS[target]}-{version}.tgz"
    bundle = output / f"irongraph-{version}-{target}.tar.gz"
    binaries = {PurePosixPath(name).name: hashlib.sha256(data).hexdigest()
                for name, data in archive_files(native_package) if "/bin/" in name}
    bundled = {PurePosixPath(name).name: hashlib.sha256(data).hexdigest()
               for name, data in archive_files(bundle) if "/bin/" in name}
    if binaries != bundled:
        raise ReleaseError("Standalone archive executables differ from the installed native package.")
    with tempfile.TemporaryDirectory(prefix="irongraph-standalone-consumer-") as temporary:
        consumer = Path(temporary)
        write_json(consumer / "package.json", {"name": "irongraph-standalone-check", "private": True})
        run(["npm", "install", "--ignore-scripts", "--no-audit", "--no-fund",
             *[output / name for name in sorted(names) if name.endswith(".tgz")]], consumer)
        for name in ("irongraph", "irongraph-mcp"):
            installed = consumer / "node_modules/@irongraph" / ("cli-" + TARGETS[target]) / "bin" / name
            actual = run([installed, "--version"], consumer, capture=True).strip()
            if actual != f"{name} {version}":
                raise ReleaseError(f"Installed standalone executable version mismatch: {name}")
        run(["node", source / "tools/release/verify-standalone.cjs", consumer, version], consumer)
    write_json(output / "standalone-qualification.json", {
        "target": target, "version": version, "installed_lifecycle": True,
        "artifacts": {name: sha256(output / name) for name in sorted(names)},
    })
    print(f"standalone installed verification passed: {target}", flush=True)


def install_node_build_tools(source):
    directory = source.parent / "node-build-tools"
    directory.mkdir(exist_ok=True)
    for name in ("package.json", "package-lock.json"):
        document = read_json(source / "bindings/node" / name)
        document.pop("optionalDependencies", None)
        if "packages" in document:
            document["packages"][""].pop("optionalDependencies", None)
        write_json(directory / name, document)
    run(["npm", "ci", "--ignore-scripts"], directory)
    modules = source / "bindings/node/node_modules"
    if modules.is_symlink():
        modules.unlink()
    elif modules.exists():
        shutil.rmtree(modules)
    modules.symlink_to(directory / "node_modules", target_is_directory=True)


def build_target(source, output, target, qualify=True, config=None):
    if target != host_target():
        raise ReleaseError("Native qualification must execute on its target architecture (Docker emulation is supported).")
    config = config or {}
    output.mkdir(parents=True, exist_ok=True)
    ensure_console(source, config.get("packaging_only", False))
    env = tool_environment(source, target)
    if sys.platform == "darwin":
        env["MACOSX_DEPLOYMENT_TARGET"] = config.get("MACOSX_DEPLOYMENT_TARGET", "15.0")
    python = venv_python(source.parent / "python-tools" / target)
    run(["rustup", "component", "add", "rust-docs", "llvm-tools-preview"], source)
    run([python, "-m", "pip", "install", "maturin>=1.15,<2", "twine>=6,<7"], source)
    env["PYO3_PYTHON"] = str(python)
    run(["cargo", "build", "--release", "--locked", "--target", target, "-p", "irongraph-ffi"], source, env)
    notices, inventory = license_notices(source, env)
    package_legal(source, notices)
    install_node_build_tools(source)
    notices += npm_notices(source / "bindings/node")
    package_legal(source, notices)
    (output / "THIRD_PARTY_NOTICES.txt").write_text(notices)
    native_dir = Path(env["CARGO_TARGET_DIR"]) / target / "release"
    archive = output / f"libirongraph_ffi-{target}.a"
    seal_native_archive(source, native_dir / "libirongraph_ffi.a", archive, target, config)
    # NAPI's build step is intentional, while publish/install lifecycle hooks remain disabled.
    run(["npx", "--no-install", "napi", "build", "--platform", "--release", "--target", target,
         "--dts", "generated.d.ts"], source / "bindings/node", env)
    binary_name = f"irongraph.{TARGETS[target]}.node"
    node_dir = source / "bindings/node"
    if sys.platform == "darwin":
        # Mach-O's LC_ID_DYLIB otherwise records the absolute local build path.
        run(["install_name_tool", "-id", f"@rpath/{binary_name}", node_dir / binary_name], source)
        run(["strip", "-S", node_dir / binary_name], source)
        run(["codesign", "--force", "--sign", "-", node_dir / binary_name], source)
    shutil.copy2(node_dir / binary_name, node_dir / "npm" / TARGETS[target] / binary_name)
    wheels = output / "wheels"
    wheels.mkdir(exist_ok=True)
    run([python, "-m", "maturin", "build", "--release", "--locked", "--target", target,
         "--manifest-path", "bindings/python/Cargo.toml", "--out", wheels,
         *([] if sys.platform == "darwin" else ["--compatibility", "manylinux_2_28"])], source, env)
    if sys.platform == "darwin":
        for wheel in wheels.glob("*.whl"):
            clean_macos_wheel(wheel)
    npm_pack(node_dir / "npm" / TARGETS[target], output)
    npm_pack(node_dir, output)
    build_standalone(source, output, target, config)
    qualify_target(source, output, target, qualify, config)


def clean_macos_wheel(wheel):
    """Remove native debug paths, re-sign, and repair wheel RECORD hashes."""
    with zipfile.ZipFile(wheel) as archive:
        entries = [(info, archive.read(info)) for info in archive.infolist()]
    replacements = {}
    for info, data in entries:
        if info.filename.endswith(".so"):
            with tempfile.TemporaryDirectory(prefix="irongraph-wheel-") as temporary:
                binary = Path(temporary) / Path(info.filename).name
                binary.write_bytes(data)
                run(["strip", "-S", binary])
                run(["codesign", "--force", "--sign", "-", binary])
                replacements[info.filename] = binary.read_bytes()
    records = [info.filename for info, _ in entries if info.filename.endswith(".dist-info/RECORD")]
    if len(records) != 1:
        raise ReleaseError("Wheel must contain exactly one RECORD file.")
    record = records[0]
    original = {info.filename: data for info, data in entries}
    rows, recorded = [], set()
    for row in csv.reader(io.StringIO(original[record].decode())):
        if row[0] in replacements:
            data = replacements[row[0]]
            row = [row[0], "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode(), str(len(data))]
            recorded.add(row[0])
        rows.append(row)
    if recorded != set(replacements):
        raise ReleaseError("Wheel RECORD does not cover every native binary.")
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    replacements[record] = buffer.getvalue().encode()
    temporary = wheel.with_suffix(".clean")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for info, data in entries:
            info.extra = b""
            info.comment = b""
            archive.writestr(info, replacements.get(info.filename, data))
    temporary.replace(wheel)


def qualify_target(source, output, target, qualify=True, config=None):
    """Verify existing artifacts without recompiling the already built database."""
    if target != host_target():
        raise ReleaseError("Installed packages must be verified on their target architecture.")
    config = config or {}
    if config.get("packaging_only"):
        version = current_version(source)
        for path in output.glob("*.tgz"):
            audit_archive(path, "npm", version)
        for path in (output / "wheels").glob("*.whl"):
            audit_archive(path, "wheel", version)
        for path in output.glob("*.tar.gz"):
            audit_archive(path, "standalone", version)
        write_json(output / "packaging.json", {
            "target": target, "version": version, "tests_run": False,
            "artifacts": {str(path.relative_to(output)): sha256(path) for path in output.rglob("*")
                          if path.is_file() and path.name != "packaging.json"},
        })
        verify_packaging(output, target, version)
        print(f"Build and package checks complete (runtime tests not run): {target}", flush=True)
        return
    verify_standalone(source, output, target)
    env = tool_environment(source, target)
    if sys.platform == "darwin":
        env["MACOSX_DEPLOYMENT_TARGET"] = config.get("MACOSX_DEPLOYMENT_TARGET", "15.0")
    python = venv_python(source.parent / "python-tools" / target)
    native_dir = source.parent / "qualified-native" / target
    native_dir.mkdir(parents=True, exist_ok=True)
    archive = output / f"libirongraph_ffi-{target}.a"
    shutil.copy2(archive, native_dir / "libirongraph_ffi.a")
    node_dir = source / "bindings/node"
    binary_name = f"irongraph.{TARGETS[target]}.node"
    version = current_version(source)
    root_package = output / f"irongraph-node-{version}.tgz"
    native_package = output / f"irongraph-node-{TARGETS[target]}-{version}.tgz"
    wheels = output / "wheels"
    for path in [root_package, native_package, *wheels.glob("*.whl")]:
        audit_archive(path, "wheel" if path.suffix == ".whl" else "npm", version)
    # Full tests and installation use only the staged archives, outside binding source directories.
    with tempfile.TemporaryDirectory(prefix="irongraph-consumer-") as temp:
        consumer = Path(temp)
        wheel_python = venv_python(consumer / "python")
        wheel_files = list(wheels.glob("*.whl"))
        if len(wheel_files) != 1:
            raise ReleaseError("Expected exactly one ABI3 wheel for each target.")
        run([python, "-m", "twine", "check", *wheel_files], source)
        run([wheel_python, "-m", "pip", "install", "--no-deps", *wheel_files], consumer)
        shutil.copy2(source / "bindings/python/test_smoke.py", consumer / "test_smoke.py")
        qualification_env = {"IRONGRAPH_QUALIFY_EMBEDDINGS": "1"} if qualify else {}
        run([wheel_python, "test_smoke.py"], consumer, qualification_env)
        if qualify and sys.platform == "darwin":
            run([wheel_python, "test_smoke.py"], consumer,
                {**qualification_env, "IRONGRAPH_QUALIFY_DEVICE": "metal"})
        write_json(consumer / "package.json", {"name": "irongraph-installed-check", "private": True})
        run(["npm", "install", "--ignore-scripts", "--no-audit", "--no-fund", root_package, native_package], consumer)
        test = (source / "bindings/node/test.cjs").read_text()
        test = test.replace("require('./index.js')", "require('@irongraph/node')")
        (consumer / "test.cjs").write_text(test)
        run(["node", "test.cjs"], consumer, qualification_env)
        if qualify and sys.platform == "darwin":
            run(["node", "test.cjs"], consumer,
                {**qualification_env, "IRONGRAPH_QUALIFY_DEVICE": "metal"})
    sdk_env = {**env, "IRONGRAPH_NATIVE_DIR": str(native_dir)}
    run(["cargo", "test", "--manifest-path", "bindings/rust/Cargo.toml"], source, sdk_env)
    if qualify:
        semantic_test = ["cargo", "test", "--manifest-path", "bindings/rust/Cargo.toml",
                         "--test", "embedded", "automatic_semantic_native_and_remote", "--", "--ignored"]
        run(semantic_test, source, sdk_env)
        if sys.platform == "darwin":
            run(semantic_test, source, {**sdk_env, "IRONGRAPH_QUALIFY_DEVICE": "metal"})
    # Record linked system libraries and toolchain versions for later support qualification.
    inspection = run(["otool", "-L", node_dir / binary_name] if sys.platform == "darwin" else
                     ["ldd", node_dir / binary_name], source, capture=True)
    write_json(output / "qualification.json", {
        "target": target, "version": current_version(source), "embedding_search": qualify,
        "os_version": platform.mac_ver()[0] if sys.platform == "darwin" else platform.release(),
        "backends": (["cpu", "metal"] if sys.platform == "darwin" else ["cpu"]) if qualify else [],
        "native_sha256": sha256(archive), "rustc": run(["rustc", "--version"], capture=True).strip(),
        "system_libraries": inspection,
        "artifacts": {str(p.relative_to(output)): sha256(p) for p in output.rglob("*")
                      if p.is_file() and p.name != "qualification.json"},
    })
    print(f"installed package verification passed: {target}", flush=True)


def archive_files(path):
    """Read contents without extracting paths or following links."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            if PRIVATE_BYTES.search(archive.comment):
                raise ReleaseError("Private information in ZIP archive metadata.")
            for info in archive.infolist():
                if PRIVATE_BYTES.search(info.filename.encode() + info.comment + info.extra):
                    raise ReleaseError("Private information in ZIP member metadata.")
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ReleaseError(f"Symlink in wheel: {info.filename}")
                if not info.is_dir():
                    yield info.filename, archive.read(info)
    else:
        with tarfile.open(path, "r:gz") as archive:
            for member in archive:
                metadata = json.dumps({"name": member.name, "uname": member.uname,
                                       "gname": member.gname, "pax": member.pax_headers}, ensure_ascii=False).encode()
                if PRIVATE_BYTES.search(metadata):
                    raise ReleaseError("Private information in tar archive metadata.")
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ReleaseError(f"Non-regular package entry: {member.name}")
                file = archive.extractfile(member)
                if file is None:
                    raise ReleaseError("Unreadable archive entry.")
                yield member.name, file.read()


def audit_archive(path, kind, version):
    names = []
    package_manifest = None
    for name, data in archive_files(path):
        if PRIVATE_BYTES.search(data):
            raise ReleaseError(f"Private identity or brand found in {path.name}: {name}")
        parts = PurePosixPath(name)
        if parts.is_absolute() or ".." in parts.parts:
            raise ReleaseError(f"Unsafe archive path: {name}")
        names.append(name)
        relative = "/".join(parts.parts[1:])
        if kind == "npm" and parts.parts[0] != "package":
            raise ReleaseError("npm archive must have a single package root.")
        if kind == "cargo":
            allowed = relative in PUBLIC_FILES | {"Cargo.toml", "Cargo.toml.orig", "Cargo.lock", "build.rs", "native-manifest.json", "src/lib.rs"}
        elif kind == "npm":
            allowed = (relative in PUBLIC_FILES | {"package.json", "index.js", "index.d.ts", "cli.cjs", "bin/irongraph", "bin/irongraph-mcp"}
                       or relative.startswith("dist/") and relative.endswith((".js", ".d.ts"))
                       or "/" not in relative and relative.startswith("irongraph.") and relative.endswith(".node"))
        elif kind == "standalone":
            allowed = (parts.parts[0] == f"irongraph-{version}"
                       and relative in PUBLIC_FILES | {"bin/irongraph", "bin/irongraph-mcp"})
        else:
            allowed = (name in {"irongraph/__init__.py", "irongraph/__init__.pyi", "irongraph/_async.py", "irongraph/py.typed"}
                       or name.startswith("irongraph/_native") and name.endswith(".so")
                       or ".dist-info/" in name and (parts.name in PUBLIC_FILES | {"METADATA", "WHEEL", "RECORD", "INSTALLER", "entry_points.txt", "top_level.txt"})
                       or name.endswith(".dist-info/sboms/auditwheel.cdx.json")
                       or name.startswith("irongraph.libs/") and ".so" in parts.name)
        if not allowed:
            raise ReleaseError(f"Unexpected file in {path.name}: {name}")
        if kind == "cargo" and relative in {"Cargo.toml", "Cargo.toml.orig"}:
            manifest = tomllib.loads(data.decode())
            for section in ("dependencies", "build-dependencies", "dev-dependencies"):
                for dependency, value in manifest.get(section, {}).items():
                    if dependency.startswith("irongraph-") or isinstance(value, dict) and ("path" in value or "git" in value):
                        raise ReleaseError("Cargo package exposes an internal implementation dependency.")
        if parts.name == "package.json":
            manifest = json.loads(data)
            audit_npm_metadata(manifest)
            package_manifest = manifest
            if manifest.get("version") != version or manifest.get("license") != "Apache-2.0":
                raise ReleaseError("npm version/license mismatch.")
            if any(value != version for name, value in manifest.get("optionalDependencies", {}).items()
                   if name.startswith("@irongraph/")):
                raise ReleaseError("npm optional native dependencies must match the release version exactly.")
        if parts.name == "METADATA":
            metadata = email.parser.Parser().parsestr(data.decode())
            if metadata["Version"] != version or metadata["License-Expression"] != "Apache-2.0":
                raise ReleaseError("Wheel version/license mismatch.")
    if len(names) != len(set(names)):
        raise ReleaseError("Duplicate archive entries are not allowed.")
    if kind == "standalone":
        expected = {f"irongraph-{version}/{name}" for name in PUBLIC_FILES | {"bin/irongraph", "bin/irongraph-mcp"}}
        if set(names) != expected:
            raise ReleaseError("Standalone archive must contain exactly both executables and public documentation.")
    if kind == "npm":
        if package_manifest is None:
            raise ReleaseError("npm package manifest is missing.")
        package_name = package_manifest.get("name", "")
        cli_names = {f"@irongraph/cli-{suffix}" for suffix in TARGETS.values()}
        relative_names = {name.removeprefix("package/") for name in names}
        if package_name == "irongraph" or package_name in cli_names:
            if path.name != f"{package_name.removeprefix('@').replace('/', '-')}-{version}.tgz":
                raise ReleaseError("Standalone npm artifact name does not match its package metadata.")
            expected = PUBLIC_FILES | {"package.json"} | (
                {"cli.cjs"} if package_name == "irongraph" else {"bin/irongraph", "bin/irongraph-mcp"})
            lifecycle_hooks = {"preinstall", "install", "postinstall", "prepare", "prepublish", "prepublishOnly",
                               "prepack", "postpack", "publish", "postpublish"}
            if relative_names != expected or lifecycle_hooks & set(package_manifest.get("scripts", {})):
                raise ReleaseError("Standalone npm package inventory or lifecycle hooks violate the distribution boundary.")
            if package_name == "irongraph" and (
                package_manifest.get("bin") != {"irongraph": "cli.cjs"}
                or package_manifest.get("optionalDependencies") != {name: version for name in cli_names}
            ):
                raise ReleaseError("Standalone launcher must expose the CLI and exact-version native matrix.")
            if package_name in cli_names:
                suffix = package_name.removeprefix("@irongraph/cli-")
                expected_os = "darwin" if suffix == "darwin-arm64" else "linux"
                expected_cpu = "x64" if suffix == "linux-x64-gnu" else "arm64"
                if (package_manifest.get("os") != [expected_os]
                        or package_manifest.get("cpu") != [expected_cpu]
                        or expected_os == "linux" and package_manifest.get("libc") != ["glibc"]):
                    raise ReleaseError("Standalone native package platform metadata does not match its target.")
        elif relative_names & {"cli.cjs", "bin/irongraph", "bin/irongraph-mcp"}:
            raise ReleaseError("Standalone executable files are only allowed in the official CLI packages.")
    if kind in {"npm", "standalone"}:
        with tarfile.open(path, "r:gz") as archive:
            for member in archive:
                if ("/bin/" in member.name or member.name == "package/cli.cjs") and not member.mode & 0o111:
                    raise ReleaseError(f"Standalone command is not executable: {member.name}")
    for required in PUBLIC_FILES:
        if not any(PurePosixPath(name).name == required for name in names):
            # Python renders the README into its metadata rather than including README.md.
            if kind == "wheel" and required == "README.md":
                continue
            raise ReleaseError(f"{path.name}: missing {required}.")
    if kind == "cargo" and path.stat().st_size > 10_000_000:
        raise ReleaseError("Cargo wrapper exceeds the crates.io default 10 MB limit.")
    if kind == "wheel" and path.stat().st_size > 100_000_000:
        raise ReleaseError("Wheel exceeds PyPI's default 100 MB limit; request an increase before release.")


def verify_standalone_report(directory, target, version):
    if not (directory / "standalone-qualification.json").is_file():
        raise ReleaseError(f"{target}: standalone installed lifecycle qualification required; SDK-only reports cannot be reused.")
    report = read_json(directory / "standalone-qualification.json")
    if (report.get("target") != target or report.get("version") != version
            or report.get("installed_lifecycle") is not True
            or set(report.get("artifacts", {})) != standalone_names(target, version)):
        raise ReleaseError(f"{target}: standalone installed lifecycle qualification required.")
    for name, expected in report["artifacts"].items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or sha256(path) != expected:
            raise ReleaseError(f"{target}: qualified standalone artifact changed: {name}")


def verify_packaging(directory, target, version):
    report = read_json(directory / "packaging.json")
    wheels = list((directory / "wheels").glob("*.whl"))
    expected = standalone_names(target, version) | {
        f"libirongraph_ffi-{target}.a", f"irongraph-node-{version}.tgz",
        f"irongraph-node-{TARGETS[target]}-{version}.tgz", "THIRD_PARTY_NOTICES.txt"}
    expected.update(str(path.relative_to(directory)) for path in wheels)
    if (report.get("target") != target or report.get("version") != version or report.get("tests_run") is not False
            or len(wheels) != 1 or set(report.get("artifacts", {})) != expected):
        raise ReleaseError(f"{target}: incomplete packaging report.")
    for name, digest in report["artifacts"].items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or sha256(path) != digest:
            raise ReleaseError(f"{target}: packaged artifact changed: {name}")


def verify_qualification(output, version, packaging_only=False):
    for target in TARGETS:
        directory = output / target
        if packaging_only:
            verify_packaging(directory, target, version)
            continue
        report = read_json(directory / "qualification.json")
        if report["target"] != target or report["version"] != version or report["embedding_search"] is not True:
            raise ReleaseError(f"{target}: complete installed-package and embedding-search qualification required.")
        verify_standalone_report(directory, target, version)
        wheels = list((directory / "wheels").glob("*.whl"))
        required = {f"libirongraph_ffi-{target}.a", f"irongraph-node-{version}.tgz",
                    f"irongraph-node-{TARGETS[target]}-{version}.tgz", "THIRD_PARTY_NOTICES.txt"}
        required.update(str(path.relative_to(directory)) for path in wheels)
        if len(wheels) != 1 or not required.issubset(report.get("artifacts", {})):
            raise ReleaseError(f"{target}: qualification must cover every current embedded SDK artifact.")
        for name, expected in report["artifacts"].items():
            path = directory / name
            if not path.is_file() or sha256(path) != expected:
                raise ReleaseError(f"{target}: verified artifact changed: {name}")


def verify_cargo_consumer(crate, env):
    """Link and run an independent application against the exact packaged public SDK."""
    with tempfile.TemporaryDirectory(prefix="irongraph-cargo-consumer-") as temporary:
        directory = Path(temporary)
        for name, data in archive_files(crate):
            destination = directory / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        sdk = directory / crate.name.removesuffix(".crate")
        consumer = directory / "consumer"
        (consumer / "src").mkdir(parents=True)
        (consumer / "Cargo.toml").write_text(
            '[package]\nname="irongraph-consumer-check"\nversion="0.0.0"\nedition="2024"\n'
            '[dependencies]\nirongraph-sdk={path=' + json.dumps(str(sdk)) + '}\n')
        (consumer / "src/main.rs").write_text('''use irongraph_sdk::{EmbeddedDatabase, EmbeddedOptions, EmbeddingPolicy, ExecutionDevice, Query};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = EmbeddedOptions::new("data")
        .with_execution_device(ExecutionDevice::Cpu)
        .with_embedding_policy(EmbeddingPolicy::Disabled);
    let database = EmbeddedDatabase::open(options.clone())?;
    database.query(Query::new("CREATE PROJECT packaged"))?;
    database.query(Query::new("USE packaged CREATE (:Document {body: 'From the crate archive'})"))?;
    database.flush()?;
    database.close()?;
    let reopened = EmbeddedDatabase::open(options)?;
    let result = reopened.query(Query::new("USE packaged MATCH (d:Document) RETURN d.body"))?;
    assert_eq!(result.rows[0][0]["value"].as_str(), Some("From the crate archive"));
    reopened.close()?;
    println!("packaged Cargo consumer passed");
    Ok(())
}
''')
        run(["cargo", "run", "--quiet", "--manifest-path", consumer / "Cargo.toml"], consumer, env)


def package_all(stage, config):
    source, output = stage / "source", stage / "artifacts"
    version = current_version(source)
    packaging_only = config.get("packaging_only", False)
    verify_qualification(output, version, packaging_only)
    for target in MOBILE_TARGETS:
        verify_mobile(output / target, target, version)
    # Cargo can select any native target, so its legal bundle covers the entire matrix.
    notices = "\n".join(f"IronGraph native distribution: {target}\n\n" +
                        (output / target / "THIRD_PARTY_NOTICES.txt").read_text()
                        for target in NATIVE_TARGETS)
    package_legal(source, notices)
    publication = stage / "publish"
    publication.mkdir(exist_ok=True)
    expected_files = {"README.md", "LICENSE.txt"}
    manifest = {"version": version, "targets": {}}
    for target in NATIVE_TARGETS:
        directory = output / target
        archive = directory / f"libirongraph_ffi-{target}.a"
        verify_native_exports(source, archive, target, config)
        manifest["targets"][target] = {
            "url": f"https://github.com/{config['IRONGRAPH_BINARY_REPO']}/releases/download/v{version}/{archive.name}",
            "sha256": sha256(archive),
        }
        shutil.copy2(archive, publication / archive.name)
        expected_files.add(archive.name)
        notice_name = f"THIRD_PARTY_NOTICES-{target}.txt"
        shutil.copy2(directory / "THIRD_PARTY_NOTICES.txt", publication / notice_name)
        expected_files.add(notice_name)
        if target in MOBILE_TARGETS:
            if list(directory.glob("*.tgz")) or list(directory.glob("*.whl")) or (directory / "wheels").exists():
                raise ReleaseError(f"{target}: mobile output must contain only library artifacts and reports.")
            continue
        suffix = TARGETS[target]
        expected_npm = {f"irongraph-node-{version}.tgz", f"irongraph-node-{suffix}-{version}.tgz",
                        f"irongraph-{version}.tgz", f"irongraph-cli-{suffix}-{version}.tgz"}
        if {path.name for path in directory.glob("*.tgz")} != expected_npm:
            raise ReleaseError(f"{target}: unexpected or missing native npm release package.")
        for wheel in (directory / "wheels").glob("*.whl"):
            audit_archive(wheel, "wheel", version)
            shutil.copy2(wheel, publication / wheel.name)
            expected_files.add(wheel.name)
        for package in directory.glob("*.tgz"):
            if package.name in {f"irongraph-node-{version}.tgz", f"irongraph-{version}.tgz"} and target != "aarch64-apple-darwin":
                continue
            audit_archive(package, "npm", version)
            shutil.copy2(package, publication / package.name)
            expected_files.add(package.name)
        standalone = directory / f"irongraph-{version}-{target}.tar.gz"
        audit_archive(standalone, "standalone", version)
        shutil.copy2(standalone, publication / standalone.name)
        expected_files.add(standalone.name)
    javascript = source / "bindings/javascript"
    run(["npm", "ci", "--ignore-scripts"], javascript)
    if not packaging_only:
        run(["npm", "test"], javascript)
    run(["npm", "run", "build"], javascript)
    # The remote browser client carries its JavaScript notices; it contains no native engine.
    (javascript / "THIRD_PARTY_NOTICES.txt").write_text(npm_notices(javascript))
    javascript_package = npm_pack(javascript, publication)
    audit_archive(javascript_package, "npm", version)
    expected_files.add(javascript_package.name)
    sdk = source / "bindings/rust"
    write_json(sdk / "native-manifest.json", manifest)
    write_json(publication / "native-manifest.json", manifest)
    expected_files.add("native-manifest.json")
    env = {"IRONGRAPH_NATIVE_DIR": str(stage / "qualified-native/aarch64-apple-darwin"),
           "CARGO_TARGET_DIR": str(stage / "sdk-package"),
           "RUSTUP_TOOLCHAIN": tomllib.loads((source / "rust-toolchain.toml").read_text())["toolchain"]["channel"]}
    # Package outside the private Git checkout so Cargo cannot attach private VCS provenance.
    with tempfile.TemporaryDirectory(prefix="irongraph-cargo-package-") as temporary:
        public_sdk = Path(temporary) / "irongraph-sdk"
        shutil.copytree(sdk, public_sdk, ignore=shutil.ignore_patterns("target", "native", ".git"))
        run(["cargo", "package", *(["--no-verify"] if packaging_only else []),
             "--manifest-path", public_sdk / "Cargo.toml"], public_sdk, env)
    crate = stage / "sdk-package/package" / f"irongraph-sdk-{version}.crate"
    audit_archive(crate, "cargo", version)
    if not packaging_only:
        verify_cargo_consumer(crate, env)
    shutil.copy2(crate, publication / crate.name)
    expected_files.add(crate.name)
    shutil.copy2(source / "README.md", publication / "README.md")
    shutil.copy2(source / "LICENSE.txt", publication / "LICENSE.txt")
    if {p.name for p in publication.iterdir()} != expected_files:
        raise ReleaseError("Publication directory has unexpected or missing files; no files will be uploaded.")
    return {p.name: sha256(p) for p in publication.iterdir() if p.is_file()}


def github(config, route, method="GET", value=None):
    request = urllib.request.Request("https://api.github.com" + route,
        data=json.dumps(value).encode() if value is not None else None, method=method,
        headers={"Authorization": "Bearer " + config["GITHUB_TOKEN"], "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "IronGraph-release"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404 and method == "GET":
            return None
        raise ReleaseError(f"GitHub {method} request failed (HTTP {error.code}); check repository permissions.") from None


def npm_auth_json(config, route):
    request = urllib.request.Request("https://registry.npmjs.org" + route, headers={
        "Authorization": "Bearer " + config["NPM_TOKEN"], "User-Agent": "IronGraph-release"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise ReleaseError(f"npm authentication check failed (HTTP {error.code}); check token permissions.") from None


def check_publish_auth(config):
    """Only GET requests: never creates a release, uploads, or changes settings."""
    if not config.get("GITHUB_TOKEN") or not config.get("NPM_TOKEN"):
        raise ReleaseError("Set GITHUB_TOKEN and NPM_TOKEN in the ignored .env.publish file.")
    identity = github(config, "/user") or {}
    if identity.get("login") != "agentbusiness":
        raise ReleaseError("GitHub token must belong to the official agentbusiness account.")
    repository = validate_binary_repo(config)
    if not repository.get("permissions", {}).get("push"):
        raise ReleaseError("GitHub token needs Contents write access to the source repository.")
    if npm_auth_json(config, "/-/whoami").get("username") != "businessagent":
        raise ReleaseError("npm token must belong to the official businessagent account.")
    route, tokens, seen = "/-/npm/v1/tokens", [], set()
    while route:
        if route in seen:
            raise ReleaseError("npm token inspection returned repeated pagination.")
        seen.add(route)
        page = npm_auth_json(config, route)
        tokens.extend(page.get("objects", []))
        next_url = (page.get("urls") or {}).get("next")
        route = None
        if next_url:
            parsed = urllib.parse.urlsplit(next_url)
            if parsed.scheme != "https" or parsed.netloc != "registry.npmjs.org" or not parsed.path.startswith("/-/npm/v1/tokens"):
                raise ReleaseError("Unexpected npm token inspection URL.")
            route = parsed.path + ("?" + parsed.query if parsed.query else "")
    matches = []
    for token in tokens:
        pattern = re.sub(r"\.{2,}|…", "*", token.get("token", ""))
        if len(pattern.replace("*", "")) >= 8 and fnmatch.fnmatchcase(config["NPM_TOKEN"], pattern):
            matches.append(token)
    if len(matches) != 1:
        raise ReleaseError("Cannot uniquely verify the supplied npm token's publishing permissions.")
    token = matches[0]
    if token.get("revoked") or token.get("bypass_2fa") is not True:
        raise ReleaseError("npm token needs Bypass 2FA for non-interactive publication; browser fallback is disabled.")
    if not any(p.get("name") == "package" and p.get("action") == "write" for p in token.get("permissions", [])):
        raise ReleaseError("npm token needs direct package publishing write access.")
    scopes = {s.get("name") for s in token.get("scopes", []) if s.get("type") == "package"}
    packages = [read_json(ROOT / "bindings" / binding / "package.json")["name"]
                for binding in ("node", "javascript", "cli")]
    packages += [f"@irongraph/{binding}-{suffix}" for binding in ("node", "cli") for suffix in TARGETS.values()]
    missing = [name for name in packages if None not in scopes and name not in scopes
               and not (name.startswith("@") and name.split("/")[0] in scopes)]
    if missing:
        raise ReleaseError("npm token does not cover: " + ", ".join(sorted(missing)))
    print("Token checks passed: GitHub agentbusiness with repository write access; "
          "npm businessagent with direct write access and Bypass 2FA for all nine packages. No publication performed.", flush=True)


def validate_binary_repo(config, allow_missing=False):
    repo = config.get("IRONGRAPH_BINARY_REPO", "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ReleaseError("Set IRONGRAPH_BINARY_REPO to the public source repository OWNER/REPO.")
    remote = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=ROOT, text=True).strip()
    remote_name = re.sub(r"\.git$", "", re.sub(r".*github\.com[:/]", "", remote))
    if remote_name.lower() != repo.lower():
        raise ReleaseError("GitHub releases must be created in the configured source repository.")
    metadata = github(config, f"/repos/{repo}")
    if metadata is None and allow_missing:
        return None
    if not metadata or metadata.get("private"):
        raise ReleaseError("The source repository must exist and be public before publishing packages.")
    return metadata


def prepare_binary_repository(config, publication):
    del publication
    validate_binary_repo(config)


def upload_asset(config, release, path):
    existing = next((asset for asset in release.get("assets", []) if asset["name"] == path.name), None)
    digest = sha256(path)
    if existing:
        if existing.get("digest") == "sha256:" + digest and existing["size"] == path.stat().st_size:
            return
        raise ReleaseError(f"Existing GitHub asset differs or has no verifiable digest: {path.name}. Refusing overwrite.")
    parsed = urllib.parse.urlsplit(release["upload_url"].split("{")[0])
    if parsed.scheme != "https" or parsed.hostname != "uploads.github.com":
        raise ReleaseError("Unexpected GitHub upload host.")
    connection = http.client.HTTPSConnection(parsed.hostname, timeout=300)
    try:
        connection.putrequest("POST", parsed.path + "?" + urllib.parse.urlencode({"name": path.name}))
        connection.putheader("Authorization", "Bearer " + config["GITHUB_TOKEN"])
        connection.putheader("Content-Type", "application/octet-stream")
        connection.putheader("Content-Length", str(path.stat().st_size))
        connection.putheader("User-Agent", "IronGraph-release")
        connection.endheaders()
        with path.open("rb") as file:
            while chunk := file.read(1024 * 1024):
                connection.send(chunk)
        response = connection.getresponse()
        body = response.read()
        if response.status != 201:
            raise ReleaseError(f"GitHub asset upload failed (HTTP {response.status}): {path.name}")
        asset = json.loads(body)
        if asset.get("digest") != "sha256:" + digest:
            raise ReleaseError(f"GitHub checksum did not match: {path.name}")
    finally:
        connection.close()


def public_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "IronGraph-release"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        if error.code in (429, 500, 502, 503, 504):
            raise RegistryPending("Registry metadata is temporarily unavailable; retry the read-only check.") from None
        raise ReleaseError(f"Registry lookup failed (HTTP {error.code}).") from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException):
        raise RegistryPending("Registry metadata connection interrupted; retry the read-only check.") from None


def verify_public_download(url, expected):
    digest = hashlib.sha256()
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "IronGraph-release"})
        with urllib.request.urlopen(request, timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
    except urllib.error.HTTPError as error:
        if error.code in (404, 429, 500, 502, 503, 504):
            raise RegistryPending("Public download is still propagating; retry the read-only check.") from None
        raise ReleaseError(f"Public download failed (HTTP {error.code}).") from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException):
        raise RegistryPending("Public download connection interrupted; retry the read-only check.") from None
    if digest.hexdigest() != expected:
        raise ReleaseError("Public download checksum differs from the reviewed artifact.")


def existing_package(path, version, verify_download=False):
    url = None
    if path.suffix == ".whl":
        metadata = public_json(f"https://pypi.org/pypi/irongraph/{version}/json")
        existing = next((item for item in (metadata or {}).get("urls", []) if item["filename"] == path.name), None)
        expected = existing and existing["digests"]["sha256"]
        url = existing and existing["url"]
        if metadata:
            audit_npm_metadata(metadata)
    elif path.suffix == ".crate":
        metadata = public_json(f"https://crates.io/api/v1/crates/irongraph-sdk/{version}")
        expected = metadata and metadata["version"]["checksum"]
        url = metadata and "https://crates.io" + metadata["version"]["dl_path"]
        if metadata:
            audit_npm_metadata(metadata)
    else:
        with tarfile.open(path) as archive:
            metadata = json.load(archive.extractfile("package/package.json"))
        package = urllib.parse.quote(metadata["name"], safe="")
        remote = public_json(f"https://registry.npmjs.org/{package}/{version}")
        if not remote:
            return False
        audit_npm_metadata(remote)
        expected_integrity = "sha512-" + base64.b64encode(hashlib.sha512(path.read_bytes()).digest()).decode()
        if remote.get("dist", {}).get("integrity") != expected_integrity:
            raise ReleaseError(f"Published npm version differs from staged archive: {metadata['name']} {version}")
        if verify_download:
            latest = public_json(f"https://registry.npmjs.org/{package}") or {}
            if latest.get("dist-tags", {}).get("latest") != version:
                return False
            if remote.get("_npmUser", {}).get("name") != "businessagent":
                raise ReleaseError("Published npm package has an unexpected publisher identity.")
            verify_public_download(remote["dist"]["tarball"], sha256(path))
        return True
    if expected and expected != sha256(path):
        raise ReleaseError(f"Published version differs from staged archive: {path.name}")
    if expected and verify_download:
        verify_public_download(url, sha256(path))
    return bool(expected)


def audit_npm_metadata(metadata, secrets=()):
    """Check the registry manifest as well as the manifest inside the archive."""
    forbidden = {"_from", "_resolved", "_where", "_args", "_location", "_requested"}
    local_path = re.compile(r"(?:(?:^|[\s\"'=(:])(?:file:\S|/(?:Users|home|Volumes|private|tmp|var/folders)/|[A-Za-z]:[\\/])|\\\\[^\\\s]+\\)", re.I)

    def check(value):
        if isinstance(value, dict):
            if forbidden & value.keys():
                raise ReleaseError("npm metadata contains local installation fields.")
            for key, child in value.items():
                check(key)
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)
        elif isinstance(value, str):
            for _ in range(4):
                if PRIVATE_BYTES.search(value.encode()) or local_path.search(value) or any(secret and secret in value for secret in secrets):
                    raise ReleaseError("npm metadata contains private information or a local filesystem path.")
                decoded = urllib.parse.unquote(value)
                if decoded == value:
                    break
                value = decoded

    check(metadata)


def publish_npm(path, env, registry="https://registry.npmjs.org/"):
    """Publish directory metadata, retaining exactly the reviewed archive bytes."""
    path = Path(path).resolve()
    if not env.get("NPM_TOKEN"):
        raise ReleaseError("NPM_TOKEN is required; interactive npm login and browser fallback are disabled.")
    parsed_registry = urllib.parse.urlsplit(registry)
    if not (registry == "https://registry.npmjs.org/" or
            parsed_registry.scheme == "http" and parsed_registry.hostname == "127.0.0.1"):
        raise ReleaseError("Unexpected npm publication registry.")
    with tarfile.open(path) as archive:
        manifest = json.load(archive.extractfile("package/package.json"))
    secrets = tuple(value for key, value in env.items()
                    if any(word in key.upper() for word in ("TOKEN", "PASSWORD", "SECRET", "CREDENTIAL")))
    audit_archive(path, "npm", manifest["version"])
    audit_npm_metadata(manifest, secrets)
    for name, contents in archive_files(path):
        if PurePosixPath(name).name.lower().startswith("readme"):
            audit_npm_metadata(contents.decode(), secrets)
    # A tarball spec makes npm inject its absolute pathname into public metadata.
    # Directory specs avoid that path. Closed stdin and captured output prevent
    # npm from falling back to browser/passkey or OTP authentication.
    with tempfile.TemporaryDirectory(prefix="irongraph-npm-", dir="/tmp") as temporary:
        root = Path(temporary).resolve()
        package = root / "package"
        output = root / "packed"
        output.mkdir()
        with tarfile.open(path) as archive:
            for member in archive:
                if member.isdir():
                    continue
                destination = root / member.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.extractfile(member).read())
                destination.chmod(member.mode & 0o777)
        npmrc = root / "npmrc"
        npmrc.touch(mode=0o600)
        npmrc.write_text(f"registry={registry}\n//{parsed_registry.netloc}/:_authToken=${{NPM_TOKEN}}\n")
        isolated_env = {**env, "NPM_CONFIG_CACHE": str(root / "cache"),
                        "NPM_CONFIG_USERCONFIG": str(npmrc), "NPM_CONFIG_GLOBALCONFIG": str(root / "global-npmrc"),
                        "NPM_CONFIG_BROWSER": "false", "BROWSER": "false", "CI": "true"}
        packed = json.loads(run(["npm", "pack", ".", "--json", "--ignore-scripts", "--registry", registry,
                                 "--pack-destination", output], package, isolated_env, capture=True))
        if len(packed) != 1 or Path(packed[0]["filename"]).name != packed[0]["filename"]:
            raise ReleaseError("Unexpected npm repack output.")
        if sha256(output / packed[0]["filename"]) != sha256(path):
            raise ReleaseError("npm repack differs from reviewed archive; refusing publication.")
        try:
            run(["npm", "publish", ".", "--access", "public", "--ignore-scripts", "--registry", registry],
                package, isolated_env, capture=True, noninteractive=True)
        except ReleaseError:
            raise ReleaseError("Non-interactive npm publish failed. Check token write access, expiry and package "
                               "2FA policy; no browser was opened. Check registry state before retrying.") from None


def npm_publish_order(publication, version):
    parents = {f"irongraph-node-{version}.tgz", f"irongraph-{version}.tgz"}
    return sorted(publication.glob("*.tgz"), key=lambda path: (path.name in parents, path.name))


def wait_for_public_package(path, version):
    deadline = time.monotonic() + 1200
    while True:
        try:
            if existing_package(path, version, verify_download=True):
                return
        except RegistryPending:
            pass
        if time.monotonic() >= deadline:
            raise ReleaseError(f"Registry publication is still pending: {path.name}; resume after it becomes public.")
        print(f"Waiting for public registry checksum: {path.name}", flush=True)
        time.sleep(15)


def publish_registry_file(stage, config, state, path, python):
    submitted = state.setdefault("submitted", {})
    expected = state["checksums"][path.name]
    if path.name in submitted and submitted[path.name] != expected:
        raise ReleaseError("Previously submitted artifact checksum changed; refusing publication.")
    if path.name not in submitted and path.name not in state.get("published", []) and not existing_package(path, state["version"]):
        if path.suffix == ".tgz":
            publish_npm(path, {"NPM_TOKEN": config["NPM_TOKEN"]})
        elif path.suffix == ".whl":
            run([python, "-m", "twine", "upload", "--non-interactive", "--disable-progress-bar", path], stage,
                {"TWINE_USERNAME": "__token__", "TWINE_PASSWORD": config["MATURIN_PYPI_TOKEN"],
                 "TWINE_REPOSITORY_URL": "https://upload.pypi.org/legacy/"}, capture=True, noninteractive=True)
        else:
            from cargo_upload import CargoPublishError, publish_crate
            try:
                publish_crate(path, config["CARGO_REGISTRY_TOKEN"])
            except CargoPublishError as error:
                raise ReleaseError(str(error)) from None
        # Record acceptance BEFORE waiting for scanning/CDN propagation. A resumed
        # release must never submit an already accepted version a second time.
        submitted[path.name] = expected
        write_json(stage / "state.json", state)
        print(f"Upload accepted: {path.name}", flush=True)
    wait_for_public_package(path, state["version"])
    if path.name not in state.setdefault("published", []):
        state["published"].append(path.name)
    write_json(stage / "state.json", state)
    print(f"Public download and metadata verified: {path.name}", flush=True)


def audit_publication(publication, config, version):
    pattern = private_audit_pattern(config)
    for path in publication.iterdir():
        if path.suffix in (".tgz", ".whl", ".crate") or path.name.endswith(".tar.gz"):
            kind = {".tgz": "npm", ".whl": "wheel", ".crate": "cargo"}.get(path.suffix, "standalone")
            audit_archive(path, kind, version)
            contents = archive_files(path)
        else:
            contents = [(path.name, path.read_bytes())]
        for name, data in contents:
            if pattern.search(name.encode() + b"\0" + data):
                raise ReleaseError(f"Private data found in publication artifact: {path.name}")
        if path.suffix == ".a":
            data = path.read_bytes()
            if not data.startswith(b"!<arch>\n"):
                raise ReleaseError("Invalid native library archive.")
            position = 8
            while position < len(data):
                header = data[position:position + 60]
                if len(header) != 60 or header[58:] != b"`\n":
                    raise ReleaseError("Invalid native library member header.")
                if int(header[28:34].strip() or b"0") or int(header[34:40].strip() or b"0"):
                    raise ReleaseError("Native archive contains local ownership metadata.")
                size = int(header[48:58])
                position += 60 + size + size % 2
            if position != len(data):
                raise ReleaseError("Truncated native archive member.")
        elif path.suffix == ".whl":
            with zipfile.ZipFile(path) as archive:
                if archive.comment or any(info.extra or info.comment for info in archive.infolist()):
                    raise ReleaseError("Wheel contains extra archive metadata.")
        elif path.suffix in (".tgz", ".crate") or path.name.endswith(".tar.gz"):
            with tarfile.open(path) as archive:
                if any(member.uid or member.gid or member.uname or member.gname or member.pax_headers for member in archive):
                    raise ReleaseError("Package contains local archive ownership metadata.")
            with path.open("rb") as file:
                header = file.read(1024 * 1024)
            flags, end = header[3], 10
            if flags & 4:
                end += 2 + int.from_bytes(header[end:end + 2], "little")
            for flag in (8, 16):
                if flags & flag:
                    end = header.index(b"\0", end) + 1
            if flags & 2:
                end += 2
            if pattern.search(header[:end]):
                raise ReleaseError("Private data found in gzip archive metadata.")


def publish(stage, config, state):
    publication = stage / "publish"
    if {p.name for p in publication.iterdir()} != set(state["checksums"]):
        raise ReleaseError("Publication directory inventory changed; refusing unreviewed uploads.")
    for name, digest in state["checksums"].items():
        if (publication / name).is_symlink() or not (publication / name).is_file() or sha256(publication / name) != digest:
            raise ReleaseError("Staged publication artifacts changed; refusing upload.")
    audit_publication(publication, config, state["version"])
    prepare_binary_repository(config, publication)
    repo = config["IRONGRAPH_BINARY_REPO"]
    base = f"/repos/{repo}"
    tag = "v" + state["version"]
    release = github(config, base + f"/releases/tags/{tag}")
    if release is None:
        # Draft releases are not found by releases/tags on every GitHub deployment.
        releases = github(config, base + "/releases?per_page=100") or []
        release = next((item for item in releases if item["tag_name"] == tag), None)
    if release is None:
        release = github(config, base + "/releases", "POST", {
            "tag_name": tag, "name": "IronGraph " + tag, "draft": True,
            "body": (publication / "README.md").read_text(),
        })
    if release is None:
        raise ReleaseError("Could not create binary release.")
    # Registry packages are published to their registries, not duplicated on GitHub.
    # The SDK downloads one matching native library at build time.
    github_assets = {f"libirongraph_ffi-{target}.a" for target in NATIVE_TARGETS}
    github_assets.update(f"THIRD_PARTY_NOTICES-{target}.txt" for target in NATIVE_TARGETS)
    github_assets.add("native-manifest.json")
    if not github_assets.issubset(state["checksums"]):
        raise ReleaseError("Missing required GitHub binary assets.")
    if {asset["name"] for asset in release.get("assets", [])} - github_assets:
        raise ReleaseError("GitHub release contains assets outside the native libraries, notices, and manifest.")
    for name in sorted(github_assets):
        upload_asset(config, release, publication / name)
    uploaded = github(config, base + f"/releases/{release['id']}") or {}
    assets = {asset["name"]: asset for asset in uploaded.get("assets", [])}
    if set(assets) != github_assets or any(
            assets[name].get("digest") != "sha256:" + state["checksums"][name]
            or assets[name].get("size") != (publication / name).stat().st_size for name in github_assets):
        raise ReleaseError("GitHub asset inventory or checksums differ; release remains a draft.")
    if release.get("draft"):
        github(config, base + f"/releases/{release['id']}", "PATCH", {"draft": False})
    public_release = public_json(f"https://api.github.com/repos/{repo}/releases/tags/{tag}")
    if not public_release or public_release.get("draft") or public_release.get("author", {}).get("login") != "agentbusiness":
        raise ReleaseError("GitHub release is not publicly visible under the official account; resume verification.")
    for asset in public_release.get("assets", []):
        name = asset["name"]
        if name not in github_assets:
            raise ReleaseError("Unexpected public GitHub asset.")
        if state.setdefault("github_verified", {}).get(name) == state["checksums"][name]:
            continue
        deadline = time.monotonic() + 1200
        while True:
            try:
                verify_public_download(asset["browser_download_url"], state["checksums"][name])
                break
            except RegistryPending:
                if time.monotonic() >= deadline:
                    raise ReleaseError("GitHub public download still pending; resume verification.") from None
                time.sleep(15)
        state["github_verified"][name] = state["checksums"][name]
        write_json(stage / "state.json", state)
    if set(state.get("github_verified", {})) != github_assets:
        raise ReleaseError("GitHub public assets are incomplete; resume verification.")
    # Cargo's build verifier now has public access to the immutable native artifacts.
    python = venv_python(stage / "publish-tools")
    run([python, "-m", "pip", "install", "twine>=6,<7"])
    # Native npm children must exist before the root optional dependencies are published.
    packages = npm_publish_order(publication, state["version"])
    packages += sorted(publication.glob("*.whl"))
    packages += sorted(publication.glob("*.crate"))
    for path in packages:
        publish_registry_file(stage, config, state, path, python)


def prerequisites(config, upload):
    if config.get("MACOSX_DEPLOYMENT_TARGET", "15.0") != "15.0":
        raise ReleaseError("This release targets macOS 15.0; change the support matrix and package descriptions together to change that floor.")
    if host_target() != "aarch64-apple-darwin":
        raise ReleaseError("Run the complete release on macOS ARM64; Linux targets build in local Docker.")
    for command in ("cargo", "rustup", "node", "npm", "docker", "git", "xcrun", "rg"):
        if not shutil.which(command):
            raise ReleaseError(f"Install required local tool: {command}")
    run(["xcrun", "--find", "clang"], capture=True)
    for target in MOBILE_TARGETS:
        mobile_environment(ROOT, target, config)
    run(["docker", "info", "--format", "{{.OSType}}"], capture=True)
    if upload:
        missing = [key for key in SECRETS if not config.get(key)]
        if missing:
            raise ReleaseError("Fill .env.publish: " + ", ".join(missing))
        if config.get("IRONGRAPH_RELEASE_REVIEWED") != "yes":
            raise ReleaseError("Review LICENSE.txt and package READMEs, then set IRONGRAPH_RELEASE_REVIEWED=yes.")
        check_publish_auth(config)
    elif not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", config.get("IRONGRAPH_BINARY_REPO", "")):
        raise ReleaseError("Set IRONGRAPH_BINARY_REPO for the native artifact URLs before packaging.")


def build_matrix(stage, config):
    source, output = stage / "source", stage / "artifacts"
    cache, shared_cache = stage / "license-cache", ROOT / "target/release-license-cache"
    cache.mkdir(parents=True, exist_ok=True)
    if shared_cache.exists():
        shutil.copytree(shared_cache, cache, dirs_exist_ok=True)
    packaging_only = config.get("packaging_only", False)
    ensure_console(source, packaging_only)
    host_env = tool_environment(source, "aarch64-apple-darwin")
    if not packaging_only and not (stage / "rust-verified.json").exists():
        run(["node", "--test", "bindings/cli/test/lifecycle.test.cjs"], source)
        run([sys.executable, "tools/bindings/verify-ports.py"], source)
        run(["bash", "tools/bindings/verify-rust.sh"], source, host_env)
        write_json(stage / "rust-verified.json", {"version": current_version(source)})
    # Copy both Linux inputs before any platform build modifies generated files.
    for arch in ("arm64", "amd64") if TARGETS else ():
        container_stage = stage / ("linux-" + arch)
        container_source = container_stage / "source"
        if not container_source.exists():
            partial = container_stage / "source.partial"
            if partial.is_symlink():
                raise ReleaseError("Refusing symlinked container staging directory.")
            if partial.exists():
                shutil.rmtree(partial)
            shutil.copytree(source, partial, ignore=shutil.ignore_patterns("node_modules", "target", "*.node", "generated.d.ts"))
            partial.rename(container_source)
        # Notice collectors write per-target caches; no concurrent shared writes.
        shutil.copytree(cache, container_stage / "license-cache", dirs_exist_ok=True)
    logs = stage / "logs"
    logs.mkdir(exist_ok=True)

    def build_one(target):
        directory = output / target
        report = "packaging.json" if packaging_only else "qualification.json"
        if (directory / report).exists():
            if packaging_only:
                verify_packaging(directory, target, current_version(source))
            else:
                verify_standalone_report(directory, target, current_version(source))
            print(f"Reusing completed target: {target}", flush=True)
            return
        directory.mkdir(parents=True, exist_ok=True)
        options = ["--packaging-only"] if packaging_only else []
        commands = []
        if target == "aarch64-apple-darwin":
            commands.append([sys.executable, source / "tools/release/release.py", "build-target",
                             "--source", source, "--output", directory, "--target", target, *options])
        else:
            arch = "arm64" if target.startswith("aarch64") else "amd64"
            image = config.get("IRONGRAPH_MANYLINUX_" + arch.upper(),
                               "quay.io/pypa/manylinux_2_28_" + ("aarch64" if arch == "arm64" else "x86_64") + ":latest")
            if not re.fullmatch(r"[A-Za-z0-9./_:@-]+", image):
                raise ReleaseError("Invalid manylinux image reference.")
            tag = "irongraph-release-" + arch
            commands.append(["docker", "build", "--platform", "linux/" + arch, "--build-arg", "MANYLINUX_IMAGE=" + image,
                             "--tag", tag, source / "tools/release"])
            container_stage = stage / ("linux-" + arch)
            commands.append(["docker", "run", "--rm", "--platform", "linux/" + arch,
                 "--env", "CARGO_BUILD_JOBS=2", "--env", "CARGO_INCREMENTAL=0",
                 "--mount", f"type=bind,source={container_stage},target=/build",
                 "--mount", f"type=bind,source={directory},target=/out",
                 "--mount", "type=volume,source=irongraph-release-models,target=/root/.irongraph/models",
                 # Cargo's extraction locks live outside the registry mount, so
                 # concurrent containers need separate writable registry caches.
                 "--mount", ("type=volume,source=irongraph-release-registry,target=/root/.cargo/registry"
                             if arch == "arm64" else
                             "type=volume,source=irongraph-release-registry-amd64,target=/root/.cargo/registry"),
                 "--workdir", "/build/source", tag, "--source", "/build/source", "--output", "/out", "--target", target, *options])
        log = logs / (target + ".log")
        print(f"Building {target}; log: {log}", flush=True)
        with log.open("a") as output_log:
            for command in commands:
                result = subprocess.run([str(arg) for arg in command], cwd=source, env=clean_env(),
                                        stdin=subprocess.DEVNULL, stdout=output_log, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise ReleaseError(f"Build failed for {target}; inspect {log} and resume the same version.")
        print(f"Build complete: {target}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for future in concurrent.futures.as_completed([pool.submit(build_one, target) for target in TARGETS]):
            future.result()
    # Mobile builds only consume Rust sources. Keep them sequential to bound release-host memory.
    for target in MOBILE_TARGETS:
        directory = output / target
        if (directory / "mobile-build.json").exists():
            verify_mobile(directory, target, current_version(source))
        else:
            build_mobile(source, directory, target, config)
    for completed_cache in (cache, stage / "linux-arm64/license-cache", stage / "linux-amd64/license-cache"):
        if completed_cache.exists():
            shutil.copytree(completed_cache, shared_cache, dirs_exist_ok=True)


def release(args, config):
    global PRIVATE_BYTES
    PRIVATE_BYTES = private_audit_pattern(config)
    config["packaging_only"] = args.packaging_only
    version = (args.resume.removeprefix("v") if args.resume else
               next_version(current_version(), args.bump) if args.bump else current_version())
    if not VERSION_RE.fullmatch(version):
        raise ReleaseError("Use vMAJOR.MINOR.PATCH for --resume.")
    if args.dry_run:
        print(f"Plan: {current_version()} -> v{version}; local macOS ARM64 + Docker Linux ARM64/AMD64; "
              "wheels -> PyPI; embedded/React/standalone launcher and native executables -> npm; "
              "iOS 18+ ARM64 device/simulator and Android 12+ ARM64 libraries cross-build on macOS; "
              "wrapper -> crates.io; six native SDK libraries, target notices and native-manifest.json -> GitHub release.\n"
              "No files changed, builds started, credentials inspected remotely, or uploads performed.")
        return
    if args.check_auth:
        check_publish_auth(config)
        return
    if args.check:
        prerequisites(config, not args.build_only)
        print("release prerequisites passed")
        return
    prerequisites(config, not args.build_only)
    audit_source_privacy(ROOT, config)
    base = ROOT / "target/releases"
    base.mkdir(parents=True, exist_ok=True)
    with (base / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ReleaseError("Another local release is running.") from None
        stage = base / ("v" + version)
        if not args.resume:
            pending = [p.parent.name for p in base.glob("v*/state.json") if not read_json(p).get("complete")]
            if pending:
                raise ReleaseError("An unfinished release exists; use ./release.sh --resume " + pending[0])
            dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, text=True)
            if dirty.strip() and not args.build_only:
                raise ReleaseError("Commit the reviewed source changes before releasing; versioning uses a clean snapshot.")
            if stage.exists():
                raise ReleaseError("Release stage already exists; use --resume.")
            stage.mkdir()
            state = {"version": version, "source_fingerprint": fingerprint(), "complete": False, "staged": False,
                     "binary_repo": config["IRONGRAPH_BINARY_REPO"], "packaging_only": args.packaging_only,
                     "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
            write_json(stage / "state.json", state)
        else:
            if not (stage / "state.json").exists():
                raise ReleaseError("No staged release with that version.")
            state = read_json(stage / "state.json")
            config["packaging_only"] = state.get("packaging_only", False)
            if state.get("complete"):
                print(f"Release v{version} is already complete.")
                return
            if state["binary_repo"] != config["IRONGRAPH_BINARY_REPO"]:
                raise ReleaseError("Cannot change binary repository while resuming a release.")
            if state.get("uploaded"):
                finalize_versions(stage, state)
                print(f"Published v{version}; local version finalization completed.")
                return
            if state["source_fingerprint"] != fingerprint():
                raise ReleaseError("Source changed since staging; restore the reviewed release source before resuming.")
        finish_staging(stage, state)
        if not state.get("checksums"):
            build_matrix(stage, config)
            state["checksums"] = package_all(stage, config)
            write_json(stage / "state.json", state)
        if args.build_only:
            print(f"Built and verified v{version}. Review {stage / 'publish'}; publish with ./release.sh --publish --resume v{version}")
            return
        publish(stage, config, state)
        state["uploaded"] = True
        write_json(stage / "state.json", state)
        finalize_versions(stage, state)
        print(f"Published v{version}. Local package versions updated; review and commit those version changes.")


def main():
    parser = argparse.ArgumentParser(
        description="Build, privacy-check and publish IronGraph through token-authenticated APIs/CLIs. "
                    "Publishing requires an explicit --publish flag; browser fallback is disabled.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Commands:\n"
               "  ./release.sh --check-auth                     Check official tokens without publishing\n"
               "  ./release.sh --dry-run --bump patch           Preview the next version\n"
               "  ./release.sh --build-only --bump patch        Build and verify all packages locally\n"
               "  ./release.sh --publish --resume vX.Y.Z        Publish the reviewed staged version\n"
               "  ./release.sh --publish --bump patch           Build, verify and publish the next version\n\n"
               "Credentials: ignored .env.publish (mode 600), with the primary checkout used for managed worktrees.\n"
               "GITHUB_TOKEN, NPM_TOKEN, MATURIN_PYPI_TOKEN and CARGO_REGISTRY_TOKEN never enter builds.")
    parser.add_argument("command", nargs="?", choices=("release", "build-target", "verify-target", "verify-local", "build-standalone", "verify-standalone", "prepare-mobile", "build-mobile"), default="release")
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--bump", choices=("patch", "minor", "major"))
    version.add_argument("--resume", metavar="vMAJOR.MINOR.PATCH")
    parser.add_argument("--dry-run", action="store_true", help="Describe next release without changes or uploads.")
    parser.add_argument("--check", action="store_true", help="Check local tools and publishing prerequisites only.")
    parser.add_argument("--check-auth", action="store_true", help="Read-only GitHub/npm token checks; no builds or publication.")
    parser.add_argument("--packaging-only", action="store_true", help="Build and privacy-check packages without runtime or product test suites.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", dest="build_only", action="store_false", help="Publish the reviewed artifacts after every verification passes.")
    mode.add_argument("--build-only", dest="build_only", action="store_true", help="Build and verify; leave all registries untouched (default).")
    parser.set_defaults(build_only=True)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--target", choices=NATIVE_TARGETS)
    args = parser.parse_args()
    if args.command == "prepare-mobile":
        prepare_mobile(args.source.resolve(), load_config(release_config_path()))
    elif args.command == "build-mobile":
        if not args.output or args.target not in MOBILE_TARGETS:
            parser.error("build-mobile needs --output and a mobile --target")
        build_mobile(args.source.resolve(), args.output.resolve(), args.target, load_config(release_config_path()))
    elif args.command in {"build-target", "verify-target", "build-standalone", "verify-standalone"}:
        if not args.output or not args.target:
            parser.error(f"{args.command} needs --output and --target")
        if args.target not in TARGETS:
            parser.error(f"{args.command} needs a desktop target; use build-mobile for phone libraries")
        operation = {"build-target": build_target, "verify-target": qualify_target,
                     "build-standalone": build_standalone, "verify-standalone": verify_standalone}[args.command]
        if args.command == "verify-standalone":
            operation(args.source.resolve(), args.output.resolve(), args.target)
        else:
            operation(args.source.resolve(), args.output.resolve(), args.target,
                      config={"packaging_only": args.packaging_only})
    elif args.command == "verify-local":
        stage = ROOT / "target/release-local-verification" / fingerprint()[:16]
        # Persistent isolated staging supports expensive native builds without deleting shared work.
        if not (stage / "source").exists():
            stage_source(stage / "source", current_version())
        build_target(stage / "source", stage / "artifacts", host_target(), qualify=False)
    else:
        config = load_config(release_config_path())
        if not config.get("IRONGRAPH_BINARY_REPO"):
            remote = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=ROOT, text=True).strip()
            match = re.fullmatch(r"(?:https://github.com/|git@github.com:)([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?", remote)
            if match:
                config["IRONGRAPH_BINARY_REPO"] = match[1]
        release(args, config)


if __name__ == "__main__":
    try:
        main()
    except (ReleaseError, OSError, ValueError) as error:
        print(f"Release stopped: {error}", file=sys.stderr)
        sys.exit(1)
