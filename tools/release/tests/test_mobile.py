"""Exercise release isolation with real object files, not mocked symbol tables."""
import importlib.util
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("mobile_release", Path(__file__).parents[1] / "release.py")
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)


class MobileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "source"
        self.root.mkdir()

    def fake_ndk(self):
        ndk = self.root / "sdk/ndk" / release.NDK_VERSION
        tools = ndk / "toolchains/llvm/prebuilt/darwin-x86_64/bin"
        tools.mkdir(parents=True)
        (ndk / "source.properties").write_text("Pkg.Revision = " + release.NDK_VERSION + "\n")
        for name in ("aarch64-linux-android31-clang", "aarch64-linux-android31-clang++",
                     "llvm-ar", "llvm-nm", "llvm-objcopy", "ld.lld"):
            (tools / name).touch()
        return ndk, tools

    def test_c_api_matches_header_and_mobile_targets_do_not_change_desktop_packages(self):
        header = (release.ROOT / "crates/ffi/include/irongraph.h").read_text()
        self.assertEqual(set(re.findall(r"\b(irongraph_\w+)\(", header)), release.C_API)
        self.assertEqual(set(release.NATIVE_TARGETS) - set(release.TARGETS), set(release.MOBILE_TARGETS))
        self.assertEqual(len(release.TARGETS), 3)

    def test_release_subprocesses_use_stable_even_when_path_prefers_homebrew(self):
        (self.root / "rust-toolchain.toml").write_text('[toolchain]\nchannel="stable"\n')
        result = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with patch.object(release.subprocess, "check_output", return_value="/pinned/bin/rustc\n") as probe, \
             patch.object(release.subprocess, "run", return_value=result) as execute:
            release.run(["cargo", "--version"], self.root)
        self.assertEqual(probe.call_args.args[0], ["rustup", "which", "--toolchain", "stable", "rustc"])
        env = execute.call_args.kwargs["env"]
        self.assertTrue(env["PATH"].startswith("/pinned/bin" + os.pathsep))
        self.assertEqual(env["RUSTC"], "/pinned/bin/rustc")
        self.assertEqual(env["RUSTUP_TOOLCHAIN"], "stable")

    def test_mobile_notices_use_target_dependencies_and_the_build_compilers_stdlib(self):
        (self.root / "rust-toolchain.toml").write_text('[toolchain]\nchannel="stable"\n')
        with patch.object(release.subprocess, "check_output", return_value="/pinned/bin/rustc\n"), \
             patch.object(release, "run", return_value="{}") as metadata, \
             patch("notices.collect", return_value=("notices", [])) as collect:
            release.license_notices(self.root, {}, "aarch64-apple-ios")
        self.assertEqual(metadata.call_args.args[0][-2:], ["--filter-platform", "aarch64-apple-ios"])
        self.assertEqual(collect.call_args.kwargs["root_packages"], {"irongraph-ffi"})
        self.assertEqual(collect.call_args.args[2]["RUSTC"], "/pinned/bin/rustc")
        self.assertTrue(collect.call_args.args[2]["PATH"].startswith("/pinned/bin" + os.pathsep))

    def test_android_environment_uses_pinned_ndk_and_api_31_for_c_and_rust(self):
        ndk, tools = self.fake_ndk()
        with patch.object(release, "host_target", return_value="aarch64-apple-darwin"):
            env = release.mobile_environment(self.root, "aarch64-linux-android", {"ANDROID_NDK_HOME": str(ndk)})
        self.assertEqual(env["CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER"], str((tools / "aarch64-linux-android31-clang").resolve()))
        self.assertEqual(env["CC_aarch64_linux_android"], env["CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER"])
        self.assertEqual(env["ANDROID_PLATFORM"], "android-31")
        (ndk / "source.properties").write_text("Pkg.Revision = 28.0.0\n")
        with self.assertRaisesRegex(release.ReleaseError, release.NDK_VERSION):
            release.android_tools({"ANDROID_NDK_HOME": str(ndk)})

    def test_ios_device_and_simulator_select_distinct_sdks_and_floor(self):
        for target, sdk in zip(release.MOBILE_TARGETS[:2], ("iphoneos", "iphonesimulator")):
            with patch.object(release, "host_target", return_value="aarch64-apple-darwin"), \
                 patch.object(release, "run", side_effect=["/sdk\n", "18.0\n"]) as run:
                env = release.mobile_environment(self.root, target, {})
            self.assertEqual(run.call_args_list[0].args[0], ["xcrun", "--sdk", sdk, "--show-sdk-path"])
            self.assertEqual(env["IPHONEOS_DEPLOYMENT_TARGET"], "18.0")
            self.assertEqual(env["IRONGRAPH_IOS_SDKROOT"], "/sdk")
            with patch.dict(os.environ, {"SDKROOT": "/inherited-ios-sdk"}):
                self.assertNotIn("SDKROOT", release.clean_env(env))

    def test_mobile_build_only_compiles_ffi_and_receipt_detects_tampering(self):
        ndk, _ = self.fake_ndk()
        (self.root / "Cargo.toml").write_text('[package]\nversion="0.1.16"\n')
        output = self.root / "output"
        def seal(source, original, archive, target, config):
            archive.write_bytes(b"library fixture")
        with patch.object(release, "host_target", return_value="aarch64-apple-darwin"), \
             patch.object(release, "run") as run, patch.object(release, "seal_native_archive", side_effect=seal), \
             patch.object(release, "license_notices", return_value=("phone notices", [])) as notices:
            release.build_mobile(self.root, output, "aarch64-linux-android", {"ANDROID_NDK_HOME": str(ndk)})
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(commands[-2], ["cargo", "build", "--release", "--locked", "--target",
                                       "aarch64-linux-android", "-p", "irongraph-ffi"])
        self.assertEqual(commands[-1], ["cargo", "test", "--locked", "--no-run", "--test", "embedded",
                                        "--target", "aarch64-linux-android"])
        self.assertEqual(len(commands), 4)
        notices.assert_called_once()
        self.assertEqual(notices.call_args.args[2], "aarch64-linux-android")
        toolchain = Path(release.tool_environment(self.root, "aarch64-linux-android")["CARGO_TARGET_DIR"]) / "toolchains/android.toolchain.cmake"
        self.assertIn("ANDROID_ABI arm64-v8a", toolchain.read_text())
        self.assertIn("ANDROID_PLATFORM android-31", toolchain.read_text())
        release.verify_mobile(output, "aarch64-linux-android", "0.1.16")
        (output / "THIRD_PARTY_NOTICES.txt").write_text("changed")
        with self.assertRaisesRegex(release.ReleaseError, "artifact changed"):
            release.verify_mobile(output, "aarch64-linux-android", "0.1.16")

    def compile_archive(self, target, tools):
        definitions = "extern int private_helper(void);\n" + "\n".join(
            f"int {name}(void) {{ return private_helper(); }}" for name in sorted(release.C_API))
        (self.root / "api.c").write_text(definitions)
        (self.root / "helper.c").write_text("int tentative; int private_helper(void) { return tentative + 7; }")
        flags = []
        if "-apple-" in target:
            env = release.tool_environment(self.root, "aarch64-apple-darwin")
            # Reproduce native dependencies that default to common C symbols.
            flags = ["-fcommon", *env.get("CFLAGS_aarch64_apple_darwin", "").split()]
        for name in ("api", "helper"):
            release.run(["clang", "-target", target, *flags, "-c", self.root / (name + ".c"), "-o", self.root / (name + ".o")])
        archive = self.root / "input.a"
        release.run([tools / "llvm-ar", "rcsD", archive, self.root / "api.o", self.root / "helper.o"])
        return archive

    def test_package_matrix_publishes_all_checksums_and_notices_without_phone_packages(self):
        version = "0.1.16"
        stage, source = self.root.parent, self.root
        (source / "Cargo.toml").write_text(f'[package]\nversion="{version}"\n')
        (source / "rust-toolchain.toml").write_text('[toolchain]\nchannel="stable"\n')
        for name in ("README.md", "LICENSE.txt"):
            (source / name).write_text("public terms")
        for binding in ("rust", "javascript"):
            (source / "bindings" / binding).mkdir(parents=True)
        for target in release.NATIVE_TARGETS:
            directory = stage / "artifacts" / target
            directory.mkdir(parents=True)
            library = f"libirongraph_ffi-{target}.a"
            (directory / library).write_text("library: " + target)
            (directory / "THIRD_PARTY_NOTICES.txt").write_text("notices: " + target)
            if target in release.MOBILE_TARGETS:
                release.write_json(directory / "mobile-build.json", {
                    "target": target, "version": version, "exports": sorted(release.C_API),
                    "deployment_target": "31" if target.endswith("android") else "18.0",
                    "ndk_version": release.NDK_VERSION if target.endswith("android") else None,
                    "runtime_tests": False,
                    "artifacts": {name: release.sha256(directory / name) for name in (library, "THIRD_PARTY_NOTICES.txt")},
                })
            else:
                suffix = release.TARGETS[target]
                for name in (f"irongraph-node-{version}.tgz", f"irongraph-node-{suffix}-{version}.tgz",
                             f"irongraph-{version}.tgz", f"irongraph-cli-{suffix}-{version}.tgz",
                             f"irongraph-{version}-{target}.tar.gz"):
                    (directory / name).write_text("desktop package")
                (directory / "wheels").mkdir()
                (directory / "wheels" / (suffix + ".whl")).write_text("wheel")
        captured = {}
        def run(command, cwd=None, env=None):
            if command[:2] == ["cargo", "package"]:
                captured.update(release.read_json(cwd / "native-manifest.json"))
                crate = stage / "sdk-package/package" / f"irongraph-sdk-{version}.crate"
                crate.parent.mkdir(parents=True)
                crate.write_text("packaged SDK")
        def pack(directory, output):
            archive = output / f"irongraph-client-{version}.tgz"
            archive.write_text("browser package")
            return archive
        with patch.object(release, "verify_qualification"), patch.object(release, "verify_native_exports") as exports, \
             patch.object(release, "package_legal"), patch.object(release, "audit_archive"), \
             patch.object(release, "npm_notices", return_value="browser notices"), \
             patch.object(release, "run", side_effect=run), patch.object(release, "npm_pack", side_effect=pack):
            checksums = release.package_all(stage, {"packaging_only": True, "IRONGRAPH_BINARY_REPO": "owner/repo"})
        publication = stage / "publish"
        manifest = release.read_json(publication / "native-manifest.json")
        self.assertEqual(captured, manifest)
        self.assertEqual(set(manifest["targets"]), set(release.NATIVE_TARGETS))
        self.assertEqual({call.args[2] for call in exports.call_args_list}, set(release.NATIVE_TARGETS))
        for target in release.NATIVE_TARGETS:
            name = f"libirongraph_ffi-{target}.a"
            self.assertEqual(manifest["targets"][target], {
                "sha256": checksums[name],
                "url": f"https://github.com/owner/repo/releases/download/v{version}/{name}",
            })
            self.assertEqual((publication / f"THIRD_PARTY_NOTICES-{target}.txt").read_text(), "notices: " + target)
        self.assertEqual(len(list(publication.glob("*.whl"))), 3)
        self.assertEqual(len(list(publication.glob("*.tar.gz"))), 3)

    @unittest.skipUnless(shutil.which("clang") and shutil.which("rustc"), "requires native compiler tools")
    def test_elf_archive_localization_preserves_cross_object_references(self):
        # NDK tools use the same LLVM relocatable-link and localization machinery.
        # This fixture checks it without claiming a real Android engine build.
        llvm = release.llvm_objcopy(release.ROOT).parent
        ndk, tools = self.fake_ndk()
        for name in ("llvm-ar", "llvm-nm", "llvm-objcopy", "ld.lld"):
            (tools / name).unlink()
            (tools / name).symlink_to(llvm / ("rust-lld" if name == "ld.lld" else name))
        archive = self.compile_archive("aarch64-linux-android31", llvm)
        config = {"ANDROID_NDK_HOME": str(ndk)}
        with self.assertRaisesRegex(release.ReleaseError, "private_helper"):
            release.verify_native_exports(release.ROOT, archive, "aarch64-linux-android", config)
        sealed = self.root / "sealed.a"
        release.seal_native_archive(release.ROOT, archive, sealed, "aarch64-linux-android", config)
        # A caller's conflicting helper can now coexist, and the archive has no
        # unresolved helper reference that could bind to the caller's definition.
        undefined = release.run([tools / "llvm-nm", "--undefined-only", sealed], capture=True)
        self.assertNotIn("private_helper", undefined)
        (self.root / "caller.c").write_text("extern int irongraph_call_v1(void); int private_helper(void) { return 42; } int entry(void) { return irongraph_call_v1(); }")
        release.run(["clang", "-target", "aarch64-linux-android31", "-c", self.root / "caller.c", "-o", self.root / "caller.o"])
        release.run([tools / "ld.lld", "-r", self.root / "caller.o", "--whole-archive", sealed,
                     "--no-whole-archive", "-o", self.root / "application.o"])

    @unittest.skipUnless(platform.system() == "Darwin" and platform.machine() == "arm64", "requires macOS ARM64")
    def test_macho_archive_links_and_runs_with_conflicting_c_symbol(self):
        llvm = release.llvm_objcopy(release.ROOT).parent
        archive = self.compile_archive("arm64-apple-macos15", llvm)
        sealed = self.root / "sealed.a"
        release.seal_native_archive(release.ROOT, archive, sealed, "aarch64-apple-darwin")
        (self.root / "caller.c").write_text("extern int irongraph_call_v1(void); int private_helper(void) { return 42; } int main(void) { return irongraph_call_v1() != 7 || private_helper() != 42; }")
        release.run(["clang", self.root / "caller.c", sealed, "-o", self.root / "application"])
        release.run([self.root / "application"])

    @unittest.skipUnless(platform.system() == "Linux" or
                         (platform.system() == "Darwin" and platform.machine() == "arm64"), "requires a release host")
    def test_bundled_rust_runtime_coexists_with_rust_application(self):
        (self.root / "library.rs").write_text("\n".join(
            '#[unsafe(no_mangle)] pub extern "C" fn ' + name + '() -> usize { format!("runtime {}", 42).len() }'
            for name in sorted(release.C_API)))
        original, sealed = self.root / "rust.a", self.root / "sealed.a"
        release.run(["rustc", "--crate-type=staticlib", "--edition=2024", "-C", "opt-level=1",
                     self.root / "library.rs", "-o", original])
        release.seal_native_archive(release.ROOT, original, sealed, release.host_target())
        (self.root / "main.rs").write_text('unsafe extern "C" { fn irongraph_call_v1() -> usize; } fn main() { assert_eq!(unsafe { irongraph_call_v1() }, format!("runtime {}", 42).len()); }')
        release.run(["rustc", "--edition=2024", self.root / "main.rs", "-C", "link-arg=" + str(sealed), "-o", self.root / "application"])
        release.run([self.root / "application"])


if __name__ == "__main__":
    unittest.main()
