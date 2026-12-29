use std::env;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

fn emit(line: &str) -> io::Result<()> {
    let mut out = io::stdout().lock();
    out.write_all(line.as_bytes())?;
    out.write_all(b"\n")
}

fn emit_err(msg: &str) {
    let mut err = io::stderr().lock();
    let _ = err.write_all(msg.as_bytes());
    let _ = err.write_all(b"\n");
}

fn build_stub_hal(manifest_dir: &Path) -> Result<(), String> {
    let out_dir = PathBuf::from(env::var("OUT_DIR").map_err(|_| "missing OUT_DIR".to_owned())?);
    let stub_c = manifest_dir.join("src").join("stub_hal.c");
    let include_dir = manifest_dir
        .join("..")
        .join("..")
        .join("hal")
        .join("include");
    let obj_path = out_dir.join("stub_hal.o");
    let lib_path = out_dir.join("libqwen4_hal_stub.a");

    let cc_status = Command::new("cc")
        .arg("-std=c11")
        .arg("-O2")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-c")
        .arg("-I")
        .arg(&include_dir)
        .arg(&stub_c)
        .arg("-o")
        .arg(&obj_path)
        .status()
        .map_err(|e| format!("failed to spawn cc: {e}"))?;
    if !cc_status.success() {
        return Err("cc failed compiling src/stub_hal.c".to_owned());
    }

    let ar_status = Command::new("ar")
        .arg("rcs")
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .map_err(|e| format!("failed to spawn ar: {e}"))?;
    if !ar_status.success() {
        return Err("ar failed archiving libqwen4_hal_stub.a".to_owned());
    }

    emit("cargo:rerun-if-changed=src/stub_hal.c").map_err(|e| e.to_string())?;
    emit(&format!(
        "cargo:rerun-if-changed={}",
        include_dir.join("qwen4_hal.h").display()
    ))
    .map_err(|e| e.to_string())?;
    emit("cargo:rustc-cfg=stub_hal").map_err(|e| e.to_string())?;
    emit(&format!(
        "cargo:rustc-link-search=native={}",
        out_dir.display()
    ))
    .map_err(|e| e.to_string())?;
    emit("cargo:rustc-link-lib=static=qwen4_hal_stub").map_err(|e| e.to_string())?;
    Ok(())
}

fn link_real_hal(manifest_dir: &Path) -> Result<(), String> {
    let hal_dir = manifest_dir.join("..").join("..").join("hal");
    let hal_build = hal_dir.join("build");
    let hal_lib = hal_build.join("libqwen4_hal.a");
    if !hal_lib.is_file() {
        let status = Command::new("make")
            .arg("-C")
            .arg(&hal_dir)
            .arg("-j")
            .arg("lib")
            .status()
            .map_err(|e| format!("failed to spawn make for hal: {e}"))?;
        if !status.success() {
            return Err("make -C hal lib failed".to_owned());
        }
    }
    emit(&format!("cargo:rerun-if-changed={}", hal_lib.display())).map_err(|e| e.to_string())?;
    emit(&format!(
        "cargo:rustc-link-search=native={}",
        hal_build.display()
    ))
    .map_err(|e| e.to_string())?;
    emit("cargo:rustc-link-lib=static=qwen4_hal").map_err(|e| e.to_string())?;
    emit("cargo:rustc-link-lib=framework=Metal").map_err(|e| e.to_string())?;
    emit("cargo:rustc-link-lib=framework=Foundation").map_err(|e| e.to_string())?;
    emit("cargo:rustc-link-lib=framework=IOSurface").map_err(|e| e.to_string())?;
    emit("cargo:rustc-link-lib=framework=CoreFoundation").map_err(|e| e.to_string())?;
    emit("cargo:rustc-link-lib=framework=Accelerate").map_err(|e| e.to_string())?;
    emit("cargo:rustc-link-lib=objc").map_err(|e| e.to_string())?;
    emit("cargo:rustc-link-lib=c++").map_err(|e| e.to_string())?;
    Ok(())
}

fn run() -> Result<(), String> {
    emit("cargo:rerun-if-env-changed=NC_OFFLINE_STUB_HAL").map_err(|e| e.to_string())?;
    emit("cargo:rustc-check-cfg=cfg(stub_hal)").map_err(|e| e.to_string())?;
    let manifest_dir = PathBuf::from(
        env::var("CARGO_MANIFEST_DIR").map_err(|_| "missing CARGO_MANIFEST_DIR".to_owned())?,
    );
    // Metal exists only on macOS, so every other target can only link the stub. Defaulting to it
    // lets a plain "cargo test" run the protocol suite on Linux.
    let requested = env::var("NC_OFFLINE_STUB_HAL").ok();
    let is_macos = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    let use_stub = requested.as_deref().map_or(!is_macos, |value| value == "1");
    if use_stub && requested.is_none() {
        emit("cargo:warning=no Metal on this target: linking the stub HAL, not a real engine")
            .map_err(|e| e.to_string())?;
    }
    if use_stub {
        build_stub_hal(&manifest_dir)
    } else {
        link_real_hal(&manifest_dir)
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            emit_err(&msg);
            ExitCode::FAILURE
        }
    }
}
