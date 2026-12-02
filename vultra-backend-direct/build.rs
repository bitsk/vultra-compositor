// SPDX-License-Identifier: GPL-3.0-or-later
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-env-changed=GLSLANG_VALIDATOR");
    println!("cargo:rerun-if-env-changed=VULTRA_DIRECT_SHADER_INPUTS");
    println!("cargo:rerun-if-changed=shader-programs.txt");
    println!("cargo:rerun-if-changed=shaders");
    for entry in std::fs::read_dir("shaders").expect("read Direct shader inputs") {
        println!("cargo:rerun-if-changed={}", entry.unwrap().path().display());
    }

    let compiler = env::var_os("GLSLANG_VALIDATOR").unwrap_or_else(|| "glslangValidator".into());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for line in include_str!("shader-programs.txt")
        .lines()
        .filter(|s| !s.starts_with('#') && !s.is_empty())
    {
        let mut fields = line.split_whitespace();
        let program = fields.next().expect("missing program name");
        let source = fields.next().expect("missing shader input");
        let status = Command::new(&compiler)
            .args(["-V", "--target-env", "vulkan1.1"])
            .args(fields)
            .arg("-o")
            .arg(out.join(program))
            .arg(PathBuf::from("shaders").join(source))
            .status()
            .expect("run glslangValidator");
        assert!(status.success(), "failed to compile {program}");
    }
}
