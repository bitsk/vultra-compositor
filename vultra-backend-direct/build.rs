// SPDX-License-Identifier: GPL-3.0-or-later
use std::{env, path::PathBuf, process::Command};

// Read fragment outputs from the compiled module so a new pipeline cannot
// select a destination blend factor whose source the shader never writes.
fn dual_source(bytes: &[u8]) -> bool {
    use std::collections::{BTreeMap, BTreeSet};
    let words: Vec<_> = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(words[0], 0x0723_0203);
    let mut code = &words[5..];
    let mut outputs = BTreeSet::new();
    let mut locations = BTreeMap::new();
    let mut indices = BTreeMap::new();
    while let Some(&header) = code.first() {
        let (instruction, rest) = code.split_at((header >> 16) as usize);
        match (header & 0xffff, &instruction[1..]) {
            (59, [_, id, 3, ..]) => {
                outputs.insert(*id);
            } // OpVariable Output
            (71, [id, 30, location]) => {
                locations.insert(*id, *location);
            }
            (71, [id, 32, index]) => {
                indices.insert(*id, *index);
            }
            _ => {}
        }
        code = rest;
    }
    let colour: BTreeSet<_> = outputs
        .into_iter()
        .filter_map(|id| {
            locations
                .get(&id)
                .map(|&location| (location, *indices.get(&id).unwrap_or(&0)))
        })
        .collect();
    assert!(
        colour == BTreeSet::from([(0, 0)]) || colour == BTreeSet::from([(0, 0), (0, 1)]),
        "unexpected fragment outputs: {colour:?}"
    );
    colour.contains(&(0, 1))
}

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
        if source.ends_with(".frag") {
            let dual = dual_source(&std::fs::read(out.join(program)).unwrap());
            std::fs::write(out.join(format!("{program}.dual")), dual.to_string()).unwrap();
        }
    }
}
