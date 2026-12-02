fn main() {
    #[cfg(feature = "vaapi")]
    {
        println!("cargo:rerun-if-changed=src/vaapi.c");
        let mut compiler = cc::Build::new();
        for name in [
            "gstreamer-app-1.0",
            "gstreamer-video-1.0",
            "gstreamer-allocators-1.0",
            "gstreamer-va-1.0",
            "libva",
        ] {
            let lib = pkg_config::Config::new()
                .atleast_version(if name == "libva" { "1.12" } else { "1.24" })
                .probe(name)
                .expect("GStreamer VAAPI development packages");
            compiler.includes(lib.include_paths);
        }
        compiler.file("src/vaapi.c").compile("vultra_gst_va");
    }
}
