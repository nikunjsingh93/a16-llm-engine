//! Sets `gpu` where the code for NVIDIA cards belongs in: Linux on x86-64.
fn main() {
    println!("cargo:rustc-check-cfg=cfg(gpu)");
    println!("cargo:rerun-if-changed=build.rs");
    let v = |k: &str| std::env::var(format!("CARGO_CFG_TARGET_{k}")).unwrap_or_default();
    if v("OS") == "linux" && v("ARCH") == "x86_64" {
        println!("cargo:rustc-cfg=gpu");
    }
}
