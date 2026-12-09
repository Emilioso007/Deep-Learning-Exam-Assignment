use burn_onnx::ModelGen;

fn main() {
    println!("cargo:rerun-if-changed=assets/resnet18.onnx");
    ModelGen::new()
        .input("assets/resnet18.onnx")
        .out_dir("model/")
        .run_from_script();
}