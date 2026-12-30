//! Changing one model must not require checking another: a model crate never depends on another model's crate. Code that is really the
//! same structure lives in `model_shared`; everything else is written out in each model.

use std::path::Path;

#[test]
fn models_do_not_depend_on_each_other() {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("simulator/models");
    let manifests: Vec<_> = std::fs::read_dir(models).unwrap().map(|entry| entry.unwrap().path().join("Cargo.toml")).filter(|path| path.exists()).collect();
    assert!(!manifests.is_empty());
    for path in manifests {
        let manifest = std::fs::read_to_string(&path).unwrap();
        for line in manifest.lines().filter(|line| line.starts_with("model-")) {
            assert!(line.starts_with("model-testing ") || line.starts_with("model-shared "), "{} depends on another model: {line}", path.display());
        }
    }
}
