//! Changing one model must not require checking another: a model folder never references another model's folder. Code that is
//! really the same structure lives in a `SHARED` module; everything else is written out in each model.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Modules every model may use. They must not reference a model themselves.
const SHARED: [&str; 14] = [
    "arch_comparison", "coupling_tests", "dflash2_draft", "dspark_draft", "expert_exchange", "glm53_flash_config", "glm53_flash_weights", "golden", "gqa_blocks", "grouped_experts",
    "iterwise", "llama3_config", "pipeline", "query_shard",
];

/// Two deployments of the same model: (user, owner), one direction only.
const SAME_MODEL: [(&str, &str); 2] = [("glm53_flash_dp_ep", "glm53_flash_tp"), ("llama3_dense", "llama3_dense_tp")];

/// First names of every path that starts with `prefix`: `prefix::a::b` gives a, `prefix::{a::b, c}` gives a and c.
fn names_after<'a>(code: &'a str, prefix: &str) -> Vec<&'a str> {
    fn first_name(path: &str) -> &str {
        let path = path.trim_start();
        &path[..path.find(|character: char| !character.is_alphanumeric() && character != '_').unwrap_or(path.len())]
    }
    let mut names = Vec::new();
    for (start, _) in code.match_indices(prefix) {
        if code[..start].ends_with(|character: char| character.is_alphanumeric() || character == '_') {
            continue;
        }
        let rest = &code[start + prefix.len()..];
        let Some(items) = rest.strip_prefix('{') else {
            names.push(first_name(rest));
            continue;
        };
        names.push(first_name(items));
        let mut depth = 1;
        for (index, character) in items.char_indices() {
            match character {
                '{' => depth += 1,
                '}' => depth -= 1,
                ',' if depth == 1 => names.push(first_name(&items[index + 1..])),
                _ => {}
            }
            if depth == 0 {
                break;
            }
        }
    }
    names
}

fn rust_files(directory: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(directory).unwrap().map(|entry| entry.unwrap().path())
        .flat_map(|path| if path.is_dir() { rust_files(&path) } else { vec![path] })
        .filter(|path| path.extension().is_some_and(|extension| extension == "rs"))
        .collect()
}

#[test]
fn paths_are_split_into_first_names() {
    let code = "use crate::unison::model::{ergo::batch::{a, b}, kimi_k31, pipeline::c}; super::ergo::x(); my_model::llama();";
    assert_eq!(names_after(code, "model::"), ["ergo", "kimi_k31", "pipeline"]);
    assert_eq!(names_after(code, "super::"), ["ergo"]);
}

#[test]
fn models_do_not_reference_each_other() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("simulator/src/unison/model");
    // The top-level module a file belongs to: `ergo/batch.rs` and `ergo.rs` are both `ergo`.
    let owner = |path: &Path| path.strip_prefix(&root).unwrap().iter().next().unwrap().to_str().unwrap().trim_end_matches(".rs").to_string();
    let files = rust_files(&root);
    let modules: BTreeSet<String> = files.iter().map(|path| owner(path)).collect();
    for name in SHARED.iter().chain(SAME_MODEL.iter().flat_map(|(user, used)| [user, used])) {
        assert!(modules.contains(*name), "{name} no longer exists: remove it from the lists above");
    }
    let mut violations = BTreeSet::new();
    for path in &files {
        let user = owner(path);
        let source = std::fs::read_to_string(path).unwrap();
        let code: String = source.lines().filter(|line| !line.trim_start().starts_with("//")).flat_map(|line| [line, "\n"]).collect();
        for used in ["model::", "super::"].iter().flat_map(|prefix| names_after(&code, prefix)) {
            let allowed = used == user || SHARED.contains(&used) || SAME_MODEL.contains(&(user.as_str(), used));
            if user != "coupling_tests" && modules.contains(used) && !allowed {
                violations.insert(format!("{} -> {used}", path.strip_prefix(&root).unwrap().display()));
            }
        }
    }
    assert!(violations.is_empty(), "a model references another model:\n{violations:#?}");
}
