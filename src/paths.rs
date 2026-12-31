//! Разрешение ресурсов относительно исполняемого файла.
//!
//! Ресурсы установки (dylib ONNX Runtime, ONNX-модель по умолчанию) ищутся
//! рядом с exe и в корне известной раскладки — не в текущем каталоге процесса:
//! рабочая директория не обязана совпадать с местом установки/крейта.

use std::path::{Path, PathBuf};

/// ORT-библиотека относительно корня установки (или крейта).
pub const ORT_REL: &str = ".models/ort/libonnxruntime.so";

/// ONNX-модель по умолчанию относительно корня установки (или крейта).
pub const MODEL_REL: &str = ".models/onnx/bs_roformer_sw_6stem_fp32.onnx";

/// Каталог исполняемого файла (канонический), если удалось определить.
pub fn exe_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
    exe.parent().map(Path::to_path_buf)
}

/// Не ищем исполняемый код в произвольных предках установки. Поддерживаем
/// `bin[/<платформа>]` и стандартные каталоги сборки и тестов Cargo.
fn resource_root(exe_dir: &Path) -> Option<&Path> {
    let profile = if exe_dir.ends_with("deps") {
        exe_dir.parent()?
    } else {
        exe_dir
    };
    if profile.ends_with("target/debug") || profile.ends_with("target/release") {
        return profile.parent()?.parent();
    }
    let bin = exe_dir
        .ancestors()
        .take(2)
        .find(|dir| dir.ends_with("bin"))?;
    bin.parent()
}

/// Сначала файл рядом с exe, затем в корне установки. Явные пути сюда не попадают.
pub fn find_exe_relative(exe_dir: &Path, rel: &str) -> Option<PathBuf> {
    std::iter::once(exe_dir)
        .chain(resource_root(exe_dir))
        .map(|dir| dir.join(rel))
        .find(|path| path.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("hexastem_paths_{}_{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn finds_resource_in_exe_dir_itself() {
        let root = tmp_root("direct");
        let file = root.join(ORT_REL);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, b"ort").unwrap();

        let found = find_exe_relative(&root, ORT_REL);

        assert_eq!(found.as_deref(), Some(file.as_path()));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn walks_up_from_nested_bin_dir() {
        let root = tmp_root("walk");
        let file = root.join(ORT_REL);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, b"ort").unwrap();
        let bin = root.join("bin/nested");
        std::fs::create_dir_all(&bin).unwrap();

        let found = find_exe_relative(&bin, ORT_REL);

        assert_eq!(found.as_deref(), Some(file.as_path()));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn cargo_layout_skips_directories_and_does_not_escape_project() {
        let root = tmp_root("cargo");
        let project = root.join("project");
        let bin = project.join("target/release");
        let library = project.join(ORT_REL);
        std::fs::create_dir_all(bin.join(ORT_REL)).unwrap();
        std::fs::create_dir_all(root.join(".models/ort")).unwrap();
        std::fs::write(root.join(ORT_REL), b"outside").unwrap();
        assert_eq!(find_exe_relative(&bin, ORT_REL), None);
        std::fs::create_dir_all(library.parent().unwrap()).unwrap();
        std::fs::write(&library, b"installed").unwrap();
        for dir in [bin, project.join("target/debug/deps"), project.join("bin")] {
            assert_eq!(find_exe_relative(&dir, ORT_REL).as_ref(), Some(&library));
        }
        assert_eq!(find_exe_relative(&project.join("unrelated"), ORT_REL), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn missing_resource_yields_none() {
        let root = tmp_root("missing");
        std::fs::create_dir_all(&root).unwrap();

        assert_eq!(find_exe_relative(&root, ORT_REL), None);

        std::fs::remove_dir_all(&root).unwrap();
    }
}
