//! Локальная папка как хранилище: реализация [`SmbOps`] поверх `std::fs`.
//!
//! Назначение — smoke-тесты и отладка пайплайна без сети (флаг `--local`):
//! `remote_dir` читается прямо с диска, без трансляции путей. Семантика
//! повторяет `SmbClient`: rename отказывает при существующем целевом пути
//! (защита от перезаписи — шаг `CONVERTED_`), get создаёт локальную
//! родительскую директорию при необходимости.

use std::ffi::OsStr;
use std::fs;
use std::io::{self, Read};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::AppError;
use crate::pipeline::SmbOps;
use crate::smb::SmbEntry;

/// Хранилище — локальная папка (без состояния: пути используются как есть).
#[derive(Debug, Clone, Copy, Default)]
pub struct LocalFs;

/// Точка подключения файлового менеджера текущего сеанса.
pub(crate) fn gvfs_root() -> Option<PathBuf> {
    let runtime = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| {
            let uid = fs::metadata("/proc/self").ok()?.uid();
            Some(Path::new("/run/user").join(uid.to_string()))
        })?;
    Some(runtime.join("gvfs"))
}

pub(crate) fn is_gvfs(path: &Path) -> bool {
    gvfs_root().is_some_and(|root| path.starts_with(root))
}

/// `AppError::Io` с путём (все операции локального диска).
fn io_error(path: &Path, source: std::io::Error) -> AppError {
    AppError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Свободно для текущего пользователя, не включая резерв файловой системы.
pub(crate) fn available_bytes(dir: &Path) -> Result<u64, AppError> {
    let out = std::process::Command::new("/usr/bin/df")
        .args(["-B1", "--output=avail", "--"])
        .arg(dir)
        .env("LC_ALL", "C")
        .output()
        .map_err(|e| io_error(dir, e))?;
    if out.status.success() {
        if let Some(value) = String::from_utf8_lossy(&out.stdout)
            .lines()
            .nth(1)
            .and_then(|line| line.trim().parse().ok())
        {
            return Ok(value);
        }
    }
    Err(AppError::Pipeline(format!(
        "df: не удалось проверить свободное место `{}`",
        dir.display()
    )))
}

pub(crate) fn check_space(dir: &Path, need: u64, free: u64) -> Result<(), AppError> {
    if need > free {
        return Err(AppError::Pipeline(format!(
            "Недостаточно места `{}`: нужно {} МиБ, доступно {} МиБ",
            dir.display(),
            need.div_ceil(1 << 20),
            free >> 20
        )));
    }
    Ok(())
}

/// Новый каталог на той же ФС, что и цель. Удаляем только свою попытку,
/// никогда не захватываем остатки других запусков после сбоя процесса.
pub(crate) struct StagedDir {
    path: PathBuf,
}

pub(crate) fn unique_dir(parent: &Path, suffix: &str) -> Result<PathBuf, AppError> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    // Потерянное сетевое подключение нельзя воссоздавать как локальную папку.
    if !is_gvfs(parent) {
        fs::create_dir_all(parent).map_err(|e| io_error(parent, e))?;
    }
    loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!(".hexastem-{}-{id}.{suffix}", std::process::id()));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io_error(&path, e)),
        }
    }
}

impl StagedDir {
    pub(crate) fn new(parent: &Path) -> Result<Self, AppError> {
        Ok(Self {
            path: unique_dir(parent, "part")?,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// На Linux rename каталога не заменяет непустую директорию или файл.
    pub(crate) fn publish(mut self, target: &Path) -> Result<(), AppError> {
        if is_gvfs(target) {
            gvfs_move(&self.path, target)?;
        } else {
            fs::rename(&self.path, target).map_err(|e| io_error(target, e))?;
        }
        self.path.clear();
        Ok(())
    }
}

impl Drop for StagedDir {
    fn drop(&mut self) {
        if !self.path.as_os_str().is_empty() {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

/// Сравнение без загрузки длинного FLAC целиком. Симлинки и каталоги не
/// считаются готовыми стемами даже при совпадающем размере.
pub(crate) fn verify_existing(local: &Path, target: &Path) -> Result<fs::Metadata, AppError> {
    let conflict = || {
        AppError::Config(format!(
            "стем `{}` уже существует и не совпадает с результатом; замена запрещена",
            target.display()
        ))
    };
    let meta = target.symlink_metadata().map_err(|e| io_error(target, e))?;
    if !meta.is_file() || meta.len() != local.metadata().map_err(|e| io_error(local, e))?.len() {
        return Err(conflict());
    }
    let mut left = fs::File::open(local).map_err(|e| io_error(local, e))?;
    let mut right = fs::File::open(target).map_err(|e| io_error(target, e))?;
    let mut a = vec![0; 65536];
    let mut b = vec![0; a.len()];
    loop {
        let n = left.read(&mut a).map_err(|e| io_error(local, e))?;
        if n == 0 {
            return Ok(meta);
        }
        right
            .read_exact(&mut b[..n])
            .map_err(|e| io_error(target, e))?;
        if a[..n] != b[..n] {
            return Err(conflict());
        }
    }
}

/// Сверяем после долгого копирования. К моменту публикации все проверенные
/// стемы должны оставаться теми же файлами, в том числе первый из них.
fn verify_before_publish(
    existing: Vec<(&Path, &Path)>,
    check: &dyn Fn() -> Result<(), AppError>,
) -> Result<(), AppError> {
    let mut verified = Vec::new();
    for (local, target) in existing {
        check()?;
        verified.push((target, verify_existing(local, target)?));
    }
    check()?;
    for (target, before) in verified {
        let now = target.symlink_metadata().map_err(|e| io_error(target, e))?;
        if before.dev() != now.dev()
            || before.ino() != now.ino()
            || before.len() != now.len()
            || before.ctime() != now.ctime()
            || before.ctime_nsec() != now.ctime_nsec()
        {
            return Err(AppError::Config(format!(
                "стем `{}` изменился во время сверки",
                target.display()
            )));
        }
    }
    Ok(())
}

/// GVFS не поддерживает hard_link. GIO перемещает файл на том же ресурсе
/// без копирования и замены. При отказе от замены gio может вернуть код 0.
fn gvfs_move(from: &Path, to: &Path) -> Result<(), AppError> {
    let output = std::process::Command::new("/usr/bin/gio")
        .args(["move", "-TCi", "--"])
        .arg(from)
        .arg(to)
        .output()
        .map_err(|e| io_error(to, e))?;
    if !output.status.success() {
        return Err(AppError::Pipeline(format!(
            "GVFS `{}`: {}",
            to.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    if from.try_exists().map_err(|e| io_error(from, e))?
        || !to.try_exists().map_err(|e| io_error(to, e))?
    {
        return Err(AppError::Pipeline(format!(
            "GVFS: не удалось переместить без замены в `{}`",
            to.display()
        )));
    }
    Ok(())
}

fn publish_missing(
    dir: &Path,
    missing: &[(PathBuf, &Path)],
    check: &dyn Fn() -> Result<(), AppError>,
) -> Result<(), AppError> {
    if !is_gvfs(dir) {
        return link_missing(missing);
    }
    for (temp, target) in missing {
        check()?;
        gvfs_move(temp, target)?;
    }
    Ok(())
}

/// В уже существующем каталоге не меняем ACL и не заменяем файлы.
/// При конфликте откатываем только ссылки на наши собственные inode.
fn link_missing(missing: &[(PathBuf, &Path)]) -> Result<(), AppError> {
    for (index, (temp, target)) in missing.iter().enumerate() {
        if let Err(e) = fs::hard_link(temp, target) {
            for (src, dst) in &missing[..index] {
                let (Ok(a), Ok(b)) = (src.symlink_metadata(), dst.symlink_metadata()) else {
                    continue;
                };
                if (a.dev(), a.ino()) == (b.dev(), b.ino()) {
                    let _ = fs::remove_file(dst);
                }
            }
            return Err(io_error(target, e));
        }
    }
    Ok(())
}

/// `true`, если оба пути указывают на один и тот же файл: канонические пути
/// совпадают; при ошибке `canonicalize` (путь ещё не существует) — точное
/// совпадение записей путей. Защита `get` от самокопирования: `fs::copy(p, p)`
/// обнуляет файл.
fn is_same_file(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(canon_a), Ok(canon_b)) => canon_a == canon_b,
        _ => a == b,
    }
}

/// Запрет `--local`-режима с совпадающими входной (`remote_dir`) и рабочей
/// (`local_dir`) директориями — защита от потери данных: при совпадении
/// пайплайн работает «сам в себя» (`put` обнуляет отчёт и стемы, rename и
/// очистка трогают исходники). Общий предстартовый страж CLI и TUI.
pub fn ensure_distinct_dirs(remote_dir: &Path, local_dir: &Path) -> Result<(), AppError> {
    // Относительные записи — от текущего каталога (одного на оба пути).
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let (remote, local) = (resolve_dir(remote_dir, &cwd), resolve_dir(local_dir, &cwd));
    if remote == local {
        return Err(AppError::Config(format!(
            "remote dir and local dir are the same directory ({}); specify different directories",
            remote.display()
        )));
    }
    Ok(())
}

/// Повторяем перед копированием: нельзя читать подменённую ссылку или
/// перезаписать через рабочую копию другой файл (в том числе hard link).
pub(crate) fn check_single_input(dir: &Path, work: &Path, name: &str) -> Result<(), AppError> {
    ensure_distinct_dirs(dir, work)?;
    let source = dir.join(name);
    if !source
        .symlink_metadata()
        .map_err(|e| io_error(&source, e))?
        .is_file()
    {
        return Err(AppError::Config(format!("Ожидался обычный файл: {name}")));
    }
    let copy = work.join(name);
    match copy.symlink_metadata() {
        // После сбоя в рабочей папке может остаться копия для retry.
        // Одноимённую чужую запись нельзя перезаписывать или удалять.
        Ok(meta) if meta.is_file() && meta.nlink() == 1 => verify_existing(&source, &copy)
            .map(|_| ())
            .map_err(|_| AppError::Config(format!("В рабочей папке уже есть другой файл: {name}"))),
        Ok(_) => Err(AppError::Config(format!(
            "Небезопасный путь рабочей копии: {}",
            copy.display()
        ))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io_error(&copy, e)),
    }
}

/// Канонический путь без побочных эффектов: относительная запись — от `base`;
/// существующий префикс — `canonicalize` (симлинки, `.`), несуществующий хвост
/// дописывается лексически (`..` поднимает на уровень — как сделал бы
/// `create_dir_all`). Ничего не создаёт.
fn resolve_dir(dir: &Path, base: &Path) -> PathBuf {
    let dir = if dir.is_relative() {
        base.join(dir)
    } else {
        dir.to_path_buf()
    };
    let parts: Vec<&OsStr> = dir
        .components()
        .map(|component| component.as_os_str())
        .collect();
    (0..=parts.len())
        .rev()
        .find_map(|split| {
            let canonical = fs::canonicalize(parts[..split].iter().collect::<PathBuf>()).ok()?;
            let suffix = parts[split..].iter().collect::<PathBuf>();
            Some(append_lexically(canonical, &suffix))
        })
        .unwrap_or(dir)
}

/// Дописывает несуществующий хвост к каноническому предку: компоненты
/// добавляются, `..` поднимает на уровень (корень — сам себе родитель).
fn append_lexically(mut base: PathBuf, suffix: &Path) -> PathBuf {
    for component in suffix.components() {
        match component {
            Component::Normal(name) => base.push(name),
            Component::ParentDir => {
                base.pop();
            }
            Component::CurDir => {}
            _ => base.push(component.as_os_str()),
        }
    }
    base
}

impl SmbOps for LocalFs {
    fn list(&self, dir: &Path) -> Result<Vec<SmbEntry>, AppError> {
        let mut entries = Vec::new();
        for item in fs::read_dir(dir).map_err(|source| io_error(dir, source))? {
            let entry = item.map_err(|source| io_error(dir, source))?;
            let metadata = entry
                .metadata()
                .map_err(|source| io_error(&entry.path(), source))?;
            entries.push(SmbEntry {
                name: entry.file_name().to_string_lossy().into_owned(),
                is_dir: metadata.is_dir(),
                size: if metadata.is_dir() { 0 } else { metadata.len() },
            });
        }
        // Детерминированный порядок — иначе тесты и отчёты зависят от read_dir.
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(entries)
    }

    fn get(&self, remote: &Path, local: &Path) -> Result<(), AppError> {
        if is_same_file(remote, local) {
            // remote и local — один файл (например, `--remote-dir == --local-dir`
            // в `--local` режиме): копирование обнулило бы файл, считаем get
            // выполненным без копирования.
            return Ok(());
        }
        if let Some(parent) = local.parent() {
            fs::create_dir_all(parent).map_err(|source| io_error(parent, source))?;
        }
        let mut input = fs::File::open(remote).map_err(|e| io_error(remote, e))?;
        let mut copy = match fs::File::create_new(local) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                // Повтор после сбоя: не затираем одноимённый файл в рабочей папке.
                let meta = verify_existing(remote, local)?;
                if meta.nlink() != 1 {
                    return Err(AppError::Config(format!(
                        "Небезопасный путь рабочей копии: {}",
                        local.display()
                    )));
                }
                return Ok(());
            }
            Err(e) => return Err(io_error(local, e)),
        };
        if let Err(e) = io::copy(&mut input, &mut copy).and_then(|_| copy.sync_all()) {
            let _ = fs::remove_file(local);
            return Err(io_error(local, e));
        }
        Ok(())
    }

    fn put(&self, local: &Path, remote: &Path) -> Result<(), AppError> {
        if let Some(parent) = remote.parent() {
            fs::create_dir_all(parent).map_err(|source| io_error(parent, source))?;
        }
        fs::copy(local, remote)
            .map(|_| ())
            .map_err(|source| io_error(remote, source))
    }

    fn stem_info(
        &self,
        path: &Path,
        check: &dyn Fn() -> Result<(), AppError>,
    ) -> Result<Option<(u32, u64)>, AppError> {
        if !path
            .parent()
            .is_some_and(|p| p.symlink_metadata().is_ok_and(|m| m.is_dir()))
        {
            return Err(AppError::Config(format!(
                "не обычный каталог: `{}`",
                path.display()
            )));
        }
        crate::engine::flac_stream::verify_flac(path, check).map(Some)
    }

    fn put_stems(
        &self,
        uploads: &[(PathBuf, PathBuf)],
        check: &dyn Fn() -> Result<(), AppError>,
    ) -> Result<(), AppError> {
        let dir = uploads
            .first()
            .and_then(|(_, path)| path.parent())
            .ok_or_else(|| AppError::Pipeline("нет каталога стемов".into()))?;
        let parent = dir
            .parent()
            .ok_or_else(|| AppError::Config("нет родителя каталога стемов".into()))?;
        let existing_dir = match dir.symlink_metadata() {
            Ok(meta) if meta.is_dir() => true,
            Ok(_) => {
                return Err(AppError::Config(format!(
                    "`{}` не обычный каталог",
                    dir.display()
                )))
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => false,
            Err(e) => return Err(io_error(dir, e)),
        };
        let mut need = 0u64;
        for (local, target) in uploads {
            if target
                .symlink_metadata()
                .is_err_and(|e| e.kind() == io::ErrorKind::NotFound)
            {
                need = need.saturating_add(local.metadata().map_err(|e| io_error(local, e))?.len());
            }
        }
        check_space(parent, need, available_bytes(parent)?)?;
        let stage = StagedDir::new(parent)?;
        let mut missing = Vec::new();
        let mut existing = Vec::new();
        for (local, target) in uploads {
            check()?;
            if target.parent() != Some(dir) {
                return Err(AppError::Pipeline("стемы в разных каталогах".into()));
            }
            match target.symlink_metadata() {
                Ok(_) if existing_dir => existing.push((local.as_path(), target.as_path())),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    let name = target
                        .file_name()
                        .ok_or_else(|| AppError::Pipeline("нет имени стема".into()))?;
                    let temp = stage.path().join(name);
                    let mut input = fs::File::open(local).map_err(|e| io_error(local, e))?;
                    let mut output = fs::File::create_new(&temp).map_err(|e| io_error(&temp, e))?;
                    io::copy(&mut input, &mut output).map_err(|e| io_error(&temp, e))?;
                    output.sync_all().map_err(|e| io_error(&temp, e))?;
                    drop(output); // GVFS завершает запись при закрытии файла.
                    verify_existing(local, &temp)?;
                    missing.push((temp, target.as_path()));
                }
                Ok(_) => {
                    return Err(AppError::Config(format!(
                        "путь `{}` занят",
                        target.display()
                    )))
                }
                Err(e) => return Err(io_error(target, e)),
            }
        }
        verify_before_publish(existing, check)?;
        if existing_dir {
            publish_missing(dir, &missing, check)
        } else {
            stage.publish(dir)
        }
    }

    fn create_dir(&self, dir: &Path) -> Result<(), AppError> {
        // create_dir_all идемпотентен: существующая директория — не ошибка.
        fs::create_dir_all(dir).map_err(|source| io_error(dir, source))
    }

    fn rename(&self, from: &Path, to: &Path) -> Result<(), AppError> {
        if to.symlink_metadata().is_ok() {
            // Как и SmbClient: цель существует → отказ, инвариант `CONVERTED_`.
            return Err(io_error(
                to,
                std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    "rename target already exists",
                ),
            ));
        }
        if is_gvfs(from) {
            return gvfs_move(from, to);
        }
        fs::rename(from, to).map_err(|source| io_error(from, source))
    }

    fn remote_exists(&self, path: &Path) -> Result<bool, AppError> {
        Ok(path.symlink_metadata().is_ok())
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::*;

    /// Уникальная локальная директория теста (параллельные тесты не пересекаются).
    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("hexastem_local_fs_{}_{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn space_check_reports_shortfall_without_rounding_down() {
        let dir = Path::new("/audio");
        check_space(dir, 1 << 20, 1 << 20).unwrap();
        let err = check_space(dir, (1 << 20) + 1, 1 << 20)
            .unwrap_err()
            .to_string();
        assert!(err.contains("/audio") && err.contains("2 МиБ") && err.contains("1 МиБ"));
    }

    #[test]
    fn list_reports_files_dirs_and_sizes_sorted() {
        let dir = temp_dir("list");
        fs::write(dir.join("b.wav"), b"12345").unwrap();
        fs::write(dir.join("a.txt"), b"x").unwrap();
        fs::create_dir(dir.join("a_dir")).unwrap();

        let entries = LocalFs.list(&dir).unwrap();

        let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["a.txt", "a_dir", "b.wav"], "sorted by name");
        assert!(entries[1].is_dir && entries[1].size == 0);
        assert!(!entries[2].is_dir && entries[2].size == 5);
    }

    #[test]
    fn list_missing_dir_is_error() {
        let dir = temp_dir("missing").join("nope");
        assert!(matches!(LocalFs.list(&dir), Err(AppError::Io { .. })));
    }

    #[test]
    fn get_copies_remote_to_local_creating_parents() {
        let dir = temp_dir("get");
        fs::write(dir.join("song.wav"), b"wav").unwrap();
        let local = dir.join("nested/deep/song.wav");

        LocalFs.get(&dir.join("song.wav"), &local).unwrap();

        assert_eq!(fs::read(&local).unwrap(), b"wav");
    }

    #[test]
    fn get_same_path_is_noop_and_keeps_content() {
        let dir = temp_dir("self_copy");
        let file = dir.join("song.wav");
        fs::write(&file, b"payload").unwrap();

        LocalFs.get(&file, &file).unwrap();

        assert_eq!(
            fs::read(&file).unwrap(),
            b"payload",
            "self-get must not truncate the file"
        );
    }

    #[test]
    fn local_retry_reuses_identical_input_and_never_replaces_a_conflict() {
        let root = StagedDir::new(&std::env::temp_dir()).unwrap();
        let src = root.path().join("source.wav");
        let dst = root.path().join("copy.wav");
        fs::write(&src, b"same").unwrap();
        LocalFs.get(&src, &dst).unwrap();
        LocalFs.get(&src, &dst).unwrap();
        fs::write(&src, b"diff").unwrap();
        assert!(LocalFs.get(&src, &dst).is_err());
        assert_eq!(fs::read(&dst).unwrap(), b"same");
    }

    #[test]
    fn get_different_paths_still_copies() {
        let dir = temp_dir("get_diff");
        fs::write(dir.join("src.wav"), b"copy-me").unwrap();
        let local = dir.join("out/src.wav");

        LocalFs.get(&dir.join("src.wav"), &local).unwrap();

        assert_eq!(fs::read(&local).unwrap(), b"copy-me");
    }

    fn stem_fixture(dir: &Path) -> Vec<(PathBuf, PathBuf)> {
        fs::create_dir(dir.join("song")).unwrap();
        crate::engine::STEM_NAMES
            .iter()
            .map(|name| {
                let file = format!("{name}.flac");
                fs::write(dir.join(&file), name).unwrap();
                (dir.join(&file), dir.join("song").join(file))
            })
            .collect()
    }

    #[test]
    fn publish_only_missing_stems_after_verifying_bass() {
        let dir = temp_dir("verified_bass");
        let uploads = stem_fixture(&dir);
        let bass = dir.join("song/bass.flac");
        fs::write(&bass, b"bass").unwrap();
        let inode = bass.metadata().unwrap().ino();
        LocalFs.put_stems(&uploads, &|| Ok(())).unwrap();
        assert_eq!(bass.metadata().unwrap().ino(), inode);
        for (local, target) in uploads {
            assert_eq!(fs::read(local).unwrap(), fs::read(target).unwrap());
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_bass_at_commit_prevents_publishing_other_stems() {
        let dir = temp_dir("lost_bass");
        let uploads = stem_fixture(&dir);
        let bass = dir.join("song/bass.flac");
        fs::write(&bass, b"bass").unwrap();
        let checks = std::cell::Cell::new(0);
        let result = LocalFs.put_stems(&uploads, &|| {
            checks.set(checks.get() + 1);
            // Шесть копирований/проверок наличия, сверка bass, затем commit.
            if checks.get() == uploads.len() + 2 {
                fs::remove_file(&bass).unwrap();
            }
            Ok(())
        });
        assert!(result.is_err());
        assert!(!bass.exists());
        assert_eq!(fs::read_dir(dir.join("song")).unwrap().count(), 0);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn late_conflict_rolls_back_only_our_links() {
        let dir = temp_dir("late_conflict");
        let uploads = stem_fixture(&dir);
        let missing: Vec<_> = uploads
            .iter()
            .map(|(src, dst)| (src.clone(), dst.as_path()))
            .collect();
        let last = &uploads.last().unwrap().1;
        fs::write(last, b"concurrent write").unwrap();
        assert!(link_missing(&missing).is_err());
        assert_eq!(fs::read(last).unwrap(), b"concurrent write");
        assert_eq!(fs::read_dir(dir.join("song")).unwrap().count(), 1);
        assert!(uploads.iter().all(|(src, _)| src.is_file()));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn cancelled_staging_leaves_no_new_directory_or_partial_stems() {
        let dir = temp_dir("cancel_upload");
        let uploads = stem_fixture(&dir);
        fs::remove_dir(dir.join("song")).unwrap();
        let checks = std::cell::Cell::new(0);
        let result = LocalFs.put_stems(&uploads, &|| {
            checks.set(checks.get() + 1);
            if checks.get() == 3 {
                return Err(AppError::Pipeline("cancelled".into()));
            }
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), uploads.len());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn conflicting_last_stem_or_copy_failure_publishes_nothing() {
        let dir = temp_dir("conflict");
        let uploads = stem_fixture(&dir);
        let (source, target) = uploads.last().unwrap();
        fs::write(target, b"wrong").unwrap(); // столько же байт, сколько в piano
        assert!(LocalFs.put_stems(&uploads, &|| Ok(())).is_err());
        assert_eq!(fs::read(target).unwrap(), b"wrong");
        assert_eq!(fs::read_dir(dir.join("song")).unwrap().count(), 1);
        fs::remove_file(target).unwrap();
        fs::remove_file(source).unwrap();
        assert!(LocalFs.put_stems(&uploads, &|| Ok(())).is_err());
        assert_eq!(fs::read_dir(dir.join("song")).unwrap().count(), 0);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn put_copies_local_to_remote_creating_parents() {
        let dir = temp_dir("put");
        let local = dir.join("in/stem.flac");
        fs::create_dir_all(local.parent().unwrap()).unwrap();
        fs::write(&local, b"flac").unwrap();

        LocalFs.put(&local, &dir.join("song/vocals.flac")).unwrap();

        assert_eq!(fs::read(dir.join("song/vocals.flac")).unwrap(), b"flac");
    }

    #[test]
    fn gio_move_does_not_report_a_skipped_overwrite_as_success() {
        if !Path::new("/usr/bin/gio").is_file() {
            return; // GIO нужен только для GVFS.
        }
        let tmp = StagedDir::new(&std::env::temp_dir()).unwrap();
        let src = tmp.path().join("mix 1.flac");
        let dst = tmp.path().join("existing.flac");
        fs::write(&src, b"new").unwrap();
        fs::write(&dst, b"original").unwrap();
        assert!(gvfs_move(&src, &dst).is_err());
        assert_eq!(fs::read(&dst).unwrap(), b"original");
        assert_eq!(fs::read(&src).unwrap(), b"new");
    }

    #[test]
    fn rename_moves_file_and_refuses_existing_target() {
        let dir = temp_dir("rename");
        fs::write(dir.join("song.wav"), b"x").unwrap();
        fs::write(dir.join("CONVERTED_song.wav"), b"old").unwrap();

        let refused = LocalFs.rename(&dir.join("song.wav"), &dir.join("CONVERTED_song.wav"));
        assert!(refused.is_err(), "existing target must be refused");
        assert!(
            dir.join("song.wav").exists(),
            "source untouched after refusal"
        );

        LocalFs
            .rename(&dir.join("song.wav"), &dir.join("CONVERTED_song.wav.bak"))
            .unwrap();
        assert!(!dir.join("song.wav").exists());
        assert!(dir.join("CONVERTED_song.wav.bak").exists());
    }

    #[test]
    fn remote_exists_matches_disk() {
        let dir = temp_dir("exists");
        fs::write(dir.join("a.wav"), b"x").unwrap();
        fs::create_dir(dir.join("sub")).unwrap();

        assert!(LocalFs.remote_exists(&dir.join("a.wav")).unwrap());
        assert!(LocalFs.remote_exists(&dir.join("sub")).unwrap());
        assert!(!LocalFs.remote_exists(&dir.join("ghost")).unwrap());
    }

    #[test]
    fn create_dir_makes_parents_and_is_idempotent() {
        let dir = temp_dir("create_dir");

        LocalFs.create_dir(&dir.join("song/stems")).unwrap();
        LocalFs.create_dir(&dir.join("song/stems")).unwrap();

        assert!(dir.join("song/stems").is_dir());
    }

    // --- предстартовый страж: remote_dir ≠ local_dir (local-режим) ------------

    /// Текст отказа для совпадающих директорий.
    fn same_dir_error(remote: &Path, local: &Path) -> String {
        ensure_distinct_dirs(remote, local)
            .expect_err("совпадающие директории — отказ")
            .to_string()
    }

    /// Отказ называет каталог и подсказывает задать разные директории.
    fn assert_same_dir_hint(error: &str, dir: &Path) {
        assert!(error.contains("specify different directories"), "{error}");
        assert!(
            error.contains(&dir.canonicalize().unwrap().display().to_string()),
            "каталог в тексте ошибки: {error}"
        );
    }

    /// Имена/типы/размеры детей каталога (снимок листинга).
    fn listing(dir: &Path) -> Vec<(String, bool, u64)> {
        LocalFs
            .list(dir)
            .unwrap()
            .into_iter()
            .map(|entry| (entry.name, entry.is_dir, entry.size))
            .collect()
    }

    #[test]
    fn single_input_rejects_work_links_to_a_neighbour() {
        let root = StagedDir::new(&std::env::temp_dir()).unwrap();
        let dir = root.path();
        let work = dir.join("work");
        fs::create_dir(&work).unwrap();
        let other = dir.join("neighbour.wav");
        fs::write(&other, b"other").unwrap();
        let name = "song.m4a";
        fs::write(dir.join(name), b"audio").unwrap();
        let copy = work.join(name);
        fs::write(&copy, b"other").unwrap();
        assert!(check_single_input(dir, &work, name).is_err());
        assert_eq!(fs::read(&copy).unwrap(), b"other");
        fs::remove_file(&copy).unwrap();
        fs::hard_link(&other, &copy).unwrap();
        assert!(check_single_input(dir, &work, name).is_err());
        fs::remove_file(&copy).unwrap();
        std::os::unix::fs::symlink(&other, &copy).unwrap();
        assert!(check_single_input(dir, &work, name).is_err());
        fs::remove_file(&copy).unwrap();
        fs::remove_file(dir.join(name)).unwrap();
        std::os::unix::fs::symlink(&other, dir.join(name)).unwrap();
        assert!(check_single_input(dir, &work, name).is_err());
        assert_eq!(fs::read(other).unwrap(), b"other");
    }

    #[test]
    fn same_dir_is_rejected_with_hint() {
        let dir = temp_dir("same_dir");
        fs::write(dir.join("song.wav"), b"wav").unwrap();

        assert_same_dir_hint(&same_dir_error(&dir, &dir), &dir);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn same_dir_via_symlink_and_dotdot_aliases_is_rejected() {
        let dir = temp_dir("same_dir_alias");
        let link = temp_dir("same_dir_alias_link");
        fs::remove_dir(&link).unwrap();
        std::os::unix::fs::symlink(&dir, &link).unwrap();

        // Симлинк на каталог, `sub/..` и `..` через несуществующий компонент —
        // всё тот же каталог.
        same_dir_error(&dir, &link);
        same_dir_error(&link, &dir);
        same_dir_error(&dir, &dir.join("sub/.."));
        same_dir_error(&dir, &dir.join("nope/../."));

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_file(&link);
    }

    #[test]
    fn same_dir_resolver_resolves_relative_names_from_base() {
        // Относительные записи (`rec`, `./nope/../rec`, пустая, `ghost/..`) —
        // от одного base (в пайплайне это cwd процесса), детерминированно.
        let base = temp_dir("same_dir_relative");
        fs::create_dir(base.join("rec")).unwrap();
        let rec = fs::canonicalize(base.join("rec")).unwrap();
        let top = fs::canonicalize(&base).unwrap();

        assert_eq!(resolve_dir(Path::new("rec"), &base), rec);
        assert_eq!(resolve_dir(Path::new("./nope/../rec"), &base), rec);
        assert_eq!(resolve_dir(&base.join("rec"), &base), rec);
        assert_eq!(resolve_dir(Path::new(""), &base), top);
        assert_eq!(resolve_dir(Path::new("ghost/.."), &base), top);
        assert_eq!(
            resolve_dir(Path::new("work/a/../b"), &base),
            top.join("work/b")
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn same_dir_check_allows_different_dirs_without_creating_them() {
        let dir = temp_dir("same_dir_different");
        fs::create_dir(dir.join("nested")).unwrap();

        ensure_distinct_dirs(&dir, &dir.join("work"))
            .expect("несуществующая рабочая директория — допустимо");
        ensure_distinct_dirs(&dir, &dir.join("nested")).expect("вложенность — не совпадение");
        ensure_distinct_dirs(&dir.join("work/a/../b"), &dir.join("work/b"))
            .expect_err("хвост `..` раскрывается до того же каталога");

        assert!(!dir.join("work").exists(), "проверка ничего не создаёт");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn same_dir_check_leaves_input_untouched() {
        let dir = temp_dir("same_dir_untouched");
        fs::write(dir.join("song.wav"), b"wav").unwrap();
        fs::create_dir(dir.join("stems")).unwrap();
        let before = listing(&dir);

        let _ = ensure_distinct_dirs(&dir, &dir);
        let _ = ensure_distinct_dirs(&dir, &dir.join("work"));

        assert_eq!(listing(&dir), before, "входная директория без изменений");
        let _ = fs::remove_dir_all(&dir);
    }
}
