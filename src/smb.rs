//! Обёртка над smbclient: list/get/put/rename по шаре, без монтирования.
//!
//! Креды — никогда не в коде и не в argv: auth-файл (`--authentication-file=`,
//! путь из `config.smb_creds_file`) либо окружение (`SMB_USER`/`SMB_PASS`
//! пробрасываются дочернему процессу как `USER`/`PASSWD`). Парсинг листинга и
//! сборка аргументов — чистые функции; сам процесс подменяется в тестах
//! фикстурами (поле `execute`), поэтому сеть не нужна.

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;

use crate::error::AppError;

/// Путь к бинарю smbclient (установлен в системе, см. docs/hardware.md).
const SMBCLIENT_BIN: &str = "/usr/bin/smbclient";

/// Хвост вывода smbclient в тексте ошибки (диагностика без засорения логов).
const OUTPUT_TAIL_CHARS: usize = 300;

/// Минимум токенов строки листинга: имя(1) + атрибуты + размер + дата(5).
const LS_MIN_TOKENS: usize = 8;

/// Одно имя в листинге SMB-директории.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmbEntry {
    /// Имя файла или директории (без пути).
    pub name: String,
    /// Признак директории (атрибут `D` в листинге).
    pub is_dir: bool,
    /// Размер в байтах (0 для директорий).
    pub size: u64,
}

impl SmbEntry {
    /// Общий фильтр для локальной папки, SMB и проверки в TUI.
    pub fn is_audio(&self) -> bool {
        !self.is_dir
            && (self.is_wav() || crate::engine::input::demuxer(Path::new(&self.name)).is_some())
    }

    /// .wav-файл (регистр расширения не важен; имя без точки — не .wav).
    pub fn is_wav(&self) -> bool {
        !self.is_dir
            && self
                .name
                .rfind('.')
                .is_some_and(|dot| self.name[dot + 1..].eq_ignore_ascii_case("wav"))
    }
}

/// Исполнитель процесса smbclient; в тестах подменяется фикстурой вывода (DI).
type Execute = Arc<dyn Fn(&mut Command) -> std::io::Result<Output> + Send + Sync>;

/// Клиент SMB-шары поверх subprocess smbclient.
#[derive(Clone)]
pub struct SmbClient {
    /// Путь к бинарю smbclient.
    program: String,
    /// Хост SMB-сервера.
    host: String,
    /// Имя шары.
    share: String,
    /// Файл креденшелов формата smbclient (`username=`, `password=`, `domain=`).
    creds_file: Option<PathBuf>,
    /// Переменные окружения для дочернего процесса (USER/PASSWD из SMB_*).
    env_overrides: Vec<(String, String)>,
    /// Исполнитель процесса: реальный в продакшене, фикстура в тестах.
    execute: Execute,
}

impl SmbClient {
    /// Продакшн-клиент: `/usr/bin/smbclient`, креды из файла и/или `SMB_*` env.
    pub fn new(
        host: impl Into<String>,
        share: impl Into<String>,
        creds_file: Option<PathBuf>,
    ) -> Self {
        Self {
            program: SMBCLIENT_BIN.to_string(),
            host: host.into(),
            share: share.into(),
            creds_file,
            env_overrides: auth_env_overrides(),
            execute: Arc::new(real_execute),
        }
    }

    /// Содержимое директории на шаре (файлы и директории, `.`/`..` отброшены).
    pub fn list(&self, dir: &Path) -> Result<Vec<SmbEntry>, AppError> {
        self.listing(dir).map(|stdout| parse_ls(&stdout))
    }

    fn listing(&self, dir: &Path) -> Result<String, AppError> {
        // `cd missing; ls` возвращает код 0 и листинг корня шары. С -D
        // клиент остановится при ошибке перехода, не выполняя ls.
        self.run_in("list", dir, Some(dir), "ls")
    }

    /// Только .wav-файлы директории (регистр расширения не важен).
    pub fn list_wav(&self, dir: &Path) -> Result<Vec<SmbEntry>, AppError> {
        Ok(self
            .list(dir)?
            .into_iter()
            .filter(SmbEntry::is_wav)
            .collect())
    }

    /// Скачивает удалённый файл в локальный путь; родительская локальная
    /// директория создаётся при необходимости.
    pub fn get(&self, remote: &Path, local: &Path) -> Result<(), AppError> {
        if let Some(parent) = local.parent() {
            std::fs::create_dir_all(parent).map_err(|err| AppError::Io {
                path: parent.to_path_buf(),
                source: err,
            })?;
        }
        let smb_command = get_command(remote, local)?;
        self.run("get", remote, &smb_command).map(|_| ())
    }

    /// Исходник в рабочей папке не должен быть укорочен при повторе.
    /// Повторное чтение с NAS необходимо: совпадения размеров недостаточно.
    pub(crate) fn download_input(&self, remote: &Path, local: &Path) -> Result<(), AppError> {
        use std::os::unix::fs::MetadataExt;
        let parent = remote.parent().unwrap_or_else(|| Path::new("."));
        let name = file_name_str(remote)?;
        let size = self
            .list(parent)?
            .into_iter()
            .find(|e| !e.is_dir && e.name == name)
            .ok_or_else(|| AppError::Pipeline(format!("SMB: не найден исходник `{name}`")))?
            .size;
        let work = local
            .parent()
            .ok_or_else(|| AppError::Pipeline("нет рабочего каталога".into()))?;
        std::fs::create_dir_all(work).map_err(|source| AppError::Io {
            path: work.into(),
            source,
        })?;
        match std::fs::File::create_new(local) {
            Ok(_) => (),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let meta = local.symlink_metadata().map_err(|source| AppError::Io {
                    path: local.into(),
                    source,
                })?;
                if !meta.is_file() || meta.nlink() != 1 || meta.len() != size {
                    return Err(AppError::Config(format!(
                        "В рабочей папке уже есть другой файл: {name}"
                    )));
                }
                return self.verify_transfer(local, remote, work);
            }
            Err(source) => {
                return Err(AppError::Io {
                    path: local.into(),
                    source,
                })
            }
        }
        let result = self.get(remote, local).and_then(|()| {
            if local
                .metadata()
                .map_err(|source| AppError::Io {
                    path: local.into(),
                    source,
                })?
                .len()
                != size
            {
                return Err(AppError::Pipeline(format!(
                    "SMB: неполная загрузка `{name}`"
                )));
            }
            Ok(())
        });
        if result.is_err() {
            let _ = std::fs::remove_file(local);
        }
        result
    }

    /// Заливает локальный файл на шару.
    pub fn put(&self, local: &Path, remote: &Path) -> Result<(), AppError> {
        let smb_command = put_command(local, remote)?;
        self.run("put", remote, &smb_command).map(|_| ())
    }

    /// Сначала сверяем уже существующие стемы. Недостающие передаём под
    /// временными именами: оборванный put никогда не виден как готовый FLAC.
    pub(crate) fn put_verified_stems(
        &self,
        uploads: &[(PathBuf, PathBuf)],
        check: &dyn Fn() -> Result<(), AppError>,
    ) -> Result<(), AppError> {
        let Some((first, target)) = uploads.first() else {
            return Err(AppError::Pipeline("нет стемов".into()));
        };
        let dir = target
            .parent()
            .ok_or_else(|| AppError::Pipeline("нет каталога стемов".into()))?;
        let work = first
            .parent()
            .ok_or_else(|| AppError::Pipeline("нет рабочего каталога".into()))?;
        check()?;
        let listing = self.ensure_dir(dir)?;
        let entries = parse_ls(&listing);
        let mut missing = Vec::new();
        let mut needed = 0u64;
        for (local, remote) in uploads {
            check()?;
            if remote.parent() != Some(dir) {
                return Err(AppError::Pipeline("стемы в разных каталогах".into()));
            }
            let name = file_name_str(remote)?;
            let size = local
                .metadata()
                .map_err(|source| AppError::Io {
                    path: local.clone(),
                    source,
                })?
                .len();
            if let Some(entry) = entries.iter().find(|e| e.name.eq_ignore_ascii_case(&name)) {
                if entry.is_dir || entry.size != size {
                    return Err(AppError::Pipeline(format!(
                        "`{}`: конфликт SMB, замена запрещена",
                        remote.display()
                    )));
                }
                self.verify_transfer(local, &dir.join(&entry.name), work)?;
            } else {
                missing.push((local, remote));
                needed = needed.saturating_add(size);
            }
        }
        if let Some(free) = free_bytes(&listing) {
            crate::local_fs::check_space(dir, needed, free)?;
        }
        for (local, remote) in missing {
            check()?;
            // Случайное короткое имя (FAT 8.3), без расширения FLAC.
            use std::hash::{BuildHasher, RandomState};
            let id = RandomState::new().hash_one(remote) as u32;
            let temp = dir.join(format!("{id:08x}.tmp"));
            if self.remote_exists(&temp)? {
                return Err(AppError::Pipeline("временный путь SMB занят".into()));
            }
            self.put(local, &temp)?;
            check()?;
            self.verify_transfer(local, &temp, work)?;
            check()?;
            self.rename(&temp, remote)?;
        }
        // Повторно проверяем финальные имена после всех сетевых операций.
        check()?;
        let published = self.list(dir)?;
        for (local, remote) in uploads {
            let name = file_name_str(remote)?;
            let size = local
                .metadata()
                .map_err(|source| AppError::Io {
                    path: local.clone(),
                    source,
                })?
                .len();
            if !published.iter().any(|entry| {
                !entry.is_dir && entry.name.eq_ignore_ascii_case(&name) && entry.size == size
            }) {
                return Err(AppError::Pipeline(format!(
                    "SMB `{}`: стем отсутствует или изменён",
                    remote.display()
                )));
            }
        }
        check()
    }

    fn verify_transfer(&self, local: &Path, remote: &Path, work: &Path) -> Result<(), AppError> {
        let size = local
            .metadata()
            .map_err(|source| AppError::Io {
                path: local.into(),
                source,
            })?
            .len();
        crate::local_fs::check_space(work, size, crate::local_fs::available_bytes(work)?)?;
        let scratch = crate::local_fs::StagedDir::new(work)?;
        let copy = scratch.path().join("readback");
        self.get(remote, &copy)?;
        crate::local_fs::verify_existing(local, &copy)
            .map(|_| ())
            .map_err(|_| {
                AppError::Pipeline(format!(
                    "SMB `{}`: данные не совпадают с `{}`, замена запрещена",
                    remote.display(),
                    file_name_str(local).unwrap_or_default()
                ))
            })
    }

    /// Создаёт каталог рядом с исходником и проверяет доступ по итоговому имени.
    pub fn create_dir(&self, remote: &Path) -> Result<(), AppError> {
        self.ensure_dir(remote).map(|_| ())
    }

    fn mkdir(&self, remote: &Path) -> Result<(), AppError> {
        let command = format!("mkdir {}", quote(&file_name_str(remote)?));
        self.run_in("mkdir", remote, remote.parent(), &command)
            .map(|_| ())
    }

    /// Возвращаем именно листинг каталога стемов, в том числе после гонки mkdir.
    fn ensure_dir(&self, remote: &Path) -> Result<String, AppError> {
        if self.remote_exists(remote)? {
            return self.listing(remote);
        }
        match self.mkdir(remote) {
            Err(err) if is_object_name_collision(&err) => return self.listing(remote),
            Err(err) => return Err(err),
            Ok(()) => {}
        }
        match self.listing(remote) {
            Err(AppError::Smb { message, .. })
                if message.starts_with("NT_STATUS_OBJECT_NAME_NOT_FOUND:")
                    || message.starts_with("NT_STATUS_OBJECT_PATH_NOT_FOUND:") => {}
            result => return result,
        }
        // Некоторые FAT-шары успешно отвечают на mkdir, но искажают длинное имя.
        // Только в этом случае нужен обход через 8.3. Чужой каталог не переименовываем.
        use std::hash::{BuildHasher, RandomState};
        let id = RandomState::new().hash_one(remote) as u32;
        let temp = remote.with_file_name(format!("{id:08x}"));
        self.mkdir(&temp)?;
        if let Err(err) = self.raw_rename(&temp, remote) {
            if !is_object_name_collision(&err) {
                return Err(err);
            }
        }
        self.listing(remote)
    }

    /// Переименовывает путь на шаре; целевой путь обязан отсутствовать —
    /// защита от перезаписи (rename используется только для шага `CONVERTED_`).
    pub fn rename(&self, from: &Path, to: &Path) -> Result<(), AppError> {
        if self.remote_exists(to)? {
            return Err(AppError::Smb {
                operation: "rename",
                path: to.to_path_buf(),
                message: "target already exists, refusing to overwrite".to_string(),
            });
        }
        self.raw_rename(from, to)
    }

    /// Rename без guard'а «цель существует»: для внутреннего шага
    /// `create_dir` (temp → финал), где занятый финал обрабатывается
    /// вызывающим кодом как успех. Публичный [`SmbClient::rename`] guard
    /// сохраняет — это инвариант шага `CONVERTED_`.
    fn raw_rename(&self, from: &Path, to: &Path) -> Result<(), AppError> {
        let smb_command = rename_command(from, to)?;
        self.run("rename", to, &smb_command).map(|_| ())
    }

    /// Существует ли путь на шаре: имя ищется в листинге родительской
    /// директории (сравнение без учёта регистра — SMB по умолчанию нечувствителен).
    pub fn remote_exists(&self, path: &Path) -> Result<bool, AppError> {
        let name = file_name_str(path)?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        Ok(self
            .list(parent)?
            .iter()
            .any(|entry| entry.name.eq_ignore_ascii_case(&name)))
    }

    /// Запускает одну команду smbclient; ненулевой код выхода → `AppError::Smb`
    /// с декодом `NT_STATUS_*` или хвостом вывода.
    fn run(
        &self,
        operation: &'static str,
        path: &Path,
        smb_command: &str,
    ) -> Result<String, AppError> {
        self.run_in(operation, path, None, smb_command)
    }

    fn run_in(
        &self,
        operation: &'static str,
        path: &Path,
        dir: Option<&Path>,
        smb_command: &str,
    ) -> Result<String, AppError> {
        let mut cmd = Command::new(&self.program);
        cmd.arg(service_arg(&self.host, &self.share));
        // -N запрещает интерактивный запрос пароля (иначе процесс зависнет);
        // она не должна перекрывать пароль из auth-файла или PASSWD.
        if !self.has_password_source() {
            cmd.arg("-N");
        }
        if let Some(creds) = &self.creds_file {
            cmd.arg(format!("--authentication-file={}", creds.display()));
        }
        for (key, value) in &self.env_overrides {
            cmd.env(key, value);
        }
        if let Some(dir) = dir.filter(|p| !p.as_os_str().is_empty() && *p != Path::new(".")) {
            cmd.arg("-D").arg(path_str(operation, dir)?);
        }
        cmd.arg("-c").arg(smb_command);

        let output = (self.execute)(&mut cmd).map_err(|err| AppError::Smb {
            operation,
            path: path.to_path_buf(),
            message: format!("smbclient spawn failed: {err}"),
        })?;
        // smbclient 4.24 может вернуть 0 при отказе mkdir. Не путать
        // сообщения сервера с именами файлов в выводе ls.
        let reported_failure = operation != "list"
            && [&output.stdout, &output.stderr].iter().any(|bytes| {
                String::from_utf8_lossy(bytes).lines().any(|line| {
                    let line = line.trim_start();
                    line.starts_with("NT_STATUS_") && !line.starts_with("NT_STATUS_OK")
                })
            });
        if !output.status.success() || reported_failure {
            return Err(nt_status_error(operation, path, &output));
        }
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    }

    /// Есть ли источник пароля кроме интерактивного запроса.
    fn has_password_source(&self) -> bool {
        self.creds_file.is_some() || self.env_overrides.iter().any(|(key, _)| key == "PASSWD")
    }
}

impl fmt::Debug for SmbClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // env_overrides и creds_file не печатаются: там могут быть секреты.
        f.debug_struct("SmbClient")
            .field("program", &self.program)
            .field("host", &self.host)
            .field("share", &self.share)
            .field("creds_file", &self.creds_file.as_ref().map(|_| "<set>"))
            .finish_non_exhaustive()
    }
}

/// `//host/share` — сервис для smbclient.
fn service_arg(host: &str, share: &str) -> String {
    format!("//{host}/{share}")
}

/// Реальный исполнитель: захватывает stdout и stderr процесса.
fn real_execute(cmd: &mut Command) -> std::io::Result<Output> {
    cmd.output()
}

/// `SMB_USER`/`SMB_PASS` из окружения → `USER`/`PASSWD` дочернего процесса:
/// секреты идут через env, не через argv и не через код.
fn auth_env_overrides() -> Vec<(String, String)> {
    [("SMB_USER", "USER"), ("SMB_PASS", "PASSWD")]
        .into_iter()
        .filter_map(|(src, dst)| {
            std::env::var(src)
                .ok()
                .map(|value| (dst.to_string(), value))
        })
        .collect()
}

/// Команда скачивания: `get <remote> <local>`.
fn get_command(remote: &Path, local: &Path) -> Result<String, AppError> {
    Ok(format!(
        "get {} {}",
        quote(&path_str("get", remote)?),
        quote(&path_str("get", local)?)
    ))
}

/// Команда заливки: `put <local> <remote>`.
fn put_command(local: &Path, remote: &Path) -> Result<String, AppError> {
    Ok(format!(
        "put {} {}",
        quote(&path_str("put", local)?),
        quote(&path_str("put", remote)?)
    ))
}

/// Команда переименования: `rename <from> <to>`.
fn rename_command(from: &Path, to: &Path) -> Result<String, AppError> {
    Ok(format!(
        "rename {} {}",
        quote(&path_str("rename", from)?),
        quote(&path_str("rename", to)?)
    ))
}

/// Оборачивает аргумент команды smbclient в двойные кавычки (пробелы в именах);
/// внутренние `"` экранируются бэкслешем.
fn quote(value: &str) -> String {
    format!("\"{}\"", value.replace('"', "\\\""))
}

/// Путь как UTF-8 строка для подстановки в команду; иначе ошибка (молча
/// потерять байты имени через lossy-конвертацию недопустимо).
fn path_str(operation: &'static str, path: &Path) -> Result<String, AppError> {
    path.to_str()
        .map(str::to_string)
        .ok_or_else(|| AppError::Smb {
            operation,
            path: path.to_path_buf(),
            message: "path is not valid UTF-8".to_string(),
        })
}

/// Имя файла пути (последний компонент) как UTF-8 строка.
fn file_name_str(path: &Path) -> Result<String, AppError> {
    path.file_name()
        .and_then(|name| name.to_str())
        .map(str::to_string)
        .ok_or_else(|| AppError::Smb {
            operation: "exists",
            path: path.to_path_buf(),
            message: "path has no valid UTF-8 file name".to_string(),
        })
}

/// Разбор листинга `ls`: `<имя> <атрибуты> <размер> <дата из 5 токенов>`.
/// Имя может содержать пробелы; служебные строки (заголовок `Domain=`,
/// футер `blocks of size`, мусор) отбрасываются валидацией.
fn parse_ls(output: &str) -> Vec<SmbEntry> {
    output.lines().filter_map(parse_ls_line).collect()
}

/// smbclient может не сообщить остаток или вывести локализованный футер.
fn free_bytes(output: &str) -> Option<u64> {
    output.lines().rev().find_map(|line| {
        let (_, tail) = line.trim().split_once(" blocks of size ")?;
        let (size, count) = tail.strip_suffix(" blocks available")?.split_once(". ")?;
        size.parse::<u64>()
            .ok()?
            .checked_mul(count.trim().parse().ok()?)
    })
}

/// Разбор одной строки листинга; `None` — строка не является записью.
fn parse_ls_line(line: &str) -> Option<SmbEntry> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() < LS_MIN_TOKENS {
        return None;
    }
    let size = tokens[tokens.len() - 6].parse::<u64>().ok()?;
    let attrs = tokens[tokens.len() - 7];
    if !attrs
        .chars()
        .all(|c| matches!(c, 'D' | 'A' | 'H' | 'N' | 'R' | 'S'))
    {
        return None;
    }
    let name = tokens[..tokens.len() - 7].join(" ");
    if name == "." || name == ".." {
        return None;
    }
    Some(SmbEntry {
        name,
        is_dir: attrs.contains('D'),
        size,
    })
}

/// Первый код `NT_STATUS_*` в выводе smbclient (ошибки уходят и в stdout).
fn find_nt_status(text: &str) -> Option<&str> {
    let rest = &text[text.find("NT_STATUS_")?..];
    let end = rest
        .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
        .unwrap_or(rest.len());
    Some(&rest[..end])
}

/// Ошибка — «цель уже существует» (идемпотентность `create_dir`): код
/// `NT_STATUS_*` smbclient кладёт в текст `AppError::Smb`, его и распознаём.
fn is_object_name_collision(err: &AppError) -> bool {
    matches!(err, AppError::Smb { message, .. } if message.contains("NT_STATUS_OBJECT_NAME_COLLISION"))
}

/// Человекочитаемое пояснение к коду NT_STATUS (для текста ошибки).
fn describe_nt_status(code: &str) -> &'static str {
    match code {
        "NT_STATUS_OBJECT_NAME_NOT_FOUND"
        | "NT_STATUS_OBJECT_PATH_NOT_FOUND"
        | "NT_STATUS_NO_SUCH_FILE"
        | "NT_STATUS_OBJECT_NAME_INVALID" => "object not found",
        "NT_STATUS_ACCESS_DENIED" => "access denied (check credentials and permissions)",
        "NT_STATUS_LOGON_FAILURE" => "logon failure (bad credentials)",
        "NT_STATUS_CONNECTION_REFUSED"
        | "NT_STATUS_BAD_NETWORK_NAME"
        | "NT_STATUS_HOST_UNREACHABLE" => "connection failed (check host and share)",
        "NT_STATUS_OBJECT_NAME_COLLISION" => "target name already exists",
        "NT_STATUS_SHARING_VIOLATION" => "file is locked by another client",
        _ => "smb operation failed",
    }
}

/// Ошибка smbclient → `AppError::Smb` с декодом NT_STATUS
/// либо хвостом вывода, если узнаваемого кода нет.
fn nt_status_error(operation: &'static str, path: &Path, output: &Output) -> AppError {
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let message = match find_nt_status(&text) {
        Some(code) => format!("{code}: {}", describe_nt_status(code)),
        // Неизвестный код: отдаём код выхода и хвост вывода для диагностики.
        None => match output.status.code() {
            Some(code) => format!("exit code {code}: {}", tail(&text, OUTPUT_TAIL_CHARS)),
            None => format!("killed by signal: {}", tail(&text, OUTPUT_TAIL_CHARS)),
        },
    };
    AppError::Smb {
        operation,
        path: path.to_path_buf(),
        message,
    }
}

/// Последние `max` символов текста (границы символов не ломаются).
fn tail(text: &str, max: usize) -> &str {
    let trimmed = text.trim();
    if trimmed.len() <= max {
        return trimmed;
    }
    let start = trimmed
        .char_indices()
        .map(|(i, _)| i)
        .rev()
        .find(|&i| trimmed.len() - i <= max)
        .unwrap_or(0);
    &trimmed[start..]
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::io;
    use std::os::unix::process::ExitStatusExt;
    use std::process::ExitStatus;
    use std::sync::{Arc, Mutex};

    use super::*;

    /// Нормальный листинг: имена с пробелами, директории, разные атрибуты.
    const LISTING: &str = "\
Domain=[WORKGROUP] OS=[Windows 6.1] Server=[Samba 4.15.13-Ubuntu]

  .                                   D        0  Mon Sep 29 18:44:27 2025
  ..                                  D        0  Mon Sep 29 18:44:27 2025
  kirtan morning session.wav          N 52428800  Thu Oct 13 12:34:56 2026
  Hare Krishna - full mix.WAV         A  1234567  Fri Jan  1 03:04:05 2027
  notes.txt                           N       99  Thu Oct 13 09:00:00 2026
  nested recordings                   D        0  Thu Oct 13 12:34:56 2026

    3 blocks of size 1048576. 12 blocks available
";

    /// Пустая директория: только `.`/`..` и футер.
    const EMPTY_DIR: &str = "\
Domain=[WORKGROUP] OS=[Windows 6.1] Server=[Samba 4.15.13-Ubuntu]

  .                                   D        0  Mon Sep 29 18:44:27 2025
  ..                                  D        0  Mon Sep 29 18:44:27 2025

    0 blocks of size 1048576. 42 blocks available
";

    /// Мусорные строки: короткие, без размера/даты, не-атрибутные токены.
    const JUNK: &str = "\
some random junk line
one two three D 100 Thu Oct 13 12:34:56 2026 extra
NT_STATUS_ACCESS_DENIED listing \\*
";

    /// Захваченный вызов smbclient (для проверок аргументов без запуска).
    #[derive(Debug, Clone)]
    struct Captured {
        program: String,
        args: Vec<String>,
        smb_command: Option<String>,
    }

    /// Фиксирует вызов команды, не запуская ничего.
    fn captured(cmd: &Command) -> Captured {
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let smb_command = args
            .iter()
            .position(|a| a == "-c")
            .and_then(|i| args.get(i + 1))
            .cloned();
        Captured {
            program: cmd.get_program().to_string_lossy().into_owned(),
            args,
            smb_command,
        }
    }

    /// Output с заданным кодом выхода (unix wait-status) и stdout.
    fn output_exit(code: i32, stdout: &str) -> Output {
        Output {
            status: ExitStatus::from_raw(code.max(0) << 8),
            stdout: stdout.as_bytes().to_vec(),
            stderr: Vec::new(),
        }
    }

    /// Клиент с подменённым исполнителем + журнал захваченных вызовов.
    /// Ответ на каждый вызов определяет `responder`.
    fn fake_client(
        responder: impl Fn(&Captured) -> io::Result<Output> + Send + Sync + 'static,
    ) -> (SmbClient, Arc<Mutex<Vec<Captured>>>) {
        let log: Arc<Mutex<Vec<Captured>>> = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&log);
        let client = SmbClient {
            program: SMBCLIENT_BIN.to_string(),
            host: "nas.local".to_string(),
            share: "music".to_string(),
            creds_file: None,
            env_overrides: Vec::new(),
            execute: Arc::new(move |cmd: &mut Command| {
                let snap = captured(cmd);
                seen.lock().expect("log lock").push(snap.clone());
                responder(&snap)
            }),
        };
        (client, log)
    }

    fn ok_listing(stdout: &str) -> io::Result<Output> {
        Ok(output_exit(0, stdout))
    }

    // --- парсинг листинга -------------------------------------------------

    #[test]
    fn smb_space_uses_available_blocks_only() {
        assert_eq!(free_bytes(LISTING), Some(12 * 1048576));
        assert_eq!(free_bytes("unavailable"), None);
    }

    #[test]
    fn interrupted_smb_download_allows_retry_without_clobbering_files() {
        let root = crate::local_fs::StagedDir::new(&std::env::temp_dir()).unwrap();
        let local = root.path().join("mix.wav");
        let (client, _) = fake_client(|call| {
            let cmd = call.smb_command.as_deref().unwrap();
            if cmd.starts_with("get ") {
                std::fs::write(cmd.split('"').nth(3).unwrap(), b"short")?;
            }
            ok_listing("mix.wav A 8 Thu Oct 13 12:00:00 2026\n")
        });
        let download = || client.download_input(Path::new("song/mix.wav"), &local);
        assert!(download()
            .unwrap_err()
            .to_string()
            .contains("неполная загрузка"));
        assert!(!local.exists());
        std::fs::write(&local, b"valuable").unwrap();
        assert!(download().is_err());
        assert_eq!(std::fs::read(&local).unwrap(), b"valuable");
    }

    #[test]
    fn short_smb_write_never_gets_a_final_name() {
        let dir = crate::local_fs::StagedDir::new(&std::env::temp_dir()).unwrap();
        let local = dir.path().join("bass.flac");
        std::fs::write(&local, b"full stem").unwrap();
        let (client, log) = fake_client(|call| {
            let cmd = call.smb_command.as_deref().unwrap();
            if cmd == "ls" {
                return ok_listing("song  D  0  Thu Oct 13 12:00:00 2026\n");
            }
            if cmd.starts_with("get ") {
                std::fs::write(cmd.split('"').nth(3).unwrap(), b"short")?;
            }
            ok_listing("")
        });
        let err = client
            .put_verified_stems(&[(local, "song/bass.flac".into())], &|| Ok(()))
            .unwrap_err();
        assert!(err.to_string().contains("не совпадают"));
        let calls = log.lock().unwrap();
        assert!(calls.iter().any(|c| c
            .smb_command
            .as_deref()
            .is_some_and(|s| s.starts_with("put ") && s.ends_with(".tmp\""))));
        assert!(!calls.iter().any(|c| c
            .smb_command
            .as_deref()
            .is_some_and(|s| s.starts_with("rename "))));
    }

    #[test]
    fn resume_smb_verifies_existing_before_sending_only_missing() {
        let root = crate::local_fs::StagedDir::new(&std::env::temp_dir()).unwrap();
        let uploads: Vec<_> = ["bass.flac", "drums.flac"]
            .into_iter()
            .map(|name| {
                let path = root.path().join(name);
                std::fs::write(&path, name).unwrap();
                (path, Path::new("song").join(name))
            })
            .collect();
        let published = std::sync::atomic::AtomicBool::new(false);
        let (client, log) = fake_client(move |call| {
            use std::sync::atomic::Ordering;
            let cmd = call.smb_command.as_deref().unwrap();
            if cmd == "ls" && !call.args.iter().any(|a| a == "-D") {
                return ok_listing("song  D  0  Thu Oct 13 12:00:00 2026\n");
            }
            if cmd == "ls" {
                let mut listing = "bass.flac A 9 Thu Oct 13 12:00:00 2026\n".to_string();
                if published.load(Ordering::Relaxed) {
                    listing.push_str("drums.flac A 10 Thu Oct 13 12:00:00 2026\n");
                }
                return ok_listing(&listing);
            }
            if cmd.starts_with("get ") {
                std::fs::write(
                    cmd.split('"').nth(3).unwrap(),
                    if cmd.contains("song/bass.flac") {
                        "bass.flac"
                    } else {
                        "drums.flac"
                    },
                )?;
            }
            if cmd.starts_with("rename ") {
                assert!(cmd.ends_with("\"song/drums.flac\""));
                published.store(true, Ordering::Relaxed);
            }
            ok_listing("")
        });
        client.put_verified_stems(&uploads, &|| Ok(())).unwrap();
        let calls = log.lock().unwrap();
        let commands: Vec<_> = calls
            .iter()
            .filter_map(|c| c.smb_command.as_deref())
            .filter(|s| *s != "ls")
            .map(|s| s.split_once(' ').unwrap().0)
            .collect();
        assert_eq!(commands, ["get", "put", "get", "rename"]);
    }

    #[test]
    fn parse_ls_handles_names_with_spaces() {
        let entries = parse_ls(LISTING);

        let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "kirtan morning session.wav",
                "Hare Krishna - full mix.WAV",
                "notes.txt",
                "nested recordings"
            ]
        );
        assert_eq!(entries[0].size, 52_428_800);
        assert_eq!(entries[1].size, 1_234_567);
        assert_eq!(entries[2].size, 99);
        assert!(entries.iter().last().is_some_and(|e| e.is_dir));
        assert!(entries[..3].iter().all(|e| !e.is_dir));
    }

    #[test]
    fn parse_ls_empty_directory_yields_no_entries() {
        assert!(parse_ls(EMPTY_DIR).is_empty());
    }

    #[test]
    fn parse_ls_ignores_junk_lines() {
        assert!(parse_ls(JUNK).is_empty());
    }

    // --- маппинг NT_STATUS ------------------------------------------------

    #[test]
    fn find_nt_status_extracts_code() {
        assert_eq!(
            find_nt_status("oops NT_STATUS_ACCESS_DENIED listing \\*"),
            Some("NT_STATUS_ACCESS_DENIED")
        );
        assert_eq!(
            find_nt_status("code NT_STATUS_OBJECT_NAME_NOT_FOUND."),
            Some("NT_STATUS_OBJECT_NAME_NOT_FOUND")
        );
        assert_eq!(find_nt_status("plain failure"), None);
    }

    #[test]
    fn nt_status_codes_map_to_readable_errors() {
        let cases = [
            ("NT_STATUS_OBJECT_NAME_NOT_FOUND", "object not found"),
            ("NT_STATUS_ACCESS_DENIED", "access denied"),
            ("NT_STATUS_CONNECTION_REFUSED", "connection failed"),
            ("NT_STATUS_LOGON_FAILURE", "logon failure"),
            ("NT_STATUS_SOMETHING_ELSE", "smb operation failed"),
        ];
        for (code, expected) in cases {
            let message = format!("{code}: {}", describe_nt_status(code));
            assert!(
                message.contains(expected),
                "`{message}` must mention `{expected}`"
            );
        }
    }

    #[test]
    fn non_zero_exit_maps_to_app_error_with_nt_status() {
        let err = nt_status_error(
            "list",
            Path::new("d"),
            &output_exit(1, "NT_STATUS_ACCESS_DENIED for '\\*'\n"),
        );
        match err {
            AppError::Smb {
                operation, message, ..
            } => {
                assert_eq!(operation, "list");
                assert!(message.contains("NT_STATUS_ACCESS_DENIED"), "{message}");
                assert!(message.contains("access denied"), "{message}");
            }
            other => panic!("expected AppError::Smb, got {other:?}"),
        }
    }

    #[test]
    fn non_zero_exit_without_nt_status_includes_tail() {
        let err = nt_status_error(
            "get",
            Path::new("f"),
            &output_exit(2, "session setup failed\n"),
        );
        assert!(err.to_string().contains("exit code 2"), "{err}");
        assert!(err.to_string().contains("session setup failed"), "{err}");
    }

    // --- построение аргументов smbclient -----------------------------------

    #[test]
    fn quote_wraps_and_escapes_double_quotes() {
        assert_eq!(quote("a b.wav"), "\"a b.wav\"");
        assert_eq!(quote("say \"hi\".wav"), "\"say \\\"hi\\\".wav\"");
    }

    #[test]
    fn root_listing_does_not_change_directory() {
        let (client, log) = fake_client(|_| ok_listing(EMPTY_DIR));
        for path in [".", ""] {
            client.list(Path::new(path)).unwrap();
        }
        for call in log.lock().unwrap().iter() {
            assert_eq!(call.smb_command.as_deref(), Some("ls"));
            assert!(!call.args.iter().any(|a| a == "-D"));
        }
    }

    #[test]
    fn get_put_rename_commands_quote_paths() {
        let get = get_command(Path::new("a b.wav"), Path::new("/tmp/w/one.wav")).unwrap();
        assert_eq!(get, "get \"a b.wav\" \"/tmp/w/one.wav\"");

        let put = put_command(
            Path::new("/tmp/w/one.flac"),
            Path::new("song/stems/one.flac"),
        )
        .unwrap();
        assert_eq!(put, "put \"/tmp/w/one.flac\" \"song/stems/one.flac\"");

        let rename =
            rename_command(Path::new("song.wav"), Path::new("CONVERTED_song.wav")).unwrap();
        assert_eq!(rename, "rename \"song.wav\" \"CONVERTED_song.wav\"");
    }

    #[test]
    fn non_utf8_path_is_rejected_not_silently_mangled() {
        use std::os::unix::ffi::OsStrExt;
        let bad = Path::new(OsStr::from_bytes(b"bad\xff.wav"));
        assert!(get_command(bad, Path::new("/tmp/x")).is_err());
    }

    #[test]
    fn service_arg_builds_unc_path() {
        assert_eq!(service_arg("nas.local", "music"), "//nas.local/music");
    }

    // --- флаги аутентификации (без реального запуска) -----------------------

    #[test]
    fn no_pass_flag_only_without_password_source() {
        // Без источника пароля -N обязательна: иначе smbclient зависнет,
        // интерактивно запрашивая пароль.
        let (plain, plain_log) = fake_client(|_| ok_listing(EMPTY_DIR));
        plain.list(Path::new(".")).unwrap();
        assert!(
            plain_log.lock().expect("lock")[0]
                .args
                .iter()
                .any(|a| a == "-N"),
            "no password source → -N must guard against interactive hang"
        );

        // С auth-файлом или env-паролем -N не ставится: она может перекрыть пароль.
        let (with_creds, creds_log) = fake_client(|_| ok_listing(EMPTY_DIR));
        let mut with_creds = with_creds;
        with_creds.creds_file = Some(PathBuf::from("/run/secrets/smb"));
        with_creds.list(Path::new(".")).unwrap();
        assert!(!creds_log.lock().expect("lock")[0]
            .args
            .iter()
            .any(|a| a == "-N"));

        let (with_env, env_log) = fake_client(|_| ok_listing(EMPTY_DIR));
        let mut with_env = with_env;
        with_env.env_overrides = vec![("PASSWD".to_string(), String::new())];
        with_env.list(Path::new(".")).unwrap();
        assert!(!env_log.lock().expect("lock")[0]
            .args
            .iter()
            .any(|a| a == "-N"));
    }

    #[test]
    fn auth_file_is_passed_via_long_option_not_argv_credentials() {
        let (client, log) = fake_client(|_| ok_listing(EMPTY_DIR));
        let mut client = client;
        client.creds_file = Some(PathBuf::from("/run/secrets/smb"));

        client.list(Path::new(".")).unwrap();

        let captured = &log.lock().expect("lock")[0];
        assert_eq!(captured.program, "/usr/bin/smbclient");
        assert!(captured
            .args
            .iter()
            .any(|a| a == "--authentication-file=/run/secrets/smb"));
        // Никаких кредов в argv: логин/пароль есть только в файле.
        assert!(!captured
            .args
            .iter()
            .any(|a| a.contains("password") || a.contains("username")));
    }

    // --- поведение операций на фикстурах (сеть не нужна) --------------------

    #[test]
    fn list_parses_fixture_output() {
        let (client, log) = fake_client(|_| ok_listing(LISTING));

        let entries = client.list(Path::new("recordings")).unwrap();

        assert_eq!(entries.len(), 4);
        let calls = log.lock().unwrap();
        assert_eq!(calls[0].smb_command.as_deref(), Some("ls"));
        assert!(calls[0].args.windows(2).any(|p| p == ["-D", "recordings"]));
    }

    #[test]
    fn list_wav_filters_directories_and_extensions() {
        let (client, _) = fake_client(|_| ok_listing(LISTING));

        let wavs = client.list_wav(Path::new(".")).unwrap();

        let names: Vec<&str> = wavs.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(
            names,
            ["kirtan morning session.wav", "Hare Krishna - full mix.WAV"]
        );
    }

    #[test]
    fn nt_status_failure_bubbles_as_app_error() {
        let (client, _) = fake_client(|_| {
            Ok(output_exit(
                1,
                "NT_STATUS_OBJECT_NAME_NOT_FOUND opening remote file\n",
            ))
        });

        let err = client
            .get(Path::new("nope.wav"), Path::new("/tmp/w/nope.wav"))
            .expect_err("must fail");

        assert!(err.to_string().contains("object not found"), "{err}");
    }

    #[test]
    fn spawn_failure_maps_to_smb_error() {
        let (client, _) = fake_client(|_| Err(io::Error::other("binary missing")));

        let err = client.list(Path::new(".")).expect_err("must fail");

        assert!(err.to_string().contains("spawn failed"), "{err}");
    }

    #[test]
    fn rename_refuses_existing_target_without_running_rename() {
        let listing_with_target = "  target.wav  N  1  Thu Oct 13 12:00:00 2026\n";
        let (client, log) = fake_client(move |_| ok_listing(listing_with_target));

        let err = client
            .rename(Path::new("a.wav"), Path::new("target.wav"))
            .expect_err("existing target must be refused");

        assert!(err.to_string().contains("already exists"), "{err}");
        let ran = log.lock().expect("lock");
        assert_eq!(ran.len(), 1, "only the existence listing may run");
        assert_eq!(
            ran[0].smb_command.as_deref(),
            Some("ls"),
            "target at share root → root listing"
        );
    }

    #[test]
    fn rename_runs_when_target_absent() {
        let (client, log) = fake_client(|_| ok_listing(LISTING));

        client
            .rename(Path::new("a.wav"), Path::new("CONVERTED_a.wav"))
            .unwrap();

        let ran = log.lock().expect("lock");
        assert_eq!(ran.len(), 2);
        assert_eq!(
            ran[1].smb_command.as_deref(),
            Some("rename \"a.wav\" \"CONVERTED_a.wav\"")
        );
    }

    #[test]
    fn remote_exists_matches_case_insensitively() {
        let (client, _) = fake_client(|_| ok_listing(LISTING));

        assert!(client.remote_exists(Path::new("sub/NOTES.TXT")).unwrap());
        assert!(!client.remote_exists(Path::new("sub/missing.wav")).unwrap());
    }

    #[test]
    fn creates_track_directory_in_selected_folder_without_rename() {
        let (client, log) = fake_client(|cap| {
            if cap
                .smb_command
                .as_deref()
                .is_some_and(|s| s.starts_with("rename "))
            {
                return Ok(output_exit(
                    1,
                    "NT_STATUS_OBJECT_NAME_NOT_FOUND renaming files",
                ));
            }
            ok_listing(EMPTY_DIR)
        });
        let parent = Path::new("2025 feb-mar/ZOOM0001");
        let target = parent.join("ZOOM0001_LR-0001");
        client.create_dir(&target).unwrap();
        let calls = log.lock().unwrap();
        assert_eq!(calls.len(), 3);
        assert!(calls[1]
            .args
            .windows(2)
            .any(|p| p == ["-D", "2025 feb-mar/ZOOM0001"]));
        assert_eq!(
            calls[1].smb_command.as_deref(),
            Some("mkdir \"ZOOM0001_LR-0001\"")
        );
        assert!(calls[2]
            .args
            .windows(2)
            .any(|p| p == ["-D", "2025 feb-mar/ZOOM0001/ZOOM0001_LR-0001"]));
    }

    #[test]
    fn failed_directory_change_never_returns_share_root() {
        let (client, _) = fake_client(|cap| {
            if cap.args.iter().any(|a| a == "-D") {
                return Ok(output_exit(
                    1,
                    "cd \\missing\\: NT_STATUS_OBJECT_NAME_NOT_FOUND",
                ));
            }
            ok_listing(&format!(
                "cd \\missing\\: NT_STATUS_OBJECT_NAME_NOT_FOUND\n{LISTING}"
            ))
        });
        let err = client.list(Path::new("missing")).unwrap_err();
        assert!(err.to_string().contains("NT_STATUS_OBJECT_NAME_NOT_FOUND"));
    }

    // --- create_dir: обход mangle длинных имён на FAT (8.3) -------------------

    /// Первый аргумент в кавычках smb-команды после `prefix` (журнал вызовов).
    fn first_quoted_arg(command: &str, prefix: &str) -> Option<String> {
        let rest = command.strip_prefix(prefix)?;
        let start = rest.find('"')? + 1;
        let end = rest[start..].find('"')? + start;
        Some(rest[start..end].replace("\\\"", "\""))
    }

    #[test]
    fn fat_fallback_renames_only_a_new_short_directory_and_checks_final_path() {
        use std::sync::atomic::{AtomicBool, Ordering};
        for collision in [false, true] {
            let renamed = AtomicBool::new(false);
            let (client, log) = fake_client(move |cap| {
                if cap.args.iter().any(|a| a == "stems/kirtan morning")
                    && !renamed.load(Ordering::Relaxed)
                {
                    return Ok(output_exit(1, "cd: NT_STATUS_OBJECT_NAME_NOT_FOUND"));
                }
                if cap.smb_command.as_deref().unwrap().starts_with("rename ") {
                    renamed.store(true, Ordering::Relaxed);
                    if collision {
                        return Ok(output_exit(1, "NT_STATUS_OBJECT_NAME_COLLISION"));
                    }
                }
                ok_listing(EMPTY_DIR)
            });
            client
                .create_dir(Path::new("stems/kirtan morning"))
                .unwrap();
            let calls = log.lock().unwrap();
            let temp = calls
                .iter()
                .filter_map(|c| first_quoted_arg(c.smb_command.as_deref()?, "mkdir"))
                .nth(1)
                .unwrap();
            assert_eq!(temp.len(), 8);
            assert!(temp.bytes().all(|b| b.is_ascii_hexdigit()));
            let rename = format!("rename \"stems/{temp}\" \"stems/kirtan morning\"");
            assert_eq!(calls[calls.len() - 2].smb_command.as_ref(), Some(&rename));
            assert!(calls
                .last()
                .unwrap()
                .args
                .windows(2)
                .any(|p| p == ["-D", "stems/kirtan morning"]));
        }
    }

    #[test]
    fn create_dir_final_already_exists_is_early_ok_without_mkdir() {
        let (client, log) = fake_client(|_| ok_listing(LISTING)); // есть "nested recordings"

        client
            .create_dir(Path::new("nested recordings"))
            .expect("идемпотентность");

        let ran = log.lock().expect("lock");
        assert_eq!(ran.len(), 2, "листинг родителя и самого каталога");
        assert!(ran.iter().all(|c| c.smb_command.as_deref() == Some("ls")));
    }

    #[test]
    fn mkdir_collision_requires_accessible_target() {
        for readable in [true, false] {
            let (client, log) = fake_client(move |cap| {
                if cap.smb_command.as_deref().unwrap().starts_with("mkdir ") {
                    return Ok(output_exit(1, "NT_STATUS_OBJECT_NAME_COLLISION"));
                }
                if !readable && cap.args.iter().any(|a| a == "stems/a") {
                    return Ok(output_exit(1, "NT_STATUS_ACCESS_DENIED"));
                }
                ok_listing(EMPTY_DIR)
            });
            assert_eq!(client.create_dir(Path::new("stems/a")).is_ok(), readable);
            assert_eq!(log.lock().unwrap().len(), 3);
        }
    }

    #[test]
    fn temp_collision_does_not_rename_someone_elses_folder() {
        let (client, log) = fake_client(|cap| {
            if cap.args.iter().any(|a| a == "stems/long recording") {
                return Ok(output_exit(1, "NT_STATUS_OBJECT_NAME_NOT_FOUND"));
            }
            let cmd = cap.smb_command.as_deref().unwrap();
            if cmd.starts_with("mkdir ") && cmd != "mkdir \"long recording\"" {
                return Ok(output_exit(1, "NT_STATUS_OBJECT_NAME_COLLISION"));
            }
            ok_listing(EMPTY_DIR)
        });
        assert!(client
            .create_dir(Path::new("stems/long recording"))
            .is_err());
        assert!(!log.lock().unwrap().iter().any(|c| c
            .smb_command
            .as_deref()
            .unwrap()
            .starts_with("rename ")));
    }

    #[test]
    fn mkdir_denied_stops_before_fat_fallback_even_with_zero_exit() {
        for (code, stderr) in [(1, false), (0, false), (0, true)] {
            let (client, log) = fake_client(move |call| {
                if call.smb_command.as_deref() != Some("mkdir \"a\"") {
                    return ok_listing(EMPTY_DIR);
                }
                let mut out = output_exit(
                    code,
                    "NT_STATUS_ACCESS_DENIED making remote directory \\stems\\a\n",
                );
                if stderr {
                    std::mem::swap(&mut out.stdout, &mut out.stderr);
                }
                Ok(out)
            });
            let err = client.create_dir(Path::new("stems/a")).unwrap_err();
            assert!(err.to_string().contains("NT_STATUS_ACCESS_DENIED"), "{err}");
            assert_eq!(log.lock().unwrap().len(), 2, "только листинг и mkdir");
        }
    }
}
