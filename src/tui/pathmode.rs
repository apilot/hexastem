//! Разбор вставленных путей: GVFS-монтирование и `smb://` → подсказка SMB.
//!
//! Drag&drop папки из файлового менеджера (GNOME) даёт FUSE-путь GVFS
//! (`/run/user/<uid>/gvfs/smb-share:server=…,share=…/…`), а «копировать путь»
//! сетевой папки — `smb://…`. Оба вида — не remote_dir внутри шары: без
//! разбора TUI подставлял путь целиком в поле Remote dir, smbclient не находил
//! такую директорию, и прогон «успешно» завершался с пустым планом. Чистый
//! нормалайзер [`normalize_pasted_path`] возвращает [`RemotePathHint`];
//! интеграцию в попап делает `app.rs` (`ConfigState::paste_text`,
//! `App::prefill_remote_dir`).

use std::path::{Path, PathBuf};

/// Распознанный SMB-путь: подключение и директория внутри шары.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemotePathHint {
    /// Хост SMB-сервера.
    pub host: String,
    /// Имя шары.
    pub share: String,
    /// Путь внутри шары без ведущего слэша (пустой — корень шары).
    pub remote_dir: String,
}

/// Префикс FUSE-монтирований GVFS: `/run/user/<uid>/gvfs/`.
const GVFS_USER_PREFIX: &str = "/run/user/";
/// Каталог монтирований внутри `/run/user/<uid>/`.
const GVFS_DIR: &str = "gvfs/";
/// Схема SMB-монтирований GVFS (перед `:` — маркер, после — параметры).
const SMB_SHARE_MARKER: &str = "smb-share";
/// Схема сетевых путей GNOME/Windows-клиентов.
const SMB_URL_PREFIX: &str = "smb://";

/// Нормализовать вставленный текст: SMB/GVFS-путь → [`RemotePathHint`],
/// локальный путь или мусор → `None` (вставляем как есть).
///
/// - GVFS: `/run/user/<uid>/gvfs/smb-share:server=<HOST>,share=<SHARE>/<rel>`
///   (uid — любые цифры; параметры `server=`/`share=`/`domain=` в любом
///   порядке и регистре);
/// - `smb://[user@]host[:port]/share/<rel>` — пользователь игнорируется,
///   порт отбрасывается;
/// - `file:///run/user/…/gvfs/…` — локальный URI того же монтирования;
/// - слэши в `rel` схлопываются, завершающий `/` отбрасывается.
pub fn normalize_pasted_path(text: &str) -> Option<RemotePathHint> {
    let trimmed = text.trim();
    if trimmed.starts_with(SMB_URL_PREFIX) {
        return parse_smb_url(trimmed);
    }
    let path = dropped_path(trimmed)?;
    parse_gvfs_mount(&path).or_else(|| {
        let root = crate::local_fs::gvfs_root()?;
        parse_gvfs_share(Path::new(&path).strip_prefix(root).ok()?.to_str()?)
    })
}

/// Kitty отдаёт уже готовый путь, а при вставке из Luciole может прийти file://.
/// Декодируем только URI, чтобы не превратить буквальное `%20` в пробел.
pub(super) fn dropped_path(text: &str) -> Option<String> {
    let Some(uri) = text.strip_prefix("file://") else {
        return Some(text.to_owned());
    };
    let (authority, path) = uri.split_once('/')?;
    if !authority.is_empty() && !authority.eq_ignore_ascii_case("localhost") {
        return None;
    }
    Some(format!("/{}", decode_uri_path(path)?))
}

/// Выбор фиксируется при вставке. Для явного пути берём только указанное
/// подключение. Для smb:// без учётной записи нужен ровно один подходящий ресурс.
pub(super) fn mounted_input(text: &str, hint: &RemotePathHint) -> Option<PathBuf> {
    let root = crate::local_fs::gvfs_root()?;
    let mounts = std::fs::read_dir(root)
        .ok()?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    select_mount(text, hint, &mounts)
}

fn select_mount(text: &str, hint: &RemotePathHint, mounts: &[PathBuf]) -> Option<PathBuf> {
    if hint.remote_dir.split('/').any(|part| part == "..") {
        return None;
    }
    let path = if let Some(url) = text.strip_prefix(SMB_URL_PREFIX) {
        let authority = url.split('/').next()?;
        if authority.contains('@')
            || authority
                .split_once(':')
                .is_some_and(|(_, port)| port != "445")
        {
            return None;
        }
        None
    } else {
        Some(PathBuf::from(dropped_path(text)?))
    };
    let mut matching = mounts.iter().filter(|mount| {
        if let Some(path) = &path {
            return path.starts_with(mount);
        }
        let Some(name) = mount.file_name().and_then(|s| s.to_str()) else {
            return false;
        };
        if name
            .split(',')
            .filter_map(|s| s.split_once('='))
            .any(|(key, value)| key.eq_ignore_ascii_case("port") && value != "445")
        {
            return false;
        }
        parse_gvfs_share(name).is_some_and(|m| {
            m.host.eq_ignore_ascii_case(&hint.host) && m.share.eq_ignore_ascii_case(&hint.share)
        })
    });
    let mount = matching.next()?;
    if matching.next().is_some() {
        return None;
    }
    Some(mount.join(&hint.remote_dir))
}

/// Декодируем по сегментам: `%2F` не должен менять границы шары и папки.
/// `+` в пути — обычный символ, не пробел. Не декодируем уже готовые пути GVFS.
fn decode_uri_path(path: &str) -> Option<String> {
    let mut decoded = Vec::with_capacity(path.len());
    let mut bytes = path.bytes();
    while let Some(byte) = bytes.next() {
        if byte != b'%' {
            decoded.push(byte);
            continue;
        }
        let high = char::from(bytes.next()?).to_digit(16)?;
        let low = char::from(bytes.next()?).to_digit(16)?;
        let value = (high * 16 + low) as u8;
        if matches!(value, b'/' | b'\\' | b'"' | b';') {
            return None;
        }
        decoded.push(value);
    }
    let path = String::from_utf8(decoded).ok()?;
    if path.chars().any(char::is_control) || path.split('/').any(|s| s == "..") {
        return None;
    }
    Some(path)
}

/// GVFS-монтирование: `/run/user/<uid>/gvfs/smb-share:<параметры>/<rel>`.
fn parse_gvfs_mount(path: &str) -> Option<RemotePathHint> {
    let rest = path.strip_prefix(GVFS_USER_PREFIX)?;
    let (uid, rest) = rest.split_once('/')?;
    if uid.is_empty() || !uid.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    parse_gvfs_share(rest.strip_prefix(GVFS_DIR)?)
}

fn parse_gvfs_share(rest: &str) -> Option<RemotePathHint> {
    let (marker, tail) = rest.split_once(':')?;
    if !marker.eq_ignore_ascii_case(SMB_SHARE_MARKER) {
        return None;
    }
    // Параметры не содержат `/` — всё после первого слэша относится к rel.
    let (params, rel) = tail.split_once('/').unwrap_or((tail, ""));
    let mut host = None;
    let mut share = None;
    for param in params.split(',') {
        let (key, value) = param.split_once('=')?;
        let (key, value) = (key.trim(), value.trim());
        match key.to_ascii_lowercase().as_str() {
            "server" if !value.is_empty() => host = Some(value.to_string()),
            "share" if !value.is_empty() => share = Some(value.to_string()),
            // domain=… и неизвестные параметры разбору не мешают.
            _ => {}
        }
    }
    Some(RemotePathHint {
        host: host?,
        share: share?,
        remote_dir: normalize_rel(rel),
    })
}

/// `smb://[user@]host[:port]/share/<rel>`: первый сегмент пути — шара.
fn parse_smb_url(url: &str) -> Option<RemotePathHint> {
    let rest = url.strip_prefix(SMB_URL_PREFIX)?;
    let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
    let host = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    let host = host_without_port(host)?;
    let path = decode_uri_path(path)?;
    let (share, rel) = path.split_once('/').unwrap_or((&path, ""));
    if share.is_empty() {
        return None; // без шары прогон невозможен — это не подсказка
    }
    Some(RemotePathHint {
        host: host.to_string(),
        share: share.to_string(),
        remote_dir: normalize_rel(rel),
    })
}

/// Хост до `:`; порт (если указан) должен быть числом — иначе это мусор.
fn host_without_port(host: &str) -> Option<&str> {
    match host.split_once(':') {
        Some((host, port))
            if !port.is_empty() && port.bytes().all(|byte| byte.is_ascii_digit()) =>
        {
            Some(host)
        }
        Some(_) => None,
        None => (!host.is_empty()).then_some(host),
    }
}

/// Схлопнуть слэши в относительном пути: ведущий, дублирующиеся и хвостовой.
fn normalize_rel(rel: &str) -> String {
    rel.split('/')
        .filter(|segment| !segment.is_empty())
        .collect::<Vec<_>>()
        .join("/")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hint(host: &str, share: &str, remote_dir: &str) -> Option<RemotePathHint> {
        Some(RemotePathHint {
            host: host.into(),
            share: share.into(),
            remote_dir: remote_dir.into(),
        })
    }

    /// Золотая таблица: боевой сценарий владельца + варианты GVFS и `smb://`.
    #[test]
    fn gvfs_mounts_and_smb_urls_normalize_to_hints() {
        let cases = [
            // Боевой случай: drag&drop папки из файлового менеджера.
            (
                "/run/user/1000/gvfs/smb-share:server=192.0.2.10,share=public/from_archive/2024/ZOOM0003",
                hint("192.0.2.10", "public", "from_archive/2024/ZOOM0003"),
            ),
            // Корень шары: без rel и с завершающим слэшем.
            ("/run/user/1000/gvfs/smb-share:server=nas.local,share=media", hint("nas.local", "media", "")),
            ("/run/user/1000/gvfs/smb-share:server=nas,share=media/rec/", hint("nas", "media", "rec")),
            // Домен перед server; rel с кириллицей и пробелом.
            (
                "/run/user/1000/gvfs/smb-share:domain=WORKGROUP,server=nas,share=media/rec/запись 1",
                hint("nas", "media", "rec/запись 1"),
            ),
            // Другой uid, порядок и регистр параметров, регистр маркера.
            ("/run/user/7/gvfs/smb-share:SHARE=Media,Server=Nas/x", hint("Nas", "Media", "x")),
            ("/run/user/65534/gvfs/SMB-Share:server=h,share=s", hint("h", "s", "")),
            // smb:// с пользователем и портом (оба отбрасываются).
            (
                "smb://admin@nas.local:445/media/rec/a b/Привет.wav",
                hint("nas.local", "media", "rec/a b/Привет.wav"),
            ),
            ("smb://192.0.2.10/public/from_share/ZOOM0003", hint("192.0.2.10", "public", "from_share/ZOOM0003")),
            ("smb://nas/media", hint("nas", "media", "")),
            ("smb://NAS/Media/", hint("NAS", "Media", "")),
            ("smb://@host/share", hint("host", "share", "")),
        ];
        for (input, expected) in cases {
            assert_eq!(normalize_pasted_path(input), expected, "вход: {input}");
        }
    }

    #[test]
    fn decode_only_uri_components_once_and_preserve_literal_gvfs_names() {
        for (input, expected) in [
            ("smb://nas/media/A+B%20%2520", "A+B %20"),
            (
                "/run/user/1000/gvfs/smb-share:server=nas,share=media/A%20B",
                "A%20B",
            ),
            (
                "file://localhost/run/user/1000/gvfs/smb-share:server=nas,share=media/A%2520B",
                "A%20B",
            ),
        ] {
            assert_eq!(normalize_pasted_path(input), hint("nas", "media", expected));
        }
    }

    /// Локальные пути и мусор не распознаются — вставляются как есть.
    #[test]
    fn local_paths_and_garbage_are_none() {
        let garbage = [
            "",
            "   ",
            "/home/user/recordings",
            "records/ZOOM0003",
            "file:///mnt/x",
            "//nas/share",
            "\\\\nas\\share",
            "/run/user/abc/gvfs/smb-share:server=h,share=s",
            "/run/user/1000/gvfs/nfs-share:server=h,share=s",
            "/run/user/1000/gvfs/smb-share:server=,share=s",
            "/run/user/1000/gvfs/smb-share:share=s",
            "/run/user/1000/gvfs/smb-share:server",
            "smb://",
            "smb://host",
            "smb://host/",
            "smb://host:abc/share",
            "smb://host:/share",
            "smb://host/share/a%2Fb",
            "smb://host/share/%2e%2e",
            "smb://host/share/a%00b",
            "smb://host/share/a%0Ab",
            "smb://host/share/a%FF",
            "file://other/run/user/1000/gvfs/smb-share:server=h,share=s",
        ];
        for input in garbage {
            assert_eq!(normalize_pasted_path(input), None, "вход: {input}");
        }
    }

    #[test]
    fn mounted_drop_uses_exact_session_or_unique_share_and_never_escapes() {
        let mount = PathBuf::from("/run/user/1000/gvfs/smb-share:server=nas,share=Studio A");
        let other =
            PathBuf::from("/run/user/1000/gvfs/smb-share:domain=other,server=nas,share=Studio A");
        let mounts = [mount.clone(), other];
        let resolve = |text, choices: &[PathBuf]| {
            select_mount(text, &normalize_pasted_path(text).unwrap(), choices)
        };
        let url = "smb://NAS/Studio%20A/Take%201";
        assert_eq!(resolve(url, &mounts[..1]), Some(mount.join("Take 1")));
        assert_eq!(resolve(url, &mounts), None);
        assert_eq!(resolve(url, &[]), None);
        assert_eq!(resolve("smb://nas/other", &mounts[..1]), None);
        assert_eq!(resolve("smb://nas:1445/Studio%20A", &mounts[..1]), None);
        let alternate = mount.with_file_name("smb-share:server=nas,port=1445,share=Studio A");
        assert_eq!(resolve(url, &[alternate]), None);
        assert_eq!(resolve("smb://user@nas/Studio%20A", &mounts[..1]), None);
        assert_eq!(
            resolve(
                "file:///run/user/1000/gvfs/smb-share%3Aserver%3Dnas%2Cshare%3DStudio%20A/Take%201",
                &mounts
            ),
            Some(mount.join("Take 1"))
        );
        assert_eq!(
            resolve(mount.to_str().unwrap(), &mounts),
            Some(mount.clone())
        );
        assert_eq!(
            resolve(mount.join("../other").to_str().unwrap(), &mounts),
            None
        );
    }

    /// Пробелы по краям и дублирующиеся слэши нормализуются.
    #[test]
    fn whitespace_and_duplicate_slashes_are_normalized() {
        let gvfs = "  /run/user/1000/gvfs/smb-share:server=nas,share=media//a///b/  ";
        assert_eq!(normalize_pasted_path(gvfs), hint("nas", "media", "a/b"));

        let smb = "  smb://nas/media//x//y//  ";
        assert_eq!(normalize_pasted_path(smb), hint("nas", "media", "x/y"));
    }
}
