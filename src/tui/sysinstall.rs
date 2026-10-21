//! Системная инсталляция CUDA-библиотек: определение семейства Linux по
//! `/etc/os-release` (поля `ID`, `ID_LIKE`) и готовые команды установки
//! cuDNN 9 + cuBLAS 12 системным пакетным менеджером.
//!
//! Попап «Системная инсталляция» (клавиша `o`, таб «Устройства») —
//! read-only: только текст команд, ничего не запускается. Пути репозиториев
//! и имена пакетов — официальные рецепты NVIDIA (network repos).

use std::path::Path;

/// Семейство Linux по полям `ID`/`ID_LIKE` из /etc/os-release.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OsFamily {
    /// Debian и наследники: apt (NVIDIA CUDA network repo + keyring).
    Debian,
    /// Fedora/RHEL-совместимые: dnf (NVIDIA CUDA repo).
    Fedora,
    /// openSUSE/SLES: zypper (NVIDIA CUDA repo).
    Suse,
    /// Arch и наследники: pacman (пакеты cuda/cudnn из extra).
    Arch,
    /// Неизвестное семейство / нет os-release — общая подсказка.
    Unknown,
}

/// Путь к os-release по спецификации freedesktop.
const OS_RELEASE_PATH: &str = "/etc/os-release";

/// Официальная страница загрузки CUDA (fallback для Unknown-семейства).
pub const CUDA_DOWNLOADS_URL: &str = "https://developer.nvidia.com/cuda-downloads";

/// Семейство текущей системы: читаем /etc/os-release; файла нет — Unknown.
pub fn detect_system_family() -> OsFamily {
    family_from_os_release_file(Path::new(OS_RELEASE_PATH))
}

/// Семейство по файлу os-release (путь снаружи — тестируемо без /etc).
pub fn family_from_os_release_file(path: &Path) -> OsFamily {
    let Ok(content) = std::fs::read_to_string(path) else {
        return OsFamily::Unknown;
    };
    family_from_os_release(&content)
}

/// Разбор содержимого os-release: строки `KEY=value`, `#`-комментарии,
/// кавычки значений снимаются. Берём первое `ID` и `ID_LIKE`.
pub fn family_from_os_release(content: &str) -> OsFamily {
    let mut id = "";
    let mut id_like = "";
    for line in content.lines() {
        let line = line.trim();
        // Пустая строка или комментарий — мимо.
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue; // строка без '=' — не поле, пропускаем
        };
        let value = value.trim().trim_matches(|c| c == '"' || c == '\'');
        match key.trim() {
            "ID" if id.is_empty() => id = value,
            "ID_LIKE" => id_like = value,
            _ => {}
        }
    }
    detect_family(id, id_like)
}

/// Семейство по полям `ID` и `ID_LIKE`: сначала сам дистрибутив, затем
/// цепочка предков из ID_LIKE (первое узнанное семейство выигрывает).
/// Регистр не важен; незнакомые токены пропускаются.
pub fn detect_family(id: &str, id_like: &str) -> OsFamily {
    id.split_whitespace()
        .chain(id_like.split_whitespace())
        .find_map(family_of_token)
        .unwrap_or(OsFamily::Unknown)
}

/// Токен `ID`/`ID_LIKE` → семейство (сравнение в нижнем регистре).
/// Наборы — типичные члены семейств (opensuse-derivatives — префиксом).
fn family_of_token(token: &str) -> Option<OsFamily> {
    let token = token.to_ascii_lowercase();
    const DEBIAN: &[&str] = &[
        "debian",
        "ubuntu",
        "mint",
        "linuxmint",
        "kali",
        "raspbian",
        "astra",
    ];
    const FEDORA: &[&str] = &["fedora", "rhel", "centos", "rocky", "almalinux"];
    const ARCH: &[&str] = &["arch", "manjaro", "endeavouros", "artix", "garuda"];
    if DEBIAN.contains(&token.as_str()) {
        return Some(OsFamily::Debian);
    }
    if FEDORA.contains(&token.as_str()) {
        return Some(OsFamily::Fedora);
    }
    if ARCH.contains(&token.as_str()) {
        return Some(OsFamily::Arch);
    }
    // openSUSE-производные (opensuse-leap/tumbleweed) — префикс; SLES — целиком.
    if token.starts_with("opensuse") || token == "sles" || token == "suse" {
        return Some(OsFamily::Suse);
    }
    None
}

/// Человекочитаемое имя семейства с пакетным менеджером (для строки
/// «Семейство: …» в попапе). Unknown → пусто: там i18n-заглушка.
pub fn family_label(family: OsFamily) -> &'static str {
    match family {
        OsFamily::Debian => "Debian / Ubuntu (apt)",
        OsFamily::Fedora => "Fedora / RHEL (dnf)",
        OsFamily::Suse => "openSUSE / SLES (zypper)",
        OsFamily::Arch => "Arch Linux (pacman)",
        OsFamily::Unknown => "",
    }
}

/// Готовые команды установки cuDNN 9 + cuBLAS 12 системным менеджером
/// (официальные пути NVIDIA: network repo → install). Не переводятся и
/// не исполняются — только показываются в попапе. Unknown → пусто:
/// попап покажет i18n-заглушку со ссылкой на CUDA downloads.
pub fn commands(family: OsFamily) -> Vec<&'static str> {
    match family {
        OsFamily::Debian => vec![
            "wget https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb",
            "sudo dpkg -i cuda-keyring_1.1-1_all.deb",
            "sudo apt update",
            "sudo apt install cudnn9-cuda-12 libcublas-12-6",
        ],
        OsFamily::Fedora => vec![
            "sudo dnf config-manager add --from-repofile=https://developer.download.nvidia.com/compute/cuda/repos/fedora41/x86_64/cuda-fedora41.repo",
            "sudo dnf install cudnn9-cuda-12 libcublas-12-6",
        ],
        OsFamily::Suse => vec![
            "sudo zypper ar -f https://developer.download.nvidia.com/compute/cuda/repos/sles15/x86_64/cuda-sles15.repo",
            "sudo zypper refresh",
            "sudo zypper install cudnn9-cuda-12 libcublas-12-6",
        ],
        OsFamily::Arch => vec!["sudo pacman -S cuda cudnn"],
        OsFamily::Unknown => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- detect_family: все ветки по ID ---------------------------------------

    #[test]
    fn id_debian_family() {
        assert_eq!(detect_family("debian", ""), OsFamily::Debian);
        assert_eq!(detect_family("ubuntu", ""), OsFamily::Debian);
        assert_eq!(detect_family("linuxmint", ""), OsFamily::Debian);
        assert_eq!(detect_family("kali", ""), OsFamily::Debian);
    }

    #[test]
    fn id_fedora_family() {
        assert_eq!(detect_family("fedora", ""), OsFamily::Fedora);
        assert_eq!(detect_family("rhel", ""), OsFamily::Fedora);
        assert_eq!(detect_family("centos", ""), OsFamily::Fedora);
        assert_eq!(detect_family("rocky", ""), OsFamily::Fedora);
        assert_eq!(detect_family("almalinux", ""), OsFamily::Fedora);
    }

    #[test]
    fn id_suse_family() {
        // openSUSE-производные — префиксом opensuse.
        assert_eq!(detect_family("opensuse-leap", ""), OsFamily::Suse);
        assert_eq!(detect_family("opensuse-tumbleweed", ""), OsFamily::Suse);
        assert_eq!(detect_family("sles", ""), OsFamily::Suse);
    }

    #[test]
    fn id_arch_family() {
        assert_eq!(detect_family("arch", ""), OsFamily::Arch);
        assert_eq!(detect_family("manjaro", ""), OsFamily::Arch);
        assert_eq!(detect_family("endeavouros", ""), OsFamily::Arch);
    }

    // --- detect_family: ID_LIKE-цепочки и Unknown ------------------------------

    #[test]
    fn unknown_id_resolved_via_id_like() {
        // Дистрибутив сам не узнан, но предок — debian.
        assert_eq!(detect_family("zorin", "ubuntu debian"), OsFamily::Debian);
        assert_eq!(detect_family("astra", "debian"), OsFamily::Debian);
        assert_eq!(
            detect_family("anolis", "rhel centos fedora"),
            OsFamily::Fedora
        );
        assert_eq!(detect_family("biglinux", "arch"), OsFamily::Arch);
    }

    #[test]
    fn unknown_family_when_nothing_matches() {
        assert_eq!(detect_family("solaris", ""), OsFamily::Unknown);
        assert_eq!(detect_family("", ""), OsFamily::Unknown);
        assert_eq!(detect_family("alpine", "busybox musl"), OsFamily::Unknown);
    }

    #[test]
    fn id_takes_priority_over_id_like() {
        // Оба поля узнаваемы и из разных семейств: ID честнее.
        assert_eq!(detect_family("fedora", "debian"), OsFamily::Fedora);
    }

    #[test]
    fn detection_is_case_insensitive() {
        assert_eq!(detect_family("Debian", ""), OsFamily::Debian);
        assert_eq!(detect_family("OpenSUSE-Leap", ""), OsFamily::Suse);
    }

    // --- парсер os-release ------------------------------------------------------

    #[test]
    fn parser_handles_quotes_comments_and_noise() {
        let content = "\
# Комментарий спецификации
NAME=\"Ubuntu\"
PRETTY_NAME='Ubuntu 24.04 LTS'
garbage-line-without-equals
VERSION_ID=\"24.04\"
ID=ubuntu
ID_LIKE=debian
HOME_URL=\"https://www.ubuntu.com/\"
";
        assert_eq!(family_from_os_release(content), OsFamily::Debian);
    }

    #[test]
    fn parser_keeps_only_first_id() {
        let content = "ID=arch\nID=debian\n";
        assert_eq!(family_from_os_release(content), OsFamily::Arch);
    }

    #[test]
    fn parser_unknown_when_fields_absent() {
        let content = "# только комментарии\nNAME=\"Mystery\"\n";
        assert_eq!(family_from_os_release(content), OsFamily::Unknown);
    }

    #[test]
    fn missing_file_yields_unknown() {
        let path = std::env::temp_dir().join("hexastem-no-such-os-release");
        let _ = std::fs::remove_file(&path); // гарантируем отсутствие
        assert_eq!(family_from_os_release_file(&path), OsFamily::Unknown);
    }

    // --- метки и команды ---------------------------------------------------------

    #[test]
    fn family_label_known_families_and_empty_unknown() {
        assert_eq!(family_label(OsFamily::Debian), "Debian / Ubuntu (apt)");
        assert_eq!(family_label(OsFamily::Fedora), "Fedora / RHEL (dnf)");
        assert_eq!(family_label(OsFamily::Suse), "openSUSE / SLES (zypper)");
        assert_eq!(family_label(OsFamily::Arch), "Arch Linux (pacman)");
        assert_eq!(family_label(OsFamily::Unknown), "");
    }

    #[test]
    fn commands_debian_keyring_then_apt() {
        let cmds = commands(OsFamily::Debian);
        assert_eq!(cmds.len(), 4);
        assert!(cmds[0].starts_with("wget https://developer.download.nvidia.com"));
        assert!(cmds[0].contains("cuda-keyring_1.1-1_all.deb"));
        assert!(cmds[1].starts_with("sudo dpkg -i"));
        assert_eq!(cmds[2], "sudo apt update");
        assert_eq!(cmds[3], "sudo apt install cudnn9-cuda-12 libcublas-12-6");
    }

    #[test]
    fn commands_fedora_dnf_repo_then_install() {
        let cmds = commands(OsFamily::Fedora);
        assert_eq!(cmds.len(), 2);
        assert!(cmds[0].contains("cuda-fedora41.repo"));
        assert_eq!(cmds[1], "sudo dnf install cudnn9-cuda-12 libcublas-12-6");
    }

    #[test]
    fn commands_suse_zypper() {
        let cmds = commands(OsFamily::Suse);
        assert_eq!(cmds.len(), 3);
        assert!(cmds[0].contains("cuda-sles15.repo"));
        assert_eq!(cmds[1], "sudo zypper refresh");
        assert_eq!(cmds[2], "sudo zypper install cudnn9-cuda-12 libcublas-12-6");
    }

    #[test]
    fn commands_arch_pacman() {
        assert_eq!(commands(OsFamily::Arch), vec!["sudo pacman -S cuda cudnn"]);
    }

    #[test]
    fn commands_unknown_is_empty_no_invented_facts() {
        assert!(commands(OsFamily::Unknown).is_empty());
    }
}
