//! Сбор данных об устройствах для таба «Устройства»: CPU, GPU, CUDA-EP, модель.
//!
//! Чистые парсеры (`parse_*`) тестируются на fixture-строках; реальный ввод
//! инъецируется через трейт [`DeviceSource`] (продакшен — [`SystemSource`] с
//! чтением /proc, вызовом nvidia-smi/ldconfig, тесты — моки). Итог одного
//! скана — [`DeviceSnapshot`], рекомендация бэкенда/варианта модели —
//! [`recommend`] (матрица hardware-aware, см.
//! docs/tasks/2026-10-20-hardware-aware-model-selection.md).
//!
//! Честность CUDA-состояния — три независимых факта вместо прежнего
//! «предварительно»:
//! 1. драйвер — `libcuda.so*` в системе (CUDA EP возможен только с ним);
//! 2. системные библиотеки — `libcublas*` вне установки hexastem с
//!    soname-мажором 12 (ORT-провайдер собран под `.12`; системные 13-е и
//!    любые другие мажоры провайдеру не подходят — см. [`CudaSystemLibs`]);
//! 3. установка hexastem — манифест `~/.local/share/hexastem/cuda12/manifest.toml`
//!    (см. [`crate::install`]).
//!
//! Финальный вердикт всё равно даёт движок при старте (событие `device`).

use std::path::{Path, PathBuf};

use crate::config::default_onnx_model;
use crate::install::{cuda12_install_dir, full_plan_names, Manifest};

/// Гибибайт в байтах (в UI подписываем «ГБ» — общепринятое упрощение).
const GIB: f64 = 1_073_741_824.0;
/// Порог VRAM (MiB): ≥ — fp32-модель целиком на CUDA.
const VRAM_FP32_MIN_MIB: u32 = 8192;
/// Порог VRAM (MiB): ≥ — fp16 на CUDA (fp32 не влезает комфортно).
const VRAM_FP16_MIN_MIB: u32 = 4096;

/// CPU: модель и число логических ядер.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CpuInfo {
    /// Строка «model name» из /proc/cpuinfo; `None` — не найдено (нет файла,
    /// пусто, нестандартный формат) — в UI «неизвестно».
    pub model: Option<String>,
    /// Число записей «processor» (логические ядра).
    pub cores: usize,
}

/// Статическая карточка NVIDIA GPU: имя + объём VRAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceGpu {
    /// Имя GPU для аппаратной рекомендации.
    pub name: String,
    /// Всего VRAM, MiB; `None` — драйвер не дал число (`[N/A]`, мусор).
    pub vram_mib: Option<u32>,
}

/// Системные CUDA-библиотеки по soname-мажору: ORT CUDA-провайдер собран
/// под `libcublas.so.12` — системные 13-е (и любые не-12) ему не подходят,
/// их наличие не делает «есть (системные)».
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum CudaSystemLibs {
    /// Системных `libcublas*` нет.
    #[default]
    Absent,
    /// `libcublas*` есть, но мажор не 12 — провайдер не запустится, ставим
    /// свои через `i`.
    OtherMajor,
    /// Есть `libcublas.so.12`/`libcublasLt.so.12` — провайдер поднимется.
    Major12,
}

/// Установленный компонент из манифеста hexastem (для панели «Устройства»).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstalledLib {
    /// Каноническое имя компонента (`cuda_cudart`, `cublas`, …).
    pub name: String,
    /// Версия из редист-JSON на момент установки.
    pub version: String,
}

/// Состояние установки CUDA-библиотек hexastem'ом (по манифесту).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CudaInstall {
    /// Манифеста нет (или не читается) — hexastem библиотеки не ставил.
    #[default]
    Absent,
    /// Манифест есть: список компонентов в порядке preload.
    Installed(Vec<InstalledLib>),
}

/// ONNX-модель по умолчанию: путь, наличие, размер.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ModelInfo {
    pub path: PathBuf,
    /// Файл существует (регулярный файл).
    pub present: bool,
    /// Размер в ГБ; `None` — файла нет или размер не читается.
    pub size_gb: Option<f64>,
}

/// Снимок устройств одного сканирования.
// Eq нет: ModelInfo держит f64 (размер в ГБ).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DeviceSnapshot {
    pub cpu: CpuInfo,
    /// `None` — NVIDIA GPU не обнаружена (нет nvidia-smi/ошибка/пустой вывод).
    pub gpu: Option<DeviceGpu>,
    /// Видимые CUDA-карты из того же источника, что и в окне запуска.
    pub cards: Vec<super::gpu::GpuOption>,
    /// Драйвер CUDA (`libcuda.so*` в системе) — без него CUDA EP не поднимется.
    pub cuda_driver: bool,
    /// Системные CUDA-библиотеки с soname-мажором 12 (пригодны провайдеру).
    pub cuda_libs_system: bool,
    /// Системные `libcublas*` есть, но мажор не 12 (например 13) — провайдер
    /// не запустится: панель честно предлагает установку.
    pub cuda_libs_system_mismatch: bool,
    /// Установка hexastem по манифесту (`…/hexastem/cuda12/manifest.toml`).
    pub cuda_install: CudaInstall,
    pub model: ModelInfo,
}

impl DeviceSnapshot {
    /// Установлен ли ПОЛНЫЙ набор hexastem-библиотек (все компоненты
    /// полного плана есть в манифесте). Путь ФС не трогаем: состояние уже
    /// в снапшоте (инъекция для тестов).
    pub fn cuda_installed_full(&self) -> bool {
        let CudaInstall::Installed(libs) = &self.cuda_install else {
            return false;
        };
        let have: Vec<&str> = libs.iter().map(|lib| lib.name.as_str()).collect();
        full_plan_names().iter().all(|name| have.contains(name))
    }

    /// Библиотеки, пригодные провайдеру прямо сейчас: манифест hexastem
    /// или системные мажора 12 (не-12 системные не считаются).
    pub fn cuda_libs_available(&self) -> bool {
        self.cuda_libs_system || matches!(self.cuda_install, CudaInstall::Installed(_))
    }
}

/// Рекомендация бэкенда и варианта модели (матрица hardware-aware).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recommendation {
    /// CUDA + fp32 (текущая модель): CUDA и VRAM ≥ 8 ГБ.
    CudaFp32,
    /// CUDA + fp16: CUDA и VRAM 4–8 ГБ; fp16-модели пока нет — честно помечаем.
    CudaFp16,
    /// CPU + текущая модель fp32: нет CUDA или VRAM < 4 ГБ (или VRAM неизвестна).
    CpuFp32,
}

/// Источник фактов об устройствах (инъекция для тестируемости `collect`).
pub trait DeviceSource {
    /// Содержимое /proc/cpuinfo; `None` — файл не читается.
    fn cpuinfo(&self) -> Option<String>;
    /// Снимок nvidia-smi; `None` — GPU не обнаружена.
    fn nvidia_gpu(&self) -> Option<DeviceGpu>;
    /// Драйвер CUDA: `libcuda.so*` в системе.
    fn cuda_driver(&self) -> bool;
    /// Системные CUDA-библиотеки: `libcublas*` вне установки hexastem,
    /// классифицированные по soname-мажору ([`CudaSystemLibs`]).
    fn cuda_system_libs(&self) -> CudaSystemLibs;
    /// Установленные hexastem компоненты (из манифеста); `None` — установки нет.
    fn cuda_manifest(&self) -> Option<Vec<InstalledLib>>;
    /// Путь к ONNX-модели по умолчанию.
    fn model_path(&self) -> PathBuf;
}

/// Продакшен-источник: /proc/cpuinfo, nvidia-smi, ldconfig+LD_LIBRARY_PATH,
/// манифест установки hexastem, `default_onnx_model()`.
pub struct SystemSource;

impl DeviceSource for SystemSource {
    fn cpuinfo(&self) -> Option<String> {
        std::fs::read_to_string("/proc/cpuinfo").ok()
    }

    fn nvidia_gpu(&self) -> Option<DeviceGpu> {
        // `nounits`: значения без «MiB» — парсер ожидает голые числа.
        let output = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        parse_nvidia_smi_static(&String::from_utf8_lossy(&output.stdout))
    }

    fn cuda_driver(&self) -> bool {
        // ldconfig — быстрый и системный; если недоступен (минимальный образ)
        // — прямой скан стандартных путей и LD_LIBRARY_PATH.
        cuda_via_ldconfig("libcuda.so") || cuda_via_dirs("libcuda.so")
    }

    fn cuda_system_libs(&self) -> CudaSystemLibs {
        // Мажор 12 ищем и в кэше ldconfig, и прямым сканом каталогов:
        // библиотека бывает видна только одному из источников (вне кэша,
        // в LD_LIBRARY_PATH); сильнейший факт выигрывает (Ord вариантов —
        // от Absent к Major12).
        let cache = ldconfig_cache()
            .map(|output| classify_system_libs(&parse_ldconfig_names(&output)))
            .unwrap_or(CudaSystemLibs::Absent);
        let names = cuda_dirs_lib_names(&std::env::var("LD_LIBRARY_PATH").unwrap_or_default());
        let dirs = classify_system_libs(&names);
        cache.max(dirs)
    }

    fn cuda_manifest(&self) -> Option<Vec<InstalledLib>> {
        let dir = cuda12_install_dir().ok()?;
        manifest_libs(&dir)
    }

    fn model_path(&self) -> PathBuf {
        default_onnx_model()
    }
}

/// Один скан устройств: сбор всех фактов из источника (blocking — вызывать
/// из `spawn_blocking`).
pub fn collect(source: &dyn DeviceSource) -> DeviceSnapshot {
    collect_snapshot(source, source.nvidia_gpu(), Vec::new())
}

/// Повторно nvidia-smi не запускаем: рекомендация относится к карте Auto.
pub(super) fn collect_with_cards(
    source: &dyn DeviceSource,
    cards: Vec<super::gpu::GpuOption>,
) -> DeviceSnapshot {
    let gpu = cards
        .iter()
        .find(|c| c.automatic)
        .or_else(|| cards.first())
        .map(|card| DeviceGpu {
            name: card.gpu.name.clone(),
            vram_mib: card.total_mib.and_then(|mib| mib.try_into().ok()),
        });
    collect_snapshot(source, gpu, cards)
}

fn collect_snapshot(
    source: &dyn DeviceSource,
    gpu: Option<DeviceGpu>,
    cards: Vec<super::gpu::GpuOption>,
) -> DeviceSnapshot {
    // Нет /proc/cpuinfo (не-Linux) → дефолт: «неизвестно», 0 ядер.
    let cpu = source
        .cpuinfo()
        .map(|text| parse_cpuinfo(&text))
        .unwrap_or_default();
    let system_libs = source.cuda_system_libs();
    DeviceSnapshot {
        cpu,
        gpu,
        cards,
        cuda_driver: source.cuda_driver(),
        cuda_libs_system: system_libs == CudaSystemLibs::Major12,
        cuda_libs_system_mismatch: system_libs == CudaSystemLibs::OtherMajor,
        cuda_install: source
            .cuda_manifest()
            .map(CudaInstall::Installed)
            .unwrap_or_default(),
        model: model_info(&source.model_path()),
    }
}

/// Компоненты манифеста из каталога установки → [`InstalledLib`] (порядок
/// preload сохраняется). `None` — манифеста нет или он не читается.
fn manifest_libs(install_dir: &Path) -> Option<Vec<InstalledLib>> {
    let manifest = Manifest::read(install_dir).ok()?;
    Some(
        manifest
            .components
            .into_iter()
            .map(|comp| InstalledLib {
                name: comp.name,
                version: comp.version,
            })
            .collect(),
    )
}

/// Парсер /proc/cpuinfo — чистая функция.
///
/// Модель — первая строка «model name : …»; ядра — счёт записей
/// «processor». Пусто/нет записей → `model: None, cores: 0` («неизвестно»).
pub fn parse_cpuinfo(text: &str) -> CpuInfo {
    let model = text.lines().find_map(|line| {
        let line = line.trim();
        line.strip_prefix("model name")
            .and_then(|rest| rest.trim_start().strip_prefix(':'))
            .map(|value| value.trim().to_string())
    });
    let cores = text
        .lines()
        .filter(|line| line.trim_start().starts_with("processor"))
        .count();
    CpuInfo { model, cores }
}

/// Парсер `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits`
/// — чистая функция. Берёт первую непустую строку (несколько GPU → первая).
/// `None` — пусто/пустое имя; VRAM нечисловая (`[N/A]`) — GPU показываем,
/// но `vram_mib: None` (честная рекомендация CPU).
pub fn parse_nvidia_smi_static(output: &str) -> Option<DeviceGpu> {
    let line = output.lines().find(|line| !line.trim().is_empty())?;
    let name = line.split(',').next()?.trim();
    if name.is_empty() {
        return None;
    }
    let vram_mib = line.split(',').nth(1).and_then(|v| v.trim().parse().ok());
    Some(DeviceGpu {
        name: name.to_string(),
        vram_mib,
    })
}

/// Имена библиотек из вывода `ldconfig -p`: первый токен каждой записи
/// («\tlibcublas.so.12 (libc6,x86-64) => /…» → `libcublas.so.12`) — чистая
/// функция. Служебные строки (счётчик в шапке кэша) не начинаются с
/// `libcublas*`/`libcuda*`, классификатору не мешают.
pub fn parse_ldconfig_names(output: &str) -> Vec<&str> {
    output
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .collect()
}

/// Есть ли в выводе `ldconfig -p` записи с префиксом `prefix` («\tlib…»)
/// — чистая функция. Записи ldconfig начинаются с таба:
/// «\tlibcuda.so.1 (libc6,x86-64) => …».
pub fn parse_ldconfig_entry(output: &str, prefix: &str) -> bool {
    parse_ldconfig_names(output)
        .into_iter()
        .any(|name| name.starts_with(prefix))
}

/// Каталоги поиска CUDA-библиотек: стандартные пути + LD_LIBRARY_PATH
/// (пустые сегменты пропускаются). Чистая функция.
pub fn cuda_search_dirs(ld_library_path: &str) -> Vec<PathBuf> {
    const STANDARD: [&str; 3] = ["/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib"];
    let mut dirs: Vec<PathBuf> = STANDARD.iter().map(PathBuf::from).collect();
    dirs.extend(
        ld_library_path
            .split(':')
            .filter(|dir| !dir.is_empty())
            .map(PathBuf::from),
    );
    dirs
}

/// Есть ли в каталоге файл с префиксом `prefix` (например `libcuda.so` —
/// заголовка достаточно, без линковки).
pub fn dir_has_lib(dir: &Path, prefix: &str) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        name.starts_with(prefix)
    })
}

/// CUDA-библиотеки через `ldconfig -p` (по префиксу) — для драйвера.
fn cuda_via_ldconfig(prefix: &str) -> bool {
    ldconfig_cache()
        .map(|output| parse_ldconfig_entry(&output, prefix))
        .unwrap_or(false)
}

/// Вывод `ldconfig -p` (`None` — команда недоступна/ошибка).
fn ldconfig_cache() -> Option<String> {
    let output = std::process::Command::new("ldconfig")
        .arg("-p")
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

/// CUDA-библиотеки прямым сканом стандартных путей + LD_LIBRARY_PATH.
fn cuda_via_dirs(prefix: &str) -> bool {
    let ld = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
    cuda_search_dirs(&ld)
        .iter()
        .any(|dir| dir_has_lib(dir, prefix))
}

/// Имена файлов в каталогах поиска CUDA-библиотек (стандартные пути +
/// LD_LIBRARY_PATH): библиотека бывает видна только скану — лежит вне кэша
/// ldconfig. Нечитаемые каталоги пропускаются.
fn cuda_dirs_lib_names(ld_library_path: &str) -> Vec<String> {
    cuda_search_dirs(ld_library_path)
        .iter()
        .filter_map(|dir| std::fs::read_dir(dir).ok())
        .flat_map(|entries| entries.flatten())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect()
}

/// Системная `libcublas` с soname-мажором 12: `libcublas.so.12`,
/// `libcublasLt.so.12` (включая точечные версии вида `…12.6.4`). Чистая
/// функция: `.12` не матчит `.123` (следующий символ — только точка).
fn is_cublas_major12(name: &str) -> bool {
    ["libcublas.so.12", "libcublasLt.so.12"]
        .iter()
        .any(|soname| {
            name == *soname
                || name
                    .strip_prefix(soname)
                    .is_some_and(|rest| rest.starts_with('.'))
        })
}

/// Классификация системных CUDA-библиотек по набору имён (записи ldconfig
/// или имена файлов) — чистая функция. Мажор 12 — пригодны провайдеру;
/// другие `libcublas*` — есть, но непригодны; драйвер `libcuda.so*` не
/// «библиотеки»: его факт — [`DeviceSnapshot::cuda_driver`].
pub fn classify_system_libs<S: AsRef<str>>(names: &[S]) -> CudaSystemLibs {
    if names.iter().any(|name| is_cublas_major12(name.as_ref())) {
        return CudaSystemLibs::Major12;
    }
    if names
        .iter()
        .any(|name| name.as_ref().starts_with("libcublas"))
    {
        return CudaSystemLibs::OtherMajor;
    }
    CudaSystemLibs::Absent
}

/// Карточка модели по пути: наличие + размер (чистая от источника — ввод
/// это путь; чтение метаданных — единственный IO, инъекция не нужна:
/// тесты создают реальный временный файл).
pub fn model_info(path: &Path) -> ModelInfo {
    // Каталог/битая ссылка не считаются моделью: только регулярный файл.
    let meta = std::fs::metadata(path).ok().filter(|meta| meta.is_file());
    ModelInfo {
        path: path.to_path_buf(),
        present: meta.is_some(),
        size_gb: meta.map(|meta| meta.len() as f64 / GIB),
    }
}

/// Рекомендация по матрице hardware-aware — чистая функция.
///
/// Логика «CUDA есть» опирается на `cuda_driver` (наличие libcuda):
/// nvidia-smi может работать, а драйвер — нет — тогда честно CPU.
/// Системные/установленные библиотеки на выбор бэкенда НЕ влияют
/// (движок сам решает при старте; отсутствие библиотек помечается
/// в UI подписью «после установки», матрица не меняется).
/// VRAM неизвестна → CPU (не можем гарантировать fp32/fp16).
pub fn recommend(snapshot: &DeviceSnapshot) -> Recommendation {
    let Some(vram_mib) = snapshot.gpu.as_ref().and_then(|gpu| gpu.vram_mib) else {
        return Recommendation::CpuFp32;
    };
    if !snapshot.cuda_driver {
        return Recommendation::CpuFp32;
    }
    if vram_mib >= VRAM_FP32_MIN_MIB {
        Recommendation::CudaFp32
    } else if vram_mib >= VRAM_FP16_MIN_MIB {
        Recommendation::CudaFp16
    } else {
        Recommendation::CpuFp32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- parse_cpuinfo ------------------------------------------------------

    const CPUINFO_TWO_CORES: &str = "\
processor\t: 0
vendor_id\t: GenuineIntel
model name\t: Intel(R) Core(TM) i7-9850H CPU @ 2.60GHz
processor\t: 1
model name\t: Intel(R) Core(TM) i7-9850H CPU @ 2.60GHz
flags\t\t: fpu vme";

    #[test]
    fn cpuinfo_parses_model_and_cores() {
        let info = parse_cpuinfo(CPUINFO_TWO_CORES);
        assert_eq!(info.cores, 2);
        assert_eq!(
            info.model.as_deref(),
            Some("Intel(R) Core(TM) i7-9850H CPU @ 2.60GHz")
        );
    }

    #[test]
    fn cpuinfo_empty_is_unknown() {
        let info = parse_cpuinfo("");
        assert_eq!(info.model, None);
        assert_eq!(info.cores, 0);
    }

    #[test]
    fn cpuinfo_crlf_and_indent_tolerated() {
        let info = parse_cpuinfo("processor\t: 0\r\nmodel name\t: AMD Ryzen 9\r\n");
        assert_eq!(info.cores, 1);
        assert_eq!(info.model.as_deref(), Some("AMD Ryzen 9"));
    }

    // --- parse_nvidia_smi_static --------------------------------------------

    #[test]
    fn smi_static_parses_name_and_vram() {
        let gpu = parse_nvidia_smi_static("NVIDIA GeForce RTX 4090, 24564\n").unwrap();
        assert_eq!(gpu.name, "NVIDIA GeForce RTX 4090");
        assert_eq!(gpu.vram_mib, Some(24564));
    }

    #[test]
    fn smi_static_trims_whitespace() {
        let gpu = parse_nvidia_smi_static(" RTX 3090 ,  24576 \r\n").unwrap();
        assert_eq!(gpu.name, "RTX 3090");
        assert_eq!(gpu.vram_mib, Some(24576));
    }

    #[test]
    fn smi_static_na_vram_keeps_name() {
        // Драйвер не дал память: GPU видим, VRAM неизвестна.
        let gpu = parse_nvidia_smi_static("RTX A2000, [N/A]\n").unwrap();
        assert_eq!(gpu.name, "RTX A2000");
        assert_eq!(gpu.vram_mib, None);
    }

    #[test]
    fn smi_static_garbage_and_empty() {
        assert_eq!(parse_nvidia_smi_static(""), None);
        assert_eq!(parse_nvidia_smi_static("   \n\t\n"), None);
        assert_eq!(parse_nvidia_smi_static(", 24564\n"), None); // пустое имя
    }

    #[test]
    fn smi_static_first_gpu_of_many() {
        let gpu =
            parse_nvidia_smi_static("GPU A, 8192\nGPU B, 4096\n").expect("первая строка валидна");
        assert_eq!(gpu.name, "GPU A");
        assert_eq!(gpu.vram_mib, Some(8192));
    }

    // --- ldconfig / каталоги -------------------------------------------------

    #[test]
    fn ldconfig_driver_and_libs_split() {
        let output = "\
\tlibacl.so.1 (libc6,x86-64) => /lib/x86_64-linux-gnu/libacl.so.1
\tlibcuda.so.1 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libcuda.so.1
\tlibcublas.so.12 (libc6,x86-64) => /usr/local/cuda/lib64/libcublas.so.12";
        assert!(parse_ldconfig_entry(output, "libcuda.so"));
        assert!(parse_ldconfig_entry(output, "libcublas"));
        // Драйвер есть, системных библиотек нет (и наоборот) — независимые факты.
        assert!(parse_ldconfig_entry(output, "libcuda.so"));
        assert!(!parse_ldconfig_entry("\tlibcuda.so.1 …\n", "libcublas"));
        assert!(!parse_ldconfig_entry("\tlibcublas.so.12 …\n", "libcuda.so"));
    }

    #[test]
    fn ldconfig_without_cuda_is_negative() {
        let output = "\tlibacl.so.1 (libc6,x86-64) => /lib/x86_64-linux-gnu/libacl.so.1\n";
        assert!(!parse_ldconfig_entry(output, "libcuda.so"));
        assert!(!parse_ldconfig_entry("", "libcublas"));
    }

    // --- классификация системных библиотек по soname-мажору --------------------

    #[test]
    fn ldconfig_names_extracts_first_token() {
        let output = "\
1283 libs found in cache '/etc/ld.so.cache'
\tlibcublas.so.12 (libc6,x86-64) => /usr/local/cuda/lib64/libcublas.so.12
\tlibcuda.so.1 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libcuda.so.1";
        assert_eq!(
            parse_ldconfig_names(output),
            vec!["1283", "libcublas.so.12", "libcuda.so.1"]
        );
    }

    #[test]
    fn system_libs_major12_ldconfig_is_usable() {
        // CUDA 12: провайдер ORT поднимется — «есть (системные)».
        let output = "\
\tlibcublas.so.12 (libc6,x86-64) => /usr/local/cuda/lib64/libcublas.so.12
\tlibcublasLt.so.12 (libc6,x86-64) => /usr/local/cuda/lib64/libcublasLt.so.12";
        assert_eq!(
            classify_system_libs(&parse_ldconfig_names(output)),
            CudaSystemLibs::Major12
        );
    }

    #[test]
    fn system_libs_major13_only_is_mismatch() {
        // Боевой случай владельца: CUDA 13 — панель НЕ должна говорить
        // «есть (системные)»: провайдеру нужен soname .12.
        let output = "\
\tlibcublas.so.13 (libc6,x86-64) => /usr/local/cuda/lib64/libcublas.so.13
\tlibcublasLt.so.13 (libc6,x86-64) => /usr/local/cuda/lib64/libcublasLt.so.13
\tlibcublas.so (libc6,x86-64) => /usr/local/cuda/lib64/libcublas.so";
        assert_eq!(
            classify_system_libs(&parse_ldconfig_names(output)),
            CudaSystemLibs::OtherMajor
        );
    }

    #[test]
    fn system_libs_driver_alone_does_not_count() {
        // Драйвер есть (libcuda.so.1), «библиотек» нет — установка предлагается.
        let output = "\tlibcuda.so.1 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libcuda.so.1\n";
        assert_eq!(
            classify_system_libs(&parse_ldconfig_names(output)),
            CudaSystemLibs::Absent
        );
        assert_eq!(
            classify_system_libs(&["libcuda.so.1"]),
            CudaSystemLibs::Absent
        );
    }

    #[test]
    fn system_libs_mixed_majors_major12_wins() {
        // 13-е и 12-е вместе: 12-х достаточно (dlopen возьмёт .12).
        assert_eq!(
            classify_system_libs(&["libcublas.so.13", "libcublasLt.so.12"]),
            CudaSystemLibs::Major12
        );
    }

    #[test]
    fn system_libs_major12_dot_versions_and_neighbors() {
        // Точечные версии .12 считаются; .13/.123 (не мажор 12) — нет.
        assert!(is_cublas_major12("libcublas.so.12"));
        assert!(is_cublas_major12("libcublas.so.12.6.4.1"));
        assert!(is_cublas_major12("libcublasLt.so.12"));
        assert!(!is_cublas_major12("libcublas.so.13.0"));
        assert!(!is_cublas_major12("libcublas.so.123"));
        assert!(!is_cublas_major12("libcuda.so.12"));
    }

    #[test]
    fn dir_names_classify_major13_from_dirs_scan() {
        let dir = temp_dir("cuda13_dirs");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("libcublas.so.13"), b"fake").unwrap();
        let names = cuda_dirs_lib_names(&dir.to_string_lossy());
        assert_eq!(classify_system_libs(&names), CudaSystemLibs::OtherMajor);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn search_dirs_standard_plus_ld_path() {
        let dirs = cuda_search_dirs("/opt/cuda/lib:/custom");
        assert!(dirs.contains(&PathBuf::from("/usr/lib/x86_64-linux-gnu")));
        assert!(dirs.contains(&PathBuf::from("/opt/cuda/lib")));
        assert!(dirs.contains(&PathBuf::from("/custom")));
        // Пустые сегменты пропускаются.
        assert!(!dirs.contains(&PathBuf::from("")));
    }

    fn temp_dir(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("hexastem_devices_{}_{tag}", std::process::id()))
    }

    #[test]
    fn dir_scan_finds_fake_libcuda_and_cublas() {
        let dir = temp_dir("cuda");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("libcuda.so.1"), b"fake").unwrap();
        assert!(dir_has_lib(&dir, "libcuda.so"));
        assert!(!dir_has_lib(&dir, "libcublas"));
        std::fs::write(dir.join("libcublas.so.12"), b"fake").unwrap();
        assert!(dir_has_lib(&dir, "libcublas"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn dir_scan_negative_for_empty_and_missing() {
        let dir = temp_dir("cuda_empty");
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!dir_has_lib(&dir, "libcuda.so"));
        assert!(!dir_has_lib(&temp_dir("cuda_absent"), "libcuda.so"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // --- model_info -----------------------------------------------------------

    #[test]
    fn model_info_reports_present_size() {
        let dir = temp_dir("model");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.onnx");
        std::fs::write(&path, vec![0u8; 2048]).unwrap();
        let info = model_info(&path);
        assert!(info.present);
        assert!(info.size_gb.unwrap_or(0.0) < 0.001);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn model_info_missing_is_absent() {
        let info = model_info(&temp_dir("no_such_model.onnx"));
        assert!(!info.present);
        assert_eq!(info.size_gb, None);
    }

    // --- CudaInstall / cuda_installed_full ------------------------------------

    fn installed_libs(names: &[&str]) -> Vec<InstalledLib> {
        names
            .iter()
            .map(|name| InstalledLib {
                name: (*name).to_string(),
                version: "1.0".into(),
            })
            .collect()
    }

    #[test]
    fn installed_full_requires_all_four_components() {
        let mut snap = DeviceSnapshot::default();
        assert!(!snap.cuda_installed_full()); // Absent
        snap.cuda_install = CudaInstall::Installed(installed_libs(&["cuda_cudart"]));
        assert!(!snap.cuda_installed_full());
        snap.cuda_install = CudaInstall::Installed(installed_libs(&[
            "cuda_cudart",
            "cublas",
            "curand",
            "cudnn",
        ]));
        assert!(snap.cuda_installed_full());
        // Порядок в манифесте не важен для полноты.
        snap.cuda_install = CudaInstall::Installed(installed_libs(&[
            "cudnn",
            "curand",
            "cublas",
            "cuda_cudart",
        ]));
        assert!(snap.cuda_installed_full());
    }

    #[test]
    fn libs_available_manifest_or_system() {
        let mut snap = DeviceSnapshot::default();
        assert!(!snap.cuda_libs_available());
        snap.cuda_libs_system = true;
        assert!(snap.cuda_libs_available());
        snap.cuda_libs_system = false;
        snap.cuda_install = CudaInstall::Installed(installed_libs(&["cuda_cudart"]));
        assert!(snap.cuda_libs_available());
    }

    // --- recommend ------------------------------------------------------------

    fn snapshot(gpu: Option<DeviceGpu>, driver: bool) -> DeviceSnapshot {
        DeviceSnapshot {
            cpu: CpuInfo {
                model: Some("CPU".into()),
                cores: 8,
            },
            gpu,
            cards: vec![],
            cuda_driver: driver,
            cuda_libs_system: false,
            cuda_libs_system_mismatch: false,
            cuda_install: CudaInstall::Absent,
            model: ModelInfo {
                path: PathBuf::from("m.onnx"),
                present: true,
                size_gb: Some(1.0),
            },
        }
    }

    #[test]
    fn reco_cuda_fp32_when_enough_vram() {
        let gpu = DeviceGpu {
            name: "RTX 4090".into(),
            vram_mib: Some(8192),
        };
        assert_eq!(
            recommend(&snapshot(Some(gpu), true)),
            Recommendation::CudaFp32
        );
    }

    #[test]
    fn reco_cuda_fp16_in_middle_band() {
        let gpu = DeviceGpu {
            name: "RTX 3050".into(),
            vram_mib: Some(4096),
        };
        assert_eq!(
            recommend(&snapshot(Some(gpu), true)),
            Recommendation::CudaFp16
        );
    }

    #[test]
    fn reco_cpu_below_fp16_band() {
        let gpu = DeviceGpu {
            name: "GT 1030".into(),
            vram_mib: Some(2048),
        };
        assert_eq!(
            recommend(&snapshot(Some(gpu), true)),
            Recommendation::CpuFp32
        );
    }

    #[test]
    fn reco_cpu_without_driver_even_with_gpu() {
        // nvidia-smi работает, libcuda нет → CUDA EP не поднимется.
        let gpu = DeviceGpu {
            name: "RTX 4090".into(),
            vram_mib: Some(24564),
        };
        assert_eq!(
            recommend(&snapshot(Some(gpu), false)),
            Recommendation::CpuFp32
        );
    }

    #[test]
    fn reco_ignores_missing_libs_matrix_unchanged() {
        // Драйвер есть, библиотек нет → матрица НЕ меняется (подпись «после
        // установки библиотек» — забота UI, не recommend).
        let gpu = DeviceGpu {
            name: "RTX 4090".into(),
            vram_mib: Some(24564),
        };
        assert_eq!(
            recommend(&snapshot(Some(gpu), true)),
            Recommendation::CudaFp32
        );
    }

    #[test]
    fn reco_cpu_without_gpu_or_unknown_vram() {
        assert_eq!(recommend(&snapshot(None, true)), Recommendation::CpuFp32);
        let gpu = DeviceGpu {
            name: "RTX A2000".into(),
            vram_mib: None,
        };
        assert_eq!(
            recommend(&snapshot(Some(gpu), true)),
            Recommendation::CpuFp32
        );
    }

    // --- collect через мок-источник -------------------------------------------

    struct MockSource;

    impl DeviceSource for MockSource {
        fn cpuinfo(&self) -> Option<String> {
            Some(CPUINFO_TWO_CORES.to_string())
        }
        fn nvidia_gpu(&self) -> Option<DeviceGpu> {
            Some(DeviceGpu {
                name: "RTX 4090".into(),
                vram_mib: Some(24564),
            })
        }
        fn cuda_driver(&self) -> bool {
            true
        }
        fn cuda_system_libs(&self) -> CudaSystemLibs {
            CudaSystemLibs::Major12
        }
        fn cuda_manifest(&self) -> Option<Vec<InstalledLib>> {
            Some(installed_libs(&[
                "cuda_cudart",
                "cublas",
                "curand",
                "cudnn",
            ]))
        }
        fn model_path(&self) -> PathBuf {
            PathBuf::from("/nonexistent/model.onnx")
        }
    }

    #[test]
    fn collect_assembles_snapshot_from_source() {
        let snap = collect(&MockSource);
        assert_eq!(snap.cpu.cores, 2);
        assert_eq!(snap.gpu.as_ref().unwrap().name, "RTX 4090");
        assert!(snap.cuda_driver);
        // Мажор 12 из источника → «есть (системные)», не-12 факта нет.
        assert!(snap.cuda_libs_system);
        assert!(!snap.cuda_libs_system_mismatch);
        assert_eq!(
            snap.cuda_install,
            CudaInstall::Installed(installed_libs(&[
                "cuda_cudart",
                "cublas",
                "curand",
                "cudnn"
            ]))
        );
        assert!(snap.cuda_installed_full());
        assert!(!snap.model.present);
        assert_eq!(recommend(&snap), Recommendation::CudaFp32);
    }

    #[test]
    fn collect_without_manifest_is_absent() {
        struct NoManifest;
        impl DeviceSource for NoManifest {
            fn cpuinfo(&self) -> Option<String> {
                None
            }
            fn nvidia_gpu(&self) -> Option<DeviceGpu> {
                None
            }
            fn cuda_driver(&self) -> bool {
                false
            }
            fn cuda_system_libs(&self) -> CudaSystemLibs {
                CudaSystemLibs::Absent
            }
            fn cuda_manifest(&self) -> Option<Vec<InstalledLib>> {
                None
            }
            fn model_path(&self) -> PathBuf {
                PathBuf::from("/nonexistent.onnx")
            }
        }
        let snap = collect(&NoManifest);
        assert_eq!(snap.cpu, CpuInfo::default());
        assert_eq!(snap.gpu, None);
        assert!(!snap.cuda_driver);
        assert!(!snap.cuda_libs_system);
        assert!(!snap.cuda_libs_system_mismatch);
        assert_eq!(snap.cuda_install, CudaInstall::Absent);
    }

    // --- manifest_libs: реальный манифест во временном каталоге -----------------

    #[test]
    fn manifest_libs_reads_written_manifest() {
        use crate::install::{Manifest, ManifestComponent, ManifestFile, ManifestMeta};
        let dir = temp_dir("manifest_read");
        std::fs::create_dir_all(&dir).unwrap();
        let manifest = Manifest {
            install: ManifestMeta {
                installed_unix: 0,
                total_bytes: 10,
                installer_version: "t".into(),
            },
            components: vec![
                ManifestComponent {
                    name: "cuda_cudart".into(),
                    version: "12.9.79".into(),
                    url: String::new(),
                    sha256: None,
                    size: 4,
                    files: vec![ManifestFile {
                        path: "lib/libcudart.so.12".into(),
                        size: 4,
                    }],
                },
                ManifestComponent {
                    name: "cublas".into(),
                    version: "12.9.1".into(),
                    url: String::new(),
                    sha256: None,
                    size: 6,
                    files: vec![ManifestFile {
                        path: "lib/libcublas.so.12".into(),
                        size: 6,
                    }],
                },
            ],
        };
        manifest.write(&dir).unwrap();
        let libs = manifest_libs(&dir).unwrap();
        assert_eq!(
            libs,
            vec![
                InstalledLib {
                    name: "cuda_cudart".into(),
                    version: "12.9.79".into()
                },
                InstalledLib {
                    name: "cublas".into(),
                    version: "12.9.1".into()
                },
            ]
        );
        // Нет манифеста → None.
        assert_eq!(manifest_libs(&temp_dir("manifest_absent")), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
