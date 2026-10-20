//! Сбор данных об устройствах для таба «Устройства»: CPU, GPU, CUDA-EP, модель.
//!
//! Чистые парсеры (`parse_*`) тестируются на fixture-строках; реальный ввод
//! инъецируется через трейт [`DeviceSource`] (продакшен — [`SystemSource`] с
//! чтением /proc, вызовом nvidia-smi/ldconfig, тесты — моки). Итог одного
//! скана — [`DeviceSnapshot`], рекомендация бэкенда/варианта модели —
//! [`recommend`] (матрица hardware-aware, см.
//! docs/tasks/2026-10-20-hardware-aware-model-selection.md).
//!
//! Важно про честность: CUDA-проверка — «предварительная» (наличие
//! libcuda/libcublas в системе, без построения сессии ONNX Runtime).
//! Финальный вердикт даёт движок при старте (событие `device`, шапка/журнал).

use std::path::{Path, PathBuf};

use crate::config::default_onnx_model;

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
    /// Имя GPU (первая строка вывода nvidia-smi).
    pub name: String,
    /// Всего VRAM, MiB; `None` — драйвер не дал число (`[N/A]`, мусор).
    pub vram_mib: Option<u32>,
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
    /// CUDA-библиотеки найдены в системе (предварительно, без сессии).
    pub cuda_preliminary: bool,
    pub model: ModelInfo,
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
    /// Есть ли libcuda/libcublas в системе (предварительная CUDA-проверка).
    fn cuda_libraries(&self) -> bool;
    /// Путь к ONNX-модели по умолчанию.
    fn model_path(&self) -> PathBuf;
}

/// Продакшен-источник: /proc/cpuinfo, nvidia-smi, ldconfig+LD_LIBRARY_PATH,
/// `default_onnx_model()`.
pub struct SystemSource;

impl DeviceSource for SystemSource {
    fn cpuinfo(&self) -> Option<String> {
        std::fs::read_to_string("/proc/cpuinfo").ok()
    }

    fn nvidia_gpu(&self) -> Option<DeviceGpu> {
        // `nounits`: значения без «MiB» — парсер ожидает голые числа.
        let output = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        parse_nvidia_smi_static(&String::from_utf8_lossy(&output.stdout))
    }

    fn cuda_libraries(&self) -> bool {
        // ldconfig — быстрый и системный; если недоступен (минимальный образ)
        // — прямой скан стандартных путей и LD_LIBRARY_PATH.
        cuda_via_ldconfig() || cuda_via_dirs()
    }

    fn model_path(&self) -> PathBuf {
        default_onnx_model()
    }
}

/// Один скан устройств: сбор всех фактов из источника (blocking — вызывать
/// из `spawn_blocking`).
pub fn collect(source: &dyn DeviceSource) -> DeviceSnapshot {
    // Нет /proc/cpuinfo (не-Linux) → дефолт: «неизвестно», 0 ядер.
    let cpu = source.cpuinfo().map(|text| parse_cpuinfo(&text)).unwrap_or_default();
    DeviceSnapshot {
        cpu,
        gpu: source.nvidia_gpu(),
        cuda_preliminary: source.cuda_libraries(),
        model: model_info(&source.model_path()),
    }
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
    Some(DeviceGpu { name: name.to_string(), vram_mib })
}

/// Есть ли в выводе `ldconfig -p` строки libcuda/libcublas — чистая функция.
/// Записи ldconfig начинаются с таба: «\tlibcuda.so.1 (libc6,x86-64) => …».
pub fn parse_ldconfig_cuda(output: &str) -> bool {
    output.lines().any(|line| {
        let line = line.trim_start();
        line.starts_with("libcuda.so") || line.starts_with("libcublas")
    })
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

/// Есть ли в каталоге файл libcuda.so*/libcublas* (заголовка достаточно —
/// проверка «предварительная», без линковки).
pub fn dir_has_cuda_lib(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        name.starts_with("libcuda.so") || name.starts_with("libcublas")
    })
}

/// CUDA-библиотеки через `ldconfig -p`.
fn cuda_via_ldconfig() -> bool {
    std::process::Command::new("ldconfig")
        .arg("-p")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| parse_ldconfig_cuda(&String::from_utf8_lossy(&output.stdout)))
        .unwrap_or(false)
}

/// CUDA-библиотеки прямым сканом стандартных путей + LD_LIBRARY_PATH.
fn cuda_via_dirs() -> bool {
    let ld = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
    cuda_search_dirs(&ld).iter().any(|dir| dir_has_cuda_lib(dir))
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
/// Логика «CUDA есть» опирается на `cuda_preliminary` (наличие libcuda):
/// nvidia-smi может работать, а CUDA Runtime — нет (нет библиотек) — тогда
/// честно CPU. VRAM неизвестна → CPU (не можем гарантировать fp32/fp16).
pub fn recommend(snapshot: &DeviceSnapshot) -> Recommendation {
    let Some(vram_mib) = snapshot.gpu.as_ref().and_then(|gpu| gpu.vram_mib) else {
        return Recommendation::CpuFp32;
    };
    if !snapshot.cuda_preliminary {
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
        assert_eq!(info.model.as_deref(), Some("Intel(R) Core(TM) i7-9850H CPU @ 2.60GHz"));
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
    fn ldconfig_detects_cuda_entries() {
        let output = "\
\tlibacl.so.1 (libc6,x86-64) => /lib/x86_64-linux-gnu/libacl.so.1
\tlibcuda.so.1 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libcuda.so.1
\tlibcublas.so.12 (libc6,x86-64) => /usr/local/cuda/lib64/libcublas.so.12";
        assert!(parse_ldconfig_cuda(output));
    }

    #[test]
    fn ldconfig_without_cuda_is_negative() {
        let output = "\tlibacl.so.1 (libc6,x86-64) => /lib/x86_64-linux-gnu/libacl.so.1\n";
        assert!(!parse_ldconfig_cuda(output));
        assert!(!parse_ldconfig_cuda(""));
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
    fn dir_scan_finds_fake_libcuda() {
        let dir = temp_dir("cuda");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("libcuda.so.1"), b"fake").unwrap();
        assert!(dir_has_cuda_lib(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn dir_scan_negative_for_empty_and_missing() {
        let dir = temp_dir("cuda_empty");
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!dir_has_cuda_lib(&dir));
        assert!(!dir_has_cuda_lib(&temp_dir("cuda_absent")));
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

    // --- recommend ------------------------------------------------------------

    fn snapshot(gpu: Option<DeviceGpu>, cuda: bool) -> DeviceSnapshot {
        DeviceSnapshot {
            cpu: CpuInfo { model: Some("CPU".into()), cores: 8 },
            gpu,
            cuda_preliminary: cuda,
            model: ModelInfo { path: PathBuf::from("m.onnx"), present: true, size_gb: Some(1.0) },
        }
    }

    #[test]
    fn reco_cuda_fp32_when_enough_vram() {
        let gpu = DeviceGpu { name: "RTX 4090".into(), vram_mib: Some(8192) };
        assert_eq!(recommend(&snapshot(Some(gpu), true)), Recommendation::CudaFp32);
    }

    #[test]
    fn reco_cuda_fp16_in_middle_band() {
        let gpu = DeviceGpu { name: "RTX 3050".into(), vram_mib: Some(4096) };
        assert_eq!(recommend(&snapshot(Some(gpu), true)), Recommendation::CudaFp16);
    }

    #[test]
    fn reco_cpu_below_fp16_band() {
        let gpu = DeviceGpu { name: "GT 1030".into(), vram_mib: Some(2048) };
        assert_eq!(recommend(&snapshot(Some(gpu), true)), Recommendation::CpuFp32);
    }

    #[test]
    fn reco_cpu_without_cuda_even_with_gpu() {
        // nvidia-smi работает, libcuda нет → CUDA EP не поднимется.
        let gpu = DeviceGpu { name: "RTX 4090".into(), vram_mib: Some(24564) };
        assert_eq!(recommend(&snapshot(Some(gpu), false)), Recommendation::CpuFp32);
    }

    #[test]
    fn reco_cpu_without_gpu_or_unknown_vram() {
        assert_eq!(recommend(&snapshot(None, true)), Recommendation::CpuFp32);
        let gpu = DeviceGpu { name: "RTX A2000".into(), vram_mib: None };
        assert_eq!(recommend(&snapshot(Some(gpu), true)), Recommendation::CpuFp32);
    }

    // --- collect через мок-источник -------------------------------------------

    struct MockSource;

    impl DeviceSource for MockSource {
        fn cpuinfo(&self) -> Option<String> {
            Some(CPUINFO_TWO_CORES.to_string())
        }
        fn nvidia_gpu(&self) -> Option<DeviceGpu> {
            Some(DeviceGpu { name: "RTX 4090".into(), vram_mib: Some(24564) })
        }
        fn cuda_libraries(&self) -> bool {
            true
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
        assert!(snap.cuda_preliminary);
        assert!(!snap.model.present);
        assert_eq!(recommend(&snap), Recommendation::CudaFp32);
    }

    #[test]
    fn collect_tolerates_unreadable_cpuinfo() {
        struct NoCpu;
        impl DeviceSource for NoCpu {
            fn cpuinfo(&self) -> Option<String> {
                None
            }
            fn nvidia_gpu(&self) -> Option<DeviceGpu> {
                None
            }
            fn cuda_libraries(&self) -> bool {
                false
            }
            fn model_path(&self) -> PathBuf {
                PathBuf::from("/nonexistent.onnx")
            }
        }
        let snap = collect(&NoCpu);
        assert_eq!(snap.cpu, CpuInfo::default());
        assert_eq!(snap.gpu, None);
        assert!(!snap.cuda_preliminary);
    }
}
