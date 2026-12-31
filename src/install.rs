//! Установщик CUDA-зависимостей: официальный NVIDIA redist → `~/.local/share/hexastem/cuda12/`.
//!
//! Пайплайн (см. `docs/tasks/2026-10-20-cuda-deps-installer.md`): редист-JSON
//! (<https://developer.download.nvidia.com/compute/cuda/redist/…> и
//! <https://developer.download.nvidia.com/compute/cudnn/redist/…>) → план
//! компонентов ([cuda_cudart, libcublas, libcurand, cudnn]) → потоковое
//! скачивание `.tar.xz` ([`download_with_progress`], ureq+rustls, без openssl)
//! → распаковка только `lib/*.so*` ([`unpack_so_files`], tar+xz2; заглушка
//! драйвера `libcuda.so*` исключается — настоящий драйвер резолвит система;
//! `libnvblas.so*` и bare-копии `lib<имя>.so` — точные дубли полной версии —
//! тоже: bare-прелоад даёт второй инстанс cuBLAS → сегфолт, см. док задачи
//! «Сегфолт-диагноз (финал)») → манифест [`Manifest`] рядом с библиотеками.
//!
//! Движок затем делает preload этих библиотек по полным путям
//! ([`crate::engine::ort_session::preload_cuda_libs`]) — soname'ы уже в
//! памяти к моменту загрузки CUDA-провайдера ORT; sudo не нужен. Для
//! голого `dlopen("libcudnn.so")` (ORT зовёт лениво) создаётся симлинк
//! [`link_cudnn_bare_soname`], а каталог установки дописывается в
//! `LD_LIBRARY_PATH` с перезапуском процесса — [`ensure_cuda_ld_path`].
//!
//! Перед распаковкой cudart сверяем SHA-256 файла с закреплённым значением.
//! Для остальных компонентов хэш из JSON сохраняем только для справки.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;

use crate::error::AppError;

/// CUDA-редист линейки 12.8: источник cudart 12.8.90 (см. пин ниже).
/// cublas/curand осознанно из 12.6.3 ([`CUDA_REDIST_JSON_URL_126`]): у
/// cublas новее 12.6 — боевой сегфолт ORT `commit_from_file`.
pub const CUDA_REDIST_JSON_URL: &str =
    "https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json";
/// CUDA-редист 12.6.3: источник cublas 12.6.4.1 и curand 10.3.7.77
/// (у cublas 12.9.1.4 сегфолт ORT, бинарным поиском локализован в 12.9.1.4).
pub const CUDA_REDIST_JSON_URL_126: &str =
    "https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.6.3.json";
/// База для `relative_path` из CUDA-редист-JSON.
pub const CUDA_REDIST_BASE_URL: &str = "https://developer.download.nvidia.com/compute/cuda/redist/";
/// Пин cudart из redistrib_12.8.1.json (GPU-стек ORT 1.31.0): версия и
/// SHA-256 тарболла. Проверяем и план, и байты скачанного архива.
pub const CUDART_1281_VERSION: &str = "12.8.90";
pub const CUDART_1281_SHA256: &str =
    "8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68";
/// cuDNN-редист: свежая 9.x (живой URL проверен 2026-10-20, HTTP 200).
pub const CUDNN_REDIST_JSON_URL: &str =
    "https://developer.download.nvidia.com/compute/cudnn/redist/redistrib_9.10.2.json";
/// База для `relative_path` из cuDNN-редист-JSON.
pub const CUDNN_REDIST_BASE_URL: &str =
    "https://developer.download.nvidia.com/compute/cudnn/redist/";

/// Имя подкаталога в `$XDG_DATA_HOME` (по умолчанию `~/.local/share`).
const INSTALL_SUBDIR: &str = "hexastem/cuda12";
/// Имя файла манифеста в корне установки.
pub const MANIFEST_FILE: &str = "manifest.toml";

/// Компонент плана установки CUDA EP (порядок = порядок preload).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComponentKind {
    /// CUDA Runtime (libcudart.so.12) — грузится первым при preload.
    Cudart,
    /// cuBLAS + cuBLASLt (12.x) — NEEDED у CUDA-провайдера ORT.
    Cublas,
    /// cuRAND (10.x) — NEEDED у CUDA-провайдера ORT.
    Curand,
    /// cuDNN 9.x (cuda12-вариант тарболла) — грузится ORT в рантайме.
    Cudnn,
}

impl ComponentKind {
    /// Полный план для CUDA EP: порядок фиксирован (cudart первым).
    pub const ALL: [ComponentKind; 4] = [
        ComponentKind::Cudart,
        ComponentKind::Cublas,
        ComponentKind::Curand,
        ComponentKind::Cudnn,
    ];

    /// Ключи компонента в редист-JSON: разные поколения JSON используют
    /// разные имена (в 12.6.3 — `libcublas`, в старых — `cublas`).
    fn json_keys(self) -> &'static [&'static str] {
        match self {
            ComponentKind::Cudart => &["cuda_cudart", "cudart"],
            ComponentKind::Cublas => &["cublas", "libcublas", "cuda_cublas"],
            ComponentKind::Curand => &["curand", "libcurand", "cuda_curand"],
            ComponentKind::Cudnn => &["cudnn"],
        }
    }

    /// Какой редист-JSON содержит компонент.
    fn redist(self) -> Redist {
        match self {
            ComponentKind::Cudart => Redist::Cuda128,
            ComponentKind::Cublas | ComponentKind::Curand => Redist::Cuda126,
            ComponentKind::Cudnn => Redist::Cudnn,
        }
    }
}

/// Какой редист-JSON.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Redist {
    /// CUDA 12.8.1 — cudart 12.8.90.
    Cuda128,
    /// CUDA 12.6.3 — cublas 12.6.4.1, curand 10.3.7.77.
    Cuda126,
    /// cuDNN 9.10.2.
    Cudnn,
}

impl Redist {
    fn json_url(self) -> &'static str {
        match self {
            Redist::Cuda128 => CUDA_REDIST_JSON_URL,
            Redist::Cuda126 => CUDA_REDIST_JSON_URL_126,
            Redist::Cudnn => CUDNN_REDIST_JSON_URL,
        }
    }

    fn base_url(self) -> &'static str {
        match self {
            Redist::Cuda128 | Redist::Cuda126 => CUDA_REDIST_BASE_URL,
            Redist::Cudnn => CUDNN_REDIST_BASE_URL,
        }
    }
}

/// Ссылка на тарболл компонента для платформы (формат NVIDIA redist).
///
/// Реальные JSON неоднородны: у CUDA 12.6.3 поля лежат прямо в объекте
/// платформы (`relative_path`/`sha256`/`size`, размер — СТРОКОЙ), у cuDNN 9.x
/// внутри платформы варианты `cuda11`/`cuda12`. Поля `Option` + ручной выбор
/// варианта покрывают оба формата (и легаси-обёртку `archive` на всякий случай).
#[derive(Debug, Clone, Deserialize, PartialEq)]
struct PlatformRef {
    #[serde(default)]
    relative_path: Option<String>,
    #[serde(default)]
    sha256: Option<String>,
    /// Размер в байтах; NVIDIA отдаёт и строкой, и числом — [`de_lenient_u64`].
    #[serde(default, deserialize_with = "de_lenient_u64")]
    size: Option<u64>,
    /// Легаси-формат: метаданные внутри `"archive": {…}`.
    #[serde(default)]
    archive: Option<Box<PlatformRef>>,
    /// Вариант под CUDA 11 (формат cuDNN 9.x).
    #[serde(default)]
    cuda11: Option<Box<PlatformRef>>,
    /// Вариант под CUDA 12 (формат cuDNN 9.x) — предпочтителен.
    #[serde(default)]
    cuda12: Option<Box<PlatformRef>>,
}

impl PlatformRef {
    /// Разрешает фактическую ссылку: cuda12-вариант → легаси-archive → поля
    /// прямо в объекте. `Err`, если тарболла для CUDA 12 здесь нет.
    fn resolve(self) -> Result<(String, Option<String>, Option<u64>), AppError> {
        let PlatformRef {
            relative_path,
            sha256,
            size,
            archive,
            cuda12,
            ..
        } = self;
        // Порядок выбора: явный cuda12 → archive-обёртка → поля самого объекта
        // (cuda11 осознанно отбрасывается — нам нужен только CUDA 12).
        let direct = PlatformRef {
            relative_path,
            sha256,
            size,
            archive: None,
            cuda11: None,
            cuda12: None,
        };
        let chosen = cuda12.map(|r| *r).or(archive.map(|r| *r)).unwrap_or(direct);
        // Деструктуризация: sha256 не участвует в match — не перемещается.
        let PlatformRef {
            relative_path,
            sha256,
            size,
            ..
        } = chosen;
        match (relative_path, size) {
            (Some(rel), size) => Ok((rel, sha256, size)),
            // Только cuda11 без cuda12 — этот JSON не подходит под CUDA 12.
            (None, _) => Err(AppError::Install(
                "в редист-JSON нет тарболла для CUDA 12 (нет relative_path)".to_string(),
            )),
        }
    }
}

/// Размер из JSON: NVIDIA пишет и строкой (`"89582256"`), и числом.
fn de_lenient_u64<'de, D>(de: D) -> Result<Option<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = serde_json::Value::deserialize(de)?;
    match v {
        serde_json::Value::Null => Ok(None),
        serde_json::Value::Number(n) => Ok(n.as_u64()),
        serde_json::Value::String(s) => s.trim().parse::<u64>().map(Some).map_err(|_| {
            serde::de::Error::invalid_value(
                serde::de::Unexpected::Str(&s),
                &"десятичное число байтов",
            )
        }),
        other => Err(serde::de::Error::custom(format!(
            "размер: ожидалась строка или число, получено {other}"
        ))),
    }
}

/// Один компонент плана: где взять и сколько ждать.
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentPlan {
    /// Каноническое имя (ключ в редист-JSON, как в 12.6.3: `cuda_cudart`…).
    pub name: String,
    /// Версия компонента из JSON (например, `12.6.4.1`).
    pub version: String,
    /// Полный URL тарболла (база редиста + `relative_path`).
    pub url: String,
    /// Размер из JSON, байт; `0` — если JSON не дал (уточнится Content-Length).
    pub size: u64,
    /// SHA-256 из JSON для манифеста; для cudart обязателен и сверяется с пином.
    pub sha256: Option<String>,
}

/// План установки: компоненты в порядке preload + суммарный объём.
#[derive(Debug, Clone, PartialEq)]
pub struct InstallPlan {
    components: Vec<ComponentPlan>,
}

impl InstallPlan {
    /// Компоненты в порядке установки/preload.
    pub fn components(&self) -> &[ComponentPlan] {
        &self.components
    }

    /// Суммарный байт по плану (размеры из JSON; `0`-заглушки не учитываются —
    /// реальные суммы после Content-Length считает вызывающий код).
    pub fn total_bytes(&self) -> u64 {
        self.components.iter().map(|c| c.size).sum()
    }
}

#[cfg(test)]
impl InstallPlan {
    /// Тестовая сборка плана (поля приватны для продакшен-кода — план
    /// строится только из редист-JSON; тестам TUI достаточно заглушек).
    pub fn from_components(components: Vec<ComponentPlan>) -> Self {
        Self { components }
    }
}

/// Строит план из текстов трёх редист-JSON (чистая функция, БЕЗ сети):
/// cudart — из 12.8.1, cublas/curand — из 12.6.3, cudnn — из 9.10.2.
///
/// # Errors
/// [`AppError::Install`]: JSON не парсится, компонент не найден (все
/// ключи-кандидаты), у компонента нет `linux-x86_64`/CUDA-12 тарболла.
pub fn build_cuda12_plan(
    cuda128_json: &str,
    cuda126_json: &str,
    cudnn_json: &str,
) -> Result<InstallPlan, AppError> {
    build_plan_with(cuda128_json, cuda126_json, cudnn_json, &ComponentKind::ALL)
}

/// То же с явным подмножеством компонентов (частичный план — для тестов и
/// будущего «докачать только недостающее»).
///
/// # Errors
/// [`AppError::Install`] — как [`build_cuda12_plan`].
pub fn build_plan_with(
    cuda128_json: &str,
    cuda126_json: &str,
    cudnn_json: &str,
    kinds: &[ComponentKind],
) -> Result<InstallPlan, AppError> {
    // Каждый JSON парсим один раз, лениво (частичный план может не требовать cuDNN).
    let mut caches: [Option<serde_json::Value>; 3] = [None, None, None];
    let mut components = Vec::with_capacity(kinds.len());
    for kind in kinds {
        let redist = kind.redist();
        let slot = &mut caches[match redist {
            Redist::Cuda128 => 0,
            Redist::Cuda126 => 1,
            Redist::Cudnn => 2,
        }];
        if slot.is_none() {
            let text = match redist {
                Redist::Cuda128 => cuda128_json,
                Redist::Cuda126 => cuda126_json,
                Redist::Cudnn => cudnn_json,
            };
            let parsed: serde_json::Value = serde_json::from_str(text).map_err(|e| {
                AppError::Install(format!("редист-JSON {}: {e}", redist.json_url()))
            })?;
            *slot = Some(parsed);
        }
        let json = slot.as_ref().expect("кэш заполнен выше");
        components.push(extract_component(json, redist, *kind)?);
    }
    Ok(InstallPlan { components })
}

/// Достаёт компонент из редист-JSON: ключи-кандидаты → `linux-x86_64` →
/// разрешение варианта → URL.
fn extract_component(
    json: &serde_json::Value,
    redist: Redist,
    kind: ComponentKind,
) -> Result<ComponentPlan, AppError> {
    let keys = kind.json_keys();
    let comp = keys.iter().find_map(|k| json.get(k)).ok_or_else(|| {
        AppError::Install(format!(
            "в редист-JSON нет ни одного ключа компонента {keys:?} \
                 (установка невозможна)"
        ))
    })?;
    let version = comp
        .get("version")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let platform = comp
        .get("linux-x86_64")
        .ok_or_else(|| {
            AppError::Install(format!(
                "у компонента {:?} версии {version} нет linux-x86_64",
                keys[0]
            ))
        })?
        .clone();
    let pref: PlatformRef = serde_json::from_value(platform).map_err(|e| {
        AppError::Install(format!("компонент {:?}: формат платформы: {e}", keys[0]))
    })?;
    let (relative_path, sha256, size) = pref
        .resolve()
        .map_err(|e| AppError::Install(format!("компонент {:?} версии {version}: {e}", keys[0])))?;
    let name = keys[0].to_string();
    Ok(ComponentPlan {
        name,
        version,
        url: format!("{}{}", redist.base_url(), relative_path),
        size: size.unwrap_or(0),
        sha256,
    })
}

/// Каталог установки по умолчанию: `$XDG_DATA_HOME/hexastem/cuda12`
/// (или `~/.local/share/hexastem/cuda12`). Без внешних dirs-крейтов.
///
/// # Errors
/// Строка: не заданы ни `XDG_DATA_HOME`, ни `HOME`.
pub fn cuda12_install_dir() -> Result<PathBuf, String> {
    resolve_data_home(
        std::env::var("XDG_DATA_HOME").ok().as_deref(),
        std::env::var("HOME").ok().as_deref(),
    )
    .map(|base| base.join(INSTALL_SUBDIR))
}

/// Канонические имена компонентов полного плана CUDA EP (порядок preload):
/// `["cuda_cudart", "cublas", "curand", "cudnn"]` — первый ключ-кандидат
/// каждого [`ComponentKind`] (совпадает с `ComponentPlan::name`).
pub fn full_plan_names() -> [&'static str; 4] {
    let mut names = [""; 4];
    for (slot, kind) in names.iter_mut().zip(ComponentKind::ALL) {
        *slot = kind.json_keys()[0];
    }
    names
}

/// Проверяет, что в манифесте присутствуют ВСЕ компоненты полного плана
/// ([`full_plan_names`]). Используется TUI, чтобы не предлагать установку,
/// когда она уже выполнена.
pub fn manifest_complete(manifest: &Manifest) -> bool {
    let wanted = full_plan_names();
    let have: Vec<&str> = manifest
        .components
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    wanted.iter().all(|name| have.contains(name))
}

/// Чистое ядро [`cuda12_install_dir`]: XDG → `~/.local/share` → Err.
fn resolve_data_home(xdg: Option<&str>, home: Option<&str>) -> Result<PathBuf, String> {
    if let Some(xdg) = xdg.filter(|v| !v.trim().is_empty()) {
        return Ok(PathBuf::from(xdg));
    }
    match home.filter(|v| !v.trim().is_empty()) {
        Some(home) => Ok(PathBuf::from(home).join(".local/share")),
        None => Err("не заданы XDG_DATA_HOME и HOME: некуда ставить CUDA-библиотеки".to_string()),
    }
}

/// Скачивает `url` в `dest` потоково (чанки 64 КиБ), дёргая
/// `on_progress(done, total)` после каждого чанка. `total` — Content-Length,
/// `0` если сервер его не отдал. Возвращает фактически скачанные байты.
///
/// `cancelled` — флаг отмены (TUI): проверяется перед запросом и после
/// каждого чанка; при отмене — [`AppError::Install`] «скачивание отменено»,
/// недокачанный файл удаляет вызывающий код.
///
/// Таймауты: соединение 30 с, чтение тела 120 с на операцию (глобальный
/// таймаут нельзя — тарболлы по ~1 ГБ на медленных каналах).
///
/// # Errors
/// [`AppError::Install`]: отмена, HTTP-ошибки (в т.ч. 4xx/5xx — дефолт ureq),
/// сетевые/таймаут-сбои, ошибка записи файла.
pub fn download_with_progress(
    url: &str,
    dest: &Path,
    mut on_progress: impl FnMut(u64, u64),
    cancelled: &AtomicBool,
) -> Result<u64, AppError> {
    if cancelled.load(Ordering::Relaxed) {
        return Err(AppError::Install(format!(
            "скачивание {url}: отменено до запроса"
        )));
    }
    let agent = http_agent();
    let response = agent
        .get(url)
        .call()
        .map_err(|e| AppError::Install(format!("скачивание {url}: {e}")))?;
    let total = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);

    let mut reader = response.into_body().into_reader();
    let file = File::create(dest).map_err(|e| io_install(dest, "создать файл", e))?;
    let mut out = BufWriter::new(file);
    let mut chunk = [0u8; 64 * 1024];
    let mut done: u64 = 0;
    loop {
        if cancelled.load(Ordering::Relaxed) {
            return Err(AppError::Install(format!("скачивание {url}: отменено")));
        }
        let n = reader
            .read(&mut chunk)
            .map_err(|e| AppError::Install(format!("скачивание {url}: чтение тела: {e}")))?;
        if n == 0 {
            break;
        }
        out.write_all(&chunk[..n])
            .map_err(|e| io_install(dest, "запись", e))?;
        done += n as u64;
        on_progress(done, total);
    }
    out.flush().map_err(|e| io_install(dest, "flush", e))?;
    Ok(done)
}

/// Мелкие текстовые ресурсы (редист-JSON) — тем же агентом, без прогресса.
///
/// # Errors
/// [`AppError::Install`] — как [`download_with_progress`], плюс ошибка
/// декодирования UTF-8.
pub fn fetch_text(url: &str) -> Result<String, AppError> {
    let agent = http_agent();
    let response = agent
        .get(url)
        .call()
        .map_err(|e| AppError::Install(format!("запрос {url}: {e}")))?;
    response
        .into_body()
        .read_to_string()
        .map_err(|e| AppError::Install(format!("чтение {url}: {e}")))
}

/// Гард плана: cudart обязан быть ровно пином из redistrib_12.8.1.json
/// ([`CUDART_1281_VERSION`] + [`CUDART_1281_SHA256`]). Вызывается после
/// [`build_cuda12_plan`] в [`fetch_cuda12_plan`] — до каких-либо скачиваний.
///
/// # Errors
/// [`AppError::Install`] — cudart в плане отличается от пина.
fn verify_cudart_pin(plan: &InstallPlan) -> Result<(), AppError> {
    let cudart = plan
        .components()
        .iter()
        .find(|c| c.name == "cuda_cudart")
        .ok_or_else(|| AppError::Install("в плане установки нет cuda_cudart".to_string()))?;
    if cudart.version != CUDART_1281_VERSION || cudart.sha256.as_deref() != Some(CUDART_1281_SHA256)
    {
        return Err(AppError::Install(format!(
            "cudart в редист-JSON {} не соответствует пину: version {} (ожидалась {}), \
             sha256 {:?} (ожидался {})",
            CUDA_REDIST_JSON_URL,
            cudart.version,
            CUDART_1281_VERSION,
            cudart.sha256,
            CUDART_1281_SHA256
        )));
    }
    Ok(())
}

/// Собирает полный план установки CUDA 12: три редист-JSON по сети →
/// [`build_cuda12_plan`] → пин-гард cudart. Точка вызова TUI («i» на табе
/// «Устройства»).
///
/// # Errors
/// [`AppError::Install`]: сеть/таймаут, формат редист-JSON или нарушение пина.
pub fn fetch_cuda12_plan() -> Result<InstallPlan, AppError> {
    let cuda128_json = fetch_text(CUDA_REDIST_JSON_URL)?;
    let cuda126_json = fetch_text(CUDA_REDIST_JSON_URL_126)?;
    let cudnn_json = fetch_text(CUDNN_REDIST_JSON_URL)?;
    let plan = build_cuda12_plan(&cuda128_json, &cuda126_json, &cudnn_json)?;
    verify_cudart_pin(&plan)?;
    Ok(plan)
}

/// HTTP-агент: rustls (без openssl), таймауты, честный User-Agent.
fn http_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(std::time::Duration::from_secs(30)))
        .timeout_recv_body(Some(std::time::Duration::from_secs(120)))
        .user_agent(concat!("hexastem/", env!("CARGO_PKG_VERSION")))
        .build()
        .new_agent()
}

/// Распаковывает `.tar.xz` NVIDIA: берёт ТОЛЬКО `lib/*.so*` / `lib64/*.so*`,
/// кладёт файлы плоско в `lib_dir` (имя файла = последний сегмент пути —
/// path traversal исключён по построению), права 0755. Симлинки и не-`lib`
/// записи пропускаются (soname-файлы `.so.12` — обычные файлы внутри архива).
/// НЕ извлекаются и в манифест не попадают: заглушка драйвера `libcuda.so*`
/// ([`is_cuda_driver_stub_name`]), `libnvblas.so*` ([`is_nvblas_name`]) и
/// bare-копии `lib<имя>.so` ([`is_bare_soname_name`]). Возвращает список
/// распакованных файлов (относительно корня установки).
///
/// # Errors
/// [`AppError::Install`]: не читается xz/tar, ошибка записи файла.
pub fn unpack_so_files(archive_path: &Path, lib_dir: &Path) -> Result<Vec<ManifestFile>, AppError> {
    unpack_archive(archive_path, lib_dir, None)
}

fn archive_sha256(file: &mut File) -> std::io::Result<String> {
    use ring::digest::{Context, SHA256};
    use std::fmt::Write as _;

    let mut hash = Context::new(&SHA256);
    let mut buffer = [0; 64 * 1024];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    let mut hex = String::with_capacity(64);
    for byte in hash.finish().as_ref() {
        write!(hex, "{byte:02x}").expect("запись в String");
    }
    Ok(hex)
}

fn unpack_archive(
    archive_path: &Path,
    lib_dir: &Path,
    expected_sha256: Option<&str>,
) -> Result<Vec<ManifestFile>, AppError> {
    let mut file =
        File::open(archive_path).map_err(|e| io_install(archive_path, "открыть архив", e))?;
    if let Some(expected) = expected_sha256 {
        let actual =
            archive_sha256(&mut file).map_err(|e| io_install(archive_path, "SHA-256", e))?;
        if actual != expected {
            return Err(AppError::Install(format!(
                "SHA-256 архива `{}` не совпадает: {actual}, ожидался {expected}",
                archive_path.display()
            )));
        }
        // Читаем тот же открытый файл, а не новый файл по тому же пути.
        file.rewind()
            .map_err(|e| io_install(archive_path, "перемотать архив", e))?;
    }
    let xz = xz2::read::XzDecoder::new(BufReader::new(file));
    let mut archive = tar::Archive::new(xz);
    let mut extracted = Vec::new();
    let entries = archive.entries().map_err(|e| {
        AppError::Install(format!("архив {}: таблица: {e}", archive_path.display()))
    })?;
    for entry in entries {
        let mut entry = entry.map_err(|e| {
            AppError::Install(format!("архив {}: запись: {e}", archive_path.display()))
        })?;
        if !entry.header().entry_type().is_file() {
            continue; // каталоги и симлинки не переносим
        }
        let raw = entry.path().map_err(|e| {
            AppError::Install(format!(
                "архив {}: путь записи: {e}",
                archive_path.display()
            ))
        })?;
        let name = match keep_so_entry(&raw) {
            Some(name) => name.to_string(),
            None => continue,
        };
        let dest = lib_dir.join(&name);
        let mut out = File::create(&dest).map_err(|e| io_install(&dest, "создать", e))?;
        let size =
            std::io::copy(&mut entry, &mut out).map_err(|e| io_install(&dest, "распаковка", e))?;
        // 0755: библиотеки должны быть читаемы+исполнимы любым пользователем
        // сессии (умолчания umask могут дать 0600).
        fs::set_permissions(&dest, fs::Permissions::from_mode(0o755))
            .map_err(|e| io_install(&dest, "chmod 0755", e))?;
        extracted.push(ManifestFile {
            path: format!("lib/{name}"),
            size,
        });
    }
    if extracted.is_empty() {
        return Err(AppError::Install(format!(
            "в архиве {} не найдено lib/*.so* — неожиданный формат",
            archive_path.display()
        )));
    }
    Ok(extracted)
}

/// Фильтр записей архива: есть сегмент `lib`/`lib64` И имя файла содержит
/// `.so`, КРОМЕ: заглушки драйвера ([`is_cuda_driver_stub_name`]),
/// `libnvblas.so*` ([`is_nvblas_name`]) и bare-копий ([`is_bare_soname_name`]).
/// Возвращает плоское имя файла для lib_dir.
fn keep_so_entry(path: &Path) -> Option<String> {
    let file_name = path.file_name()?.to_str()?;
    // Лишнее отсеиваем по имени сразу — в lib/ и манифест оно не попадает:
    // заглушка перехватила бы soname настоящего драйвера; bare-копия и
    // nvblas дали бы в preload ВТОРОЙ инстанс cuBLAS (двойное глобальное
    // состояние → сегфолт, боевой диагноз 2026-10-20).
    if is_cuda_driver_stub_name(file_name)
        || is_nvblas_name(file_name)
        || is_bare_soname_name(file_name)
    {
        return None;
    }
    let has_lib = path
        .components()
        .any(|c| matches!(c, std::path::Component::Normal(seg) if seg == "lib" || seg == "lib64"));
    (has_lib && file_name.contains(".so")).then(|| file_name.to_string())
}

/// Заглушка драйвера CUDA из архива NVIDIA: `libcuda.so` или
/// `libcuda.so.NNN` (SONAME заглушки — `libcuda.so.1`). Если такую положить в
/// наш каталог и открыть при preload, она перехватит soname НАСТОЯЩЕГО
/// драйвера в процессе, и ORT получит «CUDA driver is a stub library» вместо
/// драйвера. Настоящий `libcuda.so.1` резолвится системой (NEEDED провайдера
/// → ldconfig). Сам `libnvblas.so*` не заглушка, но исключается отдельно
/// ([`is_nvblas_name`]).
fn is_cuda_driver_stub_name(file_name: &str) -> bool {
    file_name == "libcuda.so" || file_name.starts_with("libcuda.so.")
}

/// Bare-копия soname: имя ровно `lib<имя>.so` (после `.so` ничего нет). В
/// редист-архивах NVIDIA такие файлы — байт-в-байт копии полной версии
/// (`libcublas.so` ≡ `libcublas.so.12.6.4.1`, идентичные sha256). dlopen
/// bare-копии по полному пути регистрирует soname `libcublas.so.12` ПОД ЕЁ
/// ИМЕНЕМ → второй независимый инстанс cuBLAS (то же содержимое, другое имя
/// файла = другой хендл) → двойное глобальное состояние → сегфолт в ORT
/// `commit_from_file` (боевой диагноз 2026-10-20, док задачи «Сегфолт-диагноз
/// (финал)»). Поэтому bare-файлы не извлекаются и в манифест не попадают.
/// Рабочий голый soname `libcudnn.so` фильтр практически не задевает: в
/// тарболле это симлинк (симлинки не извлекаются и так), а файловый симлинк
/// создаёт отдельно [`link_cudnn_bare_soname`] (в манифест не пишется).
pub(crate) fn is_bare_soname_name(file_name: &str) -> bool {
    file_name.starts_with("lib") && file_name.ends_with(".so")
}

/// `libnvblas.so*` (все варианты имени): nvBLAS-интерпосер. CUDA-провайдеру
/// ORT не нужен (NEEDED провайдера: libcublasLt.so.12, libcublas.so.12,
/// libcurand.so.10, libcudart.so.12), а в preload'е лишний и опасен тем же
/// механизмом двойного инстанса. Не извлекается и не грузится.
pub(crate) fn is_nvblas_name(file_name: &str) -> bool {
    file_name == "libnvblas.so" || file_name.starts_with("libnvblas.so.")
}

/// Последний сегмент пути файла (файлы распаковки лежат плоско в `lib/`).
fn base_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Имя soname-ссылки для full-version файла: `libX.so.A.B.C…` → `libX.so.A`
/// (все части после `.so.` — непустые числа, минимум две). `None` — имя не
/// full-version: soname-сам (`libX.so.A`), bare (`libX.so`), нецифровые
/// суффиксы или вообще не библиотека.
fn soname_link_name(file_name: &str) -> Option<String> {
    let (stem, tail) = file_name.split_once(".so.")?;
    let parts: Vec<&str> = tail.split('.').collect();
    let numeric = |p: &&str| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit());
    if parts.len() < 2 || !parts.iter().all(numeric) {
        return None;
    }
    Some(format!("{}.so.{}", stem, parts[0]))
}

/// Создаёт soname-симлинки (`libX.so.A` → `libX.so.A.B.C`) рядом с
/// распакованными файлами компонента. Существующий путь ссылки — реальный
/// файл старой установки или свежая копия из архива — заменяется симлинком,
/// поэтому повторная установка идемпотентна и приводит каталог установки
/// к одному layout'у: полные версии — файлы, soname'ы — симлинки.
///
/// # Errors
/// [`AppError::Install`]: ошибка замены/создания симлинка.
fn create_soname_links(files: &[ManifestFile], lib_dir: &Path) -> Result<(), AppError> {
    for file in files {
        let name = base_name(&file.path);
        let Some(link_name) = soname_link_name(name) else {
            continue;
        };
        let link = lib_dir.join(&link_name);
        if link.symlink_metadata().is_ok() {
            fs::remove_file(&link).map_err(|e| io_install(&link, "заменить soname", e))?;
        }
        std::os::unix::fs::symlink(name, &link)
            .map_err(|e| io_install(&link, "создать soname-симлинк", e))?;
    }
    Ok(())
}

/// Оставляет в манифесте только full-version файлы: soname-запись
/// (`libX.so.A` — имя совпадает с [`soname_link_name`] другого файла)
/// отбрасывается, если есть её full-твиной; soname без twins сохраняется
/// (совместимость с необычными архивами).
fn keep_full_versions(files: Vec<ManifestFile>) -> Vec<ManifestFile> {
    // Имена soname-ссылок, требуемые full-файлами (owned: borrow не должен
    // пересекаться с into_iter ниже).
    let soname_names: std::collections::HashSet<String> = files
        .iter()
        .filter_map(|f| soname_link_name(base_name(&f.path)))
        .collect();
    files
        .into_iter()
        .filter(|f| !soname_names.contains(base_name(&f.path)))
        .collect()
}

/// После распаковки cuDNN создаёт в `lib_dir` симлинк `libcudnn.so` →
/// реальный файл `libcudnn.so.9*` из списка распакованных. Зачем: ORT лениво
/// зовёт `dlopen("libcudnn.so")` (голое имя) на первом cuDNN-узле, а в
/// тарболле NVIDIA голое имя — симлинк, который [`unpack_so_files`] пропускает.
/// Симлинк в манифест НЕ пишется: это производная распакованного файла, и
/// [`manifest_complete`] не должен его требовать.
///
/// # Errors
/// [`AppError::Install`]: среди распакованных файлов нет `libcudnn.so.9*`
/// (неожиданный состав архива) или симлинк не создаётся.
fn link_cudnn_bare_soname(files: &[ManifestFile], lib_dir: &Path) -> Result<(), AppError> {
    let target = files
        .iter()
        .filter_map(|f| f.path.rsplit('/').next())
        .find(|name| *name == "libcudnn.so.9" || name.starts_with("libcudnn.so.9."))
        .ok_or_else(|| {
            AppError::Install(
                "в распакованном cudnn нет libcudnn.so.9* — голый soname не восстановить"
                    .to_string(),
            )
        })?;
    let link = lib_dir.join("libcudnn.so");
    // Идемпотентность повторной установки: старый симлинк заменяем.
    let _ = fs::remove_file(&link);
    std::os::unix::fs::symlink(target, &link)
        .map_err(|e| io_install(&link, "симлинк libcudnn.so", e))
}

/// Установка по плану: скачать каждый компонент во временный файл →
/// распаковать `lib/*.so*` → в конце записать манифест. Прогресс —
/// `on_progress(component_idx, done, total)` суммарно по компонентам.
///
/// `cancelled` — флаг отмены: передаётся в скачивание; при отмене/ошибке
/// недокачанные временные файлы удаляются, манифест НЕ пишется (установка
/// остаётся «всё или ничего», повторный вызов — идемпотентен).
///
/// # Errors
/// [`AppError::Install`]/[`AppError::Io`]: любое скачивание/распаковка/запись.
/// Промежуточные временные файлы удаляются по ходу; манифест появляется
/// только после успеха всех компонентов (атомарность уровня «установлено всё»).
pub fn install(
    plan: &InstallPlan,
    install_dir: &Path,
    mut on_progress: impl FnMut(usize, u64, u64),
    cancelled: &AtomicBool,
) -> Result<Manifest, AppError> {
    let result = install_inner(plan, install_dir, &mut on_progress, cancelled);
    if result.is_err() {
        // Частично скачанные тарболлы больше не нужны; манифест не писался.
        let _ = fs::remove_dir_all(install_dir.join("tmp"));
    }
    result
}

/// Тело [`install`] без политики очистки.
fn install_inner(
    plan: &InstallPlan,
    install_dir: &Path,
    on_progress: &mut impl FnMut(usize, u64, u64),
    cancelled: &AtomicBool,
) -> Result<Manifest, AppError> {
    let lib_dir = install_dir.join("lib");
    let tmp_dir = install_dir.join("tmp");
    fs::create_dir_all(&lib_dir).map_err(|e| io_install(&lib_dir, "создать каталог", e))?;
    fs::create_dir_all(&tmp_dir).map_err(|e| io_install(&tmp_dir, "создать каталог", e))?;

    let mut manifest_components = Vec::with_capacity(plan.components().len());
    for (idx, comp) in plan.components().iter().enumerate() {
        let file_name = comp
            .url
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("component.tar.xz");
        let dest = tmp_dir.join(file_name);
        // total: Content-Length приоритетнее; если сервер не дал — размер из JSON.
        let fallback_total = comp.size;
        let mut wrap = |done: u64, total: u64| {
            let effective = if total == 0 { fallback_total } else { total };
            on_progress(idx, done, effective);
        };
        let downloaded = download_with_progress(&comp.url, &dest, &mut wrap, cancelled)?;
        // Размер из JSON мог быть неточным — для манифеста верим факту скачивания.
        let size = if downloaded > 0 {
            downloaded
        } else {
            comp.size
        };
        // Манифест — только full-version файлы; soname-твины уходят в
        // симлинки (реальные soname-файлы старой установки заменяются).
        let pin = (comp.name == "cuda_cudart").then_some(CUDART_1281_SHA256);
        let files = keep_full_versions(unpack_archive(&dest, &lib_dir, pin)?);
        create_soname_links(&files, &lib_dir)?;
        // cuDNN: голый soname `libcudnn.so` в тарболле NVIDIA — симлинк, который
        // распаковка пропускает; восстанавливаем его файлом-целью из манифеста.
        if comp.name == "cudnn" {
            link_cudnn_bare_soname(&files, &lib_dir)?;
        }
        // Временный тарболл больше не нужен (лучшее усилие — не валим установку).
        let _ = fs::remove_file(&dest);
        manifest_components.push(ManifestComponent {
            name: comp.name.clone(),
            version: comp.version.clone(),
            url: comp.url.clone(),
            sha256: comp.sha256.clone(),
            size,
            files,
        });
    }
    // Каталог tmp пуст → убрать (лучшее усилие).
    let _ = fs::remove_dir(&tmp_dir);

    let manifest = Manifest {
        install: ManifestMeta {
            installed_unix: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            total_bytes: manifest_components.iter().map(|c| c.size).sum(),
            installer_version: env!("CARGO_PKG_VERSION").to_string(),
        },
        components: manifest_components,
    };
    manifest.write(install_dir)?;
    Ok(manifest)
}

/// Ошибка файловой операции → [`AppError::Install`] с путём и действием.
fn io_install(path: &Path, action: &str, source: std::io::Error) -> AppError {
    AppError::Install(format!("{action} `{}`: {source}", path.display()))
}

/// Метаданные установки (таблица `[install]`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ManifestMeta {
    /// Дата установки (unix-секунды; без chrono-зависимости).
    pub installed_unix: u64,
    /// Суммарный размер скачанных тарболлов.
    pub total_bytes: u64,
    /// Версия hexastem, выполнившая установку.
    pub installer_version: String,
}

/// Компонент в манифесте (одна запись `[[components]]`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ManifestComponent {
    /// Каноническое имя из редист-JSON (`cuda_cudart`, `libcublas`, …).
    pub name: String,
    /// Версия компонента.
    pub version: String,
    /// URL тарболла, из которого установлено.
    pub url: String,
    /// SHA-256 из редист-JSON (сверен с архивом для cudart).
    pub sha256: Option<String>,
    /// Размер скачанного тарболла, байт.
    pub size: u64,
    /// Распакованные библиотеки в ПОРЯДКЕ PRELOAD (cudart — первым).
    pub files: Vec<ManifestFile>,
}

/// Файл библиотеки: путь относительно корня установки (`lib/libcudart.so.12`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ManifestFile {
    /// Путь относительно корня установки.
    pub path: String,
    /// Размер файла, байт.
    pub size: u64,
}

/// Манифест установки: `manifest.toml` в корне `…/hexastem/cuda12/`.
///
/// Порядок `components`/`files` значим: движок грузит `.so` именно в этом
/// порядке (cudart раньше cublas раньше cudnn).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Manifest {
    pub install: ManifestMeta,
    pub components: Vec<ManifestComponent>,
}

impl Manifest {
    /// Пишет `manifest.toml` в корень установки.
    ///
    /// # Errors
    /// [`AppError::Install`]: сериализация/запись.
    pub fn write(&self, install_dir: &Path) -> Result<(), AppError> {
        let body = toml::to_string_pretty(self)
            .map_err(|e| AppError::Install(format!("манифест: сериализация: {e}")))?;
        let path = install_dir.join(MANIFEST_FILE);
        fs::write(&path, body).map_err(|e| io_install(&path, "запись манифеста", e))
    }

    /// Читает и парсит `manifest.toml` из корня установки.
    ///
    /// # Errors
    /// [`AppError::Install`]: файл отсутствует, не читается или битый TOML.
    pub fn read(install_dir: &Path) -> Result<Manifest, AppError> {
        let path = install_dir.join(MANIFEST_FILE);
        let body =
            fs::read_to_string(&path).map_err(|e| io_install(&path, "чтение манифеста", e))?;
        toml::from_str(&body)
            .map_err(|e| AppError::Install(format!("манифест `{}`: формат: {e}", path.display())))
    }
}

/// Метка «`LD_LIBRARY_PATH` уже дописан, процесс перезапущен» (единый
/// префикс HEXASTEM_) — защита от бесконечного re-exec.
const LD_PATCHED_ENV: &str = "HEXASTEM_LD_PATCHED";

/// Чисто собирает значение `LD_LIBRARY_PATH`: `lib_dir` впереди, затем
/// существующие пути в исходном порядке; дубли (первое вхождение выигрывает)
/// и пустые сегменты убираются.
fn build_ld_value(current: Option<&str>, lib_dir: &Path) -> String {
    let mut parts = vec![lib_dir.to_string_lossy().into_owned()];
    for part in current.into_iter().flat_map(|v| v.split(':')) {
        if part.is_empty() || parts.iter().any(|p| p == part) {
            continue;
        }
        parts.push(part.to_string());
    }
    parts.join(":")
}

/// Гарантирует, что каталог CUDA-установки входит в `LD_LIBRARY_PATH`
/// текущего процесса. Если манифест установки существует, каталог ещё не в
/// пути и метка [`LD_PATCHED_ENV`] не выставлена — дописывает каталог
/// ([`build_ld_value`]), выставляет метку и перезапускает себя через exec.
///
/// Зачем перезапуск: `dlopen("libcudnn.so")` — голое имя, ORT зовёт его
/// лениво на первом cuDNN-узле; набор путей поиска фиксируется при старте
/// процесса, поэтому симлинк из нашей установки без `LD_LIBRARY_PATH`
/// не находится. Вызывать в самом начале `main` (до остального кода).
///
/// Возвращает `true`, если перезапуск не потребовался (нечего патчить /
/// уже пропатчено) или exec не удался (работаем дальше — preload по полным
/// путям всё равно выполняется). При успешном exec управление сюда
/// НЕ возвращается.
pub fn ensure_cuda_ld_path() -> bool {
    let dir = match cuda12_install_dir() {
        Ok(dir) => dir,
        Err(_) => return true, // нет ни XDG_DATA_HOME, ни HOME — установки нет
    };
    if Manifest::read(&dir).is_err() {
        return true; // установки нет — патчить нечего
    }
    let lib_dir = dir.join("lib");
    let current = std::env::var_os("LD_LIBRARY_PATH");
    let already_listed = current
        .as_ref()
        .is_some_and(|v| std::env::split_paths(v).any(|p| p == lib_dir));
    if already_listed || std::env::var_os(LD_PATCHED_ENV).is_some() {
        return true;
    }
    let patched = build_ld_value(current.as_deref().and_then(|v| v.to_str()), &lib_dir);
    std::env::set_var("LD_LIBRARY_PATH", patched);
    std::env::set_var(LD_PATCHED_ENV, "1");
    // Аргументы без argv[0] — его задаст Command::new; /proc/self/exe — сам
    // бинарник (работает и для обоих entry-поинтов).
    let exec_err = std::process::Command::new("/proc/self/exe")
        .args(std::env::args_os().skip(1))
        .exec();
    // Сюда попадаем только при ошибке exec — не фатально (см. док).
    eprintln!("hexastem: повторный запуск с LD_LIBRARY_PATH не удался: {exec_err}");
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- ФИКСТУРЫ: структура повторяет живые JSON 12.8.1 / 12.6.3 / 9.10.2
    // (ключи libcublas/libcurand, размер СТРОКОЙ, у cuDNN варианты cuda11/cuda12).
    /// CUDA 12.8.1: источник cudart 12.8.90 (пин). libcublas 12.8.4.1 —
    /// приманка: в плане должен остаться cublas из 12.6.3.
    const FIX_CUDA_128: &str = r#"{
        "release_label": "12.8.1",
        "cuda_cudart": {
            "name": "CUDA Runtime (cudart)",
            "version": "12.8.90",
            "linux-x86_64": {
                "relative_path": "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz",
                "sha256": "8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68",
                "size": "1354240"
            }
        },
        "libcublas": {
            "name": "CUDA cuBLAS",
            "version": "12.8.4.1",
            "linux-x86_64": {
                "relative_path": "libcublas/linux-x86_64/libcublas-linux-x86_64-12.8.4.1-archive.tar.xz",
                "sha256": "tempting128",
                "size": "100000000"
            }
        }
    }"#;

    /// CUDA 12.6.3: источник cublas 12.6.4.1 и curand 10.3.7.77 (cudart
    /// 12.6.77 в этом JSON игнорируется — cudart берётся из 12.8.1).
    const FIX_CUDA_126: &str = r#"{
        "release_label": "12.6.3",
        "cuda_cudart": {
            "name": "CUDA Runtime (cudart)",
            "version": "12.6.77",
            "linux-x86_64": {
                "relative_path": "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.6.77-archive.tar.xz",
                "sha256": "aaa1",
                "size": "1500000"
            }
        },
        "libcublas": {
            "name": "CUDA cuBLAS",
            "version": "12.6.4.1",
            "linux-x86_64": {
                "relative_path": "libcublas/linux-x86_64/libcublas-linux-x86_64-12.6.4.1-archive.tar.xz",
                "sha256": "bbb2",
                "size": "933502976"
            }
        },
        "libcurand": {
            "name": "CUDA cuRAND",
            "version": "10.3.7.77",
            "linux-x86_64": {
                "relative_path": "libcurand/linux-x86_64/libcurand-linux-x86_64-10.3.7.77-archive.tar.xz",
                "sha256": "ccc3",
                "size": "89582256"
            }
        }
    }"#;

    const FIX_CUDNN: &str = r#"{
        "release_label": "9.10.2",
        "cudnn": {
            "name": "NVIDIA CUDA Deep Neural Network library",
            "version": "9.10.2.21",
            "linux-x86_64": {
                "cuda11": {
                    "relative_path": "cudnn/linux-x86_64/cudnn-linux-x86_64-9.10.2.21_cuda11-archive.tar.xz",
                    "sha256": "old11",
                    "size": "524954900"
                },
                "cuda12": {
                    "relative_path": "cudnn/linux-x86_64/cudnn-linux-x86_64-9.10.2.21_cuda12-archive.tar.xz",
                    "sha256": "new12",
                    "size": "1003149584"
                }
            }
        }
    }"#;

    #[test]
    fn data_home_prefers_xdg() {
        let got = resolve_data_home(Some("/data/custom"), Some("/home/u")).unwrap();
        assert_eq!(got, PathBuf::from("/data/custom"));
    }

    #[test]
    fn data_home_falls_back_to_home() {
        let got = resolve_data_home(None, Some("/home/u")).unwrap();
        assert_eq!(got, PathBuf::from("/home/u/.local/share"));
        // Пустой XDG считается «не задан».
        let got = resolve_data_home(Some("  "), Some("/home/u")).unwrap();
        assert_eq!(got, PathBuf::from("/home/u/.local/share"));
    }

    #[test]
    fn data_home_without_both_is_err() {
        assert!(resolve_data_home(None, None).is_err());
        assert!(resolve_data_home(Some(""), Some("")).is_err());
    }

    #[test]
    fn plan_full_from_fixtures() {
        let plan = build_cuda12_plan(FIX_CUDA_128, FIX_CUDA_126, FIX_CUDNN).unwrap();
        let names: Vec<&str> = plan.components().iter().map(|c| c.name.as_str()).collect();
        // Порядок = порядок preload: cudart первым, cudnn последним.
        // Каноническое имя = первый ключ-кандидат (стабильно между
        // поколениями JSON: 12.6.3 зовёт компонент "libcublas", старые — "cublas").
        assert_eq!(names, ["cuda_cudart", "cublas", "curand", "cudnn"]);
        let cudart = &plan.components()[0];
        assert_eq!(cudart.version, "12.8.90");
        assert_eq!(cudart.size, 1_354_240);
        assert_eq!(cudart.sha256.as_deref(), Some(CUDART_1281_SHA256));
        assert_eq!(
            cudart.url,
            format!("{CUDA_REDIST_BASE_URL}cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz")
        );
        // cublas — из 12.6.3, НЕ приманка 12.8.4.1 из 12.8.1 (сегфолт-пин).
        assert_eq!(plan.components()[1].name, "cublas");
        assert_eq!(plan.components()[1].version, "12.6.4.1");
        // `libcurand` из JSON 12.6.3 нормализован к каноническому `curand`.
        assert_eq!(plan.components()[2].name, "curand");
        assert_eq!(plan.components()[2].version, "10.3.7.77");
        // cuDNN: выбран cuda12-вариант (не cuda11).
        let cudnn = &plan.components()[3];
        assert_eq!(cudnn.version, "9.10.2.21");
        assert!(cudnn.url.ends_with("_cuda12-archive.tar.xz"));
        assert_eq!(cudnn.size, 1_003_149_584);
        assert_eq!(cudnn.sha256.as_deref(), Some("new12"));
        // Сумма плана = сумма размеров компонентов.
        assert_eq!(
            plan.total_bytes(),
            1_354_240 + 933_502_976 + 89_582_256 + 1_003_149_584
        );
    }

    #[test]
    fn cudart_pin_guard_accepts_pinned_plan() {
        let plan = build_cuda12_plan(FIX_CUDA_128, FIX_CUDA_126, FIX_CUDNN).unwrap();
        assert!(verify_cudart_pin(&plan).is_ok());
    }

    #[test]
    fn cudart_pin_guard_rejects_wrong_version() {
        let json = FIX_CUDA_128.replace("12.8.90", "12.6.77");
        let plan = build_cuda12_plan(&json, FIX_CUDA_126, FIX_CUDNN).unwrap();
        let err = verify_cudart_pin(&plan).unwrap_err();
        assert!(matches!(err, AppError::Install(_)), "реально: {err}");
        assert!(err.to_string().contains("12.8.90"), "{err}");
    }

    #[test]
    fn cudart_pin_guard_rejects_wrong_sha256() {
        let json = FIX_CUDA_128.replace(
            "8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68",
            "deadbeef",
        );
        let plan = build_cuda12_plan(&json, FIX_CUDA_126, FIX_CUDNN).unwrap();
        let err = verify_cudart_pin(&plan).unwrap_err();
        assert!(matches!(err, AppError::Install(_)), "реально: {err}");
    }

    #[test]
    fn soname_link_name_rules() {
        assert_eq!(
            soname_link_name("libcudart.so.12.8.90").as_deref(),
            Some("libcudart.so.12")
        );
        assert_eq!(
            soname_link_name("libcublasLt.so.12.6.4.1").as_deref(),
            Some("libcublasLt.so.12")
        );
        assert_eq!(
            soname_link_name("libcurand.so.10.3.7.77").as_deref(),
            Some("libcurand.so.10")
        );
        // soname-сам (одно число) — не full, ссылка не нужна.
        assert_eq!(soname_link_name("libcudart.so.12"), None);
        // bare и нецифровые — не full.
        assert_eq!(soname_link_name("libcudnn.so"), None);
        assert_eq!(soname_link_name("libx.so.12.pl"), None);
        assert_eq!(soname_link_name("readme.txt"), None);
    }

    #[test]
    fn soname_links_replace_old_real_file_and_are_idempotent() {
        let root = std::env::temp_dir().join(format!("hexastem_soname_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let lib_dir = root.join("lib");
        fs::create_dir_all(&lib_dir).unwrap();
        let full = "libcudart.so.12.8.90";
        fs::write(lib_dir.join(full), b"new").unwrap();
        // Старая установка: soname — РЕАЛЬНЫЙ файл (не симлинк).
        fs::write(lib_dir.join("libcudart.so.12"), b"old").unwrap();
        let files = vec![ManifestFile {
            path: format!("lib/{full}"),
            size: 3,
        }];

        create_soname_links(&files, &lib_dir).unwrap();

        let link = lib_dir.join("libcudart.so.12");
        let md = link.symlink_metadata().unwrap();
        assert!(md.file_type().is_symlink(), "soname должен стать симлинком");
        assert_eq!(std::fs::read_link(&link).unwrap(), PathBuf::from(full));
        // Идемпотентность: повторная установка — Ok.
        create_soname_links(&files, &lib_dir).unwrap();
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn manifest_keeps_only_full_versions_but_lone_sonames_survive() {
        let files = vec![
            ManifestFile {
                path: "lib/libcudart.so.12.8.90".to_string(),
                size: 1,
            },
            ManifestFile {
                path: "lib/libcudart.so.12".to_string(),
                size: 1,
            },
            ManifestFile {
                path: "lib/liblegacy.so.7".to_string(),
                size: 1,
            },
        ];

        let kept = keep_full_versions(files);

        let paths: Vec<&str> = kept.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(paths, ["lib/libcudart.so.12.8.90", "lib/liblegacy.so.7"]);
    }

    #[test]
    fn plan_partial_subset_only() {
        let plan = build_plan_with(
            FIX_CUDA_128,
            FIX_CUDA_126,
            FIX_CUDNN,
            &[ComponentKind::Cudart, ComponentKind::Cudnn],
        )
        .unwrap();
        assert_eq!(plan.components().len(), 2);
        assert_eq!(plan.components()[0].name, "cuda_cudart");
        assert_eq!(plan.components()[1].name, "cudnn");
    }

    #[test]
    fn plan_missing_component_is_error() {
        // Ищем cudnn в cuda-JSON (третьим аргументом) — компонента там нет.
        let err = build_plan_with(
            FIX_CUDA_128,
            FIX_CUDA_126,
            FIX_CUDA_126,
            &[ComponentKind::Cudnn],
        )
        .unwrap_err();
        assert!(matches!(err, AppError::Install(_)), "реально: {err}");
        assert!(err.to_string().contains("cudnn"));
    }

    #[test]
    fn plan_size_may_be_number_and_broken_json_is_error() {
        // Числовой размер (не строка) — легально.
        let json = r#"{ "cuda_cudart": { "version": "12.8.90",
            "linux-x86_64": { "relative_path": "a/b.tar.xz", "size": 1500 } } }"#;
        let plan =
            build_plan_with(json, FIX_CUDA_126, FIX_CUDNN, &[ComponentKind::Cudart]).unwrap();
        assert_eq!(plan.components()[0].size, 1500);
        // Битый JSON — Install-ошибка.
        let err = build_plan_with("{oops", FIX_CUDA_126, FIX_CUDNN, &[ComponentKind::Cudart])
            .unwrap_err();
        assert!(matches!(err, AppError::Install(_)));
    }

    #[test]
    fn archive_sha256_hashes_all_blocks_and_the_partial_tail() {
        // Стандартный тестовый вектор SHA-256: миллион байтов 'a'.
        let path = std::env::temp_dir().join(format!("hexastem_hash_{}", std::process::id()));
        fs::write(&path, vec![b'a'; 1_000_000]).unwrap();
        let hash = archive_sha256(&mut File::open(&path).unwrap()).unwrap();
        assert_eq!(
            hash,
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn unpack_keeps_only_lib_so_files_with_0755() {
        let root = std::env::temp_dir().join(format!("hexastem_unpack_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let archive_path = root.join("mini.tar.xz");
        let lib_dir = root.join("out");
        fs::create_dir_all(&lib_dir).unwrap();

        // Собираем мини-архив: lib/, lib64/, include/, README, симлинк.
        let tar_xz = File::create(&archive_path).unwrap();
        let enc = xz2::write::XzEncoder::new(tar_xz, 0);
        let mut builder = tar::Builder::new(enc);
        let add = |b: &mut tar::Builder<xz2::write::XzEncoder<File>>, path: &str, data: &[u8]| {
            let mut h = tar::Header::new_gnu();
            h.set_size(data.len() as u64);
            h.set_mode(0o644);
            h.set_cksum();
            b.append_data(&mut h, path, data).unwrap();
        };
        add(&mut builder, "topdir/lib/libfake.so.1", b"FAKE_ELF_1");
        add(
            &mut builder,
            "topdir/lib64/libfake64.so.2",
            b"FAKE_ELF_2_LONGER",
        );
        add(
            &mut builder,
            "topdir/include/dont_copy.h",
            b"#pragma once\n",
        );
        add(&mut builder, "topdir/LICENSE.txt", b"legal\n");
        let mut h = tar::Header::new_gnu();
        h.set_size(0);
        h.set_entry_type(tar::EntryType::Symlink);
        h.set_mode(0o777);
        h.set_cksum();
        builder
            .append_data(&mut h, "topdir/lib/link.so", std::io::empty())
            .unwrap();
        builder.into_inner().unwrap().finish().unwrap();

        // Валидный tar.xz с другим содержимым нельзя распаковывать как cudart.
        let err = unpack_archive(&archive_path, &lib_dir, Some(CUDART_1281_SHA256)).unwrap_err();
        assert!(err.to_string().contains("SHA-256"), "{err}");
        assert_eq!(fs::read_dir(&lib_dir).unwrap().count(), 0);
        let expected = archive_sha256(&mut File::open(&archive_path).unwrap()).unwrap();
        let files = unpack_archive(&archive_path, &lib_dir, Some(&expected)).unwrap();
        let mut paths: Vec<&str> = files.iter().map(|f| f.path.as_str()).collect();
        paths.sort_unstable();
        assert_eq!(paths, ["lib/libfake.so.1", "lib/libfake64.so.2"]);

        use std::os::unix::fs::PermissionsExt;
        let f1 = lib_dir.join("libfake.so.1");
        assert_eq!(fs::read(&f1).unwrap(), b"FAKE_ELF_1");
        assert_eq!(
            fs::metadata(&f1).unwrap().permissions().mode() & 0o777,
            0o755
        );
        let f2 = lib_dir.join("libfake64.so.2");
        assert_eq!(fs::metadata(&f2).unwrap().len(), 17);
        assert!(!lib_dir.join("dont_copy.h").exists());
        assert!(!lib_dir.join("LICENSE.txt").exists());
        assert!(!lib_dir.join("link.so").exists()); // симлинк пропущен
                                                    // sizes в манифест-записях совпадают с фактом.
        let by_name: std::collections::HashMap<_, _> =
            files.iter().map(|f| (f.path.clone(), f.size)).collect();
        assert_eq!(by_name["lib/libfake.so.1"], 10);
        assert_eq!(by_name["lib/libfake64.so.2"], 17);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn unpack_archive_without_so_is_error() {
        let root =
            std::env::temp_dir().join(format!("hexastem_unpack_empty_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let archive_path = root.join("empty.tar.xz");
        let tar_xz = File::create(&archive_path).unwrap();
        let enc = xz2::write::XzEncoder::new(tar_xz, 0);
        let mut builder = tar::Builder::new(enc);
        let mut h = tar::Header::new_gnu();
        h.set_size(4);
        h.set_mode(0o644);
        h.set_cksum();
        builder
            .append_data(&mut h, "topdir/readme.txt", b"text".as_ref())
            .unwrap();
        builder.into_inner().unwrap().finish().unwrap();
        let err = unpack_so_files(&archive_path, &root.join("out")).unwrap_err();
        assert!(matches!(err, AppError::Install(_)), "реально: {err}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn unpack_excludes_cuda_driver_stub_but_keeps_cudart() {
        // Мок-архив в духе cuda_cudart от NVIDIA: заглушка libcuda.so (+
        // версионированная libcuda.so.1) и обычная libcudart.so.9. Заглушки
        // НЕ извлекаются (в lib/ и манифест не попадают — иначе перехватили
        // бы soname libcuda.so.1 настоящего драйвера), cudart извлечён.
        let root =
            std::env::temp_dir().join(format!("hexastem_unpack_stub_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let archive_path = root.join("stub.tar.xz");
        let lib_dir = root.join("out");
        fs::create_dir_all(&lib_dir).unwrap();

        let tar_xz = File::create(&archive_path).unwrap();
        let enc = xz2::write::XzEncoder::new(tar_xz, 0);
        let mut builder = tar::Builder::new(enc);
        let add = |b: &mut tar::Builder<xz2::write::XzEncoder<File>>, path: &str, data: &[u8]| {
            let mut h = tar::Header::new_gnu();
            h.set_size(data.len() as u64);
            h.set_mode(0o644);
            h.set_cksum();
            b.append_data(&mut h, path, data).unwrap();
        };
        add(&mut builder, "topdir/lib/libcuda.so", b"STUB_PLAIN");
        add(&mut builder, "topdir/lib/libcuda.so.1", b"STUB_SONAME");
        add(&mut builder, "topdir/lib64/libcudart.so.9", b"REAL_CUDART");
        builder.into_inner().unwrap().finish().unwrap();

        let files = unpack_so_files(&archive_path, &lib_dir).unwrap();
        assert_eq!(files.len(), 1, "в манифест только cudart: {files:?}");
        assert_eq!(files[0].path, "lib/libcudart.so.9");
        assert!(
            !lib_dir.join("libcuda.so").exists(),
            "заглушка не извлечена"
        );
        assert!(
            !lib_dir.join("libcuda.so.1").exists(),
            "заглушка .1 не извлечена"
        );
        assert_eq!(
            fs::read(lib_dir.join("libcudart.so.9")).unwrap(),
            b"REAL_CUDART"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cuda_stub_filter_covers_only_libcuda_so_names() {
        // Границы фильтра: заглушки — да, всё остальное (cudart, nvblas,
        // похожие имена) — нет. nvblas и bare-копии исключаются ОТДЕЛЬНЫМИ
        // правилами (is_nvblas_name / is_bare_soname_name), не этим фильтром.
        for stub in ["libcuda.so", "libcuda.so.1", "libcuda.so.580.82.07"] {
            assert!(is_cuda_driver_stub_name(stub), "{stub} — заглушка");
        }
        for keep in [
            "libcudart.so.12",
            "libnvblas.so.12",
            "libcurand.so.10",
            "libcuda_compat.so",
        ] {
            assert!(!is_cuda_driver_stub_name(keep), "{keep} — не заглушка");
        }
    }

    #[test]
    fn bare_and_nvblas_filters_boundaries() {
        // bare = имя ровно lib<имя>.so (после .so ничего нет); версионированные
        // имена (.so.12, .so.12.6.4.1) — не bare. nvblas — любой вариант имени.
        for bare in [
            "libcublas.so",
            "libcublasLt.so",
            "libcudnn.so",
            "libnvblas.so",
        ] {
            assert!(is_bare_soname_name(bare), "{bare} — bare");
        }
        for full in [
            "libcublas.so.12",
            "libcublas.so.12.6.4.1",
            "libcublasLt.so.12.6.4.1",
            "libcudart.so.12.6.77",
            "libcudnn.so.9",
        ] {
            assert!(!is_bare_soname_name(full), "{full} — не bare");
        }
        for nv in ["libnvblas.so", "libnvblas.so.12", "libnvblas.so.12.6.4.1"] {
            assert!(is_nvblas_name(nv), "{nv} — nvblas");
        }
        for other in ["libcublas.so.12", "libcurand.so.10", "libcuda.so.1"] {
            assert!(!is_nvblas_name(other), "{other} — не nvblas");
        }
    }

    #[test]
    fn unpack_excludes_bare_soname_copies_and_nvblas() {
        // Боевой диагноз (финал): редист cublas кладёт в lib/ bare-файлы
        // libcublas.so / libcublasLt.so — точные (байт-в-байт) копии полной
        // версии. dlopen такой копии по полному пути регистрирует soname
        // libcublas.so.12 ПОД ЕЁ ИМЕНЕМ → второй инстанс cuBLAS → двойное
        // глобальное состояние → сегфолт в commit_from_file. nvblas —
        // интерпосер, провайдеру не нужен. Поэтому bare-файлы и nvblas НЕ
        // извлекаются и в манифест не попадают; версионированные извлекаются.
        let root =
            std::env::temp_dir().join(format!("hexastem_unpack_bare_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let archive_path = root.join("cublas.tar.xz");
        let lib_dir = root.join("out");
        fs::create_dir_all(&lib_dir).unwrap();

        let tar_xz = File::create(&archive_path).unwrap();
        let enc = xz2::write::XzEncoder::new(tar_xz, 0);
        let mut builder = tar::Builder::new(enc);
        let add = |b: &mut tar::Builder<xz2::write::XzEncoder<File>>, path: &str, data: &[u8]| {
            let mut h = tar::Header::new_gnu();
            h.set_size(data.len() as u64);
            h.set_mode(0o644);
            h.set_cksum();
            b.append_data(&mut h, path, data).unwrap();
        };
        add(&mut builder, "topdir/lib/libcublas.so", b"BARE_CUBLAS");
        add(
            &mut builder,
            "topdir/lib/libcublas.so.12.6.4.1",
            b"FULL_CUBLAS",
        );
        add(&mut builder, "topdir/lib/libcublasLt.so", b"BARE_CUBLASLT");
        add(&mut builder, "topdir/lib/libnvblas.so", b"BARE_NVBLAS");
        add(
            &mut builder,
            "topdir/lib/libnvblas.so.12.6.4.1",
            b"FULL_NVBLAS",
        );
        add(
            &mut builder,
            "topdir/lib/libcudart.so.12.6.77",
            b"REAL_CUDART",
        );
        builder.into_inner().unwrap().finish().unwrap();

        let files = unpack_so_files(&archive_path, &lib_dir).unwrap();
        let mut paths: Vec<&str> = files.iter().map(|f| f.path.as_str()).collect();
        paths.sort_unstable();
        assert_eq!(
            paths,
            ["lib/libcublas.so.12.6.4.1", "lib/libcudart.so.12.6.77"],
            "в манифесте только версионированные: {paths:?}"
        );
        for absent in [
            "libcublas.so",
            "libcublasLt.so",
            "libnvblas.so",
            "libnvblas.so.12.6.4.1",
        ] {
            assert!(
                !lib_dir.join(absent).exists(),
                "{absent} не должен извлекаться"
            );
        }
        assert_eq!(
            fs::read(lib_dir.join("libcublas.so.12.6.4.1")).unwrap(),
            b"FULL_CUBLAS"
        );
        assert_eq!(
            fs::read(lib_dir.join("libcudart.so.12.6.77")).unwrap(),
            b"REAL_CUDART"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cudnn_unpack_gets_bare_soname_symlink_and_complete_manifest() {
        // Боевой случай: ORT лениво зовёт dlopen("libcudnn.so") — голое имя.
        // В тарболле NVIDIA это симлинк (распаковка его пропускает), поэтому
        // после unpack восстанавливаем симлинк на libcudnn.so.9.
        let root = std::env::temp_dir().join(format!("hexastem_cudnn_link_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let archive_path = root.join("cudnn.tar.xz");
        let lib_dir = root.join("out");
        fs::create_dir_all(&lib_dir).unwrap();

        // Мини-архив в духе cudnn от NVIDIA: голое имя — симлинк, soname и
        // суб-библиотеки — обычные файлы.
        let tar_xz = File::create(&archive_path).unwrap();
        let enc = xz2::write::XzEncoder::new(tar_xz, 0);
        let mut builder = tar::Builder::new(enc);
        let add = |b: &mut tar::Builder<xz2::write::XzEncoder<File>>, path: &str, data: &[u8]| {
            let mut h = tar::Header::new_gnu();
            h.set_size(data.len() as u64);
            h.set_mode(0o644);
            h.set_cksum();
            b.append_data(&mut h, path, data).unwrap();
        };
        add(&mut builder, "topdir/lib/libcudnn.so.9", b"CUDNN_SONAME");
        add(
            &mut builder,
            "topdir/lib/libcudnn_graph.so.9",
            b"CUDNN_GRAPH",
        );
        let mut h = tar::Header::new_gnu();
        h.set_size(0);
        h.set_entry_type(tar::EntryType::Symlink);
        h.set_mode(0o777);
        h.set_cksum();
        builder
            .append_data(&mut h, "topdir/lib/libcudnn.so", std::io::empty())
            .unwrap();
        builder.into_inner().unwrap().finish().unwrap();

        let files = unpack_so_files(&archive_path, &lib_dir).unwrap();
        assert_eq!(files.len(), 2, "симлинк в манифест не попадает: {files:?}");

        link_cudnn_bare_soname(&files, &lib_dir).unwrap();
        let link = lib_dir.join("libcudnn.so");
        let meta = fs::symlink_metadata(&link).unwrap();
        assert!(meta.file_type().is_symlink(), "libcudnn.so — симлинк");
        assert_eq!(fs::read_link(&link).unwrap(), Path::new("libcudnn.so.9"));
        // Повторная установка: симлинк идемпотентно перезаписывается.
        link_cudnn_bare_soname(&files, &lib_dir).unwrap();

        // Манифест, собранный из факта распаковки (БЕЗ симлинк-записи) —
        // полный план: manifest_complete TRUE и без симлинка.
        let component = |name: &str, files: Vec<ManifestFile>| ManifestComponent {
            name: name.to_string(),
            version: "t".to_string(),
            url: String::new(),
            sha256: None,
            size: 0,
            files,
        };
        let manifest = Manifest {
            install: ManifestMeta {
                installed_unix: 0,
                total_bytes: 0,
                installer_version: "t".to_string(),
            },
            components: vec![
                component("cuda_cudart", vec![]),
                component("cublas", vec![]),
                component("curand", vec![]),
                component("cudnn", files),
            ],
        };
        assert!(
            manifest_complete(&manifest),
            "симлинк не требуется для полного плана"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cudnn_link_without_soname_file_is_error() {
        let root =
            std::env::temp_dir().join(format!("hexastem_cudnn_link_err_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let lib_dir = root.join("out");
        fs::create_dir_all(&lib_dir).unwrap();
        // Нет libcudnn.so.9* — голый soname восстановить не из чего.
        let files = vec![ManifestFile {
            path: "lib/libcudnn_graph.so.9".to_string(),
            size: 5,
        }];
        let err = link_cudnn_bare_soname(&files, &lib_dir).unwrap_err();
        assert!(matches!(err, AppError::Install(_)), "реально: {err}");
        assert!(!lib_dir.join("libcudnn.so").exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ld_value_empty_current_is_just_lib_dir() {
        let lib = Path::new("/home/u/.local/share/hexastem/cuda12/lib");
        assert_eq!(
            build_ld_value(None, lib),
            "/home/u/.local/share/hexastem/cuda12/lib"
        );
        // Пустые сегменты (пустой путь = «текущий каталог») выбрасываются.
        assert_eq!(
            build_ld_value(Some(""), lib),
            "/home/u/.local/share/hexastem/cuda12/lib"
        );
        assert_eq!(
            build_ld_value(Some("::"), lib),
            "/home/u/.local/share/hexastem/cuda12/lib"
        );
    }

    #[test]
    fn ld_value_existing_lib_dir_not_duplicated() {
        let lib = Path::new("/our/lib");
        // Каталог уже в пути: дубль не добавляется, позиция — впереди.
        assert_eq!(
            build_ld_value(Some("/a:/our/lib:/b"), lib),
            "/our/lib:/a:/b"
        );
        assert_eq!(build_ld_value(Some("/our/lib"), lib), "/our/lib");
    }

    #[test]
    fn ld_value_prepends_lib_dir_and_keeps_order() {
        let lib = Path::new("/our/lib");
        assert_eq!(
            build_ld_value(Some("/usr/local/lib:/x"), lib),
            "/our/lib:/usr/local/lib:/x"
        );
    }

    #[test]
    fn manifest_round_trip() {
        let root = std::env::temp_dir().join(format!("hexastem_manifest_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let manifest = Manifest {
            install: ManifestMeta {
                installed_unix: 1_760_000_000,
                total_bytes: 2_027_858_020,
                installer_version: "0.1.0".to_string(),
            },
            components: vec![ManifestComponent {
                name: "cuda_cudart".to_string(),
                version: "12.6.77".to_string(),
                url: format!("{CUDA_REDIST_BASE_URL}cuda_cudart/x.tar.xz"),
                sha256: Some("deadbeef".to_string()),
                size: 1_500_000,
                files: vec![
                    ManifestFile {
                        path: "lib/libcudart.so.12".to_string(),
                        size: 712_544,
                    },
                    ManifestFile {
                        path: "lib/libcudart.so.12.6.77".to_string(),
                        size: 712_544,
                    },
                ],
            }],
        };
        manifest.write(&root).unwrap();
        let read_back = Manifest::read(&root).unwrap();
        assert_eq!(read_back, manifest);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn manifest_read_missing_is_install_error() {
        let root =
            std::env::temp_dir().join(format!("hexastem_manifest_absent_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let err = Manifest::read(&root).unwrap_err();
        assert!(matches!(err, AppError::Install(_)));
        assert!(err.to_string().contains("манифест"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn full_plan_names_matches_component_order() {
        assert_eq!(
            full_plan_names(),
            ["cuda_cudart", "cublas", "curand", "cudnn"]
        );
    }

    #[test]
    fn manifest_complete_requires_all_full_plan_components() {
        let make = |names: &[&str]| Manifest {
            install: ManifestMeta {
                installed_unix: 0,
                total_bytes: 0,
                installer_version: "t".to_string(),
            },
            components: names
                .iter()
                .map(|n| ManifestComponent {
                    name: (*n).to_string(),
                    version: "1".to_string(),
                    url: String::new(),
                    sha256: None,
                    size: 0,
                    files: vec![],
                })
                .collect(),
        };
        assert!(manifest_complete(&make(&[
            "cuda_cudart",
            "cublas",
            "curand",
            "cudnn"
        ])));
        assert!(manifest_complete(&make(&[
            "cublas",
            "cuda_cudart",
            "cudnn",
            "curand",
            "extra"
        ])));
        // Нет хотя бы одного — не полная.
        assert!(!manifest_complete(&make(&["cuda_cudart", "cublas"])));
        assert!(!manifest_complete(&make(&[])));
    }

    #[test]
    fn download_cancelled_before_request_aborts_without_network() {
        let cancelled = AtomicBool::new(true);
        let err = download_with_progress(
            "http://127.0.0.1:9/nope.tar.xz",
            Path::new("/tmp/hexastem_never.tar.xz"),
            |_, _| {},
            &cancelled,
        )
        .unwrap_err();
        assert!(matches!(err, AppError::Install(_)), "реально: {err}");
        assert!(err.to_string().contains("отменено"));
    }

    #[test]
    fn install_failure_cleans_temp_and_writes_no_manifest() {
        let root =
            std::env::temp_dir().join(format!("hexastem_install_fail_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        // Недостижимый порт: connect refused — быстро и без сети.
        let plan = InstallPlan {
            components: vec![ComponentPlan {
                name: "cuda_cudart".to_string(),
                version: "0".to_string(),
                url: "http://127.0.0.1:9/cuda_cudart.tar.xz".to_string(),
                size: 10,
                sha256: None,
            }],
        };
        let cancelled = AtomicBool::new(false);
        let err = install(&plan, &root, |_, _, _| {}, &cancelled).unwrap_err();
        assert!(matches!(err, AppError::Install(_)), "реально: {err}");
        // Частично скачанное удалено, манифест не появлялся.
        assert!(!root.join("tmp").exists(), "tmp должен быть убран");
        assert!(!root.join(MANIFEST_FILE).exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn install_cancelled_midway_writes_no_manifest() {
        let root =
            std::env::temp_dir().join(format!("hexastem_install_cancel_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let plan = InstallPlan {
            components: vec![ComponentPlan {
                name: "cuda_cudart".to_string(),
                version: "0".to_string(),
                url: "http://127.0.0.1:9/cuda_cudart.tar.xz".to_string(),
                size: 10,
                sha256: None,
            }],
        };
        // Флаг ставится ДО вызова — install() обязан выйти Err с «отменено».
        let cancelled = AtomicBool::new(true);
        let err = install(&plan, &root, |_, _, _| {}, &cancelled).unwrap_err();
        assert!(err.to_string().contains("отменено"), "реально: {err}");
        assert!(!root.join(MANIFEST_FILE).exists());
        let _ = fs::remove_dir_all(&root);
    }

    // --- ручная smoke-проверка живых URL (в CI и `cargo test` НЕ запускается) ---

    #[test]
    #[ignore = "требует сеть: живые URL NVIDIA redist"]
    fn network_smoke_real_redist_jsons_build_plan() {
        let cuda = fetch_text(CUDA_REDIST_JSON_URL).unwrap();
        let cuda126 = fetch_text(CUDA_REDIST_JSON_URL_126).unwrap();
        let cudnn = fetch_text(CUDNN_REDIST_JSON_URL).unwrap();
        let plan = build_cuda12_plan(&cuda, &cuda126, &cudnn).unwrap();
        let names: Vec<&str> = plan.components().iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["cuda_cudart", "cublas", "curand", "cudnn"]);
        assert!(plan.total_bytes() > 1_000_000_000, "план подозрительно мал");
        println!("PLAN {names:?}: {} МиБ", plan.total_bytes() / (1024 * 1024));
    }
}
