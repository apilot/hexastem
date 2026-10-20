//! Инференс ONNX-модели BS-Roformer-SW через ort (2.0.0-rc.14, load-dynamic).
//!
//! Дизайн: CUDA EP → CPU fallback **не выполняется молча**. CUDA-сессия
//! строится с `with_disable_cpu_fallback`, и любая ошибка провайдера/графа
//! возвращает `Err` — решение о фолбэке (и логирование) остаётся за вызывающим.
//!
//! Загрузка: `load-dynamic` требует `ORT_DYLIB_PATH` — проверяется до любого
//! вызова ort, иначе ort паникует на первом обращении к API (нет dylib).
//!
//! Окружение: OrtEnv в процессе ровно один — [`ORT_ENV`] создаёт его при
//! первом `OrtSession::new` и переиспользует (ошибка init тоже кэшируется).
//!
//! Потоки: `Session::run` в ort требует `&mut self`, поэтому сессия обёрнута
//! в `Mutex` (Session: Send + Sync) — [`OrtSession`] остаётся `Send + Sync`
//! и отдаёт `run(&self)`.
//!
//! ## Preload CUDA-библиотек из установки hexastem
//!
//! CUDA-провайдер ORT линкуется на `libcublas.so.12`/`libcurand.so.10`/
//! `libcudart.so.12` (+cuDNN в рантайме); если в системе стоит CUDA 13 или
//! нет cuDNN — провайдер не грузится. Установщик ([`crate::install`]) кладёт
//! библиотеки в `~/.local/share/hexastem/cuda12/`; перед созданием CUDA-сессии
//! [`preload_cuda_libs`] делает `dlopen` каждого `.so` из манифеста ПО ПОЛНОМУ
//! пути ([`RTLD_LAZY`]|[`RTLD_GLOBAL`]) и намеренно «протекает» хендлы
//! (`std::mem::forget`): libloading выгружает библиотеку в Drop, а выгрузка
//! до конца работы сессии = use-after-free. Загруженный по полному пути файл
//! регистрирует свой soname, поэтому последующий `dlopen("libcublas.so.12")`
//! со стороны провайдера получает УЖЕ загруженный хендл (если библиотека
//! уже есть в системе — dlopen вернёт тот же хендл; безопасно).
//!
//! Выключатель для тестов/отладки: `HEXASTEM_NO_PRELOAD=1` — пропуск preload
//! (любое другое значение/отсутствие — preload включён).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::engine::{NUM_STEMS, SPEC_BINS, SPEC_FRAMES};
use crate::error::AppError;

/// Имена входов графа (контракт elicwhite/bs-roformer-sw-6stem-onnx).
const INPUT_REAL: &str = "spec_real";
/// Имена входов графа (контракт elicwhite/bs-roformer-sw-6stem-onnx).
const INPUT_IMAG: &str = "spec_imag";
/// Имена выходов графа.
const OUTPUT_REAL: &str = "out_spec_real";
/// Имена выходов графа.
const OUTPUT_IMAG: &str = "out_spec_imag";

/// Форма входного спектра [1, 2, SPEC_BINS, SPEC_FRAMES].
const SHAPE_IN: [usize; 4] = [1, 2, SPEC_BINS, SPEC_FRAMES];
/// Элементов во входном спектре (реальная или мнимая часть).
const IN_LEN: usize = 2 * SPEC_BINS * SPEC_FRAMES;
/// Элементов в выходном спектре одного знака (6 стемов).
const OUT_LEN: usize = NUM_STEMS * IN_LEN;

/// Выбор execution provider для сессии.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ep {
    /// CUDA EP на указанном устройстве; при недоступности — ошибка, не фолбэк.
    Cuda { device_id: i32 },
    /// CPU (дефолтные провайдеры ORT).
    Cpu,
}

/// Сессия ONNX-инференса BS-Roformer-SW.
pub struct OrtSession {
    // ort::Session::run принимает &mut self — Mutex даёт run(&self) наружу.
    session: Mutex<ort::session::Session>,
}

use ort::environment::Environment;

/// Процесс-wide singleton окружения ort. ONNX Runtime допускает ровно один
/// OrtEnv на процесс — повторный `ort::init().build()` отвечает
/// «only one environment is allowed per process» (внутри ort окружение
/// учтено через `Weak` в `OnceLock`: даже после дропа всех хендлов второй
/// `build()` не пройдёт). Поэтому создаём один раз и переиспользуем:
/// это позволяет строить несколько сессий (явный CUDA→CPU fallback
/// в [`crate::engine::native::default_backend_factory`]).
/// Ошибка инициализации кэшируется тоже — повторные попытки получают ту же
/// ошибку, а не «second init».
static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

/// Единое окружение ort для всего процесса (аргумент `Session::builder`).
fn ort_env() -> Result<&'static Environment, AppError> {
    ORT_ENV
        .get_or_init(|| ort::init().build().map_err(|e| format!("ort init: {e}")))
        .as_ref()
        .map_err(|msg| AppError::Dsp(msg.clone()))
}

/// Выключатель preload ([`maybe_preload_installed_cuda`]): только точное
/// `HEXASTEM_NO_PRELOAD=1` отключает; `0`, пустое или отсутствие — включён.
fn preload_disabled(env: Option<&str>) -> bool {
    matches!(env, Some(v) if v == "1")
}

/// Preload из стандартной установки (если есть): тихо ничего не делает,
/// когда установки нет — отсутствие CUDA-пакета НЕ ошибка (машина на CPU).
fn maybe_preload_installed_cuda() {
    if preload_disabled(std::env::var("HEXASTEM_NO_PRELOAD").ok().as_deref()) {
        return;
    }
    let Ok(dir) = crate::install::cuda12_install_dir() else {
        return; // нет ни XDG_DATA_HOME, ни HOME — preload некуда
    };
    if !dir.join(crate::install::MANIFEST_FILE).is_file() {
        return; // установка не выполнялась
    }
    match preload_cuda_libs(&dir) {
        Ok(n) if n > 0 => {
            eprintln!(
                "[engine] CUDA preload: загружено {n} библиотек из {}",
                dir.display()
            )
        }
        Ok(_) => eprintln!("[engine] CUDA preload: ни одна библиотека не загружена"),
        Err(msg) => eprintln!("[engine] CUDA preload пропущен: {msg}"),
    }
}

/// Загружает (dlopen) каждую библиотеку из манифеста установки по ПОЛНОМУ
/// пути, в порядке манифеста (cudart → cublas → curand → cudnn). Хендлы
/// намеренно «протекают» (`std::mem::forget`): libloading выгружает при
/// Drop, а нам нужно держать библиотеки живыми до конца процесса — выгрузка
/// при живой сессии = use-after-free.
///
/// Ошибка ОДНОГО файла — не фатал: логируется и пропуск; возвращается число
/// реально загруженных. Ошибка манифеста (нет/битый) — `Err`.
///
/// # Errors
/// Строка: манифест отсутствует или не читается.
pub fn preload_cuda_libs(dir: &Path) -> Result<usize, String> {
    let manifest = crate::install::Manifest::read(dir).map_err(|e| e.to_string())?;
    let mut loaded = 0;
    for component in &manifest.components {
        for file in &component.files {
            let full = dir.join(&file.path);
            if !full.is_file() {
                eprintln!(
                    "[engine] CUDA preload: файла нет, пропуск: {}",
                    full.display()
                );
                continue;
            }
            // RTLD_LAZY: связи резолвим лениво (порядок cudart→cudnn не строг);
            // RTLD_GLOBAL: символы NVIDIA-стека доступны последующим dlopen
            // провайдера. Повторный dlopen уже загруженного soname вернёт тот
            // же хендл — идемпотентно.
            // SAFETY: dlopen чужого .so по определению unsafe; путь — из
            // манифеста, записанного нашей установкой.
            match unsafe {
                libloading::os::unix::Library::open(
                    Some(&full),
                    libloading::os::unix::RTLD_LAZY | libloading::os::unix::RTLD_GLOBAL,
                )
            } {
                // Leak: Library выгружает при Drop — mem::forget отменяет выгрузку.
                Ok(lib) => {
                    std::mem::forget(lib);
                    loaded += 1;
                }
                Err(e) => {
                    eprintln!(
                        "[engine] CUDA preload: не удалось загрузить {}: {e}",
                        full.display()
                    )
                }
            }
        }
    }
    Ok(loaded)
}

impl OrtSession {
    /// Строит сессию из ONNX-файла с выбранным EP.
    ///
    /// Для [`Ep::Cuda`] перед регистрацией провайдера выполняется preload
    /// библиотек из `~/.local/share/hexastem/cuda12` (если манифест есть и
    /// `HEXASTEM_NO_PRELOAD=1` не выставлен) — preload НЕ фатален: любая его
    /// неудача только логируется.
    ///
    /// # Errors
    /// [`AppError::Dsp`]: `ORT_DYLIB_PATH` не задан/файл не найден, сбой
    /// инициализации ort, сбой регистрации EP или загрузки модели
    /// (для CUDA — ошибка НЕ маскируется фолбэком на CPU).
    pub fn new(model_path: &Path, ep: Ep) -> Result<Self, AppError> {
        // До ort::init: без dylib ort паникует лениво при первом вызове API.
        let dylib = dylib_path(std::env::var("ORT_DYLIB_PATH").ok().as_deref())?;
        if !dylib.is_file() {
            return Err(AppError::Dsp(format!(
                "ORT_DYLIB_PATH указывает не на файл: {}",
                dylib.display()
            )));
        }

        let env = ort_env()?;

        let builder = match ep {
            Ep::Cuda { device_id } => {
                // Preload ДО первого обращения к провайдеру: soname'ы из нашей
                // установки должны быть уже в памяти, когда провайдер начнёт
                // резолвить свои NEEDED.
                maybe_preload_installed_cuda();
                // SameAsRequested: арена без удвоений (пик VRAM предсказуем);
                // Heuristic: cudnn без бенчмарка всех алгоритмов (лишний VRAM).
                let cuda = ort::ep::CUDA::default()
                    .with_device_id(device_id)
                    .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
                    .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic)
                    .build()
                    .error_on_failure();
                let builder = ort::session::Session::builder(env).map_err(ort_err)?;
                builder
                    .with_execution_providers([cuda])
                    .map_err(ort_err)?
                    // Запрет молчаливого отката CUDA→CPU внутри сессии:
                    // решение о фолбэке — за default_backend_factory.
                    .with_disable_cpu_fallback()
                    .map_err(ort_err)?
            }
            // CPU: EP не регистрируются. disable_cpu_fallback здесь нельзя:
            // без другого EP ORT отвечает «fallback to CPU EP has been
            // explicitly disabled» — commit CPU-сессии всегда падал бы.
            Ep::Cpu => ort::session::Session::builder(env).map_err(ort_err)?,
        };

        // error_on_failure() возвращает dispatch без Result: реальная ошибка
        // регистрации EP (нет CUDA и т.п.) проявится здесь, на commit.
        let session = builder
            .with_memory_pattern(false)
            .map_err(ort_err)?
            .commit_from_file(model_path)
            .map_err(|e| {
                AppError::Dsp(format!(
                    "ort session commit ({}): {e}",
                    model_path.display()
                ))
            })?;

        Ok(Self {
            session: Mutex::new(session),
        })
    }

    /// Один инференс: спектры входа → спектры выхода (все f32, плоские).
    ///
    /// Длины входов — ровно `2·1025·345`; выходы — `6·2·1025·345`.
    ///
    /// # Errors
    /// [`AppError::Dsp`]: неверная длина входа или ошибка ort на run/extract.
    pub fn run(
        &self,
        spec_real: &[f32],
        spec_imag: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), AppError> {
        validate_inputs(spec_real, spec_imag)?;

        let mut session = self
            .session
            .lock()
            .map_err(|e| AppError::Dsp(format!("ort session lock poisoned: {e}")))?;

        // from_array требует owned-данные — копия неизбежна (контракт ort).
        let t_real =
            ort::value::Tensor::from_array((SHAPE_IN, spec_real.to_vec())).map_err(ort_err)?;
        let t_imag =
            ort::value::Tensor::from_array((SHAPE_IN, spec_imag.to_vec())).map_err(ort_err)?;

        let outputs = session
            .run(ort::inputs![INPUT_REAL => t_real, INPUT_IMAG => t_imag])
            .map_err(ort_err)?;

        let (_, data_real) = outputs[OUTPUT_REAL]
            .try_extract_tensor::<f32>()
            .map_err(ort_err)?;
        if data_real.len() != OUT_LEN {
            return Err(AppError::Dsp(format!(
                "{OUTPUT_REAL}: len {} != {OUT_LEN}",
                data_real.len()
            )));
        }
        let (_, data_imag) = outputs[OUTPUT_IMAG]
            .try_extract_tensor::<f32>()
            .map_err(ort_err)?;
        if data_imag.len() != OUT_LEN {
            return Err(AppError::Dsp(format!(
                "{OUTPUT_IMAG}: len {} != {OUT_LEN}",
                data_imag.len()
            )));
        }
        Ok((data_real.to_vec(), data_imag.to_vec()))
    }
}

/// `ort::Error` содержит !Send-варианты — в AppError идёт строкой,
/// чтобы AppError оставался Send. R — тип-контекст ошибки (builder/session),
/// на сообщение не влияет.
fn ort_err<R>(e: ort::Error<R>) -> AppError {
    AppError::Dsp(format!("ort: {e}"))
}

/// Чистая проверка `ORT_DYLIB_PATH`: None/пустая строка — ошибка
/// (ort при пустом значении тихо ищет дефолтное имя и паникует позже).
fn dylib_path(env: Option<&str>) -> Result<PathBuf, AppError> {
    match env {
        Some(path) if !path.is_empty() => Ok(PathBuf::from(path)),
        _ => Err(AppError::Dsp(
            "ORT_DYLIB_PATH не задан: укажи путь к libonnxruntime.so \
             (сборка ort с load-dynamic требует dylib ONNX Runtime ≥ 1.31)"
                .to_string(),
        )),
    }
}

/// Чистая валидация длин входных спектров.
fn validate_inputs(spec_real: &[f32], spec_imag: &[f32]) -> Result<(), AppError> {
    if spec_real.len() != IN_LEN {
        return Err(AppError::Dsp(format!(
            "{INPUT_REAL}: len {} != {IN_LEN}",
            spec_real.len()
        )));
    }
    if spec_imag.len() != IN_LEN {
        return Err(AppError::Dsp(format!(
            "{INPUT_IMAG}: len {} != {IN_LEN}",
            spec_imag.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dylib_path_none_is_dsp_error_with_hint() {
        let err = dylib_path(None).unwrap_err();
        assert!(matches!(err, AppError::Dsp(_)));
        assert!(err.to_string().contains("ORT_DYLIB_PATH"));
    }

    #[test]
    fn dylib_path_empty_string_is_dsp_error() {
        // ort трактует пустую строку как «не задано» — повторяем поведение.
        let err = dylib_path(Some("")).unwrap_err();
        assert!(matches!(err, AppError::Dsp(_)));
    }

    #[test]
    fn dylib_path_some_value_is_kept() {
        let path = dylib_path(Some("/opt/ort/libonnxruntime.so")).unwrap();
        assert_eq!(path, PathBuf::from("/opt/ort/libonnxruntime.so"));
    }

    #[test]
    fn validate_accepts_contract_lengths() {
        let ok = vec![0.0f32; IN_LEN];
        assert!(validate_inputs(&ok, &ok).is_ok());
    }

    #[test]
    fn validate_rejects_short_real() {
        let ok = vec![0.0f32; IN_LEN];
        let bad = vec![0.0f32; IN_LEN - 1];
        let err = validate_inputs(&bad, &ok).unwrap_err();
        assert!(matches!(err, AppError::Dsp(_)));
        assert!(err.to_string().contains(INPUT_REAL));
    }

    #[test]
    fn validate_rejects_long_imag() {
        let ok = vec![0.0f32; IN_LEN];
        let bad = vec![0.0f32; IN_LEN + 1];
        let err = validate_inputs(&ok, &bad).unwrap_err();
        assert!(matches!(err, AppError::Dsp(_)));
        assert!(err.to_string().contains(INPUT_IMAG));
    }

    // --- preload ---

    #[test]
    fn preload_env_switch_only_exact_one() {
        // Задокументированный контракт: отключает только ровно "1".
        assert!(preload_disabled(Some("1")));
        assert!(!preload_disabled(Some("0")));
        assert!(!preload_disabled(Some("")));
        assert!(!preload_disabled(Some("true")));
        assert!(!preload_disabled(None));
    }

    #[test]
    fn preload_without_manifest_is_err() {
        let dir =
            std::env::temp_dir().join(format!("hexastem_preload_absent_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let err = preload_cuda_libs(&dir).unwrap_err();
        assert!(err.contains("манифест"), "реально: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Полный путь к системной libm.so.6 (glibc есть на любой тестируемой
    /// Linux-машине); None — если раскладка нестандартная.
    fn find_libm() -> Option<PathBuf> {
        [
            "/lib/x86_64-linux-gnu/libm.so.6",
            "/usr/lib/x86_64-linux-gnu/libm.so.6",
            "/lib64/libm.so.6",
            "/usr/lib64/libm.so.6",
            "/lib/x86_64-linux-gnueabihf/libm.so.6",
        ]
        .into_iter()
        .map(PathBuf::from)
        .find(|p| p.is_file())
    }

    #[test]
    fn preload_smoke_dlopens_libm_by_full_path() {
        let Some(libm) = find_libm() else {
            panic!("libm.so.6 не найден по стандартным путям — добавь раскладку в find_libm");
        };
        // Мини-«установка»: manifest.toml + симлинк на libm по нашему пути.
        let dir =
            std::env::temp_dir().join(format!("hexastem_preload_smoke_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("lib")).unwrap();
        std::os::unix::fs::symlink(&libm, dir.join("lib/libm_preloaded.so.6")).unwrap();
        let manifest = crate::install::Manifest {
            install: crate::install::ManifestMeta {
                installed_unix: 0,
                total_bytes: 0,
                installer_version: "test".to_string(),
            },
            components: vec![crate::install::ManifestComponent {
                name: "libm".to_string(),
                version: "0".to_string(),
                url: String::new(),
                sha256: None,
                size: 0,
                files: vec![crate::install::ManifestFile {
                    path: "lib/libm_preloaded.so.6".to_string(),
                    size: 0,
                }],
            }],
        };
        manifest.write(&dir).unwrap();

        let loaded = preload_cuda_libs(&dir).unwrap();
        assert_eq!(loaded, 1);
        // Повторный dlopen того же файла — тот же хендл, безопасно и всё ещё Ok(1).
        let again = preload_cuda_libs(&dir).unwrap();
        assert_eq!(again, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preload_missing_file_is_skipped_not_fatal() {
        let dir = std::env::temp_dir().join(format!("hexastem_preload_gap_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let manifest = crate::install::Manifest {
            install: crate::install::ManifestMeta {
                installed_unix: 0,
                total_bytes: 0,
                installer_version: "test".to_string(),
            },
            components: vec![crate::install::ManifestComponent {
                name: "ghost".to_string(),
                version: "0".to_string(),
                url: String::new(),
                sha256: None,
                size: 0,
                files: vec![crate::install::ManifestFile {
                    path: "lib/no_such_lib.so.42".to_string(),
                    size: 0,
                }],
            }],
        };
        manifest.write(&dir).unwrap();
        // Файл отсутствует → пропуск (лог), а не Err.
        assert_eq!(preload_cuda_libs(&dir).unwrap(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
