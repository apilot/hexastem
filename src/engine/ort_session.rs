//! Инференс ONNX-модели BS-Roformer-SW через ort (2.0.0-rc.14, load-dynamic).
//!
//! Дизайн: CUDA EP → CPU fallback **не выполняется молча**. CUDA-сессия
//! строится с `with_disable_cpu_fallback`, и любая ошибка провайдера/графа
//! возвращает `Err` — решение о фолбэке (и логирование) остаётся за вызывающим.
//!
//! До первого обращения к ort проверяется общая библиотека: явный
//! `ORT_DYLIB_PATH` либо установка рядом с исполняемым файлом.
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
//! `libcudart.so.12`, а cuDNN грузит В РАНТАЙМЕ по soname'ам; если в системе
//! стоит CUDA 13 или нет cuDNN — провайдер не грузится. Установщик
//! ([`crate::install`]) кладёт библиотеки в `~/.local/share/hexastem/cuda12/`;
//! перед созданием CUDA-сессии [`preload_cuda_libs`] делает `dlopen` каждого
//! `.so` из манифеста ПО ПОЛНОМУ пути (RTLD_LAZY|RTLD_GLOBAL) и намеренно
//! «протекает» хендлы (`std::mem::forget`): libloading выгружает библиотеку
//! в Drop, а выгрузка до конца работы сессии = use-after-free. Загруженный
//! по полному пути файл регистрирует свой SONAME (все файлы NVIDIA redist
//! несут корректный SONAME: `libcudnn.so.9.10.2` → `libcudnn.so.9`,
//! `libcudnn_ops.so.9.10.2` → `libcudnn_ops.so.9` — проверено readelf),
//! поэтому последующий `dlopen("libcublas.so.12")` со стороны провайдера
//! получает УЖЕ загруженный хендл (если библиотека уже есть в системе —
//! dlopen вернёт тот же хендл; безопасно).
//!
//! Загрузка MULTI-PASS: cuDNN 9 разбит на под-библиотеки с NEEDED-зависимостями
//! друг на друга (`libcudnn_adv` → `libcudnn_ops` + `libcudnn_graph` и т.п.),
//! а dlopen по полному пути резолвит NEEDED только среди УЖЕ загруженных
//! библиотек — одиночный проход в порядке манифеста падает, если зависимость
//! стоит позже. Поэтому манифест обрабатывается за несколько проходов: в
//! каждом dlopen каждого ещё не загруженного файла, успешные вычёркиваются,
//! проходы повторяются, пока есть прогресс (макс [`MAX_PRELOAD_PASSES`]).
//! dlopen инъектируется трейтом [`LibLoader`] (продакшн — libloading, тесты —
//! фейки без реальных .so).
//!
//! Заглушка драйвера: файлы `libcuda.so*` из манифеста НЕ загружаются никогда
//! ([`is_cuda_driver_stub`]). Архив `cuda_cudart` от NVIDIA несёт заглушку
//! с SONAME `libcuda.so.1` (для линковки без драйвера) — dlopen такой заглушки
//! перехватил бы soname НАСТОЯЩЕГО драйвера в процессе, и провайдер получал бы
//! «CUDA failure 34: CUDA driver is a stub library» вместо драйвера. Настоящий
//! `libcuda.so.1` резолвится системой (NEEDED провайдера → ldconfig).
//!
//! Bare-копии и nvblas: файлы с bare-именем `lib<имя>.so` (после `.so`
//! ничего; в редист-архивах это точные байт-в-байт копии полной версии) и
//! `libnvblas.so*` (интерпосер) из манифеста НЕ загружаются
//! ([`crate::install::is_bare_soname_name`],
//! [`crate::install::is_nvblas_name`]): dlopen bare-копии регистрирует
//! soname `libcublas.so.12` ПОД ЕЁ ИМЕНЕМ → ВТОРОЙ независимый инстанс
//! cuBLAS (то же содержимое, другое имя файла = другой хендл) → двойное
//! глобальное состояние → сегфолт в `commit_from_file` (боевой диагноз
//! 2026-10-20, док задачи «Сегфолт-диагноз (финал)»). Это лечение
//! СУЩЕСТВУЮЩИХ установок, где bare-файлы уже на диске и записаны в
//! манифест; при наличии таких — одна суммарная строка в sink.
//!
//! Диагностика preload идёт через приёмник [`StderrSink`]: TUI подставляет
//! канальный sink — строки попадают в журнал, а не печатаются поверх
//! alt-screen; CLI — eprintln-дефолт.
//!
//! Выключатель для тестов/отладки: `HEXASTEM_NO_PRELOAD=1` — пропуск preload
//! (любое другое значение/отсутствие — preload включён).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::engine::{NUM_STEMS, SPEC_BINS, SPEC_FRAMES};
use crate::error::AppError;
use crate::pipeline::StderrSink;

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
/// Инициализируется с ЯВНЫМ путём dylib (результат [`dylib_path`]) —
/// не через `ort::init()`, который молча читает окружение сам: так
/// exe-относительная резолюция остаётся единственным источником пути.
fn ort_env(dylib: &Path) -> Result<&'static Environment, AppError> {
    ORT_ENV
        .get_or_init(|| {
            // rc.14: init_from возвращает Result — ошибка загрузки dylib.
            ort::init_from(dylib)
                .map_err(|e| format!("ort init: {e}"))?
                .build()
                .map_err(|e| format!("ort init: {e}"))
        })
        .as_ref()
        .map_err(|msg| {
            AppError::OrtRuntime(format!(
                "{}: {msg}; проверь ORT_DYLIB_PATH",
                dylib.display()
            ))
        })
}

/// Выключатель preload ([`maybe_preload_installed_cuda`]): только точное
/// `HEXASTEM_NO_PRELOAD=1` отключает; `0`, пустое или отсутствие — включён.
fn preload_disabled(env: Option<&str>) -> bool {
    matches!(env, Some(v) if v == "1")
}

/// Preload из стандартной установки (если есть): тихо ничего не делает,
/// когда установки нет — отсутствие CUDA-пакета НЕ ошибка (машина на CPU).
/// Диагностика — в `sink` (TUI: канальный журнал, CLI: eprintln).
fn maybe_preload_installed_cuda(sink: &StderrSink) {
    if preload_disabled(std::env::var("HEXASTEM_NO_PRELOAD").ok().as_deref()) {
        return;
    }
    let Ok(dir) = crate::install::cuda12_install_dir() else {
        return; // нет ни XDG_DATA_HOME, ни HOME — preload некуда
    };
    if !dir.join(crate::install::MANIFEST_FILE).is_file() {
        return; // установка не выполнялась
    }
    match preload_cuda_libs(&dir, sink) {
        Ok(n) if n > 0 => sink(&format!(
            "[engine] CUDA preload: загружено {n} библиотек из {}",
            dir.display()
        )),
        Ok(_) => sink("[engine] CUDA preload: ни одна библиотека не загружена"),
        Err(msg) => sink(&format!("[engine] CUDA preload пропущен: {msg}")),
    }
}

// --- preload CUDA-библиотек (multi-pass dlopen) ----------------------------------

/// Инжекция dlopen (DIP): продакшн — [`SystemLibLoader`], тесты — фейки
/// без реальных .so.
trait LibLoader {
    /// Загружает динамическую библиотеку по полному пути. Хендл обязан
    /// оставаться живым до конца процесса (выгрузка при живой сессии =
    /// use-after-free).
    ///
    /// # Errors
    /// Строка: сбой загрузки (битый ELF, неразрешённые NEEDED и т.п.).
    fn open(&self, path: &Path) -> Result<(), String>;
}

/// Продакшн-загрузчик: dlopen по полному пути, RTLD_LAZY | RTLD_GLOBAL.
struct SystemLibLoader;

impl LibLoader for SystemLibLoader {
    fn open(&self, path: &Path) -> Result<(), String> {
        // RTLD_LAZY: связи резолвим лениво (порядок cudart→cudnn не строг);
        // RTLD_GLOBAL: символы NVIDIA-стека доступны последующим dlopen
        // провайдера. Повторный dlopen уже загруженного soname вернёт тот
        // же хендл — идемпотентно.
        // SAFETY: dlopen чужого .so по определению unsafe; путь — из
        // манифеста, записанного нашей установкой.
        match unsafe {
            libloading::os::unix::Library::open(
                Some(path),
                libloading::os::unix::RTLD_LAZY | libloading::os::unix::RTLD_GLOBAL,
            )
        } {
            // Leak: Library выгружает при Drop — mem::forget отменяет выгрузку.
            Ok(lib) => {
                std::mem::forget(lib);
                Ok(())
            }
            Err(e) => Err(e.to_string()),
        }
    }
}

/// Максимум проходов preload — с запасом для любой древесной топологии
/// зависимостей cuDNN (реальная глубина ≤ 3: adv/cnn → graph/heuristic → ops).
const MAX_PRELOAD_PASSES: usize = 6;

/// Multi-pass dlopen: в каждом проходе грузим каждый ещё не загруженный файл
/// списка; успешные вычёркиваются; проходы повторяются, пока есть прогресс
/// (макс [`MAX_PRELOAD_PASSES`]). Так резолвится ЛЮБАЯ топология NEEDED
/// cuDNN (adv → ops+graph и т.п.): к очередному проходу зависимости уже
/// в процессе, и dlopen по полному пути находит их по загруженным soname.
/// Окончательные неудачи — один лог на файл (последняя ошибка), не фатал.
/// Возвращает число реально загруженных файлов.
fn preload_multipass(files: &[PathBuf], loader: &dyn LibLoader, sink: &StderrSink) -> usize {
    // pending: (путь, последняя ошибка dlopen — для финального лога).
    let mut pending: Vec<(PathBuf, String)> =
        files.iter().map(|p| (p.clone(), String::new())).collect();
    let mut loaded = 0usize;

    for _pass in 0..MAX_PRELOAD_PASSES {
        let mut next: Vec<(PathBuf, String)> = Vec::new();
        let mut progressed = false;
        for (path, _) in &pending {
            match loader.open(path) {
                Ok(()) => {
                    loaded += 1;
                    progressed = true;
                }
                Err(err) => next.push((path.clone(), err)),
            }
        }
        // Всё вычеркнуто или ни одного успеха за проход — дальше смысла нет.
        let done = next.is_empty() || !progressed;
        pending = next;
        if done {
            break;
        }
    }

    for (path, err) in &pending {
        sink(&format!(
            "[engine] CUDA preload: не удалось загрузить {}: {err}",
            path.display()
        ));
    }
    loaded
}

/// Заглушка драйвера CUDA: имя файла начинается с `libcuda.so`
/// (`libcuda.so`, `libcuda.so.1`, …). Наш каталог не грузит такие файлы
/// НИКОГДА (см. модульную доку: SONAME заглушки перехватил бы настоящий
/// драйвер). `libcudart.so*`, `libnvblas.so*` и прочие начинаются иначе —
/// фильтр их не задевает (nvblas и bare-копии отсекаются отдельным правилом
/// в [`preload_manifest_libs`]).
fn is_cuda_driver_stub(file_name: &str) -> bool {
    file_name.starts_with("libcuda.so")
}

/// Читает манифест установки, отбирает существующие файлы (отсутствующие —
/// лог-пропуск, не фатал) и грузит их multi-pass ([`preload_multipass`]).
/// НЕ попадают в загрузку никогда: заглушки драйвера `libcuda.so*`
/// ([`is_cuda_driver_stub`]) и bare/nvblas-копии (bare `lib<имя>.so` —
/// точный дубликат полной версии: dlopen даёт ВТОРОЙ инстанс cuBLAS →
/// сегфолт; `libnvblas.so*` — интерпосер, провайдеру не нужен; см.
/// модульную доку). Если такие были в манифесте — в `sink` уходит ровно
/// одна строка-пропуск на категорию (заглушка / bare+nvblas).
///
/// # Errors
/// Строка: манифест отсутствует или не читается.
fn preload_manifest_libs(
    dir: &Path,
    loader: &dyn LibLoader,
    sink: &StderrSink,
) -> Result<usize, String> {
    let manifest = crate::install::Manifest::read(dir).map_err(|e| e.to_string())?;
    let mut files = Vec::new();
    let mut stub_skipped = false;
    let mut bare_skipped = false;
    for component in &manifest.components {
        for file in &component.files {
            // Фильтр по ИМЕНИ до проверки существования: заглушка не грузится
            // даже если лежит на диске (SONAME заглушки = libcuda.so.1 —
            // перехватил бы настоящий драйвер; см. is_cuda_driver_stub).
            let name = Path::new(&file.path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            if is_cuda_driver_stub(name) {
                stub_skipped = true;
                continue;
            }
            // Bare-копия (lib<имя>.so ровно) — точный дубликат полной версии:
            // dlopen по её пути регистрирует soname ПОД ЕЁ ИМЕНЕМ → второй
            // инстанс cuBLAS → двойное глобальное состояние → сегфолт.
            // nvblas — интерпосер, провайдеру не нужен. Лечение СУЩЕСТВУЮЩИХ
            // установок: у них bare-файлы уже на диске и в манифесте (новый
            // установщик их больше не кладёт).
            if crate::install::is_bare_soname_name(name) || crate::install::is_nvblas_name(name) {
                bare_skipped = true;
                continue;
            }
            let full = dir.join(&file.path);
            if full.is_file() {
                files.push(full);
            } else {
                sink(&format!(
                    "[engine] CUDA preload: файла нет, пропуск: {}",
                    full.display()
                ));
            }
        }
    }
    if stub_skipped {
        sink("[engine] CUDA preload: libcuda.so пропущен — используется драйвер системы");
    }
    if bare_skipped {
        sink("[engine] CUDA preload: bare/nvblas-копии пропущены (предохранитель двойной загрузки cuBLAS)");
    }
    Ok(preload_multipass(&files, loader, sink))
}

/// Загружает (dlopen) каждую библиотеку из манифеста установки по ПОЛНОМУ
/// пути (multi-pass — см. [`preload_multipass`]). Хендлы намеренно
/// «протекают» (`std::mem::forget` в [`SystemLibLoader`]): libloading
/// выгружает при Drop, а нам нужно держать библиотеки живыми до конца
/// процесса — выгрузка при живой сессии = use-after-free.
///
/// # Errors
/// Строка: манифест отсутствует или не читается.
pub fn preload_cuda_libs(dir: &Path, sink: &StderrSink) -> Result<usize, String> {
    preload_manifest_libs(dir, &SystemLibLoader, sink)
}

impl OrtSession {
    /// Строит сессию из ONNX-файла с выбранным EP.
    ///
    /// Для [`Ep::Cuda`] перед регистрацией провайдера выполняется preload
    /// библиотек из `~/.local/share/hexastem/cuda12` (если манифест есть и
    /// `HEXASTEM_NO_PRELOAD=1` не выставлен) — preload НЕ фатален: любая его
    /// неудача только логируется. Диагностика preload — в `sink`
    /// (TUI: канальный журнал, не терминал; CLI: eprintln-дефолт).
    ///
    /// # Errors
    /// [`AppError::OrtRuntime`]: библиотека не найдена или не инициализирована.
    /// [`AppError::Dsp`]: сбой регистрации EP или загрузки модели
    /// (для CUDA — ошибка НЕ маскируется фолбэком на CPU).
    pub fn new(model_path: &Path, ep: Ep, sink: &StderrSink) -> Result<Self, AppError> {
        // До init: без dylib ort паникует лениво при первом вызове API.
        let override_path = std::env::var("ORT_DYLIB_PATH").ok();
        let (dylib, explicit) =
            dylib_path(override_path.as_deref(), crate::paths::exe_dir().as_deref())?;
        if !dylib.is_file() {
            return Err(if explicit {
                AppError::OrtRuntime(format!(
                    "ORT_DYLIB_PATH указывает не на файл: {}",
                    dylib.display()
                ))
            } else {
                AppError::OrtRuntime(format!(
                    "{} не найден рядом с исполняемым файлом: задай ORT_DYLIB_PATH \
                     (dylib ONNX Runtime нужна и для CPU, и для CUDA EP)",
                    crate::paths::ORT_REL
                ))
            });
        }

        let env = ort_env(&dylib)?;

        let builder = match ep {
            Ep::Cuda { device_id } => {
                // Preload ДО первого обращения к провайдеру: soname'ы из нашей
                // установки должны быть уже в памяти, когда провайдер начнёт
                // резолвить свои NEEDED. Логи — в тот же sink, что и вся
                // диагностика движка (TUI — канал, не терминал).
                maybe_preload_installed_cuda(sink);
                // SameAsRequested: арена без удвоений (пик VRAM предсказуем);
                // Heuristic: cudnn без бенчмарка всех алгоритмов (лишний VRAM).
                let cuda = ort::ep::CUDA::default()
                    .with_device_id(device_id)
                    .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
                    .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic)
                    .build()
                    .error_on_failure();
                ort::session::Session::builder(env)
                    .map_err(ort_err)?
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

        // Синхронный run заимствует оба спектра, без двух копий на каждый чанк.
        let t_real =
            ort::value::TensorRef::from_array_view((SHAPE_IN, spec_real)).map_err(ort_err)?;
        let t_imag =
            ort::value::TensorRef::from_array_view((SHAPE_IN, spec_imag)).map_err(ort_err)?;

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

/// Чистая резолюция dylib ONNX Runtime. Непустой явный `ORT_DYLIB_PATH`
/// имеет приоритет (путь возвращается как есть — существование файла
/// проверяет вызывающий); иначе ищем `libonnxruntime.so` рядом с
/// исполняемым файлом (установка/крейт), а не в текущем каталоге.
/// Пустая строка = не задано (ort при пустом значении тихо ищет дефолтное
/// имя и паникует позже). Второй элемент — признак явного override.
pub(crate) fn dylib_path(
    explicit: Option<&str>,
    exe_dir: Option<&Path>,
) -> Result<(PathBuf, bool), AppError> {
    if let Some(path) = explicit.filter(|p| !p.is_empty()) {
        return Ok((PathBuf::from(path), true));
    }
    match exe_dir.and_then(|dir| crate::paths::find_exe_relative(dir, crate::paths::ORT_REL)) {
        Some(path) => Ok((path, false)),
        None => Err(AppError::OrtRuntime(
            "libonnxruntime.so не найден рядом с исполняемым файлом: задай \
             ORT_DYLIB_PATH (dylib ONNX Runtime ≥ 1.31 нужна и для CPU, и для CUDA EP)"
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
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::*;

    #[test]
    fn dylib_path_without_override_or_exe_dir_is_error_with_hint_no_fallback_wording() {
        let err = dylib_path(None, None).unwrap_err();
        assert!(matches!(err, AppError::OrtRuntime(_)));
        let msg = err.to_string();
        assert!(msg.contains("ORT_DYLIB_PATH"), "{msg}");
        assert!(
            !msg.to_lowercase().contains("fallback"),
            "нехватка ORT — не CUDA-fallback: {msg}"
        );
    }

    #[test]
    fn dylib_path_empty_override_behaves_as_unset() {
        // ort трактует пустую строку как «не задано» — повторяем поведение.
        let err = dylib_path(Some(""), None).unwrap_err();
        assert!(matches!(err, AppError::OrtRuntime(_)));
    }

    #[test]
    fn dylib_path_explicit_override_is_kept_and_flagged() {
        let (path, explicit) = dylib_path(Some("/opt/ort/libonnxruntime.so"), None).unwrap();
        assert_eq!(path, PathBuf::from("/opt/ort/libonnxruntime.so"));
        assert!(explicit);
    }

    #[test]
    fn dylib_path_resolves_exe_relative_resource() {
        let root = std::env::temp_dir().join(format!("hexastem_dy_{}_res", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let file = root.join(crate::paths::ORT_REL);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, b"ort").unwrap();

        let (path, explicit) = dylib_path(None, Some(&root)).unwrap();

        assert!(!explicit);
        assert_eq!(path, file);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn dylib_path_walks_up_from_bin_dir() {
        let root = std::env::temp_dir().join(format!("hexastem_dy_{}_bin", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let file = root.join(crate::paths::ORT_REL);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, b"ort").unwrap();
        let bin = root.join("bin");
        std::fs::create_dir_all(&bin).unwrap();

        let (path, _) = dylib_path(None, Some(&bin)).unwrap();

        assert_eq!(path, file);
        std::fs::remove_dir_all(&root).unwrap();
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

    /// Тихий приёмник: тестам содержимое строк не нужно (или собирается явно).
    fn quiet_sink() -> StderrSink {
        Arc::new(|_| {})
    }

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
        let err = preload_cuda_libs(&dir, &quiet_sink()).unwrap_err();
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

        let loaded = preload_cuda_libs(&dir, &quiet_sink()).unwrap();
        assert_eq!(loaded, 1);
        // Повторный dlopen того же файла — тот же хендл, безопасно и всё ещё Ok(1).
        let again = preload_cuda_libs(&dir, &quiet_sink()).unwrap();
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
        // Файл отсутствует → пропуск с логом В SINK (не eprintln), а не Err.
        let lines: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let collector = Arc::clone(&lines);
        let sink: StderrSink = Arc::new(move |line: &str| {
            collector.lock().expect("sink mutex").push(line.to_string());
        });
        assert_eq!(preload_cuda_libs(&dir, &sink).unwrap(), 0);
        let got = lines.lock().expect("sink mutex");
        assert!(
            got.iter()
                .any(|l| l.contains("CUDA preload") && l.contains("файла нет")),
            "пропуск отсутствующего файла — в sink, реально: {got:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preload_skips_cuda_driver_stub_with_single_sink_line() {
        // Фикстура-установка содержит заглушку libcuda.so.1 (SONAME
        // настоящего драйвера!) + обычную библиотеку. Заглушка НЕ открывается
        // даже на попытку dlopen, остальные грузятся, в sink — ровно одна
        // строка-пропуск (боевой кейс: ORT получал «CUDA driver is a stub
        // library» вместо драйвера).
        let (dir, f) = fake_install("stub", &["libcuda.so.1", "libcudart.so.12"]);
        let loader = FakeLoader::new();
        let lines: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let collector = Arc::clone(&lines);
        let sink: StderrSink = Arc::new(move |line: &str| {
            collector.lock().expect("sink mutex").push(line.to_string());
        });
        let loaded = preload_manifest_libs(&dir, &loader, &sink).unwrap();
        assert_eq!(loaded, 1, "заглушка не считается загруженной");
        assert!(!loader.is_loaded(&f[0]), "libcuda.so.1 не открыт");
        assert!(loader.is_loaded(&f[1]), "обычная библиотека загружена");
        assert_eq!(loader.attempts(), 1, "заглушка даже не пыталась открыться");
        let got = lines.lock().expect("sink mutex");
        let skips: Vec<&String> = got.iter().filter(|l| l.contains("пропущен")).collect();
        assert_eq!(
            skips.len(),
            1,
            "ровно одна строка-пропуск, реально: {got:?}"
        );
        assert!(
            skips[0].contains("libcuda.so пропущен") && skips[0].contains("драйвер системы"),
            "текст пропуска: {}",
            skips[0]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preload_skips_bare_and_nvblas_with_single_sink_line() {
        // Боевой диагноз (финал): в манифесте СУЩЕСТВУЮЩЕЙ установки есть
        // bare libcublas.so (точная копия полной версии) и nvblas. dlopen
        // bare-копии = второй инстанс cuBLAS = сегфолт, поэтому bare/nvblas
        // не открываются НИ РАЗУ (ноль попыток), версионированная загружается,
        // в sink — ровно одна суммарная строка-пропуск.
        let (dir, f) = fake_install(
            "bare",
            &[
                "libcublas.so",
                "libcublas.so.12.6.4.1",
                "libnvblas.so.12.6.4.1",
            ],
        );
        let loader = FakeLoader::new();
        let lines: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let collector = Arc::clone(&lines);
        let sink: StderrSink = Arc::new(move |line: &str| {
            collector.lock().expect("sink mutex").push(line.to_string());
        });
        let loaded = preload_manifest_libs(&dir, &loader, &sink).unwrap();
        assert_eq!(loaded, 1, "загружена только версионированная");
        assert!(!loader.is_loaded(&f[0]), "bare libcublas.so не открыт");
        assert!(!loader.is_loaded(&f[2]), "nvblas не открыт");
        assert!(
            loader.is_loaded(&f[1]),
            "версионированная libcublas.so.12.6.4.1 загружена"
        );
        assert_eq!(loader.attempts(), 1, "попыток открыть bare/nvblas — ноль");
        let got = lines.lock().expect("sink mutex");
        let skips: Vec<&String> = got.iter().filter(|l| l.contains("пропущены")).collect();
        assert_eq!(
            skips.len(),
            1,
            "ровно одна суммарная строка, реально: {got:?}"
        );
        assert!(
            skips[0].contains("bare/nvblas-копии пропущены"),
            "текст пропуска: {}",
            skips[0]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- multi-pass preload (фейковый loader) ------------------------------------

    /// Фейковый загрузчик: имитирует NEEDED-резолв реального dlopen — файл
    /// «открывается», только если все его зависимости уже загружены (в любом
    /// из предыдущих проходов ИЛИ ранее в текущем — как реальный dlopen
    /// по полному пути резолвит NEEDED на загруженные soname).
    struct FakeLoader {
        /// deps[путь] = список путей-зависимостей (NEEDED).
        deps: HashMap<PathBuf, Vec<PathBuf>>,
        /// Пути, которые никогда не открываются (битый ELF).
        broken: HashSet<PathBuf>,
        /// Успешно загруженные («в процессе»).
        loaded: Mutex<HashSet<PathBuf>>,
        /// Число попыток open — подсчёт проходов в тестах.
        attempts: AtomicUsize,
    }

    impl FakeLoader {
        fn new() -> Self {
            Self {
                deps: HashMap::new(),
                broken: HashSet::new(),
                loaded: Mutex::new(HashSet::new()),
                attempts: AtomicUsize::new(0),
            }
        }

        /// Файл `path` требует зависимости `needs` (NEEDED).
        fn needs(mut self, path: &Path, needs: &[&Path]) -> Self {
            self.deps.insert(
                path.to_path_buf(),
                needs.iter().map(|p| p.to_path_buf()).collect(),
            );
            self
        }

        /// Файл битый — open всегда отказывает.
        fn broken(mut self, path: &Path) -> Self {
            self.broken.insert(path.to_path_buf());
            self
        }

        fn is_loaded(&self, path: &Path) -> bool {
            self.loaded.lock().expect("loaded lock").contains(path)
        }

        fn attempts(&self) -> usize {
            self.attempts.load(Ordering::SeqCst)
        }
    }

    impl LibLoader for FakeLoader {
        fn open(&self, path: &Path) -> Result<(), String> {
            self.attempts.fetch_add(1, Ordering::SeqCst);
            if self.broken.contains(path) {
                return Err(format!("dlopen failed: {path:?} (битый ELF)"));
            }
            let mut in_process = self.loaded.lock().expect("loaded lock");
            if let Some(needs) = self.deps.get(path) {
                for dep in needs {
                    if !in_process.contains(dep) {
                        return Err(format!(
                            "dlopen failed: {} требует {}, но он ещё не в процессе",
                            path.display(),
                            dep.display()
                        ));
                    }
                }
            }
            in_process.insert(path.to_path_buf());
            Ok(())
        }
    }

    /// Мини-«установка» для фейкового загрузчика: manifest.toml + файлы-
    /// заглушки (содержимое не важно — фейк fs не читает). Возвращает
    /// (директория, полные пути В ПОРЯДКЕ манифеста).
    fn fake_install(tag: &str, paths: &[&str]) -> (PathBuf, Vec<PathBuf>) {
        let dir = std::env::temp_dir().join(format!("hexastem_mp_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut full = Vec::with_capacity(paths.len());
        let mut files = Vec::with_capacity(paths.len());
        for rel in paths {
            let path = dir.join(rel);
            std::fs::write(&path, b"fake elf").unwrap();
            full.push(path);
            files.push(crate::install::ManifestFile {
                path: rel.to_string(),
                size: 0,
            });
        }
        crate::install::Manifest {
            install: crate::install::ManifestMeta {
                installed_unix: 0,
                total_bytes: 0,
                installer_version: "test".to_string(),
            },
            components: vec![crate::install::ManifestComponent {
                name: "fake".to_string(),
                version: "0".to_string(),
                url: String::new(),
                sha256: None,
                size: 0,
                files,
            }],
        }
        .write(&dir)
        .unwrap();
        (dir, full)
    }

    #[test]
    fn multipass_resolves_reverse_dependency_order() {
        // Цепочка ПРОТИВ порядка манифеста: b→a2→a1, причём манифест
        // перечисляет их в обратном порядке (b первым). Одиночный проход
        // падал бы (боевой кейс cuDNN adv→ops+graph); multi-pass за три
        // прохода загружает всё.
        let (dir, f) = fake_install("chain", &["b.so", "a2.so", "a1.so"]);
        let loader = FakeLoader::new()
            .needs(&f[0], &[&f[1]])
            .needs(&f[1], &[&f[2]]);
        let loaded = preload_manifest_libs(&dir, &loader, &quiet_sink()).unwrap();
        assert_eq!(loaded, 3, "вся цепочка загружена");
        assert!(
            f.iter().all(|p| loader.is_loaded(p)),
            "каждый файл «в процессе»"
        );
        // Попытки: 3 (проход 1) + 2 (проход 2) + 1 (проход 3) — каждый проход
        // продвигает минимум один файл, на четвёртом список пуст.
        assert_eq!(loader.attempts(), 6);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multipass_broken_file_stops_passes_others_loaded() {
        // Битый файл + зависимая цепочка против порядка манифеста: проходы
        // прекращаются, как только прогресса нет; цепочка загружена;
        // счётчик — только реально загруженные.
        let (dir, f) = fake_install("broken", &["broken.so", "b.so", "a2.so", "a1.so"]);
        let loader = FakeLoader::new()
            .broken(&f[0])
            .needs(&f[1], &[&f[2]])
            .needs(&f[2], &[&f[3]]);
        let loaded = preload_manifest_libs(&dir, &loader, &quiet_sink()).unwrap();
        assert_eq!(loaded, 3);
        assert!(!loader.is_loaded(&f[0]), "битый файл не загружен");
        assert!(
            f[1..].iter().all(|p| loader.is_loaded(p)),
            "остальные загружены"
        );
        // Попытки: 4 + 3 + 2 + 1 = 10; на пятом проходе только битый файл —
        // прогресса нет, стоп (максимум 6 и не нужен).
        assert_eq!(loader.attempts(), 10);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multipass_manifest_order_is_irrelevant() {
        // Один и тот же набор зависимостей в двух порядках манифеста —
        // результат одинаков: загружено всё.
        let (dir1, f1) = fake_install("order_ab", &["a1.so", "a2.so", "b.so"]);
        let (dir2, f2) = fake_install("order_ba", &["b.so", "a2.so", "a1.so"]);
        let loader1 = FakeLoader::new()
            .needs(&f1[2], &[&f1[1]])
            .needs(&f1[1], &[&f1[0]]);
        let loader2 = FakeLoader::new()
            .needs(&f2[0], &[&f2[1]])
            .needs(&f2[1], &[&f2[2]]);
        assert_eq!(
            preload_manifest_libs(&dir1, &loader1, &quiet_sink()).unwrap(),
            3
        );
        assert_eq!(
            preload_manifest_libs(&dir2, &loader2, &quiet_sink()).unwrap(),
            3
        );
        let _ = std::fs::remove_dir_all(&dir1);
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    fn multipass_failure_lines_go_to_sink_not_stderr() {
        // Окончательная неудача загрузки — строка в sink (TUI-журнал),
        // не eprintln поверх alt-screen.
        let (dir, f) = fake_install("sink", &["broken.so"]);
        let loader = FakeLoader::new().broken(&f[0]);
        let lines: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let collector = Arc::clone(&lines);
        let sink: StderrSink = Arc::new(move |line: &str| {
            collector.lock().expect("sink mutex").push(line.to_string());
        });
        let loaded = preload_manifest_libs(&dir, &loader, &sink).unwrap();
        assert_eq!(loaded, 0);
        let got = lines.lock().expect("sink mutex");
        assert!(
            got.iter()
                .any(|l| l.contains("CUDA preload") && l.contains("не удалось загрузить")),
            "ошибка preload — в sink, реально: {got:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
