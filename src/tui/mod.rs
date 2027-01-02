//! TUI-бинарник `hexastem_tui`: event loop, интеграция раннера и GPU,
//! композиция кадра (экран + попап старта).
//!
//! Потоки данных:
//! - ввод crossterm → поток-читатель → канал `AppEvent` (клавиши/paste);
//! - раннер (`runner::spawn`) и валидация попапа (spawn_blocking) → второй
//!   канал `AppEvent`;
//! - GPU-поллер (`gpu::spawn_poller`) → канал `GpuEvent` → `AppEvent::Gpu`.
//!
//! Все три источника мультиплексируются `tokio::select!` вместе с tick.
//!
//! Жизненный цикл прогона: Enter в попапе → локальные проверки → тяжёлая
//! валидация (листинг шары через реальный бэкенд, число аудиофайлов)
//! → повторный Enter подтверждает старт → [`runner::spawn`] с
//! `SmbClient`+`NativeEngine` (или `LocalFs` в local mode) + GPU-поллер;
//! `BatchFinished` → State::Finished; retry'и из экрана Finished живут, пока
//! пользователь не уйдёт с него (shutdown) или не выйдет из TUI — итог серии
//! ([`runner::exit_code`]) становится кодом завершения процесса.
//!
//! Bracketed paste и захват мыши: `Enable*` при старте, `Disable*` — при
//! любом выходе, включая панику (panic hook цепочкой поверх хука ratatui).

pub mod app;
pub mod devices;
pub mod event;
pub mod gpu;
pub mod i18n;
pub mod log;
pub mod pathmode;
pub mod persist;
pub mod popup;
pub mod runner;
pub mod sysinstall;
pub mod theme;
pub mod widgets;

use std::io::{self};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, KeyCode,
    MouseButton, MouseEvent, MouseEventKind,
};
use crossterm::ExecutableCommand;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::Line;
use ratatui::widgets::Paragraph;
use ratatui::{DefaultTerminal, Frame};
use tokio::sync::mpsc::{self, UnboundedSender};
use tokio::task::{JoinHandle, JoinSet};

use crate::config::default_onnx_model;
use crate::engine::device::DevicePlan;
use crate::engine::native::NativeEngine;
use crate::error::AppError;
use crate::install;
use crate::local_fs::LocalFs;
use crate::pipeline::{EngineOps, SmbOps};
use crate::smb::SmbClient;
use crate::tui::event::{
    spawn_input_thread, AppEvent, BatchOutcome, InstallFailure, InstallSummary, RunSpec, Stage,
};
use crate::tui::gpu::GpuEvent;
use crate::tui::i18n::{tr, Lang, StrTable};
use crate::tui::persist::TuiSettings;
use crate::tui::runner::{RunnerHandle, RunnerOptions};
use crate::tui::theme::Theme;
use crate::tui::widgets::{
    CurrentFileView, FileBadge, FileRowView, FooterView, HeaderView, InstallPanelView,
    InstallPhaseUi, ScreenView, WaveformView,
};

use app::{App, FileOutcome, FileView, InstallPhase, State};

/// Минимально поддерживаемый размер терминала.
pub const MIN_WIDTH: u16 = 80;
pub const MIN_HEIGHT: u16 = 24;
/// Период tick-событий event loop.
const TICK_MILLIS: u64 = 250;
/// Формат стемов и расширение для resume-плана (как у CLI по умолчанию).
const OUTPUT_FORMAT: &str = "flac";
/// Число RMS-интервалов с запасом для широких терминалов и ресайза.
const ENVELOPE_COLUMNS: usize = 200;
/// Кооперативная пауза при включённой паузе (применяется на границе файлов).
const PAUSE_WHEN_PAUSED: Duration = Duration::from_secs(30);

/// Настройки прогона выбираются внутри TUI.
#[derive(Debug, clap::Parser)]
#[command(
    name = "hexastem_tui",
    bin_name = "hexastem_tui",
    version,
    about = "Choose an audio file or folder and separate it into six FLAC stems in the terminal"
)]
pub struct TuiArgs {}

/// Точка входа TUI: `init → event loop → restore`, возвращает код выхода
/// последнего прогона (`runner::exit_code`; 0 — прогонов не было).
///
/// Panic-safe: `ratatui::init` ставит panic hook, восстанавливающий
/// терминал; поверх него цепочкой ставится hook, гасящий bracketed paste.
pub async fn run() -> io::Result<i32> {
    let terminal = ratatui::init();
    wrap_panic_hook_with_paste_restore();
    let paste_enabled = enable_bracketed_paste().is_ok();
    let mouse_enabled = enable_mouse_capture().is_ok();
    let result = event_loop(terminal).await;
    ratatui::restore();
    if paste_enabled {
        let _ = disable_bracketed_paste();
    }
    if mouse_enabled {
        let _ = disable_mouse_capture();
    }
    result
}

/// Основной цикл: отрисовать кадр → ждать событие (ввод/внутренние/GPU/tick)
/// → обновить App → синхронизировать флаги управления с раннером.
///
/// Выход: quit по клавише либо закрытие канала ввода (читатель умер).
async fn event_loop(mut terminal: DefaultTerminal) -> io::Result<i32> {
    let (tx_input, mut rx_input) = mpsc::unbounded_channel::<AppEvent>();
    spawn_input_thread(tx_input);
    let (tx_events, mut rx_events) = mpsc::unbounded_channel::<AppEvent>();
    let (tx_gpu, mut rx_gpu) = mpsc::unbounded_channel::<GpuEvent>();
    let mut tick = tokio::time::interval(Duration::from_millis(TICK_MILLIS));
    let mut app = App::new();
    // Язык интерфейса — из пресета (tui.toml); отсутствие файла = дефолт Ru.
    // Тема: пресет → Noctalia → kitty → палитра терминала.
    let settings = persist::load();
    app.set_lang(settings.lang());
    let mut theme = theme::resolve_initial(&settings);
    app.set_theme_index(theme::index_of(theme.name).unwrap_or(0));
    let mut run: Option<ActiveRun> = None;
    let mut scans = JoinSet::new();
    let mut starts = JoinSet::new();
    let mut popup_open = false;
    let mut quit = false;
    // Флаг отмены активной установки CUDA (Esc в прогрессе): живёт ровно
    // одну установку — фазы guard'ятся в App, второй одновременно не бывает.
    let mut install_cancel: Option<Arc<AtomicBool>> = None;

    while !quit {
        terminal.draw(|frame| draw(frame, &app, &theme))?;
        tokio::select! {
            maybe_event = rx_input.recv() => match maybe_event {
                // Мышь маршрутизируется по зонам кадра: App геометрии не знает.
                Some(AppEvent::Mouse(mouse)) => {
                    handle_mouse(&mut app, mouse, terminal.size()?.into())
                }
                Some(event) => app.handle(&event),
                None => quit = true, // читатель умер — завершаемся чисто
            },
            maybe_event = rx_events.recv() => if let Some(event) = maybe_event {
                apply_event(&mut app, &event);
            },
            maybe_gpu = rx_gpu.recv() => if let Some(event) = maybe_gpu {
                app.handle(&AppEvent::Gpu(event));
            },
            Some(scanned) = scans.join_next() => match scanned.unwrap_or_else(|err| Err(err.to_string())) {
                Ok(cards) => app.set_gpu_options(cards),
                Err(err) => {
                    app.set_gpu_options(Vec::new());
                    log_event(&mut app, &AppEvent::EngineLog { line: format!("[device] {err}") });
                }
            },
            Some(prepared) = starts.join_next() => match prepared {
                Ok((spec, single_file, plan)) => {
                    run = start_run(&spec, single_file, plan, tx_events.clone(), tx_gpu.clone());
                    if run.is_some() {
                        let _ = persist::save(&settings_of_spec(&spec, app.lang(), theme.name));
                    }
                }
                Err(err) => apply_event(&mut app, &AppEvent::RunFailed { error: format!("[device] {err}") }),
            },
            _ = tick.tick() => app.handle(&AppEvent::Tick),
        }
        // Попап открыт только что перешедшему в Config: преффилл из пресета,
        // плюс путь из paste вне попапа (SMB/GVFS → поля, иначе Remote dir).
        if app.state() == State::Config && !popup_open {
            popup_open = true;
            app.open_config(persist::load());
            scans.spawn(gpu::scan_menu());
            if let Some(dir) = app.take_paste_prefill() {
                app.prefill_remote_dir(&dir);
            }
        }
        if popup_open && app.state() != State::Config {
            popup_open = false;
            scans.shutdown().await;
        }
        if app.cancel_requested() && !starts.is_empty() {
            starts.shutdown().await;
            apply_event(
                &mut app,
                &AppEvent::RunFailed {
                    error: "[device] cancelled by user".into(),
                },
            );
        }
        // Уход с экрана Finished (в Idle/Config) гасит серию retry'ев
        // прежнего прогона; в Running run — сам активный прогон.
        if matches!(app.state(), State::Idle | State::Config) {
            if let Some(active) = run.take() {
                discard_run(active);
            }
        }
        sync_run_controls(&mut app, run.as_ref());
        // Переключение языка (`l`): мгновенная перерисовка происходит сама
        // (кадр на каждой итерации), выбор сохраняем в пресет.
        if app.take_lang_dirty() {
            let mut settings = persist::load();
            settings.lang = app.lang().label().to_string();
            let _ = persist::save(&settings);
        }
        // Переключение темы (`t`/`T`): мгновенная перерисовка происходит сама
        // (кадр на каждой итерации), выбор сохраняем в пресет.
        if app.take_theme_dirty() {
            theme = theme::at_index(app.theme_index());
            let mut settings = persist::load();
            settings.theme = Some(theme.name.to_string());
            let _ = persist::save(&settings);
        }
        // Рескан устройств (`r`/первый вход на таб): сбор — в spawn_blocking,
        // результат приходит событием DevicesScanned.
        if app.take_devices_rescan() {
            spawn_devices_scan(tx_events.clone());
        }
        // Установка CUDA (`i` на Devices): сбор плана (сеть) → попап;
        // подтверждение → spawn_blocking-скачивание с прогрессом и отменой.
        if app.take_install_plan_request() {
            spawn_install_plan(tx_events.clone());
        }
        if let Some(plan) = app.take_install_confirm() {
            let cancelled = Arc::new(AtomicBool::new(false));
            install_cancel = Some(Arc::clone(&cancelled));
            spawn_install(plan, cancelled, tx_events.clone());
        }
        if app.take_install_cancel() {
            if let Some(flag) = install_cancel.as_ref() {
                flag.store(true, Ordering::Relaxed);
            }
        }
        // Старт-страж: запрос старта учитывается только вне прогона
        // (App::on_key уже не пускает 's'/Enter в Running — двойная защита).
        if app.state() == State::Config {
            if let Some(spec) = app.take_start_request() {
                spawn_validation(spec, app.lang(), tx_events.clone());
            }
        }
        // Во время опроса драйвера цикл продолжает принимать ввод и отмену.
        if let Some(spec) = app.take_confirmed_start() {
            starts.spawn(prepare_run(spec, tx_events.clone()));
        }
        quit |= app.should_quit();
    }
    Ok(finish_run(run.take()).await)
}

/// Активный прогон: ручка раннера + хэндл GPU-поллера.
struct ActiveRun {
    handle: RunnerHandle,
    gpu: Option<JoinHandle<()>>,
}

/// Единая точка применения события (путь внутреннего канала event loop'а):
/// обновление App + журнал. Публично для интеграционных тестов — мок-прогон
/// гонит события через ту же пару вызовов, что и живой цикл.
pub fn apply_event(app: &mut App, event: &AppEvent) {
    app.handle(event);
    log_event(app, event);
}

/// Единая точка журналирования: события пайплайна (стадии/ошибки/итог/дедуп)
/// дописываются в кольцевой буфер таба Log. GPU-сэмплы и покадровый прогресс
/// не журналируем (шум).
fn log_event(app: &mut App, event: &AppEvent) {
    let time = log::format_hhmmss(log::now_unix_secs());
    for message in event_log_messages(event, tr(app.lang())) {
        app.log_mut().push(time.clone(), message);
    }
}

/// Сообщения журнала для события (пусто — событие не журналируется).
/// Текст — на языке интерфейса в момент события (исторические записи
/// не переписываются задним числом при переключении `l`).
fn event_log_messages(event: &AppEvent, table: &StrTable) -> Vec<String> {
    match event {
        AppEvent::RunStarted { plan } if plan.is_empty() => vec![table.empty_plan_hint.into()],
        AppEvent::RunStarted { plan } => vec![(table.run_started)(plan.pending.len())],
        AppEvent::RunFailed { error } => vec![(table.run_failed)(error)],
        AppEvent::ValidationFinished {
            error: Some(error), ..
        } => {
            vec![format!("{} валидация: {error}", table.error_log_prefix)]
        }
        AppEvent::FileStage { name, stage } => {
            vec![format!("{name}: {}", stage_label(*stage, table))]
        }
        AppEvent::FileStems { .. } => Vec::new(),
        AppEvent::FileDone { name } => vec![(table.file_done_log)(name)],
        AppEvent::FileFailed { name, error } => {
            vec![format!("{} {name}: {error}", table.error_log_prefix)]
        }
        AppEvent::FileDuplicate { name } => vec![(table.file_duplicate_log)(name)],
        AppEvent::DuplicatesKnown { names } => {
            vec![(table.dups_known_log)(&names.join(", "))]
        }
        // Строки `[engine]` (прогресс/сводка движка) — как есть в таб Log.
        AppEvent::EngineLog { line } => vec![line.clone()],
        AppEvent::BatchFinished { outcome } => batch_log_messages(outcome, table),
        // Установка CUDA: успех — итоговая строка, ошибка — с префиксом,
        // отмена пользователем — без журнального шума (видна в панели).
        AppEvent::InstallDone { outcome: Ok(_) } => {
            vec![table.install_done_notice.to_string()]
        }
        AppEvent::InstallDone {
            outcome: Err(InstallFailure::Failed(error)),
        } => {
            vec![format!(
                "{} установка CUDA: {error}",
                table.error_log_prefix
            )]
        }
        AppEvent::InstallDone {
            outcome: Err(InstallFailure::Cancelled),
        } => Vec::new(),
        _ => Vec::new(),
    }
}

/// Итог батча + решения дедупа с причинами (текст причин — widgets::keeper_reason_label).
fn batch_log_messages(outcome: &BatchOutcome, table: &StrTable) -> Vec<String> {
    let elapsed = widgets::format_mmss(outcome.elapsed.as_secs_f64());
    let mut messages = vec![(table.batch_summary_log)(
        outcome.ok,
        outcome.failed,
        outcome.dedup.pairs.len(),
        &elapsed,
    )];
    // Итоговая ошибка содержит также место сохранения FLAC после сбоя отправки.
    for result in &outcome.results {
        if let Some(error) = &result.error {
            messages.push(format!(
                "{} {}: {error}",
                table.error_log_prefix, result.name
            ));
        }
    }
    for pair in &outcome.dedup.pairs {
        let reason = widgets::keeper_reason_label(&pair.reason, table);
        messages.push((table.dup_pair_log)(&pair.duplicate, &pair.kept, &reason));
    }
    if !outcome.dedup.unparseable.is_empty() {
        let names = outcome.dedup.unparseable.join(", ");
        messages.push((table.unparseable_note)(&names));
    }
    messages
}

/// Управление активным прогоном по флагам App (cancel/pause/retry).
fn sync_run_controls(app: &mut App, run: Option<&ActiveRun>) {
    let Some(active) = run else {
        return;
    };
    if app.cancel_requested() {
        active.handle.cancel();
    }
    // Форс-отмена: убить движок немедленно (текущий файл без
    // rename — resume); раннер завершится ошибкой, finish не зависнет.
    if app.take_force_kill() {
        active.handle.force_kill();
    }
    active
        .handle
        .set_pause(app.paused().then_some(PAUSE_WHEN_PAUSED));
    for name in app.take_retry_requests() {
        active.handle.request_retry(name);
    }
}

async fn prepare_run(
    (spec, single_file): (RunSpec, bool),
    events: UnboundedSender<AppEvent>,
) -> (RunSpec, bool, Result<DevicePlan, String>) {
    let plan = gpu::plan_for(&spec.device, |line| {
        let _ = events.send(AppEvent::EngineLog { line: line.into() });
    })
    .await;
    (spec, single_file, plan)
}

/// Для файла стемы и CONVERTED_* размещаются рядом с ним, не в рабочей папке.
fn input_dir(source: &Path, single_file: bool) -> &Path {
    if single_file {
        source
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    } else {
        source
    }
}

/// Бэкенды и поллер создаём только после успешного выбора устройства.
fn start_run(
    spec: &RunSpec,
    single_file: bool,
    plan: Result<DevicePlan, String>,
    tx_events: UnboundedSender<AppEvent>,
    tx_gpu: UnboundedSender<GpuEvent>,
) -> Option<ActiveRun> {
    let smb: Arc<dyn SmbOps + Send + Sync> = if spec.local_mode {
        Arc::new(LocalFs)
    } else {
        Arc::new(SmbClient::new(spec.host.clone(), spec.share.clone(), None))
    };
    let tx_log = tx_events.clone();
    let log = move |line: &str| {
        let _ = tx_log.send(AppEvent::EngineLog { line: line.into() });
    };
    let plan = match plan {
        Ok(plan) => plan,
        Err(reason) => {
            let _ = tx_events.send(AppEvent::RunFailed {
                error: format!("[device] {reason}"),
            });
            return None;
        }
    };
    let gpu = match &plan {
        DevicePlan::Cuda { gpu, .. } => Some(gpu::spawn_poller_for(tx_gpu, Some(gpu.uuid.clone()))),
        DevicePlan::Cpu => None,
    };
    let engine: Arc<dyn EngineOps + Send + Sync> = Arc::new(
        NativeEngine::from_plan(&default_onnx_model(), plan)
            .with_file_progress()
            .with_normalization(spec.normalize)
            .on_stderr(Box::new(log)),
    );
    let deps = runner::RunnerDeps { smb, engine };
    let opts = RunnerOptions {
        remote_dir: input_dir(&spec.remote_dir, single_file).to_path_buf(),
        only_file: single_file.then(|| {
            spec.remote_dir
                .file_name()
                .expect("validated file")
                .to_string_lossy()
                .into_owned()
        }),
        local_dir: spec.local_dir.clone(),
        stem_ext: OUTPUT_FORMAT.to_string(),
        dedup: spec.dedup,
        pause_between_files: None,
        envelope_columns: ENVELOPE_COLUMNS,
    };
    let handle = runner::spawn(deps, opts, tx_events);
    Some(ActiveRun { handle, gpu })
}

/// Погасить серию без ожидания итога (уход с экрана Finished, новый старт).
fn discard_run(active: ActiveRun) {
    active.handle.cancel();
    active.handle.shutdown();
    if let Some(gpu) = active.gpu {
        gpu.abort();
    }
}

/// Итог серии при выходе: shutdown → объединённый [`crate::pipeline::BatchResult`]
/// → exit-code. Ошибка (прогон не состоялся) — код 1.
async fn finish_run(run: Option<ActiveRun>) -> i32 {
    let Some(active) = run else {
        return 0;
    };
    active.handle.shutdown();
    if let Some(gpu) = active.gpu {
        gpu.abort();
    }
    match active.handle.finish().await {
        Ok(result) => runner::exit_code(&result),
        Err(_) => 1,
    }
}

/// Тяжёлая валидация полей попапа в spawn_blocking: локальная директория
/// существует/создаётся, удалённая листится реальным бэкендом (ошибка
/// NT_STATUS возвращается текстом — видна в попапе); при успехе считается
/// факт — сколько аудиофайлов в директории (нуль виден до старта).
fn spawn_validation(spec: RunSpec, lang: Lang, tx: UnboundedSender<AppEvent>) {
    tokio::spawn(async move {
        let outcome = tokio::task::spawn_blocking({
            let spec = spec.clone();
            let log = tx.clone();
            move || {
                let (count, single_file) = validate_source(&spec, lang)?;
                let available =
                    crate::local_fs::available_bytes(&spec.local_dir).map_err(|e| e.to_string())?;
                let _ = log.send(AppEvent::EngineLog {
                    line: format!(
                        "[preflight] {count} audio · work: {} MiB free",
                        available >> 20
                    ),
                });
                if count > 0 {
                    check_resources(
                        std::env::var("ORT_DYLIB_PATH").ok().as_deref(),
                        crate::paths::exe_dir().as_deref(),
                        &default_onnx_model(),
                        lang,
                    )?;
                    if spec.normalize && !crate::engine::loudness::meter_available() {
                        return Err(match lang {
                            Lang::Ru => "Для Авто нужен FFmpeg с ebur128. Установите его или выключите нормализацию.",
                            Lang::En => "Auto requires FFmpeg with ebur128. Install it or turn normalization off.",
                        }.into());
                    }
                }
                Ok((count, single_file))
            }
        })
        .await
        .unwrap_or_else(|err| Err(format!("validation task crashed: {err}")));
        let (error, wav_count, single_file) = match outcome {
            Ok((wav_count, single_file)) => (None, wav_count, single_file),
            Err(message) => (Some(message), 0, false),
        };
        let _ = tx.send(AppEvent::ValidationFinished {
            spec,
            error,
            wav_count,
            single_file,
        });
    });
}

/// Проверка файлов без загрузки модели или провайдеров в процессе TUI.
fn check_resources(
    ort: Option<&str>,
    exe: Option<&std::path::Path>,
    model: &std::path::Path,
    lang: Lang,
) -> Result<(), String> {
    let table = tr(lang);
    if !crate::engine::ort_session::dylib_path(ort, exe).is_ok_and(|(path, _)| path.is_file()) {
        return Err(table.err_missing_ort.into());
    }
    if !model.is_file() {
        return Err(table.err_missing_model.into());
    }
    Ok(())
}

/// Скан устройств для таба Devices: чтение /proc + вызовы nvidia-smi/ldconfig
/// не должны блокировать цикл событий — собираем в spawn_blocking. Результат —
/// событие `DevicesScanned` (dropped-приёмник — тихий дроп: приложение гаснет).
fn spawn_devices_scan(tx: UnboundedSender<AppEvent>) {
    tokio::spawn(async move {
        let cards = gpu::scan_menu().await.unwrap_or_else(|err| {
            let _ = tx.send(AppEvent::EngineLog {
                line: format!("[device] {err}"),
            });
            Vec::new()
        });
        let snapshot = tokio::task::spawn_blocking(move || {
            devices::collect_with_cards(&devices::SystemSource, cards)
        })
        .await
        .inspect_err(|err| eprintln!("devices scan task crashed: {err}"))
        .ok();
        if let Some(snapshot) = snapshot {
            let _ = tx.send(AppEvent::DevicesScanned {
                snapshot: Box::new(snapshot),
            });
        }
    });
}

/// Сбор плана установки CUDA (оба редист-JSON — сеть) в spawn_blocking:
/// `Ok(план)` → попап-предупреждение, `Err(текст)` → строка в панели.
fn spawn_install_plan(tx: UnboundedSender<AppEvent>) {
    tokio::spawn(async move {
        let outcome = match tokio::task::spawn_blocking(install::fetch_cuda12_plan).await {
            Ok(Ok(plan)) => Ok(Box::new(plan)),
            Ok(Err(err)) => Err(err.to_string()),
            Err(err) => Err(format!("задача плана установки упала: {err}")),
        };
        let _ = tx.send(AppEvent::InstallPlanned { outcome });
    });
}

/// Установка по плану в spawn_blocking: прогресс компонентов транслируется
/// в `InstallProgress`, итог — в `InstallDone` (отмена проверяется по флагу:
/// [`install::install`] сам убирает temp и не пишет манифест).
fn spawn_install(
    plan: install::InstallPlan,
    cancelled: Arc<AtomicBool>,
    tx: UnboundedSender<AppEvent>,
) {
    tokio::spawn(async move {
        // Куда ставить: без XDG_DATA_HOME/HOME установка невозможна.
        let Ok(dir) = install::cuda12_install_dir() else {
            let _ = tx.send(AppEvent::InstallDone {
                outcome: Err(InstallFailure::Failed(
                    "не определён каталог установки (XDG_DATA_HOME/HOME)".to_string(),
                )),
            });
            return;
        };
        let names: Vec<String> = plan
            .components()
            .iter()
            .map(|comp| comp.name.clone())
            .collect();
        let tx_progress = tx.clone();
        let worker_cancelled = Arc::clone(&cancelled);
        let result = tokio::task::spawn_blocking(move || {
            install::install(
                &plan,
                &dir,
                |idx, done, total| {
                    let _ = tx_progress.send(AppEvent::InstallProgress {
                        component: names.get(idx).cloned().unwrap_or_default(),
                        done,
                        total,
                    });
                },
                &worker_cancelled,
            )
        })
        .await
        .unwrap_or_else(|err| Err(AppError::Install(format!("задача установки упала: {err}"))));
        let outcome = match result {
            Ok(manifest) => Ok(InstallSummary {
                components: manifest.components.len(),
                total_bytes: manifest.install.total_bytes,
            }),
            // Флаг взведён → это отмена, а не сеть: манифест не писался.
            Err(_) if cancelled.load(Ordering::Relaxed) => Err(InstallFailure::Cancelled),
            Err(err) => Err(InstallFailure::Failed(err.to_string())),
        };
        let _ = tx.send(AppEvent::InstallDone { outcome });
    });
}

/// Проверки спеки: `Ok(N)` — всё в порядке, N — число аудиофайлов;
/// `Err(текст)` — ошибка для попапа (на языке `lang`). Публично для
/// интеграционных тестов (та же валидация, что перед стартом).
pub fn validate_spec(spec: &RunSpec, lang: Lang) -> Result<usize, String> {
    validate_source(spec, lang).map(|(count, _)| count)
}

fn validate_source(spec: &RunSpec, lang: Lang) -> Result<(usize, bool), String> {
    let table = tr(lang);
    if spec.remote_dir.as_os_str().is_empty() {
        return Err(table.err_empty_remote.to_string());
    }
    if !spec.local_mode {
        if spec.host.trim().is_empty() {
            return Err(table.err_empty_host.to_string());
        }
        if spec.share.trim().is_empty() {
            return Err(table.err_empty_share.to_string());
        }
    }
    let single_file = if spec.local_mode {
        let meta = spec
            .remote_dir
            .metadata()
            .map_err(|e| format!("{} {e}", table.label_remote_dir))?;
        if !meta.is_dir() && (!meta.is_file() || spec.remote_dir.is_symlink()) {
            return Err(table.err_input_type.into());
        }
        meta.is_file()
    } else {
        false
    };
    let dir = input_dir(&spec.remote_dir, single_file);
    let mut entries = if spec.local_mode {
        crate::local_fs::ensure_distinct_dirs(dir, &spec.local_dir)
            .map_err(|_| table.err_same_dirs.to_string())?;
        LocalFs.list(dir)
    } else {
        SmbClient::new(&spec.host, &spec.share, None).list(dir)
    }
    .map_err(|err| err.to_string())?;
    if single_file {
        let name = spec
            .remote_dir
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or(table.err_input_type)?;
        if !entries
            .iter()
            .any(|entry| entry.name == name && entry.is_audio())
        {
            return Err(table.err_input_type.into());
        }
        crate::pipeline::select_audio_file(&mut entries, name).map_err(|e| e.to_string())?;
    } else {
        crate::pipeline::check_input_names(&entries).map_err(|e| e.to_string())?;
    }
    std::fs::create_dir_all(&spec.local_dir)
        .map_err(|e| (table.err_local_dir_io)(&e.to_string()))?;
    Ok((
        entries.iter().filter(|entry| entry.is_audio()).count(),
        single_file,
    ))
}

/// Пресет из спеки для записи в `tui.toml` (язык — текущий, не сбрасывается;
/// тема — активная, не сбрасывается).
fn settings_of_spec(spec: &RunSpec, lang: Lang, theme: &str) -> TuiSettings {
    TuiSettings {
        host: spec.host.clone(),
        share: spec.share.clone(),
        remote_dir: spec.remote_dir.to_string_lossy().into_owned(),
        local_dir: spec.local_dir.to_string_lossy().into_owned(),
        normalize: spec.normalize,
        dedup: spec.dedup,
        local_mode: spec.local_mode,
        device: spec.device.clone(),
        lang: lang.label().to_string(),
        theme: Some(theme.to_string()),
    }
}

// --- bracketed paste и захват мыши ------------------------------------------------

fn enable_bracketed_paste() -> io::Result<()> {
    io::stdout().execute(EnableBracketedPaste).map(|_| ())
}

fn disable_bracketed_paste() -> io::Result<()> {
    io::stdout().execute(DisableBracketedPaste).map(|_| ())
}

fn enable_mouse_capture() -> io::Result<()> {
    io::stdout().execute(EnableMouseCapture).map(|_| ())
}

fn disable_mouse_capture() -> io::Result<()> {
    io::stdout().execute(DisableMouseCapture).map(|_| ())
}

/// Panic hook цепочкой: сначала гасим paste и захват мыши, затем прежний
/// hook (ratatui восстанавливает raw mode/альтернативный экран).
fn wrap_panic_hook_with_paste_restore() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = disable_bracketed_paste();
        let _ = disable_mouse_capture();
        previous(info);
    }));
}

// --- маршрутизация мыши ------------------------------------------------------------

/// Клик переключает вкладку или выбирает файл, колесо листает пары дублей.
/// Модальные состояния не пропускают мышь к перекрытым зонам.
pub fn handle_mouse(app: &mut App, mouse: MouseEvent, area: Rect) {
    if is_too_small(area)
        || app.log_filter_input().is_some()
        || app.state() == State::Config
        || app.confirm_open()
        || app.file_error().is_some()
        // Активная установка модальна целиком (не только попап Confirm):
        // клики не переключают табы/строки во время Planning/Running.
        || app.install_active()
        // Попап системной установки тоже модален: зоны перекрыты им.
        || app.system_install_open()
    {
        return;
    }
    // Та же геометрия, что в render_screen, включая раскрытую строку очереди.
    let status_height = widgets::status_zone_height(area.height);
    let mut zones = widgets::compute_zones(area, status_height);
    widgets::commands::reserve(&mut zones, &footer_summary(app, tr(app.lang()), area.width));
    match mouse.kind {
        MouseEventKind::Up(MouseButton::Left) => {}
        MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
            if app.active_tab() == widgets::Tab::Dedup
                && (zones.tabs.bottom()..zones.footer.y).contains(&mouse.row)
            {
                app.navigate_pairs(if mouse.kind == MouseEventKind::ScrollUp {
                    KeyCode::Up
                } else {
                    KeyCode::Down
                });
            }
            return;
        }
        _ => return,
    }
    if covers(zones.tabs, mouse.row) {
        if let Some(tab) = widgets::tab_at(mouse.column, zones.tabs) {
            app.set_tab(tab);
        }
        return;
    }
    if app.active_tab() == widgets::Tab::Files {
        select_file_at(app, zones, mouse.row);
    }
}

fn select_file_at(app: &mut App, zones: widgets::ScreenZones, y: u16) {
    let count = app.files().len();
    if count == 0 || (app.state() == State::Running && count == 1) {
        return;
    }
    let current = current_file_view(app, tr(app.lang()));
    let graph_rows = widgets::graph_height(current.as_ref(), app.progress_mode());
    let content = if widgets::compact_files(app.state(), count) {
        widgets::expanded_files_area(zones, count, graph_rows)
    } else {
        zones.content
    };
    let files_area = widgets::files_table_area(content, false);
    let Some(row) = widgets::file_row_at(y, files_area) else {
        return;
    };
    let rows = widgets::queue_rows(
        files_area,
        count,
        app.selected_index(),
        app.current_index(),
        graph_rows,
    );
    if let Some(&index) = rows.get(row) {
        app.select_row(index);
    }
}

/// Строка `y` попадает в прямоугольник по вертикали.
fn covers(rect: Rect, y: u16) -> bool {
    rect.height > 0 && y >= rect.y && y < rect.y + rect.height
}

// --- композиция кадра ------------------------------------------------------------

/// Выбор кадра: слишком маленький терминал → заглушка, иначе основной UI
/// (+ попап поверх в состоянии Config). Публично для интеграционных тестов
/// (TestBackend рендерит тот же кадр, что и живой event loop).
pub fn draw(frame: &mut Frame, app: &App, theme: &Theme) {
    let area = frame.area();
    let table = tr(app.lang());
    if is_too_small(area) {
        draw_too_small(frame, area, theme, table);
        return;
    }
    let plan = app.install_confirm_plan();
    if !app.confirm_open()
        && app.file_error().is_none()
        && !app.system_install_open()
        && plan.is_none()
        && app.state() != State::Config
    {
        widgets::render_screen(
            frame,
            area,
            &screen_view(app, theme, area.width),
            theme,
            table,
        );
        return;
    }
    widgets::render_shell(
        frame,
        area,
        &header_view(app),
        app.active_tab(),
        theme,
        table,
    );
    if let Some(dialog) = app.file_error() {
        dialog.render(frame, area, theme, table);
    } else if app.confirm_open() {
        widgets::render_confirm(frame, area, theme, table);
    } else if app.system_install_open() {
        widgets::render_system_install(frame, area, app.system_install_family(), theme, table);
    } else if let Some(plan) = plan {
        widgets::render_install_confirm(frame, area, plan, theme, table);
    } else if let Some(popup) = app.popup_view() {
        popup::render_popup(frame, area, &popup, theme, table);
    }
}

fn is_too_small(area: Rect) -> bool {
    area.width < MIN_WIDTH || area.height < MIN_HEIGHT
}

/// Взгляд на кадр из состояния App: шапка из конфига прогона, активный таб
/// (Files/Dedup/Log/Help), таблица, журнал, сводка + имя темы в footer.
fn screen_view(app: &App, theme: &Theme, width: u16) -> ScreenView {
    let table = tr(app.lang());
    let (dedup_pairs, dedup_unparseable) = app
        .outcome()
        .map(|outcome| {
            (
                outcome.dedup.pairs.clone(),
                outcome.dedup.unparseable.clone(),
            )
        })
        .unwrap_or_default();
    let log_filter_input = app
        .log_filter_input()
        .map(|field| (field.as_str().to_string(), field.cursor()));
    let tick = app.tick_count();
    let install_total = match app.install_phase() {
        InstallPhase::Running { total } => *total,
        _ => 0,
    };
    let install = InstallPanelView {
        phase: match app.install_phase() {
            InstallPhase::Idle => InstallPhaseUi::Idle,
            InstallPhase::Planning => InstallPhaseUi::Planning,
            InstallPhase::Confirm(_) => InstallPhaseUi::Confirm,
            InstallPhase::Running { .. } => InstallPhaseUi::Running,
        },
        // Проценты: компонент = done/total, общий = (завершённые + done)/план.
        progress: app.install_progress().map(|p| {
            let component = if p.total > 0 {
                p.done as f64 * 100.0 / p.total as f64
            } else {
                0.0
            };
            let overall = if install_total > 0 {
                (p.overall_done + p.done) as f64 * 100.0 / install_total as f64
            } else {
                0.0
            };
            (p.component.clone(), component, overall)
        }),
        notice: app.install_notice_text().map(str::to_string),
        error: app.install_error().map(str::to_string),
    };
    ScreenView {
        header: header_view(app),
        tab: app.active_tab(),
        progress_mode: app.progress_mode(),
        files: app
            .files()
            .iter()
            .map(|view| file_row_view(view, tick, table))
            .collect(),
        selected: match app.active_tab() {
            widgets::Tab::Dedup => (!dedup_pairs.is_empty()).then_some(app.selected_pair()),
            _ => (!app.files().is_empty()).then_some(app.selected_index()),
        },
        // Details-панель — отдельный этап (таб Files, полный режим).
        details: None,
        footer: footer_view(app, width, theme.name),
        dedup_pairs,
        dedup_unparseable,
        log: app.log().clone(),
        log_filter_input,
        paused: app.paused(),
        banner: cancel_banner(app, table),
        current: current_file_view(app, table),
        devices: app.devices().cloned(),
        devices_scanning: app.devices_scanning(),
        install,
    }
}

fn footer_view(app: &App, width: u16, theme_name: &str) -> FooterView {
    FooterView {
        state: app.state(),
        summary: footer_summary(app, tr(app.lang()), width),
        theme_name: theme_name.to_string(),
    }
}

/// Баннер мягкой отмены: живёт, пока движок доигрывает текущий файл.
fn cancel_banner(app: &App, table: &StrTable) -> Option<String> {
    app.cancelling().then(|| table.cancel_banner.to_string())
}

/// Последний активный файл, не обязательно первый загруженный или выбранный.
fn current_file_view(app: &App, table: &StrTable) -> Option<CurrentFileView> {
    let view = &app.files()[app.current_index()?];
    let mut stage = stage_label(view.stage, table).to_owned();
    if let Some(done) = view.stems_done.filter(|_| app.files().len() == 1) {
        stage.push_str(&format!(
            " · {} {done}/{}",
            table.th_stems,
            crate::pipeline::EXPECTED_STEM_COUNT
        ));
    }
    Some(CurrentFileView {
        name: view.name.clone(),
        stage,
        pct: view.pct,
        estimated: view.estimated,
        phase: app.tick_count(),
        stage_elapsed: view
            .stage_started
            .map_or(0.0, |started| started.elapsed().as_secs_f64()),
        // Огибающая из App по ссылке (Arc-клон, без копирования каналов).
        waveform: WaveformView {
            pct: view.pct.unwrap_or(0.0),
            duration_secs: None,
            estimated: view.estimated,
            envelope: view
                .envelope
                .clone()
                .filter(|_| view.stage == Stage::Separate)
                .unwrap_or_default(),
        },
    })
}

/// Шапка: подключение/дир из открытого конфига, GPU-слот из поллера,
/// индикатор загрузки модели — глобальный.
fn header_view(app: &App) -> HeaderView {
    let mut view = HeaderView::default();
    if let Some(cfg) = app.config() {
        if !cfg.local_mode {
            view.host = cfg.host.as_str().into();
            view.share = cfg.share.as_str().into();
        }
        let single = matches!(
            cfg.validation,
            app::ValidationStatus::Ok {
                single_file: true,
                ..
            }
        ) && matches!(app.state(), State::Running | State::Finished);
        view.remote_dir = input_dir(Path::new(cfg.remote_dir.as_str()), single)
            .to_string_lossy()
            .into_owned();
    }
    view.idle = app.state() == State::Config
        || (app.state() == State::Idle && app.gpu().is_none() && app.gpu_device_name().is_none());
    if !view.idle {
        view.gpu = app.gpu().cloned();
        view.compute_device = app.gpu_device_name().map(str::to_string);
        view.model_pct = app.model_pct();
    }
    view
}

/// Строка таблицы из модели прогона: бейдж и стадия по исходу (терминальные
/// строки без «мёртвой» стадии), таймер стадии, индeterminate-бар.
fn file_row_view(view: &FileView, tick: u64, table: &StrTable) -> FileRowView {
    let terminal = view.outcome.is_some();
    let stage = view.outcome.as_ref().map_or_else(
        || stage_label(view.stage, table),
        |outcome| stage_label_of_outcome(outcome, table),
    );
    let stage_elapsed = if terminal {
        None
    } else {
        view.stage_started
            .map(|started| started.elapsed().as_secs_f64())
    };
    // Стадии без процента (download/upload/rename) — анимированный бар.
    let moving = matches!(view.stage, Stage::Download | Stage::Upload | Stage::Rename);
    let indeterminate = (!terminal && view.pct.is_none() && moving).then_some(tick);
    FileRowView {
        badge: file_badge(view),
        name: view.name.clone(),
        stage: stage.to_string(),
        pct: view.pct.unwrap_or(0.0),
        estimated: view.estimated,
        stems_done: view.stems_done,
        stage_elapsed,
        indeterminate,
    }
}

/// Бейдж: терминальный исход приоритетен, иначе RUN.
fn file_badge(view: &FileView) -> FileBadge {
    match &view.outcome {
        Some(FileOutcome::Ok) => FileBadge::Ok,
        Some(FileOutcome::Failed { .. }) => FileBadge::Fail,
        Some(FileOutcome::Duplicate { .. }) => FileBadge::Dup,
        Some(FileOutcome::Skipped { .. }) => FileBadge::Skip,
        None => FileBadge::Run,
    }
}

/// Метка стадии (совпадает с терминологией пайплайна).
fn stage_label(stage: Stage, table: &StrTable) -> &'static str {
    match stage {
        Stage::Queued => table.stage_queued,
        Stage::Download => table.stage_download,
        Stage::Separate => table.stage_separate,
        Stage::Upload => table.stage_upload,
        Stage::Rename => table.stage_rename,
    }
}

/// Метка стадии по терминальному исходу: строки не «зависают» на последней
/// стадии (дубль больше не выглядит как «download 0%»).
fn stage_label_of_outcome(outcome: &FileOutcome, table: &StrTable) -> &'static str {
    match outcome {
        FileOutcome::Ok => table.stage_done,
        FileOutcome::Failed { .. } => table.stage_failed,
        FileOutcome::Duplicate { .. } => table.stage_duplicate,
        FileOutcome::Skipped { .. } => table.stage_skipped,
    }
}

/// Сводка над командами: файлы done/total, исходы, общее время.
/// ETA появляется только после первого результата. После завершения ETA скрыт,
/// при батчевой ошибке прогона — её текст.
fn footer_summary(app: &App, table: &StrTable, width: u16) -> String {
    if let Some(error) = app.run_error() {
        return (table.footer_error)(error);
    }
    // Пустой итог вместо незаметного «файлы 0/0» — явная подсказка.
    if app.files().is_empty() && app.outcome().is_some_and(|outcome| outcome.total == 0) {
        return table.empty_plan_hint.to_string();
    }
    let mut counts = [0_usize; 4]; // ok, fail, dup, skip
    for file in app.files() {
        let slot = match &file.outcome {
            Some(FileOutcome::Ok) => Some(0),
            Some(FileOutcome::Failed { .. }) => Some(1),
            Some(FileOutcome::Duplicate { .. }) => Some(2),
            Some(FileOutcome::Skipped { .. }) => Some(3),
            None => None,
        };
        if let Some(slot) = slot {
            counts[slot] += 1;
        }
    }
    let done = counts.iter().sum();
    let total = app.files().len();
    // Idle без истории: пустая сводка — место в footer отдано подсказкам.
    if total == 0 && app.outcome().is_none() {
        return String::new();
    }
    if app.state() == State::Running && total == 1 {
        return String::new();
    }
    let progress = if matches!(app.state(), State::Running | State::Finished) {
        format!("{} {done}/{total}", table.files_word)
    } else {
        widgets::files_progress(table, done, total)
    };
    let timing = footer_timing(app, done, total);
    let labels = [
        table.badge_ok,
        table.badge_fail,
        table.badge_dup,
        table.badge_skip,
    ];
    let summary = |labels: [&str; 4]| {
        let mut parts = vec![progress.clone()];
        for (label, count) in labels.into_iter().zip(counts) {
            if count > 0 || app.state() != State::Running {
                parts.push(format!("{label} {count}"));
            }
        }
        parts.push(timing.clone());
        parts.join(" · ")
    };
    let full = summary(labels);
    if full.chars().count() <= usize::from(width) {
        return full;
    }
    // В узком окне оставляем символы из таблицы, чтобы не обрезать ETA.
    summary(labels.map(|label| label.split_once(' ').map_or(label, |(icon, _)| icon)))
}

fn footer_timing(app: &App, done: usize, total: usize) -> String {
    if let Some(outcome) = app.outcome() {
        return widgets::format_mmss(outcome.elapsed.as_secs_f64());
    }
    let elapsed = app
        .run_started_at()
        .map_or(0.0, |started| started.elapsed().as_secs_f64());
    let time = widgets::format_mmss(elapsed);
    match widgets::eta_secs(elapsed, done, total) {
        Some(eta) => format!("{time} · ETA {}", widgets::format_mmss(eta)),
        None => time,
    }
}

/// Заглушка при недостаточном размере (нужно `MIN_WIDTH`×`MIN_HEIGHT`).
fn draw_too_small(frame: &mut Frame, area: Rect, theme: &Theme, table: &StrTable) {
    let message = vec![
        Line::from(table.too_small_title),
        Line::from((table.too_small_size)(
            MIN_WIDTH,
            MIN_HEIGHT,
            area.width,
            area.height,
        )),
    ];
    let paragraph = Paragraph::new(message)
        .style(Style::new().fg(theme.highlight))
        .alignment(ratatui::layout::Alignment::Center);
    frame.render_widget(paragraph, area);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::app::{Focus, ValidationStatus};
    use crate::tui::event::{BatchOutcome, PlanSummary};
    use clap::Parser as _;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    /// Рендер одного кадра в TestBackend, возвращает весь текст буфера.
    fn render(width: u16, height: u16, app: &App) -> String {
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal
            .draw(|frame| draw(frame, app, &theme::TERMINAL_DEFAULT))
            .unwrap();
        terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect()
    }

    fn enter() -> AppEvent {
        AppEvent::Key(crossterm::event::KeyEvent::new(
            crossterm::event::KeyCode::Enter,
            crossterm::event::KeyModifiers::empty(),
        ))
    }

    /// Нажатие клавиши без модификаторов.
    fn key(code: crossterm::event::KeyCode) -> AppEvent {
        AppEvent::Key(crossterm::event::KeyEvent::new(
            code,
            crossterm::event::KeyModifiers::empty(),
        ))
    }

    /// Событие через ту же пару вызовов, что и в event loop
    /// (on_internal_event): обновить App + дописать журнал.
    fn feed(app: &mut App, event: AppEvent) {
        app.handle(&event);
        log_event(app, &event);
    }

    /// Запущенный прогон (Running, план из plan_fixture).
    fn running_app() -> App {
        let mut app = App::new();
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: plan_fixture(),
            },
        );
        app
    }

    /// Итог с одной парой дедупликации (для таба Dedup и журнала).
    fn outcome_with_dedup() -> BatchOutcome {
        BatchOutcome {
            total: 2,
            ok: 1,
            failed: 0,
            results: Vec::new(),
            dedup: crate::dedup::DedupSummary {
                pairs: vec![crate::dedup::PairReport {
                    duplicate: "unknown 3.wav".into(),
                    kept: "unknown 2.wav".into(),
                    corr: [0.985, 0.999, 0.991],
                    gain_db: 11.1,
                    crest_kept_db: 28.2,
                    crest_dup_db: 23.0,
                    kept_clipping: false,
                    dup_clipping: false,
                    renamed: true,
                    rename_error: None,
                    reason: crate::dedup::KeeperReason::Louder { margin_db: 11.1 },
                }],
                unparseable: vec!["broken.wav".into()],
            },
            elapsed: std::time::Duration::from_secs(65),
        }
    }

    fn plan_fixture() -> PlanSummary {
        PlanSummary {
            pending: ["a.wav".to_string()].into_iter().collect(),
            ..PlanSummary::default()
        }
    }

    // --- багфикс-волна: живой цикл отмены, инфографика, журнал движка ---

    #[test]
    fn mouse_clicks_work_while_cancelling() {
        let mut app = running_app();
        app.handle(&key(crossterm::event::KeyCode::Esc));
        app.handle(&key(crossterm::event::KeyCode::Enter));
        assert!(app.cancelling());

        handle_mouse(&mut app, click_up(30, 3), SCREEN);

        assert_eq!(
            app.active_tab(),
            widgets::Tab::Dedup,
            "клики живут в Cancelling"
        );
    }

    #[test]
    fn cancelling_screen_shows_banner() {
        let mut app = running_app();
        app.handle(&key(crossterm::event::KeyCode::Esc));
        app.handle(&key(crossterm::event::KeyCode::Enter));

        let text = render(100, 30, &app);

        assert!(text.contains("Прерывание…"), "баннер мягкой отмены");
    }

    #[test]
    fn running_screen_shows_current_file_indicator() {
        let mut app = running_app();
        app.handle(&AppEvent::FileStage {
            name: "a.wav".into(),
            stage: Stage::Download,
        });
        app.handle(&AppEvent::Tick);

        let text = render(100, 30, &app);

        assert!(text.contains("▶"), "спиннер текущего файла");
        assert!(text.contains("a.wav"));
        assert!(text.contains("загрузка") && text.contains("На этапе  00:"));
        assert!(text.contains('●') && !text.contains("0%"), "{text}");
    }

    #[test]
    fn solo_progress_is_not_repeated_in_a_table_or_footer() {
        let mut app = running_app();
        feed(
            &mut app,
            AppEvent::FileProgress {
                name: "a.wav".into(),
                stage: Stage::Separate,
                pct: 37.0,
                estimated: true,
            },
        );
        for (lang, title) in [(Lang::Ru, "Сейчас в работе"), (Lang::En, "Now processing")]
        {
            app.set_lang(lang);
            for (width, height) in [(80, 24), (82, 49), (140, 30)] {
                let text = render(width, height, &app);
                assert!(text.contains(title), "{text}");
                assert_eq!(text.matches("a.wav").count(), 1);
                assert_eq!(text.matches('%').count(), 1);
                assert!(text.contains("~37%") && !text.contains("ETA --"));
            }
        }
    }

    #[test]
    fn long_track_names_keep_both_ends_without_overwriting_stage() {
        for count in [1, 2] {
            let mut app = App::new();
            let name = format!("01 — {}_2026.m4a", "音楽".repeat(30));
            let plan = PlanSummary {
                pending: vec![name.clone(), "02.wav".to_owned()]
                    .into_iter()
                    .take(count)
                    .collect(),
                ..PlanSummary::default()
            };
            feed(&mut app, AppEvent::RunStarted { plan });
            feed(
                &mut app,
                AppEvent::FileStage {
                    name,
                    stage: Stage::Separate,
                },
            );
            let text = render(80, 24, &app);
            for label in ["01 — 音", "…", "_2026.m4a", "разделение"] {
                assert!(text.contains(label), "{text}");
            }
        }
    }

    #[test]
    fn visual_modes_cycle_on_the_live_file_in_solo_and_queue() {
        use crossterm::event::KeyCode;
        for (plan, name) in [
            (plan_fixture(), "a.wav"),
            (plan_with_three_files(), "b.wav"),
        ] {
            let mut app = App::new();
            feed(&mut app, AppEvent::RunStarted { plan });
            feed(
                &mut app,
                AppEvent::FileProgress {
                    name: name.into(),
                    stage: Stage::Separate,
                    pct: 37.0,
                    estimated: false,
                },
            );
            feed(
                &mut app,
                AppEvent::Envelope {
                    path: name.into(),
                    envelope: Arc::new(crate::envelope::StereoEnvelope {
                        left: vec![0.012; 200],
                        right: vec![0.008; 200],
                    }),
                },
            );
            for mode in ["Волна", "Полоска", "Брайль", "Волна"] {
                let text = render(80, 24, &app);
                assert!(text.contains(&format!("v  {mode}")), "{text}");
                assert_eq!(text.matches("37%").count(), 1);
                assert_eq!(text.contains('●'), mode == "Полоска");
                assert_eq!(
                    text.chars().any(|c| ('\u{2801}'..='\u{28ff}').contains(&c)),
                    mode == "Брайль"
                );
                if mode == "Волна" {
                    assert!(text.contains("█ █"), "{text}");
                }
                if name == "b.wav" {
                    let y = if mode == "Полоска" { 10 } else { 14 };
                    handle_mouse(&mut app, click_up(25, y - 1), Rect::new(0, 0, 80, 24));
                    assert_eq!(app.selected_index(), 1);
                    handle_mouse(&mut app, click_up(25, y), Rect::new(0, 0, 80, 24));
                    assert_eq!(app.selected_index(), 2);
                }
                app.handle(&key(KeyCode::Char('v')));
            }
        }
    }

    #[test]
    fn queue_expands_the_active_row_not_the_selected_or_first_download() {
        let mut app = App::new();
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: plan_with_three_files(),
            },
        );
        for name in ["a.wav", "b.wav"] {
            feed(
                &mut app,
                AppEvent::FileStage {
                    name: name.into(),
                    stage: Stage::Download,
                },
            );
        }
        feed(
            &mut app,
            AppEvent::FileProgress {
                name: "b.wav".into(),
                stage: Stage::Separate,
                pct: 37.0,
                estimated: false,
            },
        );
        let text = render(80, 24, &app);
        assert_eq!(text.matches("▶ В работе").count(), 1, "{text}");
        assert_eq!(text.matches("37%").count(), 1);
        assert!(text.find("b.wav") < text.find("37%") && text.find("37%") < text.find("c.wav"));
        assert_eq!(app.selected_index(), 0);
        let area = Rect::new(0, 0, 80, 24);
        handle_mouse(&mut app, click_up(25, 9), area);
        assert_eq!(
            app.selected_index(),
            1,
            "клик по прогрессу выбирает его файл"
        );
        handle_mouse(&mut app, click_up(25, 10), area);
        assert_eq!(app.selected_index(), 2);
    }

    #[test]
    fn file_error_dialog_shows_selected_final_error_and_blocks_other_actions() {
        use crate::pipeline::{FileResult, FileStatus};
        let mut app = App::new();
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: plan_with_three_files(),
            },
        );
        let mut outcome = outcome_with_dedup();
        outcome.total = 3;
        outcome.failed = 2;
        outcome.dedup = Default::default();
        outcome.results = [
            ("a.wav", "96000 Hz unsupported"),
            ("b.wav", "upload failed\nno space left"),
        ]
        .map(|(name, error)| FileResult {
            name: name.into(),
            status: FileStatus::Failed,
            error: Some(error.into()),
            elapsed: Default::default(),
        })
        .into();
        feed(&mut app, AppEvent::BatchFinished { outcome });
        for (lang, shortcut, close, retry, quit) in [
            (
                Lang::Ru,
                "e  Ошибка",
                "Esc  Закрыть",
                "r  Повторить",
                "q  Выход",
            ),
            (Lang::En, "e  Error", "Esc  Close", "r  Retry", "q  Quit"),
        ] {
            app.set_lang(lang);
            app.select_row(0);
            let files = render(80, 24, &app);
            assert!(render(140, 32, &app).contains(tr(lang).key_clear));
            for label in [shortcut, retry, quit] {
                assert!(files.contains(label), "{label}: {files}");
            }
            app.handle(&key(KeyCode::Char('e')));
            let popup = render(80, 24, &app);
            assert!(
                popup.contains("a.wav") && popup.contains("96000 Hz unsupported"),
                "{popup}"
            );
            assert!(popup.contains(close) && !popup.contains("b.wav") && !popup.contains(quit));
            for code in [
                KeyCode::Char('r'),
                KeyCode::Char('3'),
                KeyCode::Char('q'),
                KeyCode::Enter,
            ] {
                app.handle(&key(code));
            }
            app.handle(&AppEvent::Paste {
                text: "/another".into(),
            });
            handle_mouse(&mut app, click_up(10, 8), Rect::new(0, 0, 80, 24));
            assert_eq!(render(80, 24, &app), popup);
            assert!(app.take_retry_requests().is_empty() && !app.should_quit());
            app.handle(&key(KeyCode::Esc));
            assert_eq!(render(80, 24, &app), files);
            app.handle(&key(KeyCode::Down));
            app.handle(&key(KeyCode::Char('e')));
            let popup = render(140, 32, &app);
            assert!(
                popup.contains("b.wav")
                    && popup.contains("upload failed")
                    && popup.contains("no space left")
            );
            assert!(!popup.contains("96000 Hz"));
            app.handle(&key(KeyCode::Esc));
            app.handle(&key(KeyCode::Down));
            let normal = render(80, 24, &app);
            assert!(!normal.contains(shortcut));
            app.handle(&key(KeyCode::Char('e')));
            assert_eq!(render(80, 24, &app), normal);
        }
    }

    #[test]
    fn file_error_dialog_scrolls_to_the_end_without_moving_selection() {
        let mut app = App::new();
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: plan_with_three_files(),
            },
        );
        feed(
            &mut app,
            AppEvent::FileFailed {
                name: "a.wav".into(),
                error: format!("first line\n{}\nlast line", "界".repeat(900)),
            },
        );
        app.handle(&key(KeyCode::Char('e')));
        let first = render(80, 24, &app);
        assert!(
            first.contains("first line")
                && first.contains("PgUp/PgDn")
                && !first.contains("last line")
        );
        app.handle(&key(KeyCode::PageDown));
        let next = render(80, 24, &app);
        assert!(!next.contains("first line") && !next.contains("last line"));
        app.handle(&key(KeyCode::End));
        let last = render(80, 24, &app);
        assert!(last.contains("last line") && last.contains("Esc  Закрыть"));
        app.handle(&key(KeyCode::Home));
        assert_eq!(render(80, 24, &app), first);
        app.handle(&key(KeyCode::Esc));
        assert_eq!(app.selected_index(), 0);
        assert!(!app.confirm_open());
    }

    #[test]
    fn footer_tracks_selection_pause_and_cancellation() {
        let mut app = running_app();
        let text = render(80, 24, &app);
        assert!(
            text.contains("Tab  Вкладки") && text.contains("q  Отмена"),
            "{text}"
        );
        assert!(!text.contains("p  Пауза") && !text.contains("r  Повторить"));
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: plan_with_three_files(),
            },
        );
        feed(
            &mut app,
            AppEvent::FileFailed {
                name: "a.wav".into(),
                error: "failure".into(),
            },
        );
        app.handle(&key(KeyCode::Char('v')));
        let text = render(80, 24, &app);
        assert!(
            text.contains("v  Полоска") && text.contains("q  Отмена"),
            "{text}"
        );
        assert!(
            text.contains("r  Повторить") && text.contains("p  Пауза 30 с"),
            "{text}"
        );
        app.select_row(1);
        app.handle(&key(KeyCode::Char('p')));
        let text = render(80, 24, &app);
        assert!(
            !text.contains("r  Повторить") && text.contains("p  Без пауз"),
            "{text}"
        );
        app.handle(&key(KeyCode::Char('q')));
        app.handle(&enter());
        let text = render(80, 24, &app);
        assert!(
            text.contains("Остановить сразу") && !text.contains("q  Отмена"),
            "{text}"
        );
    }

    #[test]
    fn footer_eta_computed_from_completed_files() {
        let mut app = App::new();
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: plan_with_three_files(),
            },
        );
        feed(
            &mut app,
            AppEvent::FileDone {
                name: "a.wav".into(),
            },
        );
        // run_started_at только что — elapsed ≈ 0, но ETA уже не «--».
        let text = render(100, 30, &app);
        assert!(text.contains("файлы 1/3"));
        assert!(!text.contains("ETA --"), "после первого файла ETA есть");
    }

    #[test]
    fn engine_log_lines_land_in_log_tab_and_leave_state_alone() {
        let mut app = App::new();

        apply_event(
            &mut app,
            &AppEvent::EngineLog {
                line: "[engine] tmp/a.wav: load 3.0%".into(),
            },
        );

        assert!(app
            .log()
            .visible()
            .iter()
            .any(|entry| entry.message.contains("[engine] tmp/a.wav: load 3.0%")));
        assert_eq!(
            app.state(),
            State::Idle,
            "строки движка не меняют состояние"
        );
    }

    #[test]
    fn run_started_replaces_rows_of_previous_series() {
        let mut app = App::new();
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: plan_with_three_files(),
            },
        );
        feed(
            &mut app,
            AppEvent::BatchFinished {
                outcome: outcome_with_dedup(),
            },
        );

        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: plan_fixture(),
            },
        );

        let names: Vec<&str> = app.files().iter().map(|file| file.name.as_str()).collect();
        assert_eq!(
            names,
            ["a.wav"],
            "новая серия заменяет строки, а не дописывает"
        );
    }

    #[test]
    fn duplicate_rows_are_seeded_from_prefix_dups_without_dead_stage() {
        let mut app = App::new();
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: plan_with_three_files(),
            },
        );

        // seeded из skipped_duplicate: см. app::run_started_seeds_files —
        // здесь проверяем рендер: DUP-строка без стадии download.
        let text = render(100, 30, &app);
        assert!(!text.contains("download  0%"), "мёртвых «download 0%» нет");
    }

    // --- рендеры ------------------------------------------------------------

    #[test]
    fn idle_screen_renders_frame_with_empty_state() {
        let text = render(100, 30, &App::new());
        assert!(text.contains("hexastem"));
        assert!(text.contains("Настроить запуск"));
        assert!(text.contains("t  Тема"));
        assert!(text.contains("Перетащите файл или папку"));
        assert!(!text.contains("Esc → настройка"));
    }

    #[test]
    fn min_size_still_renders_main_ui() {
        let text = render(MIN_WIDTH, MIN_HEIGHT, &App::new());
        assert!(text.contains("hexastem"));
        assert!(!text.contains("маленький"));
    }

    #[test]
    fn too_small_terminal_shows_message_without_panic() {
        let text = render(40, 12, &App::new());
        assert!(text.contains("маленький"));
        assert!(text.contains("40×12"));
    }

    #[test]
    fn config_state_renders_popup_over_screen() {
        let mut app = App::new();
        app.handle(&enter()); // Idle → Config (попап откроет event loop)
        app.open_config(TuiSettings::default());

        let text = render(100, 30, &app);
        assert!(text.contains("Запуск прогона"));
        assert!(text.contains("Хост:"));
        assert!(text.contains("1 Файлы"), "экран за попапом жив");
    }

    #[test]
    fn running_state_renders_table_with_run_badge() {
        let mut app = App::new();
        app.handle(&AppEvent::RunStarted {
            plan: plan_with_three_files(),
        });
        app.handle(&AppEvent::FileStage {
            name: "a.wav".into(),
            stage: Stage::Download,
        });
        let text = render(100, 30, &app);
        assert!(text.contains(" Файлы ─"), "{text}");
        assert!(text.contains("▶ В работе"));
        assert!(text.contains("a.wav"));
    }

    #[test]
    fn solo_stems_counter_only_appears_after_engine_event() {
        let mut app = running_app();

        let text = render(100, 30, &app);
        assert!(!text.contains("СТЕМЫ") && !text.contains("0/6"), "{text}");

        feed(
            &mut app,
            AppEvent::FileStems {
                name: "a.wav".into(),
                count: 6,
            },
        );
        let text = render(100, 30, &app);
        assert!(
            text.contains("6/6"),
            "живой счётчик по событию движка: {text}"
        );
    }

    #[test]
    fn key_screens_render_in_both_locales() {
        let mut app = App::new();
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: plan_with_three_files(),
            },
        );
        feed(
            &mut app,
            AppEvent::FileStage {
                name: "a.wav".into(),
                stage: Stage::Download,
            },
        );

        // ru (дефолт): шапка-приложение, табы, таблица, футер.
        let text = render(100, 30, &app);
        assert!(text.contains("hexastem"), "шапка: {text}");
        assert!(text.contains("1 Файлы"), "табы ru: {text}");
        assert!(text.contains("СТАДИЯ"), "заголовок таблицы ru: {text}");
        assert!(text.contains("файлы 0/3"), "футер ru: {text}");
        assert!(
            !text.contains("Ошибка 0") && !text.contains("ETA --"),
            "{text}"
        );
        // Подсказки клавиш — в широком кадре (со сводкой не влезают в 100).
        let wide = render(160, 30, &app);
        assert!(
            wide.contains("p  Пауза 30 с"),
            "подсказки клавиш ru: {wide}"
        );
        assert!(text.contains("загрузка"), "стадия ru: {text}");

        // Переключение `l` — те же экраны на en, состояние живо.
        app.handle(&key(crossterm::event::KeyCode::Char('l')));
        let text = render(100, 30, &app);
        assert!(text.contains("1 Files"), "табы en: {text}");
        assert!(text.contains("STAGE"), "заголовок таблицы en: {text}");
        assert!(text.contains("files 0/3"), "футер en: {text}");
        let wide = render(160, 30, &app);
        assert!(
            wide.contains("p  Pause 30 s"),
            "подсказки клавиш en: {wide}"
        );
        assert!(text.contains("download"), "стадия en: {text}");
        assert_eq!(app.state(), State::Running, "язык не сбрасывает прогон");
        assert!(!text.contains("Файлы"), "ru-строки ушли: {text}");

        // Попап на en (язык задаётся до открытия — в попапе `l` модален).
        let mut config = App::new();
        config.set_lang(Lang::En);
        config.handle(&enter());
        config.open_config(persist::load());
        let text = render(100, 30, &config);
        assert!(text.contains("Run setup"), "попап en: {text}");
        assert!(text.contains("Source:*"), "подписи полей en: {text}");

        // Тот же попап на ru.
        let mut config_ru = App::new();
        config_ru.handle(&enter());
        config_ru.open_config(persist::load());
        let text = render(100, 30, &config_ru);
        assert!(text.contains("Запуск прогона"), "попап ru: {text}");
        assert!(text.contains("Источник:*"), "подписи полей ru: {text}");
    }

    #[test]
    fn confirm_dialog_renders_in_both_locales() {
        // ru: confirm по q/Esc в Running.
        let mut ru = running_app();
        ru.handle(&key(crossterm::event::KeyCode::Char('q')));
        let text = render(MIN_WIDTH, MIN_HEIGHT, &ru);
        assert!(text.contains("Подтверждение"), "заголовок ru: {text}");
        assert!(text.contains("после подтверждения."));
        assert!(
            !text.contains("a.wav"),
            "таблица должна быть скрыта: {text}"
        );
        assert!(
            text.contains("Прервать прогон и выйти?"),
            "вопрос ru: {text}"
        );
        assert!(text.contains("границе файлов"), "мягкая отмена ru: {text}");

        // en: переключение до открытия модала.
        let mut en = running_app();
        en.handle(&key(crossterm::event::KeyCode::Char('l')));
        en.handle(&key(crossterm::event::KeyCode::Char('q')));
        let text = render(MIN_WIDTH, MIN_HEIGHT, &en);
        assert!(text.contains("Confirm"), "заголовок en: {text}");
        assert!(text.contains("after confirming."));
        assert!(
            text.contains("Interrupt the run and quit?"),
            "вопрос en: {text}"
        );
        assert!(text.contains("file boundaries"), "мягкая отмена en: {text}");
        assert!(!text.contains("Подтверждение"), "ru-строки ушли: {text}");
    }

    #[test]
    fn log_messages_render_in_both_locales() {
        let mut app = App::new();
        app.set_lang(Lang::En);
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: plan_fixture(),
            },
        );
        feed(
            &mut app,
            AppEvent::FileDone {
                name: "a.wav".into(),
            },
        );
        feed(
            &mut app,
            AppEvent::FileDuplicate {
                name: "z.wav".into(),
            },
        );
        feed(
            &mut app,
            AppEvent::BatchFinished {
                outcome: outcome_with_dedup(),
            },
        );

        app.handle(&key(crossterm::event::KeyCode::Char('3')));
        let text = render(100, 30, &app);
        assert!(text.contains("run started: 1 files"), "журнал en: {text}");
        assert!(text.contains("a.wav: done"), "журнал en: {text}");
        assert!(
            text.contains("z.wav: duplicate (skipped)"),
            "журнал en: {text}"
        );
        assert!(text.contains("run finished"), "сводка en: {text}");
        assert!(
            text.contains("louder by 11.1 dB"),
            "причина дедупа en: {text}"
        );
        assert!(
            text.contains("unparseable as WAV: broken.wav"),
            "примечание en: {text}"
        );
    }

    #[test]
    fn idle_header_invites_drop_instead_of_reporting_unavailable_gpu() {
        let mut app = App::new();
        let text = render(100, 30, &app);
        assert!(text.contains("Перетащите файл или папку"));
        assert!(!text.contains("GPU: n/a"));

        app.handle(&AppEvent::Gpu(GpuEvent::Info(Some(
            crate::tui::gpu::GpuInfo {
                name: "RTX".into(),
                util_percent: Some(10),
                mem_used_mib: 1024,
                mem_total_mib: 8192,
            },
        ))));
        let text = render(100, 30, &app);
        assert!(text.contains("1.0/8.0GiB"));
        assert!(!text.contains("n/a"));
    }

    /// Событие `device` обновляет шапку («Считает: …»); до события —
    /// прежний рендер (слота нет, GPU-виджет «n/a»).
    #[test]
    fn device_event_shows_computing_in_header() {
        let mut app = running_app();
        let text = render(100, 30, &app);
        assert!(
            !text.contains("Считает:"),
            "до события device слота нет: {text}"
        );
        assert!(text.contains("GPU: n/a"), "прежний рендер шапки: {text}");

        feed(
            &mut app,
            AppEvent::Device {
                name: "RTX 4090".into(),
            },
        );
        let text = render(100, 30, &app);
        assert!(
            text.contains("Считает: RTX 4090"),
            "событие device обновляет шапку: {text}"
        );
    }

    // --- аргументы TUI (мини-clap) --------------------------------------------

    #[test]
    fn tui_args_parse_without_any_flags() {
        let _args =
            TuiArgs::try_parse_from(["hexastem_tui"]).expect("запуск без аргументов валиден");
    }

    // --- валидация спеки (реальный диск, без сети) ----------------------------

    #[test]
    fn preflight_reports_missing_runtime_or_model_before_work_starts() {
        let file = std::env::current_exe().unwrap();
        let missing = file.join("missing");
        assert_eq!(
            check_resources(None, None, &file, Lang::Ru).unwrap_err(),
            tr(Lang::Ru).err_missing_ort
        );
        assert_eq!(
            check_resources(file.to_str(), None, &missing, Lang::En).unwrap_err(),
            tr(Lang::En).err_missing_model
        );
        assert!(check_resources(file.to_str(), None, &file, Lang::Ru).is_ok());
    }

    #[test]
    fn validate_local_spec_with_existing_dirs_is_ok() {
        let base = std::env::temp_dir().join(format!("hexastem_mod_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let spec = RunSpec {
            normalize: true,
            host: String::new(),
            share: String::new(),
            remote_dir: base.clone(),
            local_dir: base.join("work"),
            dedup: true,
            local_mode: true,
            device: "auto".to_string(),
        };

        let wav_count = validate_spec(&spec, Lang::Ru).expect("локальная валидация проходит");

        assert_eq!(wav_count, 0, "пустая директория — ноль .wav");
        assert!(
            spec.local_dir.exists(),
            "локальная директория создана при проверке"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn validate_counts_supported_audio_files_in_local_dir() {
        let base = std::env::temp_dir().join(format!("hexastem_mod_wav_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(base.join("a.wav"), b"x").unwrap();
        for name in ["B.WAV", "c.M4a", "d.MP3", "e.FlAc"] {
            std::fs::write(base.join(name), b"x").unwrap();
        }
        std::fs::create_dir(base.join("dir.mp3")).unwrap();
        std::fs::write(base.join("notes.txt"), b"x").unwrap();
        let spec = RunSpec {
            normalize: true,
            host: String::new(),
            share: String::new(),
            remote_dir: base.clone(),
            local_dir: base.join("work"),
            dedup: true,
            local_mode: true,
            device: "auto".to_string(),
        };

        let wav_count = validate_spec(&spec, Lang::Ru).expect("листинг проходит");

        assert_eq!(
            wav_count, 5,
            "только файлы поддерживаемых форматов, без учёта регистра"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn dropped_audio_file_validates_alone_and_uses_its_parent_for_work() {
        let base = crate::local_fs::StagedDir::new(&std::env::temp_dir()).unwrap();
        let dir = base.path();
        std::fs::write(dir.join("neighbour.wav"), b"audio").unwrap();
        let mut app = App::new();
        app.handle(&enter());
        app.open_config(TuiSettings::default());
        for name in ["Мой ｜ трек.M4A", "two.mp3", "three.flac", "four.wav"] {
            let path = dir.join(name);
            std::fs::write(&path, b"audio").unwrap();
            app.prefill_remote_dir(&format!("'{}' ", path.display()));
            let mut spec = app.config().unwrap().to_spec();
            assert_eq!(spec.remote_dir, path);
            assert_eq!(spec.local_dir, dir.join(".hexastem-work"));
            assert_eq!(validate_spec(&spec, Lang::Ru), Ok(1));
            spec.local_dir = dir.to_path_buf();
            assert!(validate_spec(&spec, Lang::Ru)
                .unwrap_err()
                .contains("разные папки"));
        }
        std::fs::write(dir.join("notes.txt"), b"text").unwrap();
        app.prefill_remote_dir(dir.join("notes.txt").to_str().unwrap());
        let spec = app.config().unwrap().to_spec();
        assert!(validate_spec(&spec, Lang::En).unwrap_err().contains("M4A"));
    }

    #[tokio::test]
    async fn confirmed_file_never_expands_to_a_replacement_directory() {
        let base = crate::local_fs::StagedDir::new(&std::env::temp_dir()).unwrap();
        let path = base.path().join("Мой трек.m4a");
        let work = base.path().join("manual");
        std::fs::write(&path, b"original").unwrap();
        let mut app = App::new();
        app.handle(&enter());
        app.open_config(TuiSettings {
            local_mode: true,
            local_dir: work.display().to_string(),
            ..Default::default()
        });
        app.handle(&AppEvent::Paste {
            text: format!("'{}' ", path.display()),
        });
        app.handle(&enter());
        let spec = app.take_start_request().unwrap();
        assert_eq!(spec.local_dir, work);
        let (wav_count, single_file) = validate_source(&spec, Lang::Ru).unwrap();
        assert_eq!((wav_count, single_file), (1, true));
        app.handle(&AppEvent::ValidationFinished {
            spec,
            error: None,
            wav_count,
            single_file,
        });
        assert!(render(80, 24, &app).contains("Только выбранный файл"));
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        std::fs::write(path.join("other.wav"), b"untouched").unwrap();
        app.handle(&enter());
        let (spec, single) = app.take_confirmed_start().unwrap();
        assert!(single);
        let (events, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let (gpu, _) = tokio::sync::mpsc::unbounded_channel();
        let run = start_run(&spec, single, Ok(DevicePlan::Cpu), events, gpu);
        assert_eq!(finish_run(run).await, 1);
        assert!(matches!(rx.try_recv(), Ok(AppEvent::RunFailed { .. })));
        assert_eq!(std::fs::read(path.join("other.wav")).unwrap(), b"untouched");
    }

    #[test]
    fn validate_reports_missing_remote_directory() {
        let base =
            std::env::temp_dir().join(format!("hexastem_mod_missing_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let spec = RunSpec {
            host: String::new(),
            share: String::new(),
            normalize: true,
            remote_dir: base.join("nope"),
            local_dir: base.clone(),
            dedup: true,
            local_mode: true,
            device: "auto".to_string(),
        };

        let error = validate_spec(&spec, Lang::Ru).expect_err("нет директории — ошибка");

        assert!(error.contains("no such file") || error.contains("No such file"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn validate_same_dir_is_rejected_before_creating_local_dir() {
        let base = std::env::temp_dir().join(format!("hexastem_mod_same_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("rec")).unwrap();
        std::fs::write(base.join("rec/song.wav"), b"wav").unwrap();
        let spec = RunSpec {
            host: String::new(),
            share: String::new(),
            remote_dir: base.join("rec"),
            normalize: true,
            local_dir: base.join("nope/../rec"),
            dedup: true,
            local_mode: true,
            device: "auto".to_string(),
        };

        let error = validate_spec(&spec, Lang::Ru).expect_err("совпадение директорий — ошибка");

        assert!(error.contains("разные папки"), "{error}");
        assert!(validate_spec(&spec, Lang::En)
            .unwrap_err()
            .contains("different directories"));
        assert!(
            !base.join("nope").exists(),
            "после отказа рабочая директория не создаётся"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn validate_smb_without_host_fails_before_spawn() {
        let spec = RunSpec {
            normalize: true,
            host: String::new(),
            share: "media".into(),
            remote_dir: "/rec".into(),
            local_dir: std::env::temp_dir(),
            dedup: true,
            local_mode: false,
            device: "auto".to_string(),
        };

        let error =
            validate_spec(&spec, Lang::Ru).expect_err("пустой хост — ошибка до запуска smbclient");

        assert!(error.contains("хост"));
    }

    // --- SMB/GVFS-paste → валидация с фактом → подтверждение старта -------------

    /// Боевой сценарий: paste `smb://` в попапе заполняет host/share/remote_dir
    /// и выключает local mode; валидация показывает факт, старт — вторым Enter.
    #[test]
    fn smb_paste_then_validate_then_confirm_starts_run() {
        let mut app = App::new();
        app.handle(&enter());
        app.open_config(TuiSettings {
            local_mode: true,
            dedup: true,
            ..TuiSettings::default()
        });

        app.handle(&AppEvent::Paste {
            text: "smb://nas/media/records".into(),
        });
        let cfg = app.config().expect("попап открыт");
        assert_eq!(cfg.host.as_str(), "nas");
        assert_eq!(cfg.share.as_str(), "media");
        assert_eq!(cfg.remote_dir.as_str(), "records");
        assert!(!cfg.local_mode, "SMB-путь выключает local mode");
        assert_eq!(cfg.focus, Focus::RemoteDir);
        assert!(cfg.hint.is_some(), "статус-строка распознанного пути");

        app.handle(&key(crossterm::event::KeyCode::Tab)); // RemoteDir → LocalDir
        app.handle(&AppEvent::Paste {
            text: "/tmp/work".into(),
        });

        // Enter №1 — запрос валидации; факт приходит из spawn_validation.
        app.handle(&enter());
        let spec = app.take_start_request().expect("валидация запрошена");
        app.handle(&AppEvent::ValidationFinished {
            spec: spec.clone(),
            error: None,
            wav_count: 3,
            single_file: false,
        });

        assert_eq!(
            app.state(),
            State::Config,
            "валидация показывает факт, но не стартует"
        );
        assert_eq!(
            app.config().unwrap().validation,
            ValidationStatus::Ok {
                wav_count: 3,
                single_file: false
            }
        );

        // Enter №2 — подтверждение старта проверенной спеки.
        app.handle(&enter());
        assert_eq!(app.state(), State::Running);
        assert_eq!(app.take_confirmed_start(), Some((spec, false)));
    }

    /// Правка поля после успешной валидации устаревает факт: следующий Enter
    /// перепроверяет, подтверждённого старта нет.
    #[test]
    fn editing_after_validation_ok_requires_revalidation() {
        let mut app = App::new();
        app.handle(&enter());
        app.open_config(TuiSettings {
            local_mode: true,
            ..TuiSettings::default()
        });
        app.handle(&AppEvent::Paste {
            text: "smb://nas/media/rec".into(),
        });
        app.handle(&key(crossterm::event::KeyCode::Tab));
        app.handle(&AppEvent::Paste {
            text: "/tmp/work".into(),
        });
        app.handle(&enter());
        let spec = app.take_start_request().expect("валидация запрошена");
        app.handle(&AppEvent::ValidationFinished {
            spec,
            error: None,
            wav_count: 2,
            single_file: false,
        });

        app.handle(&key(crossterm::event::KeyCode::Backspace));

        assert_eq!(
            app.config().unwrap().validation,
            ValidationStatus::Idle,
            "факт устарел"
        );
        app.handle(&enter());
        assert!(
            app.take_start_request().is_some(),
            "перепроверка после правки"
        );
        assert!(app.take_confirmed_start().is_none());
    }

    /// GVFS-paste вне попапа: event loop преффиллит попап — поля SMB заполнены.
    #[test]
    fn global_paste_prefill_applies_smb_hint() {
        let mut app = App::new();
        let gvfs =
            "/run/user/1000/gvfs/smb-share:server=192.0.2.10,share=public/from_share/ZOOM0003";
        app.handle(&AppEvent::Paste {
            text: gvfs.to_string(),
        });
        assert_eq!(app.state(), State::Config, "paste пути открывает попап");
        let dir = app.take_paste_prefill().expect("путь в преффилле");

        // Как живой event loop: открыть попап и применить преффилл.
        app.open_config(TuiSettings::default());
        app.prefill_remote_dir(&dir);

        let cfg = app.config().expect("попап открыт");
        assert_eq!(cfg.host.as_str(), "192.0.2.10");
        assert_eq!(cfg.share.as_str(), "public");
        assert_eq!(cfg.remote_dir.as_str(), "from_share/ZOOM0003");
        assert!(!cfg.local_mode, "GVFS-путь переключает в SMB-режим");
        assert!(cfg.hint.is_some());
    }

    /// Пустой план и пустой итог — явная подсказка в футере и в табе Log.
    #[test]
    fn empty_plan_and_outcome_warn_about_directory() {
        let mut app = App::new();
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: PlanSummary::default(),
            },
        );
        feed(
            &mut app,
            AppEvent::BatchFinished {
                outcome: BatchOutcome {
                    total: 0,
                    ok: 0,
                    failed: 0,
                    results: Vec::new(),
                    dedup: Default::default(),
                    elapsed: std::time::Duration::ZERO,
                },
            },
        );

        let text = render(100, 30, &app);
        assert!(
            text.contains("Аудиофайлы не найдены"),
            "footer итога: {text}"
        );

        app.handle(&key(crossterm::event::KeyCode::Char('3')));
        let text = render(100, 30, &app);
        assert!(text.contains("Аудиофайлы не найдены"), "таб Log: {text}");
        let warnings = app
            .log()
            .visible()
            .into_iter()
            .filter(|entry| entry.message == tr(app.lang()).empty_plan_hint)
            .count();
        assert_eq!(warnings, 1, "одна подсказка на пустой прогон");
    }

    #[test]
    fn skipped_files_are_not_an_empty_folder() {
        let mut app = App::new();
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: PlanSummary {
                    skipped_converted: vec!["CONVERTED_Recording.mp3".into()],
                    ..PlanSummary::default()
                },
            },
        );
        feed(
            &mut app,
            AppEvent::BatchFinished {
                outcome: BatchOutcome {
                    total: 0,
                    ok: 0,
                    failed: 0,
                    results: vec![],
                    dedup: Default::default(),
                    elapsed: std::time::Duration::ZERO,
                },
            },
        );
        let text = render(80, 24, &app);
        assert!(
            text.contains("файлы 1/1") && text.contains("CONVERTED_Recording.mp3"),
            "{text}"
        );
        assert!(!text.contains("Аудиофайлы не найдены"));
        assert!(
            !text.contains("ПРОГРЕСС") && !text.contains("100%"),
            "{text}"
        );
        assert!(!app
            .log()
            .visible()
            .iter()
            .any(|e| e.message.contains("Аудиофайлы не найдены")));
    }

    // --- жизненный цикл прогона (реальный раннер на LocalFs) --------------------

    /// Движок-заглушка: пайплайн с пустым планом его не вызывает.
    #[allow(dead_code)]
    struct IdleEngine;

    impl EngineOps for IdleEngine {
        fn separate_batch(
            &self,
            _files: &[std::path::PathBuf],
            _output_dir: &std::path::Path,
            _on_event: &mut dyn FnMut(crate::pipeline::EngineEvent),
        ) -> Result<(), crate::error::AppError> {
            Err(crate::error::AppError::Pipeline(
                "движок не должен зваться".into(),
            ))
        }
    }

    #[tokio::test]
    async fn invalid_preset_fails_before_start_instead_of_selecting_auto() {
        let (tx_events, mut rx_events) = mpsc::unbounded_channel();
        let (tx_gpu, _) = mpsc::unbounded_channel();
        let spec = RunSpec {
            host: String::new(),
            share: String::new(),
            remote_dir: Default::default(),
            local_dir: Default::default(),
            dedup: true,
            local_mode: true,
            normalize: true,
            device: " ".into(),
        };
        let (spec, single, plan) = prepare_run((spec, false), tx_events.clone()).await;
        assert!(start_run(&spec, single, plan, tx_events, tx_gpu).is_none());
        let event = rx_events.try_recv().expect("сообщение об ошибке");
        let mut app = App::new();
        apply_event(&mut app, &event);
        assert_eq!(app.state(), State::Finished);
        assert!(event_log_messages(&event, tr(app.lang()))
            .iter()
            .any(|line| line.contains("[device] пустое значение")));
    }

    #[tokio::test]
    async fn local_run_completes_with_zero_files_and_exit_code_zero() {
        let base = std::env::temp_dir().join(format!("hexastem_mod_run_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let (tx_events, mut rx_events) = mpsc::unbounded_channel();
        let (tx_gpu, _rx_gpu) = mpsc::unbounded_channel();
        let spec = RunSpec {
            normalize: true,
            host: String::new(),
            share: String::new(),
            remote_dir: base.clone(),
            local_dir: base.join("work"),
            dedup: true,
            local_mode: true,
            device: "cpu".to_string(),
        };

        let (spec, single, plan) = prepare_run((spec, false), tx_events.clone()).await;
        let active = start_run(&spec, single, plan, tx_events, tx_gpu).expect("явный CPU без CUDA");
        // Диагностика устройства обязана прийти ДО RunStarted (до обработки).
        let mut device_lines = Vec::new();
        let event = loop {
            let event = tokio::time::timeout(Duration::from_secs(30), rx_events.recv())
                .await
                .expect("раннер завис")
                .expect("канал закрыт");
            match event {
                AppEvent::EngineLog { line } if line.starts_with("[device]") => {
                    device_lines.push(line);
                }
                other => break other,
            }
        };
        let code = finish_run(Some(active)).await;
        let _ = std::fs::remove_dir_all(&base);

        assert!(matches!(event, AppEvent::RunStarted { ref plan } if plan.pending.is_empty()));
        assert!(
            device_lines.iter().any(|l| l.contains("[device] план:")),
            "диагностика выбора до обработки: {device_lines:?}"
        );
        assert_eq!(code, 0, "пустой прогон без отказов — код 0");
    }

    #[test]
    fn settings_roundtrip_through_spec() {
        let spec = RunSpec {
            normalize: false,
            host: "nas".into(),
            share: "media".into(),
            remote_dir: "/rec".into(),
            local_dir: "/tmp/w".into(),
            dedup: false,
            local_mode: true,
            device: "auto".to_string(),
        };

        let settings = settings_of_spec(&spec, Lang::Ru, "terminal-default");

        assert!(!settings.normalize);
        assert!(!settings.dedup);
        assert!(settings.local_mode);
        assert_eq!(settings.remote_dir, "/rec");
    }

    #[test]
    fn finish_run_without_active_run_is_zero() {
        // Синхронная часть: без прогона код 0 (обёртка в tokio для await).
        let code = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(finish_run(None));
        assert_eq!(code, 0);
    }

    // --- табы / журнал / confirm (seq 05) ---------------------------------------

    #[test]
    fn confirm_dialog_renders_over_running_screen() {
        let mut app = running_app();
        app.handle(&key(crossterm::event::KeyCode::Char('q')));
        assert!(app.confirm_open());

        let text = render(100, 30, &app);

        assert!(text.contains("Подтверждение"), "модал поверх экрана");
        assert!(text.contains("Прервать прогон и выйти?"));
        assert!(
            text.contains("границе файлов"),
            "предупреждение о границе отмены"
        );
        assert!(text.contains("Esc"), "путь отказа виден текстом");
    }

    #[test]
    fn dedup_tab_renders_pairs_from_last_outcome() {
        let mut app = running_app();
        app.handle(&AppEvent::BatchFinished {
            outcome: outcome_with_dedup(),
        });
        app.handle(&key(crossterm::event::KeyCode::Char('2')));

        let text = render(100, 30, &app);

        assert!(text.contains("ДУБЛ"), "заголовок таблицы");
        assert!(text.contains("unknown 3.wav"), "дубль");
        assert!(text.contains("unknown 2.wav"), "хранитель");
        assert!(text.contains("0.99/1.00/0.99"), "corr по окнам");
        assert!(text.contains("+11.1"), "gain");
        assert!(text.contains("28.2/23.0"), "crest");
        assert!(text.contains("громче на 11.1 дБ"), "причина KeeperReason");
        assert!(
            text.contains("не разобраны как WAV: broken.wav"),
            "примечание"
        );
    }

    #[test]
    fn dedup_navigation_reaches_last_pair_without_moving_file_selection() {
        let mut app = App::new();
        app.handle(&AppEvent::RunStarted {
            plan: plan_with_three_files(),
        });
        let mut outcome = outcome_with_dedup();
        let template = outcome.dedup.pairs[0].clone();
        outcome.dedup.pairs = (1..=24)
            .map(|i| crate::dedup::PairReport {
                duplicate: format!("copy-{i:02}.wav"),
                ..template.clone()
            })
            .collect();
        app.handle(&AppEvent::BatchFinished { outcome });
        app.select_row(1);
        app.handle(&key(KeyCode::Char('2')));
        assert!(!render(80, 24, &app).contains("copy-24.wav"));
        app.handle(&key(KeyCode::End));
        app.handle(&key(KeyCode::Down));
        for (width, height) in [(80, 24), (130, 24)] {
            let text = render(width, height, &app);
            assert!(
                text.contains("▸ copy-24.wav") && text.contains("24/24"),
                "{text}"
            );
            assert!(text.contains("broken.wav"));
        }
        app.handle(&key(KeyCode::Char('k')));
        assert!(render(80, 24, &app).contains("▸ copy-23.wav"));
        handle_mouse(
            &mut app,
            MouseEvent {
                kind: MouseEventKind::ScrollDown,
                ..click_up(10, 10)
            },
            Rect::new(0, 0, 80, 24),
        );
        assert!(render(80, 24, &app).contains("▸ copy-24.wav"));
        app.handle(&key(KeyCode::Home));
        assert!(render(80, 24, &app).contains("▸ copy-01.wav"));
        app.handle(&key(KeyCode::Char('1')));
        assert_eq!(app.selected_index(), 1);
    }

    #[test]
    fn dedup_tab_without_outcome_shows_empty_state() {
        let mut app = App::new();
        app.handle(&key(crossterm::event::KeyCode::Char('2')));

        let text = render(100, 30, &app);

        assert!(text.contains("дублей не найдено"));
    }

    #[test]
    fn log_tab_renders_pipeline_events() {
        let mut app = running_app();
        feed(
            &mut app,
            AppEvent::FileFailed {
                name: "a.wav".into(),
                error: "engine boom".into(),
            },
        );
        app.handle(&key(crossterm::event::KeyCode::Char('3')));

        let text = render(100, 30, &app);

        assert!(text.contains("прогон начат: 1 файлов"), "старт прогона");
        assert!(text.contains("ОШИБКА: a.wav: engine boom"), "ошибка файла");
        assert!(text.contains("f  Фильтр"), "подсказки журнала");
    }

    #[test]
    fn log_tab_batch_summary_includes_dedup_reasons() {
        let mut app = running_app();
        feed(
            &mut app,
            AppEvent::BatchFinished {
                outcome: outcome_with_dedup(),
            },
        );
        app.handle(&key(crossterm::event::KeyCode::Char('3')));

        let text = render(100, 30, &app);

        assert!(text.contains("прогон завершён: 1 ок, 0 ошибок, 1 дублей"));
        assert!(text.contains("дубль unknown 3.wav → хранитель unknown 2.wav: громче на 11.1 дБ"));
    }

    #[test]
    fn log_tab_empty_state() {
        let mut app = App::new();
        app.handle(&key(crossterm::event::KeyCode::Char('3')));

        let text = render(100, 30, &app);

        assert!(text.contains("журнал пуст"));
    }

    #[test]
    fn log_tab_filter_input_renders_cursor() {
        let mut app = App::new();
        app.handle(&key(crossterm::event::KeyCode::Char('3')));
        app.handle(&key(crossterm::event::KeyCode::Char('f')));
        app.handle(&key(crossterm::event::KeyCode::Char('x')));

        let text = render(100, 30, &app);

        assert!(text.contains("фильтр:"), "строка ввода");
        assert!(text.contains("x▌"), "курсор после текста");
        assert!(text.contains("Enter  Применить") && text.contains("Esc  Отмена"));
        assert!(!text.contains("q  Выход") && !text.contains("c  Очистить"));
    }

    #[test]
    fn help_tab_uses_its_own_surface() {
        let mut app = App::new();
        app.handle(&key(crossterm::event::KeyCode::Char('4')));

        let text = render(100, 30, &app);

        assert!(text.contains("Справка"));
        assert!(text.contains("[1–5]/Tab"), "навигация табов");
        assert!(text.contains("PgUp/PgDn"), "прокрутка журнала");
        assert!(text.contains("системная установка"));
        assert!(!text.contains("Перетащите файл или папку"));
        assert!(!text.contains("Настроить запуск"));
    }

    /// Мок-снимок устройств: GPU 24 ГБ + драйвер + системные библиотеки
    /// → рекомендация CUDA+fp32 без предложения установки.
    fn devices_fixture() -> devices::DeviceSnapshot {
        devices::DeviceSnapshot {
            cards: vec![],
            cpu: devices::CpuInfo {
                model: Some("Mock CPU".into()),
                cores: 8,
            },
            gpu: Some(devices::DeviceGpu {
                name: "Mock GPU".into(),
                vram_mib: Some(24564),
            }),
            cuda_driver: true,
            cuda_libs_system: true,
            cuda_libs_system_mismatch: false,
            cuda_install: devices::CudaInstall::Absent,
            model: devices::ModelInfo {
                path: std::path::PathBuf::from("/models/mock.onnx"),
                present: true,
                size_gb: Some(1.2),
            },
        }
    }

    #[test]
    fn devices_tab_key5_autoscan_and_event_fills_panel() {
        let mut app = App::new();
        app.handle(&key(crossterm::event::KeyCode::Char('5')));
        assert_eq!(app.active_tab(), crate::tui::widgets::Tab::Devices);
        assert!(app.devices_scanning(), "первый вход — автоскан");

        // Пока скан идёт: панель показывает «Сканирование…».
        let text = render(100, 30, &app);
        assert!(text.contains("Сканирование устройств…"));

        feed(
            &mut app,
            crate::tui::event::AppEvent::DevicesScanned {
                snapshot: Box::new(devices_fixture()),
            },
        );
        let text = render(100, 30, &app);
        assert!(text.contains("CPU: Mock CPU"));
        assert!(text.contains("GPU: Mock GPU"));
        assert!(text.contains("VRAM: 24.0 ГБ"));
        assert!(text.contains("Рекомендация: CUDA + fp32"));
        assert!(text.contains("r  Обновить"));
    }

    #[test]
    fn event_log_messages_map_pipeline_events() {
        let mut app = App::new();
        log_event(
            &mut app,
            &AppEvent::RunStarted {
                plan: plan_fixture(),
            },
        );
        log_event(
            &mut app,
            &AppEvent::FileStage {
                name: "a.wav".into(),
                stage: Stage::Separate,
            },
        );
        log_event(
            &mut app,
            &AppEvent::FileDone {
                name: "a.wav".into(),
            },
        );
        log_event(
            &mut app,
            &AppEvent::FileDuplicate {
                name: "z.wav".into(),
            },
        );
        log_event(
            &mut app,
            &AppEvent::BatchFinished {
                outcome: outcome_with_dedup(),
            },
        );

        let messages: Vec<String> = app
            .log()
            .visible()
            .iter()
            .map(|e| e.message.clone())
            .collect();
        assert_eq!(
            messages.len(),
            4 + 3,
            "старт + стадия + done + dup + сводка + пара + unparseable"
        );
        assert!(messages[0].contains("прогон начат: 1 файлов"));
        assert!(messages[1].contains("a.wav: разделение"));
        assert!(messages[2].contains("a.wav: готово"));
        assert!(messages[3].contains("z.wav: дубль"));
        assert!(messages[4].starts_with("прогон завершён"));
    }

    #[test]
    fn event_log_skips_gpu_progress_and_resize() {
        let mut app = App::new();
        log_event(&mut app, &AppEvent::ModelProgress { pct: 42.0 });
        log_event(
            &mut app,
            &AppEvent::Resize {
                width: 100,
                height: 30,
            },
        );
        log_event(&mut app, &AppEvent::Tick);

        assert!(app.log().is_empty(), "шум не журналируем");
    }

    // --- мышь (seq 07): клики по зонам кадра ------------------------------------

    const SCREEN: ratatui::layout::Rect = ratatui::layout::Rect::new(0, 0, 100, 30);

    /// Клик «отпущена левая кнопка» в координате кадра.
    fn click_up(column: u16, row: u16) -> MouseEvent {
        MouseEvent {
            kind: MouseEventKind::Up(crossterm::event::MouseButton::Left),
            column,
            row,
            modifiers: crossterm::event::KeyModifiers::empty(),
        }
    }

    /// Клик «нажата левая кнопка» (не триггерит действия).
    fn click_down(column: u16, row: u16) -> MouseEvent {
        MouseEvent {
            kind: MouseEventKind::Down(crossterm::event::MouseButton::Left),
            column,
            row,
            modifiers: crossterm::event::KeyModifiers::empty(),
        }
    }

    fn plan_with_three_files() -> PlanSummary {
        PlanSummary {
            pending: ["a.wav", "b.wav", "c.wav"]
                .map(str::to_string)
                .into_iter()
                .collect(),
            ..PlanSummary::default()
        }
    }

    #[test]
    fn mouse_click_on_tab_bar_switches_tab() {
        let mut app = running_app();

        handle_mouse(&mut app, click_up(30, 3), SCREEN); // зона Dedup (25..49)

        assert_eq!(app.active_tab(), widgets::Tab::Dedup);
    }

    #[test]
    fn mouse_click_on_file_row_selects_it() {
        let mut app = App::new();
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: plan_with_three_files(),
            },
        );

        // Без активной стадии каждая запись занимает одну строку с y=7.
        handle_mouse(&mut app, click_up(10, 8), SCREEN);

        assert_eq!(app.selected_index(), 1, "клик по второй строке таблицы");
        assert_eq!(
            app.selected_file().map(|file| file.name.as_str()),
            Some("b.wav")
        );
    }

    #[test]
    fn compact_files_clicks_follow_scroll_and_ignore_bottom_border() {
        let mut app = App::new();
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: PlanSummary {
                    pending: (0..32).map(|i| format!("{i:02}.wav")).collect(),
                    ..PlanSummary::default()
                },
            },
        );
        app.select_row(20);
        feed(
            &mut app,
            AppEvent::FileProgress {
                name: "00.wav".into(),
                stage: Stage::Separate,
                pct: 42.0,
                estimated: false,
            },
        );
        let area = Rect::new(0, 0, MIN_WIDTH, MIN_HEIGHT);
        let text = render(MIN_WIDTH, MIN_HEIGHT, &app);
        assert!(
            text.contains("00.wav")
                && text.contains("42%")
                && text.contains("20.wav")
                && !text.contains("01.wav"),
            "{text}"
        );
        for y in 20..24 {
            handle_mouse(&mut app, click_up(10, y), area);
            assert_eq!(app.selected_index(), 20, "рамка и футер, y={y}");
        }
        handle_mouse(&mut app, click_up(10, 8), area);
        assert_eq!(app.selected_index(), 0);
    }

    #[test]
    fn mouse_click_below_compact_queue_keeps_selection() {
        let mut app = App::new();
        feed(
            &mut app,
            AppEvent::RunStarted {
                plan: plan_with_three_files(),
            },
        );

        handle_mouse(&mut app, click_up(10, 25), SCREEN);
        assert_eq!(app.selected_index(), 0, "клик ниже рамки не меняет выбор");
    }

    #[test]
    fn mouse_press_without_release_is_ignored() {
        let mut app = running_app();

        handle_mouse(&mut app, click_down(30, 3), SCREEN);

        assert_eq!(
            app.active_tab(),
            widgets::Tab::Files,
            "действие — только на Up"
        );
    }

    #[test]
    fn mouse_click_outside_zones_is_noop() {
        let mut app = running_app();

        handle_mouse(&mut app, click_up(10, 29), SCREEN); // footer

        assert_eq!(app.active_tab(), widgets::Tab::Files);
        assert_eq!(app.selected_index(), 0);
    }

    #[test]
    fn mouse_cannot_hide_active_log_filter() {
        let mut app = App::new();
        app.handle(&key(KeyCode::Char('3')));
        app.handle(&key(KeyCode::Char('f')));
        handle_mouse(&mut app, click_up(30, 3), SCREEN);
        assert_eq!(app.active_tab(), widgets::Tab::Log);
        assert!(app.log_filter_input().is_some());
        app.handle(&key(KeyCode::Esc));
        handle_mouse(&mut app, click_up(30, 3), SCREEN);
        assert_eq!(app.active_tab(), widgets::Tab::Dedup);
    }

    #[test]
    fn mouse_click_is_ignored_while_popup_open() {
        let mut app = App::new();
        app.handle(&enter()); // Idle → Config
        app.open_config(persist::load());

        handle_mouse(&mut app, click_up(30, 3), SCREEN);

        assert_eq!(app.active_tab(), widgets::Tab::Files, "попап модален");
    }

    #[test]
    fn mouse_click_is_ignored_while_confirm_open() {
        let mut app = running_app();
        app.handle(&key(crossterm::event::KeyCode::Char('q')));
        assert!(app.confirm_open());

        handle_mouse(&mut app, click_up(10, 7), SCREEN);

        assert_eq!(app.selected_index(), 0, "confirm модален");
    }

    #[test]
    fn mouse_click_is_ignored_while_install_active() {
        // Активная установка (не только попап Confirm) модальна: клик по
        // табам не переключает таб во время Planning/Running.
        let mut app = running_app();
        app.handle(&AppEvent::DevicesScanned {
            snapshot: Box::new(devices_fixture()),
        });
        app.handle(&key(crossterm::event::KeyCode::Char('5'))); // таб Devices
        app.handle(&key(crossterm::event::KeyCode::Char('i')));
        assert!(matches!(app.install_phase(), InstallPhase::Planning));

        // Клик по табу Dedup (зона 25..49) не переключает таб при установке.
        handle_mouse(&mut app, click_up(30, 3), SCREEN);
        assert_eq!(
            app.active_tab(),
            widgets::Tab::Devices,
            "установка модальна"
        );

        app.handle(&AppEvent::InstallPlanned {
            outcome: Ok(Box::new(crate::install::InstallPlan::from_components(
                Vec::new(),
            ))),
        });
        handle_mouse(&mut app, click_up(30, 3), SCREEN);
        assert_eq!(
            app.active_tab(),
            widgets::Tab::Devices,
            "попап Confirm модален"
        );

        app.handle(&key(crossterm::event::KeyCode::Enter));
        assert!(matches!(app.install_phase(), InstallPhase::Running { .. }));
        handle_mouse(&mut app, click_up(30, 3), SCREEN);
        assert_eq!(app.active_tab(), widgets::Tab::Devices, "и в загрузке тоже");
    }

    #[test]
    fn mouse_click_on_too_small_screen_is_ignored() {
        let mut app = running_app();

        handle_mouse(
            &mut app,
            click_up(30, 3),
            ratatui::layout::Rect::new(0, 0, 40, 12),
        );

        assert_eq!(app.active_tab(), widgets::Tab::Files);
    }
}
