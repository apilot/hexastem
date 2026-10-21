//! Виджеты TUI: чистые функции рендера над собственными view-структурами.
//!
//! Контракт subtask 02: `render_*(frame, area, &view)` не имеет side-effects
//! и не знает про `App`/раннер — seq 03 отображает `EngineEvent`→view,
//! композиция кадра — `render_screen` (кадр: шапка → табы → FILES+DETAILS →
//! footer). Карта координат для мыши: [`tab_at`] / [`file_row_at`] — те же
//! зоны, что у рендера, поэтому клик и отрисовка не расходятся.
//!
//! Ограничения: min 80×24 (проверяется выше по стеку, `tui::MIN_WIDTH`);
//! ширина < [`FULL_LAYOUT_MIN_WIDTH`] — compact-режим (таблица без DETAILS).

use std::ops::Range;
use std::sync::Arc;

use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::canvas::{Canvas, Painter, Shape};
use ratatui::widgets::{Block, BorderType, Cell, Clear, Paragraph, Row, Table, TableState, Widget};
use ratatui::Frame;

use crate::dedup::{KeeperReason, PairReport};
use crate::envelope::StereoEnvelope;
use crate::install::InstallPlan;
use crate::pipeline::EXPECTED_STEM_COUNT;
use crate::tui::devices::{recommend, CudaInstall, DeviceSnapshot, InstalledLib, Recommendation};
use crate::tui::i18n::StrTable;
use crate::tui::log::{LogBuffer, LogEntry};
use crate::tui::sysinstall::{self, OsFamily};
use crate::tui::theme::{self, Theme};

// --- глифы и геометрия ----------------------------------------------------------

/// Уровни громкости для спарклайна GPU: 0 — пусто, 7 — полный блок.
const WAVE_BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
/// Пикселей брайль-сетки в ячейке канваса (горизонталь, вертикаль).
const BRAILLE_PX: (usize, usize) = (2, 4);
/// Высота брайль-карты минимум: 2 текстовые строки = 8 пиксельных рядов.
const WAVE_CANVAS_ROWS_MIN: u16 = 2;
/// Высота брайль-карты максимум: 12 текстовых рядов (48 пиксельных) —
/// крупная карта статус-зоны (решение владельца 2026-10-14); Details держит
/// свою зону в 5 рядах и ограничена площадью, не этой константой.
const WAVE_CANVAS_ROWS_MAX: u16 = 12;
/// Крупная статус-зона с текущим файлом: доля свободной высоты экрана.
const STATUS_ZONE_SHARE: f64 = 0.4;
/// Границы высоты статус-зоны с текущим файлом (текстовых рядов).
const STATUS_ZONE_MIN_ROWS: u16 = 6;
const STATUS_ZONE_MAX_ROWS: u16 = 14;
const BAR_FILLED: char = '█';
const BAR_EMPTY: char = '░';
const PROGRESS_BAR_WIDTH: usize = 12;
const GPU_BAR_WIDTH: usize = 6;
/// Колонок спарклайна утилизации GPU в шапке (btop-стиль).
const GPU_SPARK_WIDTH: usize = 20;
/// Колонок мини-бара глобального прогресса в футере.
const FILES_BAR_WIDTH: usize = 6;
/// Ниже этой ширины DETAILS-колонка скрывается (compact-режим).
const FULL_LAYOUT_MIN_WIDTH: u16 = 100;
/// Ширина DETAILS-колонки: подпись waveform (40 символов) + рамка + запас.
const DETAILS_WIDTH: u16 = 44;
const TAB_COUNT: usize = 5;

// --- стили темы -------------------------------------------------------------------
//
// Хардкод Color::* в рендерах запрещён (задача T2): каждый цвет — слот
// активной Theme. Хелперы pub(crate): переиспользуются popup.rs.

/// Приглушённый текст, пустые бары.
pub(crate) fn dim(t: &Theme) -> Style {
    Style::new().fg(t.dim)
}

/// Заполненные бары, активные элементы.
pub(crate) fn filled(t: &Theme) -> Style {
    Style::new().fg(t.highlight)
}

/// Пустой бар/спарклайн (та же роль, что dim — отдельное имя для читаемости).
pub(crate) fn empty(t: &Theme) -> Style {
    dim(t)
}

/// Заголовки колонок/панелей.
pub(crate) fn header(t: &Theme) -> Style {
    Style::new().fg(t.accent).add_modifier(Modifier::BOLD)
}

/// Подсказки клавиш.
pub(crate) fn hint(t: &Theme) -> Style {
    Style::new().fg(t.hint)
}

/// Акцент: выбранная вкладка, сводка, подписи.
pub(crate) fn accent(t: &Theme) -> Style {
    Style::new().fg(t.accent)
}

/// Ошибочный текст.
pub(crate) fn error(t: &Theme) -> Style {
    Style::new().fg(t.err)
}

/// Рамка панели.
pub(crate) fn border(t: &Theme) -> Style {
    Style::new().fg(t.border)
}

/// Приглушённая рамка.
pub(crate) fn border_dim(t: &Theme) -> Style {
    Style::new().fg(t.border_dim)
}

// --- бейджи ----------------------------------------------------------------------

/// Статус файла в таблице. Текст + цвет (`color-not-only`): бейдж читается
/// и без различения цветов.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileBadge {
    /// Обрабатывается.
    Run,
    /// Готов: стемы на NAS, исходник переименован.
    Ok,
    /// Ошибка.
    Fail,
    /// Пропущен (resume по `CONVERTED_`).
    Skip,
    /// Дубль (решение дедупликации).
    Dup,
}

impl FileBadge {
    /// Текст бейджа (локализованный; фикс. ширина — на рендере).
    pub fn label(self, tr: &StrTable) -> &'static str {
        match self {
            Self::Run => tr.badge_run,
            Self::Ok => tr.badge_ok,
            Self::Fail => tr.badge_fail,
            Self::Skip => tr.badge_skip,
            Self::Dup => tr.badge_dup,
        }
    }

    /// Ячейка бейджа: ФИКСИРОВАННАЯ ширина 4 в обеих локалях — колонка
    /// таблицы не «пляшет» (английские метки короче — добиваются пробелом).
    pub fn cell(self, tr: &StrTable) -> String {
        format!("{:<4}", self.label(tr))
    }

    /// Цвет статуса (дополняет текст, не заменяет его).
    pub fn style(self, t: &Theme) -> Style {
        let color = match self {
            Self::Run => t.highlight,
            Self::Ok => t.ok,
            Self::Fail => t.err,
            Self::Skip => t.accent,
            Self::Dup => t.dup,
        };
        Style::new().fg(color).add_modifier(Modifier::BOLD)
    }
}

// --- view-структуры --------------------------------------------------------------

/// Шапка: подключение + индикатор загрузки модели. `gpu: None` → «GPU: n/a»
/// (поллер — seq 06).
#[derive(Debug, Clone, Default)]
pub struct HeaderView {
    /// Хост SMB.
    pub host: String,
    /// Имя шары.
    pub share: String,
    /// Удалённая директория прогона.
    pub remote_dir: String,
    /// Снимок GPU-поллера, когда он поднят.
    pub gpu: Option<GpuView>,
    /// Имя вычислительного устройства движка (событие `device`):
    /// шапка показывает «Считает: <name>»; `None` — слот скрыт, GPU-виджет
    /// живёт прежней семантикой («GPU: n/a» до данных поллера).
    pub compute_device: Option<String>,
    /// Прогресс загрузки модели (`Some` — видимый индикатор «модель: NN%»,
    /// гаснет по достижении 100%).
    pub model_pct: Option<f64>,
}

/// Снимок GPU для шапки (заполняет seq 06 из nvidia-smi).
#[derive(Debug, Clone, Default)]
pub struct GpuView {
    /// Имя GPU.
    pub name: String,
    /// Занято VRAM, GiB.
    pub used_gib: f32,
    /// Всего VRAM, GiB.
    pub total_gib: f32,
    /// Утилизация, % (`None` — nvidia-smi не даёт: показываем «n/a»).
    pub util_pct: Option<f64>,
    /// История утилизации (%) для спарклайна (btop-стиль).
    pub util_history: Vec<u8>,
}

/// Строка таблицы файлов (UI-модель; источник — маппинг EngineEvent, seq 03).
#[derive(Debug, Clone)]
pub struct FileRowView {
    /// Статус-бейдж.
    pub badge: FileBadge,
    /// Имя файла.
    pub name: String,
    /// Текущая стадия (`scan`/`download`/`separate`/…).
    pub stage: String,
    /// Прогресс отдельной стадии, 0..=100.
    pub pct: f64,
    /// `true` — pct оценочный (драйвер): UI помечает тильдой «~NN%».
    pub estimated: bool,
    /// Готовых стемов (`Some(x)` — счётчик известен); `None` — неизвестен:
    /// колонка STEMS рисует «—», а не врущее «0/6».
    pub stems_done: Option<u8>,
    /// Секунд с входа в текущую стадию (`None` — таймер не идёт).
    pub stage_elapsed: Option<f64>,
    /// Фаза неопределённого прогресса (тики): `Some` — анимированный бар
    /// вместо «мёртвых 0%» на стадиях download/upload/rename.
    pub indeterminate: Option<u64>,
}

/// Состояние стема в чеклисте Details.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StemState {
    /// Готов (`✓`).
    Done,
    /// В работе (`▸`).
    Current,
    /// Ожидает (`·`).
    Pending,
}

/// Один стем чеклиста Details.
#[derive(Debug, Clone)]
pub struct StemView {
    /// Имя стема (`vocals`, `drums`, …).
    pub name: String,
    /// Состояние.
    pub state: StemState,
}

/// Огибающая громкости (стерео-карта «в зеркале», брайль-версия): верхняя
/// половина — L (вверх от центра), нижняя — R; серые пики непройденной
/// части, пройденная — градиентом по амплитуде пикселя.
#[derive(Debug, Clone, Default)]
pub struct WaveformView {
    /// Прогресс separate, 0..=100.
    pub pct: f64,
    /// Длительность трека, сек (`None` — метки времени скрыты).
    pub duration_secs: Option<f64>,
    /// `true` — pct оценочный: подпись с тильдой «~NN%».
    pub estimated: bool,
    /// Стерео-огибающая по каналам 0..1 (seq 03, `wav_stereo_envelope`);
    /// пустая → fallback-бар.
    pub envelope: Arc<StereoEnvelope>,
}

/// Панель Details выбранного файла.
#[derive(Debug, Clone, Default)]
pub struct DetailsView {
    /// Имя файла.
    pub name: String,
    /// Текущая стадия.
    pub stage: String,
    /// Источник (путь/имя исходника).
    pub source: String,
    /// Оценка остатка, сек.
    pub eta_secs: Option<f64>,
    /// Формат выходных стемов (`flac`).
    pub format: String,
    /// Чеклист стемов `✓/▸/·`.
    pub stems: Vec<StemView>,
    /// Последние события (порядок: старые → новые).
    pub events: Vec<String>,
    /// Waveform-прогресс.
    pub waveform: WaveformView,
}

/// Footer: подсказка клавиш + сводка прогона + имя активной темы.
#[derive(Debug, Clone, Default)]
pub struct FooterView {
    /// Сводка справа (`OK 3 · FAIL 1 · DUP 2 · ETA 04:12`).
    pub summary: String,
    /// Имя активной темы (после сводки; пустое — не показывать).
    pub theme_name: String,
}

/// Индикатор текущего файла (статус-строка над контентом, «крупно»).
#[derive(Debug, Clone, Default)]
pub struct CurrentFileView {
    /// Имя файла.
    pub name: String,
    /// Стадия.
    pub stage: String,
    /// Процент стадии (`None` — стадия без процента: индeterminate-бар).
    pub pct: Option<f64>,
    /// `true` — pct оценочный: метка «~NN%» вместо «NN%».
    pub estimated: bool,
    /// Фаза анимации (тики): спиннер + бегущий бар.
    pub phase: u64,
    /// Секунд в текущей стадии.
    pub stage_elapsed: f64,
    /// Огибающая текущего файла: брайль-карта на всю ширину статус-зоны
    /// (пустые пики → fallback-бар под строкой индикатора).
    pub waveform: WaveformView,
}

/// Табы основного экрана (клики мышью — [`tab_at`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tab {
    /// Таблица файлов.
    #[default]
    Files,
    /// Дедупликация.
    Dedup,
    /// Журнал.
    Log,
    /// Справка.
    Help,
    /// Устройства: скан железа + рекомендация бэкенда.
    Devices,
}

/// Порядок и подписи табов (индекс = клавиша 1..5).
pub const TABS: [Tab; TAB_COUNT] = [Tab::Files, Tab::Dedup, Tab::Log, Tab::Help, Tab::Devices];

impl Tab {
    /// Подпись таба с номером клавиши (локализованная).
    pub fn label(self, tr: &StrTable) -> &'static str {
        match self {
            Self::Files => tr.tab_files,
            Self::Dedup => tr.tab_dedup,
            Self::Log => tr.tab_log,
            Self::Help => tr.tab_help,
            Self::Devices => tr.tab_devices,
        }
    }

    /// Таб по индексу клавиши (0-based).
    pub fn from_index(index: usize) -> Option<Self> {
        TABS.get(index).copied()
    }
}

/// Фаза установщика для рендера (ослабленный взгляд на `App::InstallPhase`):
/// попап рисует mod.rs отдельно, здесь важны планирование/загрузка.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum InstallPhaseUi {
    /// Установщик неактивен.
    #[default]
    Idle,
    /// Собирается план (сеть) — строка в панели.
    Planning,
    /// Открыт попап (панель продолжает показывать карточку).
    Confirm,
    /// Скачивание/распаковка идёт — строка прогресса в панели.
    Running,
}

/// Взгляд панели устройств на установщик (заполняет mod.rs из `App`).
#[derive(Debug, Clone, Default)]
pub struct InstallPanelView {
    pub phase: InstallPhaseUi,
    /// `(компонент, pct компонента, pct общий)`; `None` — прогресса нет.
    pub progress: Option<(String, f64, f64)>,
    /// Одноразовое уведомление («уже установлены», «готово», «отменено»).
    pub notice: Option<String>,
    /// Ошибка последней попытки.
    pub error: Option<String>,
}

/// Взгляд на весь кадр (собирает seq 03+ из состояния `App`).
#[derive(Debug, Clone, Default)]
pub struct ScreenView {
    /// Шапка.
    pub header: HeaderView,
    /// Активный таб.
    pub tab: Tab,
    /// Строки таблицы файлов.
    pub files: Vec<FileRowView>,
    /// Индекс выбранной строки таблицы.
    pub selected: Option<usize>,
    /// Панель Details (`None` — ничего не выбрано).
    pub details: Option<DetailsView>,
    /// Footer.
    pub footer: FooterView,
    /// Пары дедупликации последнего прогона (таб Dedup).
    pub dedup_pairs: Vec<PairReport>,
    /// Файлы с нечитаемым заголовком (таб Dedup, примечание).
    pub dedup_unparseable: Vec<String>,
    /// Журнал событий (таб Log).
    pub log: LogBuffer,
    /// Режим ввода фильтра журнала: текст и позиция курсора в символах.
    pub log_filter_input: Option<(String, usize)>,
    /// Баннер над контентом (приоритетнее current): «Прерывание…».
    pub banner: Option<String>,
    /// Индикатор текущего файла в статус-строке (`None` — не показывать).
    pub current: Option<CurrentFileView>,
    /// Снимок устройств (таб Devices); `None` — ещё не сканировали.
    pub devices: Option<DeviceSnapshot>,
    /// Идёт сканирование устройств (индикатор на пустой панели).
    pub devices_scanning: bool,
    /// Установщик CUDA: фаза/прогресс/уведомления (строки в панели Devices).
    pub install: InstallPanelView,
}

/// Прямоугольники зон кадра (рендер и мышь используют одни значения).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScreenZones {
    /// Шапка.
    pub header: Rect,
    /// Полоса табов.
    pub tabs: Rect,
    /// Статус-строка: баннер отмены или индикатор текущего файла.
    pub status: Rect,
    /// FILES (+ DETAILS в полном режиме).
    pub content: Rect,
    /// Footer.
    pub footer: Rect,
}

// --- чистые хелперы (unit-тестируемые) ------------------------------------------

/// `MM:SS` (минуты не заворачиваются: 3600 c → `60:00`); отрицательное → `00:00`.
pub fn format_mmss(secs: f64) -> String {
    let total = secs.max(0.0).floor() as u64;
    format!("{:02}:{:02}", total / 60, total % 60)
}

/// Прогресс → (обработано, осталось) сек; `pct` обрезается в 0..=100.
pub fn split_progress(duration_secs: f64, pct: f64) -> (f64, f64) {
    let duration = duration_secs.max(0.0);
    let done = duration * pct.clamp(0.0, 100.0) / 100.0;
    (done, duration - done)
}

/// Прогресс-бар из полуколонок: `████░░░░` (unicode-safe, моно-ширина).
pub fn progress_bar(pct: f64, width: usize) -> String {
    let (filled, empty) = progress_bar_parts(pct, width);
    format!("{filled}{empty}")
}

/// Части прогресс-бара для раздельной стилизации (заполнено/остаток).
pub fn progress_bar_parts(pct: f64, width: usize) -> (String, String) {
    let filled = fill_columns(pct, width);
    (
        BAR_FILLED.to_string().repeat(filled),
        BAR_EMPTY.to_string().repeat(width - filled),
    )
}

/// Число заполненных колонок: `floor(pct% × width)`, граница — на колонке.
fn fill_columns(pct: f64, width: usize) -> usize {
    let clamped = pct.clamp(0.0, 100.0);
    ((clamped / 100.0) * width as f64).floor() as usize
}

/// Уровень спарклайна: значение 0..=100 → индекс блока `▁..█`.
fn spark_level(value: u8) -> usize {
    let scaled = f64::from(value.min(100)) / 100.0 * (WAVE_BLOCKS.len() - 1) as f64;
    scaled.round() as usize
}

/// Спарклайн истории (btop-стиль): последние `width` значений, каждый — блок
/// `▁▂▃▄▅▆▇█` по величине; недостающие колонки слева — пробелы.
pub fn sparkline(history: &[u8], width: usize) -> String {
    let skip = history.len().saturating_sub(width);
    let bars: String = history[skip..]
        .iter()
        .map(|v| WAVE_BLOCKS[spark_level(*v)])
        .collect();
    format!("{}{bars}", " ".repeat(width - (history.len() - skip)))
}

/// Глобальная полоса футера по завершённым/всего: «файлы 1/3 ██░░░░ 33%».
/// Заполнение округляется (не floor): 1/3 даёт 2 из 6 колонок, как в btop.
pub fn files_progress(tr: &StrTable, done: usize, total: usize) -> String {
    if total == 0 {
        return format!("{} 0/0", tr.files_word);
    }
    let pct = done as f64 / total as f64 * 100.0;
    let filled = (pct / 100.0 * FILES_BAR_WIDTH as f64).round() as usize;
    let bar = format!(
        "{}{}",
        BAR_FILLED.to_string().repeat(filled),
        BAR_EMPTY.to_string().repeat(FILES_BAR_WIDTH - filled),
    );
    format!("{} {done}/{total} {bar} {pct:.0}%", tr.files_word)
}

/// Неопределённый прогресс (download/upload без процента): бегущее окно
/// заполненных колонок; `phase` — номер тика (анимация при перерисовке).
pub fn indeterminate_bar(phase: u64, width: usize) -> String {
    if width == 0 {
        return String::new();
    }
    let fill = (width / 4).clamp(1, width);
    let pos = (phase as usize) % (width + fill);
    (0..width)
        .map(|col| {
            if (pos..pos + fill).contains(&col) {
                BAR_FILLED
            } else {
                BAR_EMPTY
            }
        })
        .collect()
}

/// ETA прогона: среднее время на завершённый файл × остаток.
/// `None` — считать нечем (ни одного завершённого) или всё завершено.
pub fn eta_secs(elapsed_secs: f64, done: usize, total: usize) -> Option<f64> {
    if done == 0 || total == 0 || done >= total {
        return None;
    }
    Some(elapsed_secs / done as f64 * (total - done) as f64)
}

/// Ячейка стадии с тикающим таймером: `download · 00:12` (без таймера — как есть).
pub fn stage_cell(stage: &str, stage_elapsed: Option<f64>) -> String {
    match stage_elapsed {
        Some(secs) => format!("{stage} · {}", format_mmss(secs)),
        None => stage.to_string(),
    }
}

/// Кадры спиннера для статус-строки (анимация по тикам).
const SPINNER: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

/// Символ спиннера по фазе тиков.
pub fn spinner(phase: u64) -> char {
    SPINNER[(phase as usize) % SPINNER.len()]
}

/// Амплитуда пиксельной колонки 0..=1: сжатие — max по окну `peaks`,
/// растяжение — ближайший сэмпл (переиспользует ресемплинг текстовой карты).
fn pixel_amplitude(peaks: &[f32], px: usize, px_w: usize) -> f32 {
    column_peak(peaks, px, px_w).clamp(0.0, 1.0)
}

/// Диапазон рядов верхней половины (канал L): от центра вверх на
/// `ceil(a × полцентра)` рядов; `None` — тишина. Даже шёпот даёт видимую
/// точку (ceil), максимум занимает всю половину.
fn up_span(amplitude: f32, rows_px: usize) -> Option<(usize, usize)> {
    let center = rows_px / 2;
    let half = (amplitude.clamp(0.0, 1.0) * center as f32).ceil() as usize;
    (half > 0).then_some((center - half, center - 1))
}

/// Диапазон рядов нижней половины (канал R): от центра вниз — карта «в зеркале».
fn down_span(amplitude: f32, rows_px: usize) -> Option<(usize, usize)> {
    let center = rows_px / 2;
    let half = (amplitude.clamp(0.0, 1.0) * center as f32).ceil() as usize;
    (half > 0).then_some((center, center + half - 1))
}

/// Вертикальные следы стерео-огибающей для колонок `range` пиксельной сетки:
/// L — вверх от центра, R — вниз («в зеркале»); каждый пиксель красится
/// цветом от амплитуды колонки (градиент пройденной части / серый).
struct EnvelopeTrace<'a> {
    envelope: &'a StereoEnvelope,
    px_w: usize,
    px_h: usize,
    range: Range<usize>,
    /// Активная тема: источник цветов пикселей.
    theme: &'a Theme,
    /// Градиент ok→warn→err (пройденная часть) или серый (непройденная).
    gradient: bool,
}

impl Shape for EnvelopeTrace<'_> {
    fn draw(&self, painter: &mut Painter) {
        for px in self.range.clone() {
            let left = pixel_amplitude(&self.envelope.left, px, self.px_w);
            if let Some((top, bottom)) = up_span(left, self.px_h) {
                let color = if self.gradient {
                    theme::amplitude_color(self.theme, left)
                } else {
                    self.theme.dim
                };
                for py in top..=bottom {
                    painter.paint(px, py, color);
                }
            }
            let right = pixel_amplitude(&self.envelope.right, px, self.px_w);
            if let Some((top, bottom)) = down_span(right, self.px_h) {
                let color = if self.gradient {
                    theme::amplitude_color(self.theme, right)
                } else {
                    self.theme.dim
                };
                for py in top..=bottom {
                    painter.paint(px, py, color);
                }
            }
        }
    }
}

/// Пик колонки: сжатие — max по окну, растяжение — ближайший сэмпл.
fn column_peak(peaks: &[f32], col: usize, columns: usize) -> f32 {
    if peaks.is_empty() {
        return 0.0;
    }
    let start = col * peaks.len() / columns;
    if peaks.len() <= columns {
        return peaks[start];
    }
    let end = ((col + 1) * peaks.len() / columns).max(start + 1);
    peaks[start..end.min(peaks.len())]
        .iter()
        .copied()
        .fold(0.0_f32, f32::max)
}

// --- рендеры ---------------------------------------------------------------------

/// Шапка: `hexastem ─ //host/share ─ dir ─ GPU [бар] mem`.
pub fn render_header(frame: &mut Frame, area: Rect, view: &HeaderView, t: &Theme, tr: &StrTable) {
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .title(" hexastem ")
        .border_style(border(t));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.is_empty() {
        return;
    }
    let line = Line::from(header_spans(view, t, tr));
    frame.render_widget(Paragraph::new(line), inner);
}

/// Спаны шапки: подключение, директория, загрузка модели, GPU-слот.
fn header_spans(view: &HeaderView, t: &Theme, tr: &StrTable) -> Vec<Span<'static>> {
    let mut spans = vec![
        Span::styled("hexastem", header(t)),
        Span::raw(" ─ "),
        Span::styled(format!("//{}/{}", view.host, view.share), accent(t)),
        Span::raw(" ─ "),
        Span::raw(view.remote_dir.clone()),
    ];
    if let Some(pct) = view.model_pct {
        // Глобальная загрузка модели: видна только пока идёт (до 100%).
        spans.push(Span::raw(" ─ "));
        spans.push(Span::styled((tr.model_loading)(pct), filled(t)));
    }
    // Устройство движка («Считает: RTX 4090» / «cpu»): пока движок не
    // сообщил — слота нет, GPU-виджет остаётся прежним.
    if let Some(name) = &view.compute_device {
        spans.push(Span::raw(" ─ "));
        spans.push(Span::styled((tr.computing_on)(name), filled(t)));
    }
    spans.push(Span::raw(" ─ "));
    spans.extend(gpu_spans(view.gpu.as_ref(), t, tr));
    spans
}

/// GPU-слот: `None` → `GPU: n/a` (graceful без поллера); иначе утилизация
/// «NN%» + спарклайн истории (btop-стиль) + VRAM-бар `▓ X/Y GiB`. Без данных
/// утилизации — «n/a», VRAM остаётся (поллер мог не дать util_percent).
fn gpu_spans(gpu: Option<&GpuView>, t: &Theme, tr: &StrTable) -> Vec<Span<'static>> {
    let Some(gpu) = gpu else {
        return vec![Span::styled(tr.gpu_na.to_string(), dim(t))];
    };
    let mut spans = vec![Span::styled("GPU ", dim(t))];
    match gpu.util_pct {
        Some(pct) => {
            spans.push(Span::styled(format!("{pct:.0}%"), filled(t)));
            spans.push(Span::styled(
                format!(" {} ", sparkline(&gpu.util_history, GPU_SPARK_WIDTH)),
                filled(t),
            ));
        }
        None => spans.push(Span::styled("n/a ", dim(t))),
    }
    spans.push(Span::styled("▓ ", filled(t)));
    let pct = if gpu.total_gib > 0.0 {
        f64::from(gpu.used_gib) / f64::from(gpu.total_gib) * 100.0
    } else {
        0.0
    };
    let (filled_part, empty_part) = progress_bar_parts(pct, GPU_BAR_WIDTH);
    spans.push(Span::styled(filled_part, filled(t)));
    spans.push(Span::styled(empty_part, empty(t)));
    spans.push(Span::styled(
        format!(" {:.1}/{:.1}GiB", gpu.used_gib, gpu.total_gib),
        dim(t),
    ));
    spans
}

/// Полоса табов: 4 равные зоны, активный подсвечен (зоны = [`tab_at`]).
pub fn render_tab_bar(frame: &mut Frame, area: Rect, selected: Tab, t: &Theme, tr: &StrTable) {
    let chunks = Layout::horizontal([Constraint::Fill(1); TAB_COUNT]).split(area);
    for (tab, chunk) in TABS.iter().zip(chunks.iter()) {
        let style = if *tab == selected {
            Style::new().fg(t.accent).add_modifier(Modifier::BOLD)
        } else {
            dim(t)
        };
        let line = Line::from(tab.label(tr))
            .style(style)
            .alignment(Alignment::Center);
        frame.render_widget(Paragraph::new(line), *chunk);
    }
}

/// Таблица файлов; пустой список → empty-state подсказка.
pub fn render_files(
    frame: &mut Frame,
    area: Rect,
    files: &[FileRowView],
    selected: Option<usize>,
    t: &Theme,
    tr: &StrTable,
) {
    if files.is_empty() {
        render_files_empty(frame, area, t, tr);
        return;
    }
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .title(tr.files_title)
        .border_style(border(t));
    let header = Row::new([
        tr.th_st,
        tr.th_stage,
        tr.th_file,
        tr.th_progress,
        tr.th_stems,
    ])
    .style(header(t));
    let rows: Vec<Row> = files.iter().map(|view| file_row(view, t, tr)).collect();
    let widths = [
        Constraint::Length(5),
        Constraint::Length(16),
        Constraint::Min(8),
        Constraint::Length(18),
        Constraint::Length(6),
    ];
    let table = Table::new(rows, widths)
        .header(header)
        .block(block)
        .row_highlight_style(
            Style::new()
                .fg(t.selection)
                .add_modifier(Modifier::REVERSED),
        )
        .highlight_symbol("▸ ");
    let mut state = TableState::default();
    state.select(selected);
    frame.render_stateful_widget(table, area, &mut state);
}

/// Empty-state таблицы: «нет файлов — Esc → настройка».
fn render_files_empty(frame: &mut Frame, area: Rect, t: &Theme, tr: &StrTable) {
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .title(tr.files_title)
        .border_style(border(t));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.is_empty() {
        return;
    }
    let hint = Line::from(tr.no_files_hint)
        .style(dim(t))
        .alignment(Alignment::Center);
    frame.render_widget(Paragraph::new(hint), inner);
}

/// Строка таблицы: бейдж / стадия(+таймер) / имя / прогресс или
/// индeterminate-бар / стемы (моно-цифры).
fn file_row(view: &FileRowView, t: &Theme, tr: &StrTable) -> Row<'static> {
    let badge = Cell::from(Span::styled(view.badge.cell(tr), view.badge.style(t)));
    let stage = Cell::from(Span::styled(
        stage_cell(&view.stage, view.stage_elapsed),
        dim(t),
    ));
    let name = Cell::from(view.name.clone());
    let progress = match view.indeterminate {
        // Стадия без процента: анимированный бар вместо «мёртвых 0%».
        Some(phase) => Cell::from(Line::from(vec![
            Span::styled(indeterminate_bar(phase, PROGRESS_BAR_WIDTH), filled(t)),
            Span::styled("  ··", dim(t)),
        ])),
        None => {
            let (filled_part, empty_part) = progress_bar_parts(view.pct, PROGRESS_BAR_WIDTH);
            // Оценочный процент честно помечаем тильдой (~63%), фактический — как раньше.
            let label = if view.estimated {
                format!("~{:.0}%", view.pct)
            } else {
                format!(" {:>3.0}%", view.pct)
            };
            Cell::from(Line::from(vec![
                Span::styled(filled_part, filled(t)),
                Span::styled(empty_part, empty(t)),
                Span::raw(label),
            ]))
        }
    };
    // Счётчик стемов: неизвестен — «—», а не врущее «0/6» (честная колонка).
    let stems = Cell::from(stems_cell(view.stems_done, tr));
    Row::new([badge, stage, name, progress, stems])
}

/// Ячейка счётчика стемов: `x/6`; пока счётчик неизвестен — «—»
/// (честная колонка: нет данных — не рисуем «0/6»).
fn stems_cell(done: Option<u8>, tr: &StrTable) -> String {
    match done {
        Some(count) => format!("{count}/{EXPECTED_STEM_COUNT}"),
        None => tr.stems_unknown.to_string(),
    }
}

/// Панель Details выбранного файла; `None` → пустое состояние.
pub fn render_details_or_empty(
    frame: &mut Frame,
    area: Rect,
    view: Option<&DetailsView>,
    t: &Theme,
    tr: &StrTable,
) {
    match view {
        Some(details) => render_details(frame, area, details, t, tr),
        None => render_details_empty(frame, area, t, tr),
    }
}

/// Details: заголовок, стадия/ETA, источник, формат, стемы, события + waveform.
pub fn render_details(frame: &mut Frame, area: Rect, view: &DetailsView, t: &Theme, tr: &StrTable) {
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .title(tr.details_title)
        .border_style(border(t));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.is_empty() {
        return;
    }
    // Waveform — фикс. блок снизу (брайль-карта 3 ряда + подпись + метки),
    // текст — сверху.
    let chunks = Layout::vertical([Constraint::Min(1), Constraint::Length(5)]).split(inner);
    frame.render_widget(
        Paragraph::new(details_lines(view, t, tr, chunks[0].height as usize)),
        chunks[0],
    );
    render_waveform(frame, chunks[1], &view.waveform, t, tr);
}

/// Строки текстовой части Details (без waveform).
fn details_lines(
    view: &DetailsView,
    t: &Theme,
    tr: &StrTable,
    max_lines: usize,
) -> Vec<Line<'static>> {
    let eta = match view.eta_secs {
        Some(secs) => format!(" · ETA {}", format_mmss(secs)),
        None => String::new(),
    };
    let mut lines = vec![
        Line::from(view.name.clone()).style(header(t)),
        Line::from(format!("{} {}{eta}", tr.details_stage, view.stage)),
        Line::from(format!("{} {}", tr.details_source, view.source)),
        Line::from(format!("{} {}", tr.details_format, view.format)),
        stems_line(&view.stems, t),
        Line::from(tr.details_events).style(dim(t)),
    ];
    // События — последние, сколько влезает (новые снизу).
    let free = max_lines.saturating_sub(lines.len());
    let visible = view.events.len().min(free);
    lines.extend(
        view.events[view.events.len() - visible..]
            .iter()
            .map(|event| Line::from(format!("  {event}")).style(dim(t))),
    );
    lines
}

/// Чеклист стемов одной строкой: `✓ vocals  ▸ drums  · bass …`.
fn stems_line(stems: &[StemView], t: &Theme) -> Line<'static> {
    let spans: Vec<Span> = stems
        .iter()
        .flat_map(|stem| {
            let (glyph, style) = match stem.state {
                StemState::Done => ("✓", Style::new().fg(t.ok)),
                StemState::Current => ("▸", Style::new().fg(t.highlight)),
                StemState::Pending => ("·", dim(t)),
            };
            let name = stem.name.clone();
            [
                Span::styled(format!("{glyph} {name}"), style),
                Span::raw("  "),
            ]
        })
        .collect();
    Line::from(spans)
}

/// Пустое состояние Details (ничего не выбрано).
fn render_details_empty(frame: &mut Frame, area: Rect, t: &Theme, tr: &StrTable) {
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .title(tr.details_title)
        .border_style(border(t));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.is_empty() {
        return;
    }
    let hint = Line::from(tr.details_empty)
        .style(dim(t))
        .alignment(Alignment::Center);
    frame.render_widget(Paragraph::new(hint), inner);
}

/// Waveform-прогресс: подпись, брайль-карта стерео-огибающей (Canvas от 2
/// до 12 рядов — сколько даёт зона), метки времени. Без огибающей или в
/// тесную высоту — прежний fallback.
pub fn render_waveform(
    frame: &mut Frame,
    area: Rect,
    view: &WaveformView,
    t: &Theme,
    tr: &StrTable,
) {
    if area.is_empty() {
        return;
    }
    if !view.envelope.left.is_empty() {
        if let Some((canvas, label, labels)) = wave_areas(area, view.duration_secs.is_some()) {
            frame.render_widget(envelope_canvas(view, t, canvas), canvas);
            frame.render_widget(Paragraph::new(waveform_label_line(view, t, tr)), label);
            if let Some(labels_area) = labels {
                let duration = view.duration_secs.unwrap_or_default();
                frame.render_widget(
                    Paragraph::new(time_labels(duration, labels_area.width as usize, t)),
                    labels_area,
                );
            }
            return;
        }
    }
    render_waveform_fallback(frame, area, view, t, tr);
}

/// Разметка виджета: брайль-карта (от [`WAVE_CANVAS_ROWS_MIN`] до
/// [`WAVE_CANVAS_ROWS_MAX`] рядов), под ней подпись, ниже метки времени,
/// когда влезают; `None` — на карту даже минимума высоты нет (fallback).
fn wave_areas(area: Rect, with_labels: bool) -> Option<(Rect, Rect, Option<Rect>)> {
    if area.height < WAVE_CANVAS_ROWS_MIN + 1 {
        return None;
    }
    let labels = with_labels && area.height >= WAVE_CANVAS_ROWS_MIN + 2;
    let canvas_rows = (area.height - 1 - u16::from(labels)).min(WAVE_CANVAS_ROWS_MAX);
    let rows = Layout::vertical([
        Constraint::Length(canvas_rows),
        Constraint::Length(1),
        Constraint::Length(u16::from(labels)),
    ])
    .split(area);
    Some((rows[0], rows[1], labels.then_some(rows[2])))
}

/// Брайль-канвас: серые пики всей карты, поверх — пройденная часть
/// градиентом по амплитуде пикселя. Один слой: ячейка брайля хранит один
/// цвет, порядок отрисовки (серые → цвет) красит граничную ячейку заливкой
/// — граница с точностью пиксельной колонки.
fn envelope_canvas<'a>(view: &'a WaveformView, t: &'a Theme, area: Rect) -> impl Widget + 'a {
    let px_w = usize::from(area.width) * BRAILLE_PX.0;
    let px_h = usize::from(area.height) * BRAILLE_PX.1;
    let fill = fill_columns(view.pct, px_w);
    let envelope: &StereoEnvelope = &view.envelope;
    Canvas::default()
        .marker(Marker::Braille)
        .x_bounds([0.0, px_w.saturating_sub(1) as f64])
        .y_bounds([0.0, px_h.saturating_sub(1) as f64])
        .paint(move |ctx| {
            let gray = EnvelopeTrace {
                envelope,
                px_w,
                px_h,
                range: fill..px_w,
                theme: t,
                gradient: false,
            };
            let passed = EnvelopeTrace {
                envelope,
                px_w,
                px_h,
                range: 0..fill,
                theme: t,
                gradient: true,
            };
            ctx.draw(&gray);
            ctx.draw(&passed);
        })
}

/// Fallback (нет пиков / тесно): подпись + обычный прогресс-бар (+ метки).
fn render_waveform_fallback(
    frame: &mut Frame,
    area: Rect,
    view: &WaveformView,
    t: &Theme,
    tr: &StrTable,
) {
    let mut lines = vec![waveform_label_line(view, t, tr)];
    if area.height > 1 {
        let (filled_part, empty_part) = progress_bar_parts(view.pct, area.width as usize);
        lines.push(Line::from(vec![
            Span::styled(filled_part, filled(t)),
            Span::styled(empty_part, empty(t)),
        ]));
    }
    if area.height > 2 {
        if let Some(duration) = view.duration_secs {
            lines.push(time_labels(duration, area.width as usize, t));
        }
    }
    frame.render_widget(Paragraph::new(lines), area);
}

/// Подпись «[~]NN%[ · обработано MM:SS · осталось MM:SS]».
fn waveform_label_line(view: &WaveformView, t: &Theme, tr: &StrTable) -> Line<'static> {
    Line::from(waveform_label(view, tr)).style(accent(t))
}

fn waveform_label(view: &WaveformView, tr: &StrTable) -> String {
    let mark = if view.estimated { "~" } else { "" };
    match view.duration_secs {
        Some(duration) => {
            let (done, left) = split_progress(duration, view.pct);
            format!(
                "{mark}{:.0}% · {} {} · {} {}",
                view.pct,
                tr.wf_processed,
                format_mmss(done),
                tr.wf_left,
                format_mmss(left)
            )
        }
        None => format!("{mark}{:.0}%", view.pct),
    }
}

/// Метки времени по краям: `00:00` … длительность.
fn time_labels(duration: f64, width: usize, t: &Theme) -> Line<'static> {
    let right = format_mmss(duration);
    let pad = " ".repeat(width.saturating_sub(5 + right.len()));
    Line::from(vec![
        Span::styled("00:00", dim(t)),
        Span::raw(pad),
        Span::styled(right, dim(t)),
    ])
}

/// Footer: подсказки клавиш слева, сводка справа, за ней — имя активной темы.
/// Не влезают подсказки+хвост — остаются сводка и тема (сводка пуста —
/// только тема; пусты оба — место целиком подсказкам).
pub fn render_footer(frame: &mut Frame, area: Rect, view: &FooterView, t: &Theme, tr: &StrTable) {
    if area.is_empty() {
        return;
    }
    let hints_width = tr.keyhints.chars().count();
    let name = &view.theme_name;
    let tail = !name.is_empty();
    let summary = &view.summary;
    // Хвост = сводка (если есть) + разделитель + имя темы.
    let tail_width = summary.chars().count() + if tail { name.chars().count() + 3 } else { 0 };
    let hints_fit =
        (summary.is_empty() && !tail) || area.width as usize > hints_width + tail_width + 1;
    let mut spans = Vec::new();
    if hints_fit {
        spans.push(Span::styled(tr.keyhints.to_string(), hint(t)));
        if tail || !summary.is_empty() {
            let gap = (area.width as usize).saturating_sub(hints_width + tail_width);
            spans.push(Span::raw(" ".repeat(gap.max(1))));
        }
    }
    if !summary.is_empty() {
        spans.push(Span::styled(summary.clone(), accent(t)));
        if tail {
            spans.push(Span::styled(" · ", dim(t)));
        }
    }
    if tail {
        spans.push(Span::styled(name.clone(), dim(t)));
    }
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

// --- табы Dedup / Log / Help и confirm-диалог ------------------------------------

/// Человекочитаемая причина выбора хранителя. Единственный источник текста:
/// используют таблица Dedup и журнал (mod.rs).
pub fn keeper_reason_label(reason: &KeeperReason, tr: &StrTable) -> String {
    match reason {
        KeeperReason::SoleCandidate => tr.reason_sole.to_string(),
        KeeperReason::OnlyNonClipped => tr.reason_no_clip.to_string(),
        KeeperReason::CleanerDynamics { margin_db } => (tr.reason_dynamic)(f64::from(*margin_db)),
        KeeperReason::Louder { margin_db } => (tr.reason_louder)(f64::from(*margin_db)),
        KeeperReason::AllClipped { margin_db } => (tr.reason_all_clipped)(f64::from(*margin_db)),
    }
}

/// Corr по окнам: `0.99/1.00/0.99` (tabular-цифры, моноширинный шрифт).
fn corr_cells(corr: &[f32]) -> String {
    corr.iter()
        .map(|c| format!("{c:.2}"))
        .collect::<Vec<_>>()
        .join("/")
}

/// Флаг клипа пары: текст + цвет (`color-not-only`). `K` — хранитель,
/// `D` — дубль, `KD` — оба, `—` — никто.
fn clip_flag(kept_clipping: bool, dup_clipping: bool, t: &Theme) -> (&'static str, Style) {
    match (kept_clipping, dup_clipping) {
        (false, false) => ("—", dim(t)),
        (true, false) => ("K", error(t)),
        (false, true) => ("D", error(t)),
        (true, true) => ("KD", error(t)),
    }
}

/// Таблица дедупликации (таб Dedup): пары дубль → хранитель; пустой итог —
/// заглушка; под таблицей — примечание о нечитаемых WAV.
pub fn render_dedup(
    frame: &mut Frame,
    area: Rect,
    pairs: &[PairReport],
    unparseable: &[String],
    t: &Theme,
    tr: &StrTable,
) {
    let (content, note) = split_dedup_note(area, unparseable);
    if pairs.is_empty() {
        render_dedup_empty(frame, content, t, tr);
    } else {
        render_dedup_table(frame, content, pairs, t, tr);
    }
    if let (Some(note_area), false) = (note, unparseable.is_empty()) {
        let names = unparseable.join(", ");
        let text = (tr.unparseable_note)(&names);
        frame.render_widget(Paragraph::new(text).style(filled(t)), note_area);
    }
}

/// Место под примечание: одна строка внизу, если есть нечитаемые файлы.
fn split_dedup_note(area: Rect, unparseable: &[String]) -> (Rect, Option<Rect>) {
    if unparseable.is_empty() {
        return (area, None);
    }
    let rows = Layout::vertical([Constraint::Min(1), Constraint::Length(1)]).split(area);
    (rows[0], Some(rows[1]))
}

fn render_dedup_empty(frame: &mut Frame, area: Rect, t: &Theme, tr: &StrTable) {
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .title(tr.dedup_title)
        .border_style(border(t));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.is_empty() {
        return;
    }
    frame.render_widget(Paragraph::new(tr.dedup_empty).style(dim(t)), inner);
}

fn render_dedup_table(
    frame: &mut Frame,
    area: Rect,
    pairs: &[PairReport],
    t: &Theme,
    tr: &StrTable,
) {
    let header = Row::new([
        tr.th_dup,
        tr.th_kept,
        tr.th_corr,
        tr.th_gain,
        tr.th_crest,
        tr.th_clip,
        tr.th_ren,
        tr.th_reason,
    ])
    .style(header(t));
    let rows: Vec<Row> = pairs.iter().map(|pair| dedup_row(pair, t, tr)).collect();
    let widths = [
        Constraint::Length(14),
        Constraint::Length(14),
        Constraint::Length(15),
        Constraint::Length(7),
        Constraint::Length(10),
        Constraint::Length(4),
        Constraint::Length(3),
        Constraint::Min(10),
    ];
    frame.render_widget(Table::new(rows, widths).header(header), area);
}

/// Таб «Устройства»: карточка железа + рекомендация бэкенда/варианта модели.
/// Обычная контент-зона таба (стабильный лэйаут кадра не меняется); все
/// стили — слоты темы. `None` без сканирования — пустая рамка (скан придёт
/// событием `DevicesScanned`).
fn render_devices(
    frame: &mut Frame,
    area: Rect,
    devices: Option<&DeviceSnapshot>,
    scanning: bool,
    install: &InstallPanelView,
    t: &Theme,
    tr: &StrTable,
) {
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .title(tr.devices_title)
        .border_style(border(t));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.is_empty() {
        return;
    }
    let Some(snapshot) = devices else {
        if scanning {
            frame.render_widget(Paragraph::new(tr.devices_scanning).style(dim(t)), inner);
        }
        return;
    };
    let mut lines = device_lines(snapshot, t, tr);
    if scanning {
        // Повторный скан поверх уже показанных данных — строкой в конце.
        lines.push(Line::from(Span::styled(tr.devices_scanning, dim(t))));
    }
    lines.extend(install_lines(install, t, tr));
    lines.push(Line::from(String::new()));
    // Подсказки клавиш: рескан всегда, установка — когда есть что ставить,
    // системная установка (`o`) — всегда (read-only справка).
    let mut hints = vec![Span::styled(tr.devices_rescan_hint, hint(t))];
    if install_offer_available(snapshot) {
        hints.push(Span::styled(
            format!(" · {}", tr.devices_install_hint),
            hint(t),
        ));
    }
    hints.push(Span::styled(
        format!(" · {}", tr.devices_sysinstall_hint),
        hint(t),
    ));
    lines.push(Line::from(hints));
    frame.render_widget(Paragraph::new(lines), inner);
}

/// Панель предлагает установку (`i` в подсказке): GPU есть И полный набор
/// hexastem-библиотек ещё не установлен. Без GPU клавиша недоступна.
fn install_offer_available(snapshot: &DeviceSnapshot) -> bool {
    snapshot.gpu.is_some() && !snapshot.cuda_installed_full()
}

/// Строки установщика в панели: планирование / прогресс / уведомление / ошибка.
fn install_lines(install: &InstallPanelView, t: &Theme, tr: &StrTable) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    match install.phase {
        InstallPhaseUi::Planning => {
            lines.push(Line::from(Span::styled(tr.install_planning, dim(t))));
        }
        InstallPhaseUi::Running => {
            if let Some((component, pct, overall)) = install.progress.as_ref() {
                let bar = progress_bar(*pct, PROGRESS_BAR_WIDTH);
                lines.push(Line::from(vec![
                    Span::styled(format!("{} ", tr.install_progressing), header(t)),
                    Span::styled(format!("{component} {bar} {pct:.0}%"), filled(t)),
                    Span::styled(format!(" · {} {overall:.0}%", tr.install_overall), dim(t)),
                ]));
            }
        }
        InstallPhaseUi::Idle | InstallPhaseUi::Confirm => {}
    }
    if let Some(notice) = install.notice.as_deref() {
        lines.push(Line::from(Span::styled(
            notice.to_string(),
            Style::new().fg(t.ok),
        )));
    }
    if let Some(error) = install.error.as_deref() {
        lines.push(Line::from(Span::styled(
            error.to_string(),
            Style::new().fg(t.warn),
        )));
    }
    lines
}

/// Имя компонента для показа: `cuda_cudart` → `cudart` (префикс `cuda_` —
/// технический ключ редист-JSON).
pub fn display_component_name(name: &str) -> &str {
    name.strip_prefix("cuda_").unwrap_or(name)
}

/// Версия до двух сегментов: `12.9.79` → `12.9`, `9.10.2.21` → `9.10`
/// (полные длинные версии в панели не нужны).
fn short_version(version: &str) -> String {
    version.split('.').take(2).collect::<Vec<_>>().join(".")
}

/// Список установленных компонентов для панели: `cudart 12.9, cublas 12.9`.
fn installed_libs_list(libs: &[InstalledLib], tr: &StrTable) -> String {
    let list = libs
        .iter()
        .map(|lib| {
            format!(
                "{} {}",
                display_component_name(&lib.name),
                short_version(&lib.version)
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    (tr.devices_libs_installed)(&list)
}

/// Строки карточки устройств (без рамки и подсказки клавиши). Компактно:
/// CPU и GPU — по одной строке (карточка должна влезать в контент-зону
/// малого экрана 80×24: контент ~10 рядов).
fn device_lines(snapshot: &DeviceSnapshot, t: &Theme, tr: &StrTable) -> Vec<Line<'static>> {
    let cores = (tr.devices_cpu_cores)(snapshot.cpu.cores);
    let cpu_value = match snapshot.cpu.model.as_deref() {
        Some(model) => format!("{model} — {cores}"),
        None => format!("{} — {cores}", tr.devices_unknown),
    };
    let (gpu_value, gpu_style) = match snapshot.gpu.as_ref() {
        Some(gpu) => {
            let vram = gpu
                .vram_mib
                .map(|mib| (tr.devices_vram)(f64::from(mib) / 1024.0))
                .unwrap_or_else(|| tr.devices_vram_unknown.to_string());
            (format!("{} — {vram}", gpu.name), filled(t))
        }
        None => (tr.devices_gpu_none.to_string(), dim(t)),
    };
    // Честное состояние CUDA: драйвер и библиотеки — независимые факты.
    let (driver_value, driver_style) = if snapshot.cuda_driver {
        (tr.devices_driver_present, Style::new().fg(t.ok))
    } else {
        (tr.devices_driver_missing, dim(t))
    };
    let (libs_value, libs_style) = match &snapshot.cuda_install {
        CudaInstall::Installed(libs) => (installed_libs_list(libs, tr), Style::new().fg(t.ok)),
        CudaInstall::Absent if snapshot.cuda_libs_system => {
            (tr.devices_libs_system.to_string(), filled(t))
        }
        // Системные есть, но не мажора 12: провайдер не запустится —
        // честно предлагаем установку своих 12-х.
        CudaInstall::Absent if snapshot.gpu.is_some() && snapshot.cuda_libs_system_mismatch => (
            tr.devices_libs_mismatch.to_string(),
            Style::new().fg(t.warn),
        ),
        CudaInstall::Absent if snapshot.gpu.is_some() => {
            (tr.devices_libs_absent.to_string(), Style::new().fg(t.warn))
        }
        CudaInstall::Absent => (tr.devices_libs_none.to_string(), dim(t)),
    };

    let mut lines = vec![
        label_value(tr.devices_cpu, &cpu_value, filled(t), t),
        label_value(tr.devices_gpu, &gpu_value, gpu_style, t),
        label_value(tr.devices_cuda_driver, driver_value, driver_style, t),
        label_value(tr.devices_cuda_libs, &libs_value, libs_style, t),
        Line::from(Span::styled(tr.devices_cuda_note, dim(t))),
    ];
    if snapshot.model.present {
        let name = snapshot
            .model
            .path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| snapshot.model.path.to_string_lossy().into_owned());
        let size = snapshot
            .model
            .size_gb
            .map(|gb| (tr.devices_model_size)(gb))
            .unwrap_or_default();
        let value = if size.is_empty() {
            name
        } else {
            format!("{name} — {size}")
        };
        lines.push(label_value(tr.devices_model, &value, filled(t), t));
    } else {
        lines.push(label_value(
            tr.devices_model,
            tr.devices_model_missing,
            error(t),
            t,
        ));
    }
    lines.push(Line::from(String::new()));
    lines.extend(reco_lines(snapshot, t, tr));
    lines
}

/// Строка рекомендации (значение + честные пометки) и строка-объяснение.
///
/// Матрица не меняется: если драйвер есть, а библиотек — нет (ни манифеста,
/// ни системных), рекомендация остаётся CUDA — с подписью «после установки
/// библиотек» (реальный вердикт даст движок при старте).
fn reco_lines(snapshot: &DeviceSnapshot, t: &Theme, tr: &StrTable) -> Vec<Line<'static>> {
    let (value, why, note) = match recommend(snapshot) {
        Recommendation::CudaFp32 => (tr.reco_cuda_fp32, tr.reco_cuda_fp32_why, None),
        Recommendation::CudaFp16 => (
            tr.reco_cuda_fp16,
            tr.reco_cuda_fp16_why,
            Some(tr.reco_fp16_note),
        ),
        Recommendation::CpuFp32 => (tr.reco_cpu_fp32, tr.reco_cpu_fp32_why, None),
    };
    let mut spans = vec![
        Span::styled(format!("{} ", tr.devices_reco), accent(t)),
        Span::styled(value.to_string(), Style::new().fg(t.ok)),
    ];
    if let Some(note) = note {
        spans.push(Span::styled(format!(" — {note}"), Style::new().fg(t.warn)));
    }
    if snapshot.cuda_driver && !snapshot.cuda_libs_available() {
        spans.push(Span::styled(
            format!(" — {}", tr.reco_after_install),
            Style::new().fg(t.warn),
        ));
    }
    vec![Line::from(spans), Line::from(Span::styled(why, dim(t)))]
}

/// Строка «Метка: значение» — метка жирным акцентом, стиль значения — аргумент.
fn label_value(label: &'static str, value: &str, value_style: Style, t: &Theme) -> Line<'static> {
    Line::from(vec![
        Span::styled(format!("{label}: "), header(t)),
        Span::styled(value.to_string(), value_style),
    ])
}

fn dedup_row(pair: &PairReport, t: &Theme, tr: &StrTable) -> Row<'static> {
    let (clip, clip_style) = clip_flag(pair.kept_clipping, pair.dup_clipping, t);
    let (renamed, renamed_style) = if pair.rename_error.is_some() {
        ("!", error(t))
    } else if pair.renamed {
        ("✓", dim(t))
    } else {
        ("—", dim(t))
    };
    Row::new([
        Cell::from(pair.duplicate.clone()),
        Cell::from(pair.kept.clone()),
        Cell::from(corr_cells(&pair.corr)),
        Cell::from(format!("{:+.1}", pair.gain_db)),
        Cell::from(format!(
            "{:.1}/{:.1}",
            pair.crest_kept_db, pair.crest_dup_db
        )),
        Cell::from(Span::styled(clip, clip_style)),
        Cell::from(Span::styled(renamed, renamed_style)),
        Cell::from(Span::styled(keeper_reason_label(&pair.reason, tr), dim(t))),
    ])
}

/// Журнал (таб Log): хвост буфера (автоскролл при scroll == 0), прокрутка
/// вверх, строка статуса/фильтра внизу. Пустой буфер — заглушка.
pub fn render_log(
    frame: &mut Frame,
    area: Rect,
    log: &LogBuffer,
    filter_input: Option<&(String, usize)>,
    t: &Theme,
    tr: &StrTable,
) {
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .title(tr.log_title)
        .border_style(border(t));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.is_empty() {
        return;
    }
    let rows = Layout::vertical([Constraint::Min(1), Constraint::Length(1)]).split(inner);
    render_log_lines(frame, rows[0], log, t, tr);
    render_log_status(frame, rows[1], log, filter_input, t, tr);
}

/// Окно журнала: `scroll` строк от хвоста вверх; 0 — последние строки.
fn render_log_lines(frame: &mut Frame, area: Rect, log: &LogBuffer, t: &Theme, tr: &StrTable) {
    if log.is_empty() {
        frame.render_widget(Paragraph::new(tr.log_empty).style(dim(t)), area);
        return;
    }
    let visible = log.visible();
    if visible.is_empty() {
        frame.render_widget(Paragraph::new(tr.log_no_match).style(dim(t)), area);
        return;
    }
    let height = area.height as usize;
    let start = visible.len().saturating_sub(height + log.scroll());
    let end = (start + height).min(visible.len());
    let lines: Vec<Line> = visible[start..end]
        .iter()
        .map(|e| log_entry_line(e, t))
        .collect();
    frame.render_widget(Paragraph::new(lines), area);
}

/// Строка журнала: dim-время + текст события.
fn log_entry_line(entry: &LogEntry, t: &Theme) -> Line<'static> {
    Line::from(vec![
        Span::styled(entry.time.clone(), dim(t)),
        Span::raw("  "),
        Span::raw(entry.message.clone()),
    ])
}

/// Нижняя строка таба Log: ввод фильтра → активный фильтр → подсказки.
fn render_log_status(
    frame: &mut Frame,
    area: Rect,
    log: &LogBuffer,
    filter_input: Option<&(String, usize)>,
    t: &Theme,
    tr: &StrTable,
) {
    let line = match filter_input {
        Some((text, cursor)) => filter_input_line(text, *cursor, t, tr),
        None => match log.filter() {
            Some(filter) => Line::from(vec![
                Span::raw((tr.log_filter_active)(filter, log.visible_len(), log.len())),
                Span::styled(tr.log_filter_edit_hints.to_string(), dim(t)),
            ]),
            None => log_hints_line(log, t, tr),
        },
    };
    frame.render_widget(Paragraph::new(line), area);
}

/// Ввод фильтра: курсор `▌` вставлен по позиции (unicode-safe).
fn filter_input_line(text: &str, cursor: usize, t: &Theme, tr: &StrTable) -> Line<'static> {
    let mut value: String = text.chars().take(cursor).collect();
    value.push('▌');
    value.extend(text.chars().skip(cursor));
    Line::from(vec![
        Span::raw(tr.log_filter_label.to_string()),
        Span::styled(value, filled(t)),
        Span::styled(tr.log_filter_apply_hints.to_string(), dim(t)),
    ])
}

fn log_hints_line(log: &LogBuffer, t: &Theme, tr: &StrTable) -> Line<'static> {
    let mut spans = vec![Span::styled(tr.log_hints.to_string(), dim(t))];
    if log.scroll() > 0 {
        spans.push(Span::styled((tr.log_scroll_back)(log.scroll()), filled(t)));
    }
    Line::from(spans)
}

/// Строка справки: клавиша (подсвечена) — действие.
fn help_line(key: &str, desc: &str, t: &Theme) -> Line<'static> {
    Line::from(vec![
        Span::styled(format!(" {key:<10}"), filled(t)),
        Span::raw(" "),
        Span::raw(desc.to_string()),
    ])
}

/// Справка: оверлей со всеми кейбиндами (истина — по коду app.rs/mod.rs:
/// Tab-навигация, таб Log, confirm выхода, попап запуска).
pub fn render_help(frame: &mut Frame, area: Rect, t: &Theme, tr: &StrTable) {
    let popup = centered(area, 86, 88);
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .title(tr.help_title)
        .border_style(border(t));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.is_empty() {
        return;
    }
    let lines: Vec<Line> = help_lines(tr)
        .into_iter()
        .map(|(key, desc)| help_line(key, desc, t))
        .chain(std::iter::once(Line::from(Span::styled(
            tr.help_clip_legend,
            dim(t),
        ))))
        .collect();
    frame.render_widget(Paragraph::new(lines), inner);
}

/// Пары «клавиша — описание» справки (клавиши языконезависимы).
fn help_lines(tr: &StrTable) -> Vec<(&'static str, &'static str)> {
    vec![
        ("[1–5]/Tab", tr.help_tabs),
        ("?", tr.help_self),
        ("Enter/s", tr.help_start),
        ("Enter", tr.help_new_cycle),
        ("p", tr.help_pause),
        ("r", tr.help_retry),
        ("r", tr.help_rescan),
        ("o", tr.help_sysinstall),
        ("x", tr.help_clear_files),
        ("↑/↓, j/k", tr.help_select),
        ("f", tr.help_filter),
        ("c", tr.help_clear_log),
        ("PgUp/PgDn", tr.help_scroll),
        ("l", tr.help_lang),
        ("t/T", tr.help_theme),
        ("Enter", tr.help_confirm),
        ("Esc", tr.help_close),
        ("q/Esc", tr.help_quit),
        ("o", tr.help_reserved),
    ]
}

/// Модальный диалог выхода во время прогона (поверх всего кадра).
pub fn render_confirm(frame: &mut Frame, area: Rect, t: &Theme, tr: &StrTable) {
    let popup = centered(area, 70, 44);
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(filled(t))
        .title(tr.confirm_title);
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.is_empty() {
        return;
    }
    let lines = vec![
        Line::from(tr.confirm_question),
        Line::from(String::new()),
        Line::from(Span::styled(tr.confirm_soft_head, filled(t))),
        Line::from(Span::styled(tr.confirm_soft_body, filled(t))),
        Line::from(String::new()),
        Line::from(vec![
            Span::styled("Enter", filled(t)),
            Span::raw(tr.confirm_soft_action),
            Span::styled("Esc/q", filled(t)),
            Span::raw(tr.confirm_stay),
        ]),
        Line::from(Span::styled(tr.confirm_force_head, dim(t))),
        Line::from(Span::styled(tr.confirm_force_body, dim(t))),
    ];
    frame.render_widget(Paragraph::new(lines), inner);
}

/// Попап-предупреждение установки CUDA-библиотек (клавиша `i`, таб
/// «Устройства»): состав и объёмы — из плана (не хардкод), честный
/// дисклеймер про сеть/NVIDIA/манифест. Enter=установить, Esc=отмена —
/// клавиши разбирает `App` (модальная фаза установщика).
///
/// Раскладка разнесена по блокам (пустая строка между блоками, боковые
/// поля 2): таблица состава (имя | версия | размер по правому краю;
/// ширины колонок — из данных плана), разделитель + акцентный «Всего»,
/// «Куда:» с путём и содержимым каталога, абзац-дисклеймер; заголовок
/// рамки и подсказка клавиш — по центру.
///
/// Геометрия по содержимому: ширина — самая широкая строка + рамки и
/// паддинги (зажата в [40; 90% ширины экрана]), высота — точное число строк
/// после переноса по словам длинных строк («Куда:», дисклеймер). Область
/// попапа перед рендером очищается ([`Clear`]) — иначе сквозь него
/// просвечивает панель устройств (паттерн popup.rs).
pub fn render_install_confirm(
    frame: &mut Frame,
    area: Rect,
    plan: &InstallPlan,
    t: &Theme,
    tr: &StrTable,
) {
    // --- таблица состава: моноширинная сетка, ширины колонок — из данных ---
    let total_size = format!("~{}", (tr.fmt_size)(plan.total_bytes()));
    let components: Vec<(&str, &str, String)> = plan
        .components()
        .iter()
        .map(|comp| {
            (
                display_component_name(&comp.name),
                comp.version.as_str(),
                (tr.fmt_size)(comp.size),
            )
        })
        .collect();
    let name_w = components
        .iter()
        .map(|(name, _, _)| name.chars().count())
        .chain([tr.th_component.chars().count()])
        .max()
        .unwrap_or(1);
    let version_w = components
        .iter()
        .map(|(_, version, _)| version.chars().count())
        .chain([tr.th_version.chars().count()])
        .max()
        .unwrap_or(1);
    let size_w = components
        .iter()
        .map(|(_, _, size)| size.chars().count())
        .chain([total_size.chars().count(), tr.th_size.chars().count()])
        .max()
        .unwrap_or(1);
    // Строка таблицы: имя слева | версия слева | размер по правому краю.
    let grid = |name: &str, version: &str, size: &str| {
        format!(
            "{:<name_w$}  {:<version_w$}  {:>size_w$}",
            name, version, size
        )
    };
    let table_w = name_w + 2 + version_w + 2 + size_w;

    let mut lines = vec![
        Line::default(),
        Line::from(Span::styled(
            grid(tr.th_component, tr.th_version, tr.th_size),
            header(t),
        )),
    ];
    for (name, version, size) in &components {
        lines.push(Line::from(vec![
            Span::raw(format!("{:<name_w$}  {:<version_w$}  ", name, version)),
            Span::styled(format!("{:>size_w$}", size), dim(t)),
        ]));
    }
    // Итог: разделитель на всю таблицу + акцентная строка «Всего».
    lines.push(Line::from(Span::styled("─".repeat(table_w), dim(t))));
    lines.push(Line::from(Span::styled(
        grid(tr.install_total_label, "", &total_size),
        accent(t),
    )));
    lines.push(Line::default());

    // «Куда:» — длинный путь может не влезть — переносится, как дисклеймер;
    // вторая строка (содержимое каталога) — с отступом под путь (текст
    // фиксированный и короткий — без переноса).
    let dest_dir = crate::install::cuda12_install_dir()
        .ok()
        .map(|dir| dir.to_string_lossy().into_owned());
    let dest = dest_dir.as_deref().map(|dir| (tr.install_dest)(dir));
    let contents_indent = dest
        .as_deref()
        .zip(dest_dir.as_deref())
        .map(|(line, dir)| line.chars().count() - dir.chars().count())
        .unwrap_or(0);
    let contents = format!(
        "{}{}",
        " ".repeat(contents_indent),
        tr.install_dest_contents
    );

    // Ширина: контент + рамки/паддинги, зажим [40; 90% экрана] и не шире экрана.
    let content_w = [
        table_w,
        dest.as_deref().map_or(0, |text| text.chars().count()),
        contents.chars().count(),
        tr.install_confirm_hints.chars().count(),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    let width = (content_w + POPUP_PADDING_TOTAL)
        .max(MIN_POPUP_WIDTH)
        .min(usize::from(area.width) * 9 / 10)
        .max(MIN_POPUP_WIDTH.min(area.width as usize))
        .min(area.width as usize);

    // Высота: точное число строк после переноса по словам — без обрезки.
    let text_w = width.saturating_sub(POPUP_PADDING_TOTAL).max(1);
    let disc_rows = word_wrap(&(tr.install_disclaimer)(&total_size), text_w);

    if let Some(dest_text) = dest.as_deref() {
        for row in word_wrap(dest_text, text_w) {
            lines.push(Line::from(Span::styled(row, dim(t))));
        }
        lines.push(Line::from(Span::styled(contents, dim(t))));
        lines.push(Line::default());
    }
    lines.extend(
        disc_rows
            .iter()
            .map(|row| Line::from(Span::styled(row.clone(), dim(t)))),
    );
    lines.push(Line::default());
    // Подсказка — по центру нижней строки (выравнивание строки в абзаце).
    lines.push(Line::from(Span::styled(tr.install_confirm_hints, accent(t))).centered());

    let height = (lines.len() + 2).min(area.height as usize) as u16; // +2 — рамка
    let popup = Rect {
        x: area.x + area.width.saturating_sub(width as u16) / 2,
        y: area.y + area.height.saturating_sub(height) / 2,
        width: width as u16,
        height,
    };
    frame.render_widget(Clear, popup);
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(filled(t))
        .title(Line::from(tr.install_popup_title).centered())
        .style(Style::new().bg(t.bg).fg(t.fg));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.is_empty() {
        return;
    }
    // Текстовая зона: боковые поля 2 внутри рамки (вертикальный — как в popup.rs).
    let text_area = Rect {
        x: inner.x + 2,
        width: inner.width.saturating_sub(4),
        ..inner
    };
    frame.render_widget(Paragraph::new(lines), text_area);
}

/// Read-only попап «Системная инсталляция» (клавиша `o`, таб «Устройства»):
/// определённое семейство ОС и готовые команды системного пакетного
/// менеджера для cuDNN 9 + cuBLAS 12 ([`sysinstall::commands`]). Только
/// текст — ничего не исполняется; для Unknown-семейства команд нет —
/// заглушка со ссылкой на официальную страницу CUDA.
///
/// Геометрия — по образцу установочного попапа: ширина по самой длинной
/// строке (зажата в [40; 90% экрана]), высота — точное число строк после
/// переноса по словам; область перед рендером очищается ([`Clear`]) —
/// иначе сквозь попап просвечивает панель устройств (урок 3de826f).
pub fn render_system_install(
    frame: &mut Frame,
    area: Rect,
    family: OsFamily,
    t: &Theme,
    tr: &StrTable,
) {
    let cmds = sysinstall::commands(family);
    // Строка семейства: определённое — из метки, Unknown — i18n-заглушка.
    let family_line = if family == OsFamily::Unknown {
        tr.sysinstall_family_unknown.to_string()
    } else {
        (tr.sysinstall_family)(sysinstall::family_label(family))
    };
    // Сырые длинные строки (переносятся по словам после выбора ширины).
    let unknown_advice = (family == OsFamily::Unknown).then_some(tr.sysinstall_unknown_hint);

    // Ширина: самый широкий контент + рамки/паддинги, зажим [40; 90% экрана].
    let content_w = cmds
        .iter()
        .map(|cmd| cmd.chars().count())
        .chain([
            family_line.chars().count(),
            tr.sysinstall_commands_label.chars().count(),
            tr.sysinstall_inner_hint.chars().count(),
            tr.sysinstall_close_hint.chars().count(),
            sysinstall::CUDA_DOWNLOADS_URL.chars().count(),
            unknown_advice.map_or(0, |text| text.chars().count()),
        ])
        .max()
        .unwrap_or(0);
    let width = (content_w + POPUP_PADDING_TOTAL)
        .max(MIN_POPUP_WIDTH)
        .min(usize::from(area.width) * 9 / 10)
        .max(MIN_POPUP_WIDTH.min(area.width as usize))
        .min(area.width as usize);

    // Высота: точное число строк после переноса по словам — без обрезки.
    let text_w = width.saturating_sub(POPUP_PADDING_TOTAL).max(1);

    let mut lines = vec![
        Line::from(Span::styled(family_line, filled(t))),
        Line::default(),
        Line::from(Span::styled(tr.sysinstall_commands_label, header(t))),
    ];
    // Команды — моноширинным списком; длинные (URL репозитория) переносятся.
    for cmd in &cmds {
        for row in word_wrap(cmd, text_w) {
            lines.push(Line::from(Span::styled(row, hint(t))));
        }
    }
    if let Some(advice) = unknown_advice {
        lines.push(Line::from(Span::styled(advice, dim(t))));
        lines.push(Line::from(Span::styled(
            sysinstall::CUDA_DOWNLOADS_URL,
            accent(t),
        )));
    }
    lines.push(Line::default());
    // Встроенная установка — альтернативный путь (без sudo), приглушённо.
    lines.push(Line::from(Span::styled(tr.sysinstall_inner_hint, dim(t))));
    // Подсказка — по центру нижней строки (как у установочного попапа).
    lines.push(Line::from(Span::styled(tr.sysinstall_close_hint, accent(t))).centered());

    let height = (lines.len() + 2).min(area.height as usize) as u16; // +2 — рамка
    let popup = Rect {
        x: area.x + area.width.saturating_sub(width as u16) / 2,
        y: area.y + area.height.saturating_sub(height) / 2,
        width: width as u16,
        height,
    };
    frame.render_widget(Clear, popup);
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(filled(t))
        .title(Line::from(tr.sysinstall_title).centered())
        .style(Style::new().bg(t.bg).fg(t.fg));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    if inner.is_empty() {
        return;
    }
    let text_area = Rect {
        x: inner.x + 2,
        width: inner.width.saturating_sub(4),
        ..inner
    };
    frame.render_widget(Paragraph::new(lines), text_area);
}

/// Горизонтальный запас попапа установки: рамка (2) + боковые поля (2 × 2).
const POPUP_PADDING_TOTAL: usize = 6;
/// Минимальная ширина попапа установки (уже — нечитаемо).
const MIN_POPUP_WIDTH: usize = 40;

/// Перенос текста по словам на ширину `width`: жадная упаковка пробелом-
/// разделённых слов; слово шире строки (путь без пробелов) — добивает
/// текущую строку своей головой и режется на целые строки. Возвращает
/// строки с длиной ≤ `width` — высота попапа по ним точна по построению.
fn word_wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut rows: Vec<String> = Vec::new();
    let mut row = String::new();
    for word in text.split(' ') {
        let len = word.chars().count();
        if len > width {
            if !row.is_empty() && row.chars().count() + 1 < width {
                row.push(' ');
            }
            let head: String = word.chars().take(width - row.chars().count()).collect();
            row.push_str(&head);
            rows.push(std::mem::take(&mut row));
            let rest: Vec<char> = word.chars().skip(head.chars().count()).collect();
            rows.extend(rest.chunks(width).map(|chunk| chunk.iter().collect()));
        } else if row.chars().count() + len + usize::from(!row.is_empty()) > width {
            rows.push(std::mem::take(&mut row));
            row.push_str(word);
        } else {
            if !row.is_empty() {
                row.push(' ');
            }
            row.push_str(word);
        }
    }
    if !row.is_empty() {
        rows.push(row);
    }
    rows
}

/// Центрированный прямоугольник в процентах от площади (паттерн popup.rs).
fn centered(area: Rect, percent_x: u16, percent_y: u16) -> Rect {
    let side_y = (100 - percent_y) / 2;
    let side_x = (100 - percent_x) / 2;
    let rows = Layout::vertical([
        Constraint::Percentage(side_y),
        Constraint::Percentage(percent_y),
        Constraint::Percentage(side_y),
    ])
    .split(area);
    Layout::horizontal([
        Constraint::Percentage(side_x),
        Constraint::Percentage(percent_x),
        Constraint::Percentage(side_x),
    ])
    .split(rows[1])[1]
}

// --- композиция кадра и карта для мыши ------------------------------------------

/// Полный кадр: шапка → табы → статус-зона → контент активного таба → footer.
/// Зоны всегда зарезервированы с одинаковыми координатами: вне прогона
/// статус-зона рендерится затенённой (dim), см. [`render_status_line`].
pub fn render_screen(frame: &mut Frame, area: Rect, view: &ScreenView, t: &Theme, tr: &StrTable) {
    // Фон/передний план всей площади экрана (темы с фоном, не только Reset).
    frame.render_widget(Block::new().style(Style::new().bg(t.bg).fg(t.fg)), area);
    let status_height = status_zone_height(area.height);
    let zones = compute_zones(area, status_height);
    render_header(frame, zones.header, &view.header, t, tr);
    render_tab_bar(frame, zones.tabs, view.tab, t, tr);
    render_status_line(
        frame,
        zones.status,
        view.banner.as_deref(),
        view.current.as_ref(),
        t,
        tr,
    );
    match view.tab {
        Tab::Files => render_files_tab(frame, zones, view, t, tr),
        Tab::Dedup => {
            render_dedup(
                frame,
                zones.content,
                &view.dedup_pairs,
                &view.dedup_unparseable,
                t,
                tr,
            );
        }
        Tab::Log => {
            render_log(
                frame,
                zones.content,
                &view.log,
                view.log_filter_input.as_ref(),
                t,
                tr,
            );
        }
        Tab::Devices => {
            render_devices(
                frame,
                zones.content,
                view.devices.as_ref(),
                view.devices_scanning,
                &view.install,
                t,
                tr,
            );
        }
        // Фон — таблица файлов, справка поверх.
        Tab::Help => {
            render_files_tab(frame, zones, view, t, tr);
            render_help(frame, zones.content, t, tr);
        }
    }
    render_footer(frame, zones.footer, &view.footer, t, tr);
}

/// Классический вид таба Files: таблица + DETAILS в полном режиме.
fn render_files_tab(
    frame: &mut Frame,
    zones: ScreenZones,
    view: &ScreenView,
    t: &Theme,
    tr: &StrTable,
) {
    let has_details = view.details.is_some();
    let (files_area, details_area) = content_split(zones.content, has_details);
    render_files(frame, files_area, &view.files, view.selected, t, tr);
    render_details_or_empty(frame, details_area, view.details.as_ref(), t, tr);
}

/// Статус-зона: баннер отмены (приоритет, вся зона); в прогоне — индикатор
/// текущего файла (строка «спиннер ▶ имя ─ стадия ─ бар NN%» + крупная
/// брайль-карта стерео-огибающей); вне прогона — затенённая рамка
/// «Текущий файл» с подсказкой. Высота зоны — clamp(40% экрана, 6, 14),
/// см. [`status_zone_height`].
fn render_status_line(
    frame: &mut Frame,
    area: Rect,
    banner: Option<&str>,
    current: Option<&CurrentFileView>,
    t: &Theme,
    tr: &StrTable,
) {
    if let Some(text) = banner {
        let line = Line::from(Span::styled(format!("! {text}"), filled(t)));
        frame.render_widget(Paragraph::new(line), area);
        return;
    }
    let Some(current) = current else {
        render_status_idle(frame, area, t, tr);
        return;
    };
    let rows = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).split(area);
    render_current_line(frame, rows[0], current, t);
    render_waveform(frame, rows[1], &current.waveform, t, tr);
}

/// Затенённая (dim) статус-зона вне прогона: та же рамка «Текущий файл»,
/// внутри — подсказка «график появится при старте». Зона занята всегда,
/// чтобы кадр не «прыгал» между состояниями.
fn render_status_idle(frame: &mut Frame, area: Rect, t: &Theme, tr: &StrTable) {
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .title(Span::styled(tr.current_file_title, dim(t)))
        .border_style(border_dim(t));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.is_empty() {
        return;
    }
    let hint = Line::from(tr.status_idle_hint)
        .style(dim(t))
        .alignment(Alignment::Center);
    frame.render_widget(Paragraph::new(hint), inner);
}

/// Строка индикатора: спиннер, имя, стадия с таймером, бар/индeterminate, %.
fn render_current_line(frame: &mut Frame, area: Rect, current: &CurrentFileView, t: &Theme) {
    let (bar, pct_label) = match current.pct {
        Some(pct) if current.estimated => {
            (progress_bar(pct, PROGRESS_BAR_WIDTH), format!("~{pct:.0}%"))
        }
        Some(pct) => (
            progress_bar(pct, PROGRESS_BAR_WIDTH),
            format!("{pct:>3.0}%"),
        ),
        None => (
            indeterminate_bar(current.phase, PROGRESS_BAR_WIDTH),
            "··".to_string(),
        ),
    };
    let line = Line::from(vec![
        Span::styled(spinner(current.phase).to_string(), filled(t)),
        Span::raw(" ▶ "),
        Span::styled(
            current.name.clone(),
            Style::new().add_modifier(Modifier::BOLD),
        ),
        Span::raw(" ─ "),
        Span::styled(
            stage_cell(&current.stage, Some(current.stage_elapsed)),
            dim(t),
        ),
        Span::raw(" ─ "),
        Span::styled(bar, filled(t)),
        Span::styled(format!(" {pct_label}"), dim(t)),
    ]);
    frame.render_widget(Paragraph::new(line), area);
}

/// Зона таблицы файлов внутри контента (мышь — [`file_row_at`] по ней же);
/// `has_details` — полный режим с DETAILS-панелью справа.
pub fn files_table_area(content: Rect, has_details: bool) -> Rect {
    content_split(content, has_details).0
}

/// Высота статус-зоны: КРУПНАЯ карта всегда (и в прогоне, и в простое —
/// стабильный лэйаут 2026-10-20, зона не зависит от состояния):
/// clamp(40% высоты экрана, 6, 14) текстовых рядов (решение владельца
/// 2026-10-14). Значение общее для рендера и карты кликов мыши —
/// расхождений зон нет.
pub fn status_zone_height(screen_height: u16) -> u16 {
    let share = (f64::from(screen_height) * STATUS_ZONE_SHARE).round() as u16;
    share.clamp(STATUS_ZONE_MIN_ROWS, STATUS_ZONE_MAX_ROWS)
}

/// Зоны кадра: шапка 3, табы 1, статус-зона (крупная карта, см.
/// [`status_zone_height`]), контент Min(1), footer 1.
pub fn compute_zones(area: Rect, status_height: u16) -> ScreenZones {
    let rows = Layout::vertical([
        Constraint::Length(3),
        Constraint::Length(1),
        Constraint::Length(status_height.max(1)),
        Constraint::Min(1),
        Constraint::Length(1),
    ])
    .split(area);
    ScreenZones {
        header: rows[0],
        tabs: rows[1],
        status: rows[2],
        content: rows[3],
        footer: rows[4],
    }
}

/// Разделение контента: полный режим (≥100 колонок) — FILES + DETAILS.
fn content_split(area: Rect, has_details: bool) -> (Rect, Rect) {
    if !has_details || area.width < FULL_LAYOUT_MIN_WIDTH {
        return (area, Rect::default());
    }
    let chunks =
        Layout::horizontal([Constraint::Min(30), Constraint::Length(DETAILS_WIDTH)]).split(area);
    (chunks[0], chunks[1])
}

/// Таб под координатой X (клик мышью); зоны те же, что в [`render_tab_bar`].
pub fn tab_at(x: u16, tabs_area: Rect) -> Option<Tab> {
    if tabs_area.is_empty() {
        return None;
    }
    let chunks = Layout::horizontal([Constraint::Fill(1); TAB_COUNT]).split(tabs_area);
    TABS.iter().copied().find(|tab| {
        let chunk = chunks[tab_index(*tab)];
        x >= chunk.x && x < chunk.x + chunk.width
    })
}

/// Индекс таба в [`TABS`] (для сопоставления с зонами layout).
fn tab_index(tab: Tab) -> usize {
    TABS.iter().position(|t| *t == tab).unwrap_or_default()
}

/// Строка таблицы под координатой Y (рамка + заголовок учитываются);
/// валидность индекса против `files.len()` — на вызывающей стороне.
pub fn file_row_at(y: u16, table_area: Rect) -> Option<usize> {
    if table_area.width == 0 || table_area.height < 3 {
        return None;
    }
    let first_row_y = table_area.y + 2;
    if y < first_row_y || y >= table_area.y + table_area.height - 1 {
        return None;
    }
    Some((y - first_row_y) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::devices::{CpuInfo, CudaInstall, DeviceGpu, InstalledLib, ModelInfo};
    use crate::tui::i18n::{self, Lang};
    use ratatui::style::Color;
    use ratatui::Terminal;
    use std::path::PathBuf;

    /// Активная тема в golden-тестах: terminal-default сохраняет прежний вид.
    fn t() -> &'static Theme {
        &theme::TERMINAL_DEFAULT
    }

    /// Дефолтная (русская) таблица строк для golden-рендеров.
    fn tr() -> &'static i18n::StrTable {
        i18n::tr(Lang::Ru)
    }
    use ratatui::backend::TestBackend;

    /// Рендер произвольной функции в буфер (текст + доступ к ячейкам).
    fn render_frame<F>(width: u16, height: u16, draw: F) -> Terminal<TestBackend>
    where
        F: FnOnce(&mut Frame, Rect),
    {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|frame| draw(frame, frame.area())).unwrap();
        terminal
    }

    /// Весь текст буфера одной строкой.
    fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
        terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect()
    }

    /// Цвет ячейки буфера.
    fn fg_at(terminal: &Terminal<TestBackend>, x: u16, y: u16) -> Color {
        terminal.backend().buffer()[(x, y)].fg
    }

    // --- форматтеры и чистые функции ---

    #[test]
    fn format_mmss_zero_and_bounds() {
        assert_eq!(format_mmss(0.0), "00:00");
        assert_eq!(format_mmss(59.9), "00:59");
        assert_eq!(format_mmss(60.0), "01:00");
        assert_eq!(format_mmss(-5.0), "00:00");
    }

    #[test]
    fn format_mmss_non_integer_duration() {
        assert_eq!(format_mmss(125.4), "02:05");
        assert_eq!(format_mmss(3661.0), "61:01");
    }

    #[test]
    fn split_progress_zero_fifty_hundred() {
        assert_eq!(split_progress(200.0, 0.0), (0.0, 200.0));
        assert_eq!(split_progress(200.0, 50.0), (100.0, 100.0));
        assert_eq!(split_progress(200.0, 100.0), (200.0, 0.0));
    }

    #[test]
    fn split_progress_clamps_pct() {
        assert_eq!(split_progress(200.0, 150.0), (200.0, 0.0));
        assert_eq!(split_progress(200.0, -10.0), (0.0, 200.0));
    }

    #[test]
    fn progress_bar_fifty_percent_is_half() {
        assert_eq!(progress_bar(50.0, 10), "█████░░░░░");
        assert_eq!(progress_bar(0.0, 4), "░░░░");
        assert_eq!(progress_bar(100.0, 4), "████");
    }

    #[test]
    fn progress_bar_edge_inputs() {
        assert_eq!(progress_bar(0.0, 0), "");
        assert_eq!(progress_bar(150.0, 3), "███");
        assert_eq!(progress_bar(-5.0, 3), "░░░");
    }

    #[test]
    fn wave_span_silence_is_empty() {
        assert_eq!(up_span(0.0, 8), None, "тишина — точек нет");
        assert_eq!(down_span(0.0, 8), None);
        assert_eq!(up_span(-0.5, 12), None, "отрицательное клампится в 0");
    }

    #[test]
    fn wave_span_full_peak_fills_its_half() {
        // Полная амплитуда: L занимает верхнюю половину, R — нижнюю.
        assert_eq!(up_span(1.0, 8), Some((0, 3)));
        assert_eq!(down_span(1.0, 8), Some((4, 7)));
        // Клампинг выше 1.0.
        assert_eq!(up_span(1.5, 12), Some((0, 5)));
        assert_eq!(down_span(1.5, 12), Some((6, 11)));
    }

    #[test]
    fn wave_span_half_amplitude_is_symmetric_mirror() {
        // Половина амплитуды: центр 4 из 8 → L ряды 2..=3, R ряды 4..=5.
        assert_eq!(up_span(0.5, 8), Some((2, 3)));
        assert_eq!(down_span(0.5, 8), Some((4, 5)));
        // 12 рядов: центр 6 → L 3..=5, R 6..=8.
        assert_eq!(up_span(0.5, 12), Some((3, 5)));
        assert_eq!(down_span(0.5, 12), Some((6, 8)));
        // Шёпот: ceil даёт видимые точки вокруг оси (L над центром, R под).
        assert_eq!(up_span(0.01, 8), Some((3, 3)));
        assert_eq!(down_span(0.01, 8), Some((4, 4)));
    }

    // Градиент амплитуды и серый трейс — тесты в theme.rs (цветовая
    // математика переехала туда вместе с хардкодом).

    #[test]
    fn pixel_amplitude_empty_peaks_is_silence() {
        assert_eq!(pixel_amplitude(&[], 0, 10), 0.0);
    }

    #[test]
    fn pixel_amplitude_compress_takes_window_max() {
        // 4 пика на 2 пиксельные колонки: max по окну.
        let peaks = [0.1, 0.9, 0.2, 0.3];
        assert_eq!(pixel_amplitude(&peaks, 0, 2), 0.9);
        assert_eq!(pixel_amplitude(&peaks, 1, 2), 0.3);
    }

    #[test]
    fn pixel_amplitude_stretch_takes_nearest_sample() {
        // 2 пика на 4 пиксельные колонки: ближайший сэмпл.
        let peaks = [0.5, 0.25];
        assert_eq!(pixel_amplitude(&peaks, 0, 4), 0.5);
        assert_eq!(pixel_amplitude(&peaks, 1, 4), 0.5);
        assert_eq!(pixel_amplitude(&peaks, 2, 4), 0.25);
        assert_eq!(pixel_amplitude(&peaks, 3, 4), 0.25);
    }

    #[test]
    fn badge_labels_are_fixed_text() {
        let ru = tr();
        assert_eq!(FileBadge::Run.label(ru), "ПРЦ");
        assert_eq!(FileBadge::Ok.label(ru), "ГОТ");
        assert_eq!(FileBadge::Fail.label(ru), "ОШБ");
        assert_eq!(FileBadge::Skip.label(ru), "ПРОП");
        assert_eq!(FileBadge::Dup.label(ru), "ДУБЛ");

        let en = i18n::tr(Lang::En);
        assert_eq!(FileBadge::Run.label(en), "RUN");
        assert_eq!(FileBadge::Ok.label(en), "OK");
        assert_eq!(FileBadge::Fail.label(en), "FAIL");
        assert_eq!(FileBadge::Skip.label(en), "SKIP");
        assert_eq!(FileBadge::Dup.label(en), "DUP");
    }

    #[test]
    fn badge_cells_are_padded_to_four_columns_in_both_locales() {
        for lang in [Lang::Ru, Lang::En] {
            let table = i18n::tr(lang);
            for badge in [
                FileBadge::Run,
                FileBadge::Ok,
                FileBadge::Fail,
                FileBadge::Skip,
                FileBadge::Dup,
            ] {
                assert_eq!(badge.cell(table).chars().count(), 4, "{lang:?}: {badge:?}");
            }
        }
    }

    #[test]
    fn badge_colors_are_distinct_in_every_theme() {
        let badges = [
            FileBadge::Run,
            FileBadge::Ok,
            FileBadge::Fail,
            FileBadge::Skip,
            FileBadge::Dup,
        ];
        for theme in theme::ALL {
            for (i, a) in badges.iter().enumerate() {
                for b in &badges[i + 1..] {
                    assert_ne!(
                        a.style(theme).fg,
                        b.style(theme).fg,
                        "{:?}: {a:?} и {b:?} одного цвета",
                        theme.name
                    );
                }
            }
        }
    }

    // --- карта координат для мыши ---

    #[test]
    fn tab_at_hits_five_equal_zones() {
        let area = Rect::new(0, 10, 80, 1);
        assert_eq!(tab_at(10, area), Some(Tab::Files));
        assert_eq!(tab_at(25, area), Some(Tab::Dedup));
        assert_eq!(tab_at(45, area), Some(Tab::Log));
        assert_eq!(tab_at(50, area), Some(Tab::Help));
        assert_eq!(tab_at(79, area), Some(Tab::Devices));
    }

    #[test]
    fn tab_at_outside_area_is_none() {
        let area = Rect::new(5, 0, 40, 1);
        assert_eq!(tab_at(4, area), None);
        assert_eq!(tab_at(45, area), None);
        assert_eq!(tab_at(10, Rect::default()), None);
    }

    #[test]
    fn file_row_at_maps_inner_rows() {
        let area = Rect::new(0, 0, 50, 10);
        assert_eq!(file_row_at(0, area), None); // верхняя рамка
        assert_eq!(file_row_at(1, area), None); // заголовок таблицы
        assert_eq!(file_row_at(2, area), Some(0));
        assert_eq!(file_row_at(5, area), Some(3));
        assert_eq!(file_row_at(9, area), None); // нижняя рамка
        assert_eq!(file_row_at(2, Rect::new(0, 0, 50, 2)), None);
    }

    #[test]
    fn zones_layout_is_stable() {
        let zones = compute_zones(Rect::new(0, 0, 80, 24), status_zone_height(24));
        assert_eq!(zones.header, Rect::new(0, 0, 80, 3));
        assert_eq!(zones.tabs, Rect::new(0, 3, 80, 1));
        assert_eq!(
            zones.status,
            Rect::new(0, 4, 80, 10),
            "зона всегда крупная (40% от 24)"
        );
        assert_eq!(zones.content, Rect::new(0, 14, 80, 9));
        assert_eq!(zones.footer, Rect::new(0, 23, 80, 1));
    }

    #[test]
    fn status_zone_height_clamps_share_of_screen() {
        assert_eq!(status_zone_height(24), 10, "40% от 24 → 10");
        assert_eq!(status_zone_height(30), 12, "40% от 30 → 12");
        assert_eq!(status_zone_height(40), 14, "40% от 40 = 16 → cap 14");
        assert_eq!(status_zone_height(10), 6, "40% от 10 = 4 → floor 6");
    }

    // --- инфографика: таймеры/ETA/анимация (багфикс-волна G) ---

    #[test]
    fn indeterminate_bar_moves_window_and_loops() {
        let width = 12;
        assert_ne!(
            indeterminate_bar(0, width),
            indeterminate_bar(1, width),
            "анимация по фазе"
        );
        // Окно = width/4; период = width + fill → фаза циклится.
        let fill = width / 4;
        assert_eq!(
            indeterminate_bar(0, width)
                .chars()
                .filter(|c| *c == BAR_FILLED)
                .count(),
            fill
        );
        assert_eq!(
            indeterminate_bar(0, width),
            indeterminate_bar((width + fill) as u64, width)
        );
        assert_eq!(indeterminate_bar(0, 0), "");
    }

    #[test]
    fn eta_secs_is_average_times_remaining() {
        assert_eq!(
            eta_secs(20.0, 0, 10),
            None,
            "до первого завершённого ETA нет"
        );
        assert_eq!(eta_secs(20.0, 10, 10), None, "всё завершено");
        assert_eq!(eta_secs(20.0, 2, 0), None, "пустой план");
        let eta = eta_secs(20.0, 2, 5).expect("ETA по двум завершённым");
        assert!((eta - 30.0).abs() < 1e-9, "10 c/файл × 3 остатка");
    }

    #[test]
    fn stage_cell_appends_ticking_timer() {
        assert_eq!(stage_cell("download", None), "download");
        assert_eq!(stage_cell("download", Some(12.4)), "download · 00:12");
        assert_eq!(stage_cell("separate", Some(252.0)), "separate · 04:12");
    }

    #[test]
    fn spinner_cycles_through_frames() {
        assert_eq!(spinner(0), spinner(10), "полный оборот — 10 кадров");
        assert_ne!(spinner(0), spinner(1));
    }

    #[test]
    fn header_shows_model_load_indicator_only_while_active() {
        let loading = HeaderView {
            model_pct: Some(37.4),
            ..HeaderView::default()
        };
        let text = buffer_text(&render_frame(100, 3, |f, a| {
            render_header(f, a, &loading, t(), tr())
        }));
        assert!(
            text.contains("модель: 37%"),
            "глобальная загрузка модели видна"
        );

        let idle = HeaderView::default();
        let text = buffer_text(&render_frame(100, 3, |f, a| {
            render_header(f, a, &idle, t(), tr())
        }));
        assert!(!text.contains("модель:"), "вне загрузки слот скрыт");
    }

    #[test]
    fn header_model_loading_label_in_both_locales() {
        let loading = HeaderView {
            model_pct: Some(37.4),
            ..HeaderView::default()
        };
        let text = buffer_text(&render_frame(100, 3, |f, a| {
            render_header(f, a, &loading, t(), tr())
        }));
        assert!(text.contains("модель: 37%"), "ru: {text}");

        let en = i18n::tr(Lang::En);
        let text = buffer_text(&render_frame(100, 3, |f, a| {
            render_header(f, a, &loading, t(), en)
        }));
        assert!(text.contains("model: 37%"), "en: {text}");
        assert!(!text.contains("модель:"), "ru-строка ушла: {text}");
    }

    #[test]
    fn status_line_shows_current_file_and_banner_takes_priority() {
        let current = CurrentFileView {
            name: "a.wav".into(),
            stage: "download".into(),
            pct: None,
            estimated: false,
            phase: 2,
            stage_elapsed: 5.0,
            waveform: WaveformView::default(),
        };
        let text = buffer_text(&render_frame(100, 1, |f, a| {
            render_status_line(f, a, None, Some(&current), t(), tr())
        }));
        assert!(text.contains("a.wav"));
        assert!(text.contains("download · 00:05"), "таймер стадии");
        assert!(
            text.contains("··"),
            "стадия без процента — индeterminate-бар"
        );

        let text = buffer_text(&render_frame(100, 1, |f, a| {
            render_status_line(
                f,
                a,
                Some("Прерывание… текущий файл доигрывается"),
                Some(&current),
                t(),
                tr(),
            )
        }));
        assert!(text.contains("Прерывание…"), "баннер приоритетен");
        assert!(
            !text.contains("a.wav"),
            "индикатор файла скрыт под баннером"
        );
    }

    #[test]
    fn status_line_marks_estimated_pct_with_tilde() {
        let base = |pct: Option<f64>, estimated: bool| CurrentFileView {
            name: "a.wav".into(),
            stage: "separate".into(),
            pct,
            estimated,
            phase: 0,
            stage_elapsed: 0.0,
            waveform: WaveformView::default(),
        };
        let text = buffer_text(&render_frame(100, 1, |f, a| {
            render_status_line(f, a, None, Some(&base(Some(42.0), true)), t(), tr())
        }));
        assert!(text.contains("~42%"), "оценка — с тильдой: {text}");

        let text = buffer_text(&render_frame(100, 1, |f, a| {
            render_status_line(f, a, None, Some(&base(Some(42.0), false)), t(), tr())
        }));
        assert!(text.contains(" 42%"), "фактический — без тильды: {text}");
    }

    #[test]
    fn status_line_renders_waveform_below_indicator_full_width() {
        let current = CurrentFileView {
            name: "a.wav".into(),
            stage: "separate".into(),
            pct: Some(50.0),
            estimated: false,
            phase: 0,
            stage_elapsed: 3.0,
            waveform: WaveformView {
                pct: 50.0,
                duration_secs: None,
                estimated: false,
                envelope: flat_envelope(80, 0.75),
            },
        };
        // Зона 4 ряда: строка индикатора + карта 2 ряда + подпись.
        let terminal = render_frame(80, 4, |f, a| {
            render_status_line(f, a, None, Some(&current), t(), tr())
        });
        let text = buffer_text(&terminal);
        assert!(
            text.contains("▶ a.wav"),
            "индикатор в первой строке: {text}"
        );
        assert!(text.contains("50%"), "подпись под картой: {text}");
        // Карта — брайль-точки на всю ширину; пройденная часть слева —
        // градиент по амплитуде (0.75 → середина жёлто-красного), справа
        // серые пики.
        assert_eq!(fg_at(&terminal, 5, 2), mid_peak());
        assert_eq!(fg_at(&terminal, 75, 2), t().dim);
    }

    #[test]
    fn status_line_without_peaks_shows_fallback_bar_under_indicator() {
        let current = CurrentFileView {
            name: "a.wav".into(),
            stage: "download".into(),
            pct: Some(0.0),
            estimated: false,
            phase: 0,
            stage_elapsed: 1.0,
            waveform: WaveformView::default(),
        };
        let terminal = render_frame(80, 4, |f, a| {
            render_status_line(f, a, None, Some(&current), t(), tr())
        });
        let text = buffer_text(&terminal);
        assert!(text.contains('░'), "fallback-бар вместо карты: {text}");
    }

    #[test]
    fn status_line_banner_hides_waveform() {
        let current = CurrentFileView {
            name: "a.wav".into(),
            stage: "separate".into(),
            pct: Some(50.0),
            estimated: false,
            phase: 0,
            stage_elapsed: 3.0,
            waveform: WaveformView {
                pct: 50.0,
                duration_secs: None,
                estimated: false,
                envelope: flat_envelope(80, 0.75),
            },
        };
        let terminal = render_frame(80, 4, |f, a| {
            render_status_line(f, a, Some("Прерывание…"), Some(&current), t(), tr())
        });
        assert!(buffer_text(&terminal).contains("Прерывание…"));
        assert_ne!(
            fg_at(&terminal, 5, 2),
            mid_peak(),
            "карта скрыта под баннером"
        );
    }

    #[test]
    fn table_stage_column_shows_timer_and_indeterminate_bar() {
        let rows = vec![FileRowView {
            badge: FileBadge::Run,
            name: "a.wav".into(),
            stage: "download".into(),
            pct: 0.0,
            estimated: false,
            stems_done: None,
            stage_elapsed: Some(65.0),
            indeterminate: Some(3),
        }];
        let text = buffer_text(&render_frame(100, 8, |f, a| {
            render_files(f, a, &rows, None, t(), tr())
        }));
        assert!(text.contains("download · 01:05"));
        assert!(text.contains("··"), "индeterminate-бар");
        assert!(!text.contains("  0%"), "мёртвых 0% больше нет");
    }

    // --- golden-рендеры ---
    fn header_view() -> HeaderView {
        HeaderView {
            host: "nas.local".into(),
            share: "media".into(),
            remote_dir: "/recordings".into(),
            gpu: None,
            compute_device: None,
            model_pct: None,
        }
    }

    #[test]
    fn header_shows_computing_device_when_known() {
        let mut view = header_view();
        view.compute_device = Some("NVIDIA GeForce RTX 4090".into());

        let text = buffer_text(&render_frame(140, 3, |f, a| {
            render_header(f, a, &view, t(), tr())
        }));
        assert!(
            text.contains("Считает: NVIDIA GeForce RTX 4090"),
            "ru: {text}"
        );
        assert!(
            text.contains("GPU"),
            "GPU-виджет не вытесняется слотом устройства"
        );

        let en = i18n::tr(Lang::En);
        let text = buffer_text(&render_frame(140, 3, |f, a| {
            render_header(f, a, &view, t(), en)
        }));
        assert!(
            text.contains("Compute: NVIDIA GeForce RTX 4090"),
            "en: {text}"
        );
        assert!(!text.contains("Считает:"), "ru-строка ушла: {text}");
    }

    #[test]
    fn header_without_device_keeps_gpu_na_slot() {
        let view = header_view();
        let text = buffer_text(&render_frame(100, 3, |f, a| {
            render_header(f, a, &view, t(), tr())
        }));
        assert!(
            text.contains("GPU: n/a"),
            "прежнее поведение до события device: {text}"
        );
        assert!(
            !text.contains("Считает:"),
            "слот устройства скрыт, пока неизвестно"
        );
    }

    fn file_row_view(badge: FileBadge, name: &str, pct: f64, stems: Option<u8>) -> FileRowView {
        FileRowView {
            badge,
            name: name.into(),
            stage: "separate".into(),
            pct,
            estimated: false,
            stems_done: stems,
            stage_elapsed: None,
            indeterminate: None,
        }
    }

    /// Плоская стерео-огибающая: все колонки обоих каналов одинаковые —
    /// детерминированный golden. Цвет пройденной части при `peak = 0.75` —
    /// середина жёлто-красного сегмента градиента.
    fn flat_envelope(columns: usize, peak: f32) -> Arc<StereoEnvelope> {
        Arc::new(StereoEnvelope {
            left: vec![peak; columns],
            right: vec![peak; columns],
        })
    }

    /// Цвет пройденной части карты при амплитуде 0.75 (середина жёлто-красного
    /// сегмента градиента, см. `theme::amplitude_color`).
    fn mid_peak() -> Color {
        theme::amplitude_color(t(), 0.75)
    }

    #[test]
    fn header_renders_connection_and_gpu_placeholder() {
        let terminal = render_frame(80, 3, |f, area| {
            render_header(f, area, &header_view(), t(), tr())
        });
        let text = buffer_text(&terminal);
        assert!(text.contains("hexastem"));
        assert!(text.contains("//nas.local/media"));
        assert!(text.contains("/recordings"));
        assert!(text.contains("GPU: n/a"));
    }

    #[test]
    fn header_renders_gpu_bar_when_poller_present() {
        let mut view = header_view();
        view.gpu = Some(GpuView {
            name: "RTX".into(),
            used_gib: 2.1,
            total_gib: 6.0,
            util_pct: Some(63.0),
            util_history: vec![10, 40, 63, 90],
        });
        // Широкий кадр: спарклайн (20) + VRAM должны помещаться в одну строку.
        let terminal = render_frame(140, 3, |f, area| render_header(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        // 2.1/6.0 = 35% → 2 из 6 полуколонок заполнены.
        assert!(text.contains("GPU 63%"), "утилизация процентом: {text}");
        assert!(
            text.contains("▂▄▅▇"),
            "спарклайн по истории [10,40,63,90]: {text}"
        );
        assert!(text.contains("▓"), "разделитель VRAM-бара: {text}");
        assert!(text.contains("██░░░░"));
        assert!(text.contains("2.1/6.0GiB"));
        assert!(!text.contains("n/a"));
    }

    #[test]
    fn header_gpu_without_utilization_shows_na_but_keeps_vram() {
        let mut view = header_view();
        view.gpu = Some(GpuView {
            name: "RTX".into(),
            used_gib: 1.0,
            total_gib: 8.0,
            util_pct: None,
            util_history: Vec::new(),
        });
        let terminal = render_frame(120, 3, |f, area| render_header(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("GPU n/a "), "утилизация неизвестна: {text}");
        assert!(text.contains("▓"), "VRAM-бар остаётся: {text}");
        assert!(text.contains("1.0/8.0GiB"));
    }

    #[test]
    fn sparkline_maps_values_to_blocks_right_aligned() {
        assert_eq!(sparkline(&[], 4), "    ", "пустая история — пробелы");
        assert_eq!(sparkline(&[100], 4), "   █", "хвост выравнивается вправо");
        assert_eq!(
            sparkline(&[0, 50, 100], 4),
            " ▁▅█",
            "уровень 50 → round(3.5) → ▅"
        );
        assert_eq!(
            sparkline(&[10, 20, 30, 40], 2),
            "▃▄",
            "берутся последние width значений"
        );
        assert_eq!(sparkline(&[255], 4), "   █", "значения выше 100 клампятся");
    }

    #[test]
    fn files_progress_bar_over_done_total() {
        assert_eq!(files_progress(tr(), 0, 3), "файлы 0/3 ░░░░░░ 0%");
        assert_eq!(files_progress(tr(), 1, 3), "файлы 1/3 ██░░░░ 33%");
        assert_eq!(files_progress(tr(), 3, 3), "файлы 3/3 ██████ 100%");
        assert_eq!(
            files_progress(tr(), 0, 0),
            "файлы 0/0",
            "пустой план — без бара"
        );
    }

    #[test]
    fn table_marks_estimated_pct_with_tilde() {
        let mut row = file_row_view(FileBadge::Run, "a.wav", 63.0, None);
        row.estimated = true;
        let terminal = render_frame(80, 10, |f, area| {
            render_files(f, area, &[row], None, t(), tr())
        });
        let text = buffer_text(&terminal);
        assert!(text.contains("~63%"), "оценка помечается тильдой: {text}");

        let real = file_row_view(FileBadge::Run, "a.wav", 63.0, None);
        let terminal = render_frame(80, 10, |f, area| {
            render_files(f, area, &[real], None, t(), tr())
        });
        let text = buffer_text(&terminal);
        assert!(text.contains(" 63%"), "фактический — без тильды: {text}");
    }

    #[test]
    fn table_renders_all_five_badges_and_numbers() {
        let files = [
            file_row_view(FileBadge::Run, "a.wav", 63.0, None),
            file_row_view(FileBadge::Ok, "b.wav", 100.0, Some(6)),
            file_row_view(FileBadge::Fail, "c.wav", 0.0, None),
            file_row_view(FileBadge::Skip, "d.wav", 0.0, None),
            file_row_view(FileBadge::Dup, "e.wav", 0.0, None),
        ];
        let terminal = render_frame(80, 10, |f, area| {
            render_files(f, area, &files, None, t(), tr())
        });
        let text = buffer_text(&terminal);
        assert!(text.contains("ПРЦ"));
        assert!(text.contains("ГОТ"));
        assert!(text.contains("ОШБ"));
        assert!(text.contains("ПРОП"));
        assert!(text.contains("ДУБЛ"));
        assert!(text.contains(" 63%"));
        assert!(text.contains("6/6"), "известный счётчик — числом");
        assert!(text.contains("—"), "неизвестный счётчик — «—», не «0/6»");
        assert!(text.contains("████████████"));
    }

    #[test]
    fn stems_cell_is_dash_until_count_known() {
        assert_eq!(stems_cell(None, tr()), "—");
        assert_eq!(stems_cell(Some(0), tr()), "0/6");
        assert_eq!(stems_cell(Some(6), tr()), "6/6");
    }

    #[test]
    fn table_selected_row_is_marked_with_arrow() {
        let files = [file_row_view(FileBadge::Run, "a.wav", 10.0, None)];
        let terminal = render_frame(60, 8, |f, area| {
            render_files(f, area, &files, Some(0), t(), tr())
        });
        assert!(buffer_text(&terminal).contains("▸"));
        let unselected = render_frame(60, 8, |f, area| {
            render_files(f, area, &files, None, t(), tr())
        });
        assert!(!buffer_text(&unselected).contains("▸"));
    }

    #[test]
    fn empty_table_shows_hint() {
        let terminal = render_frame(60, 8, |f, area| render_files(f, area, &[], None, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("нет файлов — Esc → настройка"));
        assert!(!text.contains("ПРЦ"));
    }

    #[test]
    fn waveform_at_zero_percent_all_dim() {
        let view = WaveformView {
            pct: 0.0,
            duration_secs: Some(120.0),
            estimated: false,
            envelope: flat_envelope(80, 0.75),
        };
        let terminal = render_frame(80, 5, |f, area| render_waveform(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("0% · обработано 00:00 · осталось 02:00"));
        // Ни одной окрашенной колонки на рядах карты (y=0..2): только серые пики.
        for y in 0..3 {
            assert_eq!(fg_at(&terminal, 0, y), t().dim);
            assert_eq!(fg_at(&terminal, 79, y), t().dim);
        }
    }

    #[test]
    fn waveform_at_fifty_percent_boundary_on_column() {
        let view = WaveformView {
            pct: 50.0,
            duration_secs: Some(120.0),
            estimated: false,
            envelope: flat_envelope(80, 0.75),
        };
        let terminal = render_frame(80, 5, |f, area| render_waveform(f, area, &view, t(), tr()));
        assert!(buffer_text(&terminal).contains("50% · обработано 01:00 · осталось 01:00"));
        // Граница заливки в пикселях канваса (2 px на колонку): 40 колонок
        // окрашены градиентом (амплитуда 0.75), 41-я — серая.
        assert_eq!(fg_at(&terminal, 39, 2), mid_peak());
        assert_eq!(fg_at(&terminal, 40, 2), t().dim);
    }

    #[test]
    fn waveform_at_hundred_percent_all_bright() {
        let view = WaveformView {
            pct: 100.0,
            duration_secs: Some(120.0),
            estimated: false,
            envelope: flat_envelope(80, 0.75),
        };
        let terminal = render_frame(80, 5, |f, area| render_waveform(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("100% · обработано 02:00 · осталось 00:00"));
        assert_eq!(fg_at(&terminal, 0, 2), mid_peak());
        assert_eq!(fg_at(&terminal, 79, 2), mid_peak());
        assert!(text.contains("00:00"));
        assert!(text.contains("02:00"));
    }

    #[test]
    fn waveform_renders_braille_dots_full_resolution() {
        // Карта — брайль-символы: полная амплитуда в средней строке канваса
        // закрашивает все 2×4 точки ячейки → «⣿»; в ячейку колонки попадают
        // обе пиксельные колонки (2× разрешение по горизонтали).
        let view = WaveformView {
            pct: 0.0,
            duration_secs: None,
            estimated: false,
            envelope: flat_envelope(80, 1.0),
        };
        let terminal = render_frame(80, 4, |f, area| render_waveform(f, area, &view, t(), tr()));
        let symbol_at = |x: u16, y: u16| terminal.backend().buffer()[(x, y)].symbol().to_string();
        assert_eq!(symbol_at(0, 2), "⣿", "полный след — все точки ячейки");
        assert_eq!(symbol_at(40, 2), "⣿", "карта тянется на всю ширину");
        assert_eq!(
            symbol_at(0, 1),
            "⣿",
            "полная амплитуда закрашивает и верхний ряд"
        );
    }

    #[test]
    fn waveform_silence_renders_no_dots() {
        // Тихие колонки дают пустую ячейку (след симметрично сжат в точку).
        let view = WaveformView {
            pct: 0.0,
            duration_secs: None,
            estimated: false,
            envelope: flat_envelope(80, 0.0),
        };
        let terminal = render_frame(80, 4, |f, area| render_waveform(f, area, &view, t(), tr()));
        let symbol_at = |x: u16, y: u16| terminal.backend().buffer()[(x, y)].symbol().to_string();
        assert_eq!(symbol_at(0, 2), " ", "тишина — точек нет");
        assert!(buffer_text(&terminal).contains("0%"));
    }

    /// Карта «в зеркале»: L растёт вверх от центра, R — вниз; цвет
    /// пройденной части — градиент по амплитуде пикселя.
    #[test]
    fn mirror_map_draws_left_up_and_right_down() {
        let loud_left = WaveformView {
            pct: 100.0,
            duration_secs: None,
            estimated: false,
            envelope: Arc::new(StereoEnvelope {
                left: vec![1.0; 80],
                right: vec![0.0; 80],
            }),
        };
        let terminal = render_frame(80, 4, |f, area| {
            render_waveform(f, area, &loud_left, t(), tr())
        });
        let symbol_at = |x: u16, y: u16| terminal.backend().buffer()[(x, y)].symbol().to_string();
        assert_ne!(symbol_at(0, 0), " ", "верх карты — канал L");
        assert_eq!(symbol_at(0, 2), " ", "низ карты пуст: R тише");
        assert_eq!(
            fg_at(&terminal, 0, 0),
            theme::amplitude_color(t(), 1.0),
            "пройденное — градиент"
        );

        let loud_right = WaveformView {
            pct: 0.0,
            duration_secs: None,
            estimated: false,
            envelope: Arc::new(StereoEnvelope {
                left: vec![0.0; 80],
                right: vec![1.0; 80],
            }),
        };
        let terminal = render_frame(80, 4, |f, area| {
            render_waveform(f, area, &loud_right, t(), tr())
        });
        let symbol_at = |x: u16, y: u16| terminal.backend().buffer()[(x, y)].symbol().to_string();
        assert_eq!(symbol_at(0, 0), " ", "верх пуст: L тише");
        assert_ne!(symbol_at(0, 2), " ", "низ карты — канал R");
        assert_eq!(fg_at(&terminal, 0, 2), t().dim, "серые пики вне pct");
    }

    #[test]
    fn waveform_label_marks_estimated_with_tilde() {
        let estimated = WaveformView {
            pct: 42.0,
            duration_secs: None,
            estimated: true,
            envelope: Arc::default(),
        };
        let terminal = render_frame(40, 2, |f, area| {
            render_waveform(f, area, &estimated, t(), tr())
        });
        assert!(buffer_text(&terminal).contains("~42%"));

        let real = WaveformView {
            pct: 42.0,
            duration_secs: None,
            estimated: false,
            envelope: Arc::default(),
        };
        let text = buffer_text(&render_frame(40, 2, |f, area| {
            render_waveform(f, area, &real, t(), tr())
        }));
        assert!(text.contains("42%"), "фактический — без тильды: {text}");
        assert!(!text.contains('~'), "никаких тильд у фактического: {text}");
    }

    #[test]
    fn waveform_narrow_height_degrades_to_two_canvas_rows() {
        // 3 ряда: карта 2 ряда (8 пиксельных) + подпись под ней; метки времени
        // уходят первыми.
        let view = WaveformView {
            pct: 50.0,
            duration_secs: Some(120.0),
            estimated: false,
            envelope: flat_envelope(40, 0.75),
        };
        let terminal = render_frame(40, 3, |f, area| render_waveform(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("50% ·"), "подпись под картой: {text}");
        assert_eq!(
            fg_at(&terminal, 5, 1),
            mid_peak(),
            "карта жива: окрашенные колонки"
        );
        assert!(!text.contains("00:00"), "метки времени не влезли — скрыты");
    }

    #[test]
    fn waveform_falls_back_to_plain_bar_without_peaks() {
        let view = WaveformView {
            pct: 40.0,
            duration_secs: Some(120.0),
            estimated: false,
            envelope: Arc::default(),
        };
        let terminal = render_frame(40, 5, |f, area| render_waveform(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains('█'));
        assert!(text.contains('░'));
        assert!(text.contains("40% · обработано 00:48 · осталось 01:12"));
    }

    #[test]
    fn waveform_too_short_area_falls_back_without_panic() {
        let view = WaveformView {
            pct: 50.0,
            duration_secs: None,
            estimated: false,
            envelope: flat_envelope(40, 0.75),
        };
        render_frame(40, 1, |f, area| render_waveform(f, area, &view, t(), tr()));
        render_frame(0, 0, |f, area| render_waveform(f, area, &view, t(), tr()));
    }

    #[test]
    fn details_renders_stage_eta_stems_and_events() {
        let view = DetailsView {
            name: "a.wav".into(),
            stage: "separate".into(),
            source: "//nas/media/a.wav".into(),
            eta_secs: Some(252.0),
            format: "flac".into(),
            stems: vec![
                StemView {
                    name: "vocals".into(),
                    state: StemState::Done,
                },
                StemView {
                    name: "drums".into(),
                    state: StemState::Current,
                },
                StemView {
                    name: "bass".into(),
                    state: StemState::Pending,
                },
            ],
            events: vec!["download ok".into(), "separate 45%".into()],
            waveform: WaveformView::default(),
        };
        let terminal = render_frame(50, 14, |f, area| render_details(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("DETAILS"));
        assert!(text.contains("a.wav"));
        assert!(text.contains("стадия: separate · ETA 04:12"));
        assert!(text.contains("источник: //nas/media/a.wav"));
        assert!(text.contains("формат: flac"));
        assert!(text.contains("✓"));
        assert!(text.contains("▸"));
        assert!(text.contains("·"));
        assert!(text.contains("separate 45%"));
    }

    #[test]
    fn details_empty_state_when_nothing_selected() {
        let terminal = render_frame(50, 10, |f, area| {
            render_details_or_empty(f, area, None, t(), tr())
        });
        assert!(buffer_text(&terminal).contains("нет выбранного файла"));
    }

    #[test]
    fn footer_renders_keyhints_and_summary() {
        let view = FooterView {
            summary: "OK 3 · FAIL 1 · DUP 2".into(),
            theme_name: String::new(),
        };
        // 100 колонок: подсказки (60) + сводка (21) влезают с зазором.
        let terminal = render_frame(100, 1, |f, area| render_footer(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("[s]тарт"));
        assert!(text.contains("[p]ауза"));
        assert!(text.contains("[r]етрай"));
        assert!(text.contains("[o]тчёт"));
        assert!(text.contains("[?]справка"));
        assert!(text.contains("[q]выход"));
        assert!(text.contains("OK 3 · FAIL 1 · DUP 2"));
    }

    fn screen_view(files: Vec<FileRowView>, details: Option<DetailsView>) -> ScreenView {
        ScreenView {
            header: header_view(),
            tab: Tab::Files,
            files,
            selected: Some(0),
            details,
            footer: FooterView {
                summary: "ETA 04:12".into(),
                theme_name: String::new(),
            },
            ..Default::default()
        }
    }

    #[test]
    fn screen_idle_renders_full_frame_with_empty_state() {
        let view = screen_view(Vec::new(), None);
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("hexastem"));
        assert!(text.contains("[1]Файлы"));
        assert!(text.contains("[4]Справка"));
        assert!(text.contains("нет файлов — Esc → настройка"));
        assert!(text.contains("[q]выход"));
        assert!(text.contains("ETA 04:12"));
    }

    #[test]
    fn screen_running_compact_hides_details_panel() {
        let files = [file_row_view(FileBadge::Run, "a.wav", 63.0, Some(2))];
        let view = screen_view(files.into(), None);
        let terminal = render_frame(80, 24, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("ФАЙЛЫ"));
        assert!(text.contains("ПРЦ"));
        // Compact-режим: DETAILS-колонка скрыта на 80 колонках.
        assert!(!text.contains("DETAILS"));
        assert!(!text.contains("нет выбранного файла"));
    }

    #[test]
    fn screen_running_full_shows_details_with_waveform() {
        let files = [file_row_view(FileBadge::Run, "a.wav", 50.0, Some(3))];
        let details = DetailsView {
            name: "a.wav".into(),
            stage: "separate".into(),
            source: "//nas/media/a.wav".into(),
            eta_secs: Some(60.0),
            format: "flac".into(),
            stems: vec![StemView {
                name: "vocals".into(),
                state: StemState::Done,
            }],
            events: vec!["separate 50%".into()],
            waveform: WaveformView {
                pct: 50.0,
                duration_secs: Some(120.0),
                estimated: false,
                envelope: flat_envelope(34, 0.6),
            },
        };
        let view = screen_view(files.into(), Some(details));
        let terminal = render_frame(110, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("DETAILS"));
        assert!(text.contains("50% · обработано 01:00 · осталось 01:00"));
        assert!(text.contains("стадия: separate · ETA 01:00"));
    }

    #[test]
    fn screen_running_shows_waveform_in_status_zone() {
        let files = [file_row_view(FileBadge::Run, "a.wav", 50.0, Some(3))];
        let mut view = screen_view(files.into(), None);
        view.current = Some(CurrentFileView {
            name: "a.wav".into(),
            stage: "separate".into(),
            pct: Some(50.0),
            estimated: false,
            phase: 0,
            stage_elapsed: 3.0,
            waveform: WaveformView {
                pct: 50.0,
                duration_secs: None,
                estimated: false,
                envelope: flat_envelope(80, 0.75),
            },
        });
        let terminal = render_frame(80, 24, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("▶ a.wav"), "индикатор текущего файла: {text}");
        assert!(text.contains("50%"), "подпись карты в статус-зоне: {text}");
        // Карта на всю ширину: слева градиент по амплитуде, справа серые пики.
        assert_eq!(fg_at(&terminal, 5, 6), mid_peak());
        assert_eq!(fg_at(&terminal, 75, 6), t().dim);
    }

    /// Мин-гейт 80×24: крупная карта статус-зоны (10 рядов) — канвас реально
    /// высокий, таблица FILES под ним жива.
    #[test]
    fn screen_running_map_is_tall_on_min_terminal() {
        let files = [file_row_view(FileBadge::Run, "a.wav", 50.0, Some(3))];
        let mut view = screen_view(files.into(), None);
        view.current = Some(CurrentFileView {
            name: "a.wav".into(),
            stage: "separate".into(),
            pct: Some(50.0),
            estimated: false,
            phase: 0,
            stage_elapsed: 3.0,
            waveform: WaveformView {
                pct: 50.0,
                duration_secs: None,
                estimated: false,
                envelope: flat_envelope(80, 1.0),
            },
        });
        let terminal = render_frame(80, 24, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        let symbol_at = |x: u16, y: u16| terminal.backend().buffer()[(x, y)].symbol().to_string();
        assert!(text.contains("ФАЙЛЫ"), "таблица FILES жива: {text}");
        assert!(text.contains("a.wav"), "строка файла на месте: {text}");
        assert_eq!(
            symbol_at(5, 5),
            "⣿",
            "карта начинается сразу под индикатором"
        );
        assert_eq!(
            symbol_at(5, 11),
            "⣿",
            "карта высокая — рисует в нижних рядах зоны"
        );
        assert!(text.contains("50%"), "подпись под картой: {text}");
    }

    /// Большой терминал 80×40 (golden): статус-зона 14 рядов (cap), карта
    /// реально высокая (12 рядов канваса = 48 пиксельных), FILES жива.
    #[test]
    fn screen_running_map_is_tall_on_big_terminal() {
        let files = [file_row_view(FileBadge::Run, "a.wav", 50.0, Some(3))];
        let mut view = screen_view(files.into(), None);
        view.current = Some(CurrentFileView {
            name: "a.wav".into(),
            stage: "separate".into(),
            pct: Some(50.0),
            estimated: false,
            phase: 0,
            stage_elapsed: 3.0,
            waveform: WaveformView {
                pct: 50.0,
                duration_secs: None,
                estimated: false,
                envelope: flat_envelope(80, 1.0),
            },
        });
        let terminal = render_frame(80, 40, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        let symbol_at = |x: u16, y: u16| terminal.backend().buffer()[(x, y)].symbol().to_string();
        assert_eq!(status_zone_height(40), 14, "40% от 40 → cap 14");
        assert!(text.contains("ФАЙЛЫ"), "таблица FILES жива: {text}");
        assert!(text.contains("a.wav"), "строка файла на месте: {text}");
        assert_eq!(symbol_at(5, 5), "⣿", "верх карты");
        assert_eq!(
            symbol_at(5, 15),
            "⣿",
            "карта реально высокая (12 рядов канваса)"
        );
        assert_ne!(symbol_at(5, 17), "⣿", "ниже карты — подпись, не канвас");
        assert!(text.contains("50%"), "подпись под картой: {text}");
    }

    /// Вне прогона (current = None) статус-зона не пустеет: затенённая рамка
    /// «Текущий файл» с подсказкой (стабильный лэйаут).
    #[test]
    fn status_zone_idle_renders_dim_frame_with_hint() {
        let terminal = render_frame(80, 10, |f, area| {
            render_status_line(f, area, None, None, t(), tr());
        });
        let text = buffer_text(&terminal);
        assert!(text.contains("Текущий файл"), "рамка с заголовком: {text}");
        assert!(text.contains("ожидание прогона"), "подсказка: {text}");
        assert_eq!(fg_at(&terminal, 0, 0), t().dim, "рамка затенена (dim)");
    }

    /// Координатный тест стабильного лэйаута: в Idle и Running зона статуса
    /// занимает ОДНИ И ТЕ ЖЕ координаты — рамка-плейсхолдер точно там, где
    /// при прогоне строка индикатора и карта огибающей. Кадр не «прыгает».
    #[test]
    fn screen_status_zone_coordinates_identical_idle_and_running() {
        let status = compute_zones(Rect::new(0, 0, 80, 24), status_zone_height(24)).status;
        assert_eq!(status, Rect::new(0, 4, 80, 10), "зона: y 4..13, вся ширина");
        let at = |t: &Terminal<TestBackend>, x: u16, y: u16| {
            t.backend().buffer()[(x, y)].symbol().to_string()
        };
        let row = |t: &Terminal<TestBackend>, y: u16| {
            (0..80)
                .map(|x| t.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        };

        // Idle: затенённая рамка ровно по границам зоны.
        let idle = screen_view(Vec::new(), None);
        let idle_term = render_frame(80, 24, |f, area| render_screen(f, area, &idle, t(), tr()));
        let right = status.right() - 1;
        let bottom = status.bottom() - 1;
        assert_eq!(at(&idle_term, status.x, status.y), "╭", "левый верх рамки");
        assert_eq!(at(&idle_term, right, status.y), "╮", "правый верх рамки");
        assert_eq!(at(&idle_term, status.x, bottom), "╰", "левый низ рамки");
        assert_eq!(at(&idle_term, right, bottom), "╯", "правый низ рамки");
        assert_eq!(
            fg_at(&idle_term, status.x, status.y),
            t().dim,
            "рамка затенена"
        );
        let idle_text = buffer_text(&idle_term);
        assert!(
            idle_text.contains("Текущий файл"),
            "заголовок зоны: {idle_text}"
        );
        assert!(
            idle_text.contains("ожидание прогона"),
            "подсказка: {idle_text}"
        );

        // Running: индикатор и карта в тех же координатах.
        let mut running = screen_view(Vec::new(), None);
        running.current = Some(CurrentFileView {
            name: "a.wav".into(),
            stage: "separate".into(),
            pct: Some(50.0),
            estimated: false,
            phase: 0,
            stage_elapsed: 3.0,
            waveform: WaveformView {
                pct: 50.0,
                duration_secs: None,
                estimated: false,
                envelope: flat_envelope(80, 1.0),
            },
        });
        let run_term = render_frame(80, 24, |f, area| {
            render_screen(f, area, &running, t(), tr())
        });
        assert!(
            row(&run_term, status.y).contains("▶ a.wav"),
            "строка индикатора на y=4"
        );
        assert_eq!(
            at(&run_term, 5, status.y + 1),
            "⣿",
            "карта там же, где рамка Idle"
        );
    }

    #[test]
    fn screen_finished_renders_summary_and_badges() {
        let files = [
            file_row_view(FileBadge::Ok, "a.wav", 100.0, Some(6)),
            file_row_view(FileBadge::Fail, "b.wav", 0.0, None),
            file_row_view(FileBadge::Dup, "c.wav", 0.0, None),
        ];
        let mut view = screen_view(files.into(), None);
        view.footer.summary = "OK 1 · FAIL 1 · DUP 1".into();
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("OK 1 · FAIL 1 · DUP 1"));
        assert!(text.contains("FAIL"));
        assert!(text.contains("DUP"));
    }

    #[test]
    fn screen_too_small_area_renders_without_panic() {
        let files = [file_row_view(FileBadge::Run, "a.wav", 63.0, Some(1))];
        let view = screen_view(files.into(), None);
        // Ниже минимума 80×24 — рендер не паникует; сводка важнее подсказок,
        // в 40 колонок влезает только она (новое правило приоритета footer).
        let terminal = render_frame(40, 12, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("hexastem"));
        assert!(
            text.contains("ETA 04:12"),
            "сводка видна даже в узком кадре"
        );
    }

    #[test]
    fn degenerate_areas_do_not_panic() {
        let view = screen_view(Vec::new(), None);
        // Нулевой и усечённый размеры не должны паниковать при сборке кадра.
        render_frame(0, 0, |f, area| render_screen(f, area, &view, t(), tr()));
        render_frame(10, 2, |f, area| render_screen(f, area, &view, t(), tr()));
    }

    // --- табы Dedup / Log / Help и confirm (seq 05) ------------------------------

    use crate::dedup::KeeperReason;
    use crate::tui::log::LogBuffer;

    /// Пара дедупликации для таба Dedup (числа из CLI-кейса unknown 2/3).
    fn dedup_pair() -> PairReport {
        PairReport {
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
            reason: KeeperReason::Louder { margin_db: 11.1 },
        }
    }

    /// Журнал с двумя записями.
    fn log_fixture() -> LogBuffer {
        let mut log = LogBuffer::default();
        log.push("00:00:01", "download a.wav");
        log.push("00:00:02", "separate b.wav");
        log
    }

    /// Экран с нестандартным табом/данными поверх базовой фикстуры.
    fn tab_view(tab: Tab, fill: impl FnOnce(&mut ScreenView)) -> ScreenView {
        let mut view = ScreenView {
            tab,
            ..ScreenView::default()
        };
        view.header = header_view();
        view.footer = FooterView {
            summary: String::new(),
            theme_name: String::new(),
        };
        fill(&mut view);
        view
    }

    #[test]
    fn keeper_reason_labels_cover_all_variants() {
        assert_eq!(
            keeper_reason_label(&KeeperReason::SoleCandidate, tr()),
            "единственный кандидат"
        );
        assert_eq!(
            keeper_reason_label(&KeeperReason::OnlyNonClipped, tr()),
            "без клипа"
        );
        assert_eq!(
            keeper_reason_label(&KeeperReason::CleanerDynamics { margin_db: 3.25 }, tr()),
            "динамичнее на 3.2 дБ"
        );
        assert_eq!(
            keeper_reason_label(&KeeperReason::Louder { margin_db: 11.1 }, tr()),
            "громче на 11.1 дБ"
        );
        assert_eq!(
            keeper_reason_label(&KeeperReason::AllClipped { margin_db: 0.5 }, tr()),
            "макс. crest при клипе (+0.5 дБ)"
        );
    }

    #[test]
    fn corr_cells_format_three_windows() {
        assert_eq!(corr_cells(&[0.985, 0.999, 0.991]), "0.99/1.00/0.99");
    }

    #[test]
    fn dedup_tab_renders_pairs_table() {
        let view = tab_view(Tab::Dedup, |v| {
            v.dedup_pairs = vec![dedup_pair()];
            v.dedup_unparseable = vec!["broken.wav".into()];
        });
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);

        assert!(text.contains("ДУБЛ"), "заголовок");
        assert!(text.contains("ХРАН"));
        assert!(text.contains("CORR"));
        assert!(text.contains("ПРИЧИНА"));
        assert!(text.contains("unknown 3.wav"), "файл-дубль");
        assert!(text.contains("unknown 2.wav"), "хранитель");
        assert!(text.contains("0.99/1.00/0.99"), "corr по окнам");
        assert!(text.contains("+11.1"), "gain со знаком");
        assert!(text.contains("28.2/23.0"), "crest пары");
        assert!(text.contains("✓"), "переименован");
        assert!(text.contains("громче на 11.1 дБ"), "решение с причиной");
        assert!(
            text.contains("не разобраны как WAV: broken.wav"),
            "примечание"
        );
    }

    // --- таб Devices -----------------------------------------------------------

    fn device_snapshot_fixture() -> DeviceSnapshot {
        DeviceSnapshot {
            cpu: CpuInfo {
                model: Some("Intel Test CPU".into()),
                cores: 12,
            },
            gpu: Some(DeviceGpu {
                name: "RTX 4090".into(),
                vram_mib: Some(24564),
            }),
            cuda_driver: true,
            cuda_libs_system: true,
            cuda_libs_system_mismatch: false,
            cuda_install: CudaInstall::Absent,
            model: ModelInfo {
                path: PathBuf::from("/models/bs_roformer.onnx"),
                present: true,
                size_gb: Some(1.2),
            },
        }
    }

    #[test]
    fn devices_tab_renders_hardware_card() {
        let view = tab_view(Tab::Devices, |v| {
            v.devices = Some(device_snapshot_fixture())
        });
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);

        assert!(text.contains(" Устройства "), "заголовок панели");
        assert!(text.contains("CPU: Intel Test CPU"));
        assert!(text.contains("ядер: 12"));
        assert!(text.contains("GPU: RTX 4090"));
        assert!(text.contains("VRAM: 24.0 ГБ"));
        // Честное состояние: драйвер и библиотеки — отдельные строки.
        assert!(text.contains("Драйвер CUDA: есть"));
        assert!(text.contains("CUDA-библиотеки: есть (системные)"));
        assert!(
            !text.contains("предварительно"),
            "старой формулировки быть не должно"
        );
        assert!(text.contains("финальный вердикт — при старте движка"));
        assert!(text.contains("Модель: bs_roformer.onnx"));
        assert!(text.contains("1.2 ГБ"));
        assert!(text.contains("Рекомендация: CUDA + fp32 (текущая модель)"));
        assert!(
            text.contains("r — пересканировать устройства"),
            "подсказка клавиши"
        );
        // GPU есть, полного манифеста нет — панель предлагает установку.
        assert!(text.contains("i — установить CUDA-библиотеки"));
    }

    #[test]
    fn devices_tab_manifest_installed_shows_components_and_no_offer() {
        let mut snap = device_snapshot_fixture();
        snap.cuda_libs_system = false;
        snap.cuda_install = CudaInstall::Installed(vec![
            InstalledLib {
                name: "cuda_cudart".into(),
                version: "12.9.79".into(),
            },
            InstalledLib {
                name: "cublas".into(),
                version: "12.9.1.4".into(),
            },
            InstalledLib {
                name: "curand".into(),
                version: "10.3.10.19".into(),
            },
            InstalledLib {
                name: "cudnn".into(),
                version: "9.10.2.21".into(),
            },
        ]);
        let view = tab_view(Tab::Devices, |v| v.devices = Some(snap));
        let terminal = render_frame(110, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);

        // Зелёная строка из манифеста: имена без технического префикса cuda_,
        // версии до двух сегментов.
        assert!(text.contains(
            "CUDA-библиотеки: установлены (cudart 12.9, cublas 12.9, curand 10.3, cudnn 9.10)"
        ));
        // Полный набор — предложение установки не рисуется.
        assert!(!text.contains("i — установить"));
        assert!(text.contains("r — пересканировать устройства"));
    }

    #[test]
    fn devices_tab_absent_libs_offer_install_and_tag_recommendation() {
        let mut snap = device_snapshot_fixture();
        snap.cuda_libs_system = false; // GPU есть, библиотек нет вовсе
        let view = tab_view(Tab::Devices, |v| v.devices = Some(snap));
        let terminal = render_frame(110, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);

        assert!(text.contains("CUDA-библиотеки: отсутствуют — i установит (~1.9 ГиБ)"));
        assert!(text.contains("i — установить CUDA-библиотеки"));
        // Матрица НЕ меняется — только подпись.
        assert!(
            text.contains("Рекомендация: CUDA + fp32 (текущая модель) — после установки библиотек")
        );
    }

    #[test]
    fn install_panel_lines_render_progress_notice_error() {
        let mut view = tab_view(Tab::Devices, |v| {
            v.devices = Some(device_snapshot_fixture())
        });
        view.install = InstallPanelView {
            phase: InstallPhaseUi::Running,
            progress: Some(("cublas".to_string(), 50.0, 25.0)),
            notice: Some("готово — CUDA будет использована при следующем прогоне".to_string()),
            error: Some("сеть недоступна".to_string()),
        };
        // Высота 40: панель Devices должна вместить все строки установщика.
        let terminal = render_frame(110, 40, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);

        // 50% из 12 сегментов — 6 заполненных.
        assert!(
            text.contains("Установка: cublas ██████░░░░░░ 50% · всего 25%"),
            "прогресс-строка: {text}"
        );
        assert!(text.contains("готово — CUDA будет использована при следующем прогоне"));
        assert!(text.contains("сеть недоступна"), "ошибка видна текстом");
    }

    /// Фикстура плана установки: два компонента, суммарно ~891 МиБ.
    fn install_plan_fixture() -> InstallPlan {
        InstallPlan::from_components(vec![
            crate::install::ComponentPlan {
                name: "cuda_cudart".into(),
                version: "12.9.79".into(),
                url: String::new(),
                size: 1_400_000, // 1.4 МиБ
                sha256: None,
            },
            crate::install::ComponentPlan {
                name: "cublas".into(),
                version: "12.9.1.4".into(),
                url: String::new(),
                size: 933_000_000, // ~890 МиБ
                sha256: None,
            },
        ])
    }

    #[test]
    fn install_confirm_popup_renders_plan_components_and_disclaimer() {
        let plan = install_plan_fixture();
        let terminal = render_frame(100, 30, |f, area| {
            render_install_confirm(f, area, &plan, t(), tr())
        });
        let text = buffer_text(&terminal);

        assert!(
            text.contains(" Установка CUDA-библиотек "),
            "заголовок попапа"
        );
        assert!(
            text.contains("Компонент") && text.contains("Версия") && text.contains("Размер"),
            "шапка таблицы состава: {text}"
        );
        assert!(
            text.contains("cudart") && text.contains("1.3 МиБ"),
            "размер из плана"
        );
        assert!(
            text.contains("cublas") && text.contains("890 МиБ"),
            "размер из плана"
        );
        assert!(
            text.contains("Всего") && text.contains("~891 МиБ"),
            "сумма из плана: {text}"
        );
        assert!(text.contains("Куда: "), "каталог установки");
        assert!(text.contains("lib/ + manifest.toml"), "содержимое каталога");
        // Длинный дисклеймер переносится по словам (слова не рвутся) —
        // начало и хвост присутствуют в кадре целиком.
        assert!(
            text.contains("hexastem скачает ~891 МиБ"),
            "начало дисклеймера: {text}"
        );
        assert!(
            text.contains("манифест") && text.contains("установкой"),
            "хвост дисклеймера: {text}"
        );
        assert!(
            text.contains("Потребуется сеть"),
            "сеть — в абзаце дисклеймера"
        );
        assert!(text.contains("Enter — установить · Esc — отмена"));
    }

    /// Колонки таблицы: правая граница ячеек размера (шапка «Размер», строки,
    /// «Всего») — один столбец; заголовок рамки и подсказка клавиш — по центру
    /// (зазоры до рамки слева/справа равны ±1 — целочисленное округление).
    #[test]
    fn install_confirm_popup_aligns_columns_and_centers_title_and_hints() {
        let plan = install_plan_fixture();
        let terminal = render_frame(100, 30, |f, area| {
            render_install_confirm(f, area, &plan, t(), tr())
        });
        let buffer = terminal.backend().buffer();
        let row = |y: u16| {
            (0..100u16)
                .map(|x| buffer[(x, y)].symbol())
                .collect::<String>()
        };
        // Колонка маркера в строке буфера (в символах, не в байтах).
        let col = |line: &str, marker: &str| {
            let pos = line.find(marker).unwrap();
            line[..pos].chars().count()
        };

        // Размер по правому краю.
        let mut ends = Vec::new();
        for y in 0..30u16 {
            let line = row(y);
            let marker = if line.contains("Компонент") {
                "Размер"
            } else if line.contains("cudart") {
                "1.3 МиБ"
            } else if line.contains("cublas") {
                "890 МиБ"
            } else if line.contains("Всего") {
                "~891 МиБ"
            } else {
                continue;
            };
            ends.push(col(&line, marker) + marker.chars().count());
        }
        assert_eq!(ends.len(), 4, "все строки таблицы найдены: {ends:?}");
        assert!(
            ends.windows(2).all(|w| w[0] == w[1]),
            "размер по правому краю: {ends:?}"
        );

        // Заголовок центрирован (рамка не на нулевой строке — попап
        // центрирован: ищем строку верхней границы).
        let top_y = (0..30u16).find(|&y| row(y).contains('╭')).unwrap();
        let top = row(top_y);
        let (lx, rx) = (col(&top, "╭"), col(&top, "╮"));
        let start = col(&top, "Установка");
        let end = col(&top, "библиотек") + "библиотек".chars().count();
        let (gap_l, gap_r) = (start - lx - 1, rx - end);
        assert!(
            gap_l == gap_r || gap_l + 1 == gap_r,
            "заголовок по центру: {top}"
        );

        // Подсказка центрирована в нижней строке попапа.
        let mut checked = 0;
        for y in 1..30u16 {
            let line = row(y);
            if !line.contains("Enter — установить") {
                continue;
            }
            let lx = col(&line, "│");
            let rx = line
                .rfind('│')
                .map(|pos| line[..pos].chars().count())
                .unwrap();
            let start = col(&line, "Enter");
            let end = col(&line, "отмена") + "отмена".chars().count();
            let (gap_l, gap_r) = (start - lx - 1, rx - end);
            assert!(
                gap_l == gap_r || gap_l + 1 == gap_r,
                "подсказка по центру: {line}"
            );
            checked += 1;
        }
        assert_eq!(checked, 1, "подсказка ровно в одной строке");
    }

    /// Попап системной установки: семейство, подпись и команды присутствуют,
    /// длинные строки (URL keyring) не рвутся посреди слова.
    #[test]
    fn system_install_popup_renders_family_and_commands() {
        let terminal = render_frame(120, 30, |f, area| {
            render_system_install(f, area, OsFamily::Debian, t(), tr())
        });
        let text = buffer_text(&terminal);

        assert!(text.contains(" Системная инсталляция "), "заголовок попапа");
        assert!(
            text.contains("Семейство: Debian / Ubuntu (apt)"),
            "строка семейства: {text}"
        );
        assert!(
            text.contains("Команды установки cuDNN 9 + cuBLAS 12:"),
            "подпись команд: {text}"
        );
        // Команды: keyring URL целиком (перенос между словами, не внутри).
        assert!(text.contains("wget"), "загрузка keyring: {text}");
        assert!(
            text.contains("cuda-keyring_1.1-1_all.deb"),
            "URL keyring не разорван: {text}"
        );
        assert!(text.contains("sudo dpkg -i"), "установка keyring");
        assert!(text.contains("sudo apt update"));
        assert!(
            text.contains("cudnn9-cuda-12") && text.contains("libcublas-12-6"),
            "пакеты cuDNN/cuBLAS: {text}"
        );
        assert!(
            text.contains("i — встроенная установка без sudo"),
            "подсказка про `i`"
        );
        assert!(text.contains("Esc — закрыть"));
    }

    /// Unknown-семейство: заглушка без выдуманных команд, ссылка на NVIDIA.
    #[test]
    fn system_install_unknown_family_shows_stub_without_commands() {
        let terminal = render_frame(120, 30, |f, area| {
            render_system_install(f, area, OsFamily::Unknown, t(), tr())
        });
        let text = buffer_text(&terminal);

        assert!(
            text.contains("неизвестный дистрибутив"),
            "строка неизвестного семейства: {text}"
        );
        assert!(text.contains("cuda-downloads"), "ссылка на NVIDIA: {text}");
        // Никаких выдуманных команд: ни одного менеджера/пакета.
        assert!(!text.contains("sudo "), "нет команд с sudo: {text}");
        assert!(
            !text.contains("apt")
                && !text.contains("dnf")
                && !text.contains("zypper")
                && !text.contains("pacman")
                && !text.contains("cudnn9-cuda-12"),
            "нет команд установки: {text}"
        );
    }

    /// Фон не просвечивает: подложка-строка на всей площади экрана, попап
    /// очищает свою область ([`Clear`]) — в его центре подложки быть не должно.
    #[test]
    fn install_confirm_clears_backdrop_under_popup() {
        let plan = install_plan_fixture();
        let backdrop = "ФОН".repeat(40); // 120 символов — шире тестового экрана
        let mut terminal = Terminal::new(TestBackend::new(100, 30)).unwrap();
        terminal
            .draw(|frame| {
                let rows: Vec<Line> = (0..frame.area().height)
                    .map(|_| Line::from(backdrop.clone()))
                    .collect();
                frame.render_widget(Paragraph::new(rows), frame.area());
                render_install_confirm(frame, frame.area(), &plan, t(), tr());
            })
            .unwrap();
        let buffer = terminal.backend().buffer();
        // Центр 100×30 заведомо внутри попапа: ширина ≥ 40 (x ∈ [30..70] и шире),
        // высота ≥ 13, центрирование ⇒ область 45..55 × 13..16 всегда внутренняя.
        for y in 13..17 {
            for x in 45..56 {
                assert_ne!(
                    buffer[(x, y)].symbol(),
                    "Ф",
                    "фон просвечивает в ({x}, {y})"
                );
            }
        }
    }

    /// Узкий экран: дисклеймер заведомо шире попапа — переносится по словам
    /// и виден целиком (хвост в кадре); ничего не обрезано и не наложено:
    /// сетевая строка и подсказка на месте после перенесённых строк.
    #[test]
    fn install_confirm_wraps_long_disclaimer_without_clipping() {
        let plan = install_plan_fixture();
        let terminal = render_frame(46, 24, |f, area| {
            render_install_confirm(f, area, &plan, t(), tr())
        });
        let text = buffer_text(&terminal);
        assert!(
            text.contains("hexastem скачает ~891 МиБ"),
            "начало дисклеймера: {text}"
        );
        assert!(
            text.contains("установкой"),
            "хвост дисклеймера виден: {text}"
        );
        assert!(
            text.contains("Потребуется сеть"),
            "сеть не вытеснена переносом: {text}"
        );
        assert!(
            text.contains("Enter — установить · Esc — отмена"),
            "подсказка не вытеснена переносом: {text}"
        );
    }

    /// Перенос по словам: жадная упаковка без разрыва слов; слово шире
    /// строки (путь без пробелов) режется жёстко; вырожденная ширина — без паники.
    #[test]
    fn word_wrap_packs_words_and_hard_splits_overlong_tokens() {
        assert_eq!(word_wrap("альфа бета", 10), vec!["альфа бета"]);
        assert_eq!(
            word_wrap("альфа бета гамма", 11),
            vec!["альфа бета", "гамма"]
        );
        assert_eq!(
            word_wrap("альфа бета гамма", 6),
            vec!["альфа", "бета", "гамма"]
        );
        assert_eq!(
            word_wrap("/very/long/path/without/spaces", 9),
            vec!["/very/lon", "g/path/wi", "thout/spa", "ces"]
        );
        assert_eq!(word_wrap("abc", 1), vec!["a", "b", "c"]);
    }

    #[test]
    fn devices_tab_system_libs_wrong_major_offers_install() {
        // CUDA 13 в системе: НЕ «есть (системные)», а честное предложение
        // установки 12-х (провайдер собран под .12 — 13-й не запустится).
        let mut snap = device_snapshot_fixture();
        snap.cuda_libs_system = false;
        snap.cuda_libs_system_mismatch = true;
        let view = tab_view(Tab::Devices, |v| v.devices = Some(snap));
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(
            text.contains("CUDA-библиотеки: есть, но не CUDA 12 — i установит"),
            "честный вердикт вместо «есть (системные)»: {text}"
        );
        assert!(
            !text.contains("есть (системные)"),
            "ложного позитива нет: {text}"
        );
    }

    #[test]
    fn devices_tab_marks_fp16_as_planned() {
        let view = tab_view(Tab::Devices, |v| {
            v.devices = Some(DeviceSnapshot {
                gpu: Some(DeviceGpu {
                    name: "RTX 3050".into(),
                    vram_mib: Some(6132),
                }),
                ..device_snapshot_fixture()
            });
        });
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);

        assert!(text.contains("CUDA + fp16"));
        assert!(text.contains("fp16-модель — в планах"), "честная пометка");
        assert!(text.contains("VRAM 4–8 ГБ"), "объяснение");
    }

    #[test]
    fn devices_tab_without_gpu_recommends_cpu() {
        let view = tab_view(Tab::Devices, |v| {
            v.devices = Some(DeviceSnapshot {
                gpu: None,
                cuda_driver: false,
                cuda_libs_system: false,
                model: ModelInfo {
                    path: PathBuf::from("/models/bs_roformer.onnx"),
                    present: false,
                    size_gb: None,
                },
                ..device_snapshot_fixture()
            });
        });
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);

        assert!(text.contains("GPU NVIDIA не обнаружена"));
        assert!(text.contains("Драйвер CUDA: нет"));
        assert!(
            text.contains("CUDA-библиотеки: нет"),
            "без GPU — «нет», не предложение"
        );
        assert!(
            !text.contains("i — установить"),
            "без GPU клавиша недоступна"
        );
        assert!(text.contains("Модель: файл не найден"));
        assert!(text.contains("Рекомендация: CPU + текущая модель fp32"));
    }

    #[test]
    fn devices_tab_unknown_vram_shows_unknown() {
        // GPU есть, VRAM драйвер не дал — честное «неизвестно», CPU-рекомендация.
        let view = tab_view(Tab::Devices, |v| {
            v.devices = Some(DeviceSnapshot {
                gpu: Some(DeviceGpu {
                    name: "RTX A2000".into(),
                    vram_mib: None,
                }),
                ..device_snapshot_fixture()
            });
        });
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);

        assert!(text.contains("GPU: RTX A2000 — VRAM: неизвестно"));
        assert!(text.contains("Рекомендация: CPU + текущая модель fp32"));
    }

    #[test]
    fn devices_tab_scanning_state_without_snapshot() {
        let view = tab_view(Tab::Devices, |v| v.devices_scanning = true);
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        assert!(buffer_text(&terminal).contains("Сканирование устройств…"));
    }

    #[test]
    fn devices_tab_en_locale() {
        let view = tab_view(Tab::Devices, |v| {
            v.devices = Some(device_snapshot_fixture())
        });
        let en = i18n::tr(Lang::En);
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), en));
        let text = buffer_text(&terminal);

        assert!(text.contains(" Devices "));
        assert!(text.contains("cores: 12"));
        assert!(text.contains("VRAM: 24.0 GB"));
        assert!(text.contains("CUDA driver: present"));
        assert!(text.contains("CUDA libraries: present (system)"));
        assert!(text.contains("Recommendation: CUDA + fp32 (current model)"));
        assert!(text.contains("r — rescan devices"));
        assert!(text.contains("i — install CUDA libraries"));
    }

    #[test]
    fn dedup_empty_state_shows_hint() {
        let view = tab_view(Tab::Dedup, |_| {});
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        assert!(buffer_text(&terminal).contains("дублей не найдено"));
    }

    #[test]
    fn dedup_clip_flags_text_and_rename_error() {
        let mut pair = dedup_pair();
        pair.kept_clipping = true;
        pair.dup_clipping = true;
        pair.rename_error = Some("EACCES".into());
        let view = tab_view(Tab::Dedup, |v| v.dedup_pairs = vec![pair]);

        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);

        assert!(text.contains("KD"), "клипуют оба (текст, не только цвет)");
        assert!(text.contains("!"), "ошибка rename видна текстом");
    }

    #[test]
    fn log_tab_renders_entries_with_timestamps() {
        let view = tab_view(Tab::Log, |v| v.log = log_fixture());
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);

        assert!(text.contains("Журнал"), "заголовок");
        assert!(text.contains("00:00:01"), "timestamp");
        assert!(text.contains("download a.wav"));
        assert!(text.contains("separate b.wav"));
        assert!(text.contains("f — фильтр"), "подсказки");
    }

    #[test]
    fn log_empty_state_shows_hint() {
        let view = tab_view(Tab::Log, |_| {});
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        assert!(buffer_text(&terminal).contains("журнал пуст"));
    }

    #[test]
    fn log_filtered_to_nothing_shows_hint() {
        let view = tab_view(Tab::Log, |v| {
            v.log = log_fixture();
            v.log.set_filter(Some("нет-таких".into()));
        });
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("нет записей по фильтру"));
        assert!(text.contains("фильтр: \"нет-таких\""));
    }

    #[test]
    fn log_filter_input_renders_cursor_in_text() {
        let view = tab_view(Tab::Log, |v| v.log_filter_input = Some(("do".into(), 1)));
        let terminal = render_frame(100, 30, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("фильтр:"), "строка ввода");
        assert!(text.contains("d▌o"), "курсор внутри текста");
        assert!(text.contains("Enter — применить"));
    }

    #[test]
    fn log_window_follows_tail_and_scrolls_up() {
        let mut log = LogBuffer::default();
        for i in 0..30 {
            log.push("00:00:00", format!("msg-{i:02}"));
        }
        let mut view = tab_view(Tab::Log, |v| v.log = log.clone());

        let tail = render_frame(80, 24, |f, area| render_screen(f, area, &view, t(), tr()));
        let tail_text = buffer_text(&tail);
        assert!(tail_text.contains("msg-29"), "автоскролл: хвост виден");
        assert!(!tail_text.contains("msg-00"), "голова за окном");

        log.scroll_up(100);
        view.log = log;
        let head = render_frame(80, 24, |f, area| render_screen(f, area, &view, t(), tr()));
        let head_text = buffer_text(&head);
        assert!(
            head_text.contains("msg-00"),
            "прокрутка вверх: голова видна"
        );
        assert!(head_text.contains("от хвоста"), "индикатор отступа");
    }

    #[test]
    fn help_overlay_renders_all_keybind_groups() {
        let view = tab_view(Tab::Help, |_| {});
        // Экран 100×45: статус-зона всегда занимает 40% (cap 14), попапу
        // справки (88% контента ≥ 17 строк) нужен запас по высоте.
        let terminal = render_frame(100, 45, |f, area| render_screen(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);

        assert!(text.contains("Справка"));
        assert!(text.contains("[1–5]/Tab"), "табы");
        assert!(text.contains("эта справка"), "?");
        assert!(text.contains("настройки прогона"), "Enter/s");
        assert!(text.contains("пауза"), "p");
        assert!(text.contains("повтор"), "r");
        assert!(text.contains("фильтр журнала"), "f");
        assert!(text.contains("очистить журнал"), "c");
        assert!(text.contains("PgUp/PgDn"), "прокрутка");
        assert!(text.contains("подтверждение отмены"), "q/Esc в Running");
        assert!(text.contains("зарезервировано"), "o");
        assert!(text.contains("язык интерфейса"), "l — переключатель языка");
        assert!(text.contains("тема оформления"), "t/T — переключатель темы");
        assert!(text.contains("K/D — клипует"), "легенда CLIP");
    }

    #[test]
    fn confirm_renders_warning_and_both_actions() {
        let terminal = render_frame(100, 30, |f, area| render_confirm(f, area, t(), tr()));
        let text = buffer_text(&terminal);

        assert!(text.contains("Подтверждение"));
        assert!(text.contains("Прервать прогон и выйти?"));
        assert!(text.contains("границе файлов"), "предупреждение");
        assert!(text.contains("доигран раннером"));
        assert!(text.contains("Esc/q — остаться"));
        assert!(text.contains("мягко: доиграть текущий файл"));
        assert!(text.contains("форс"), "форс-ветка описана");
        assert!(text.contains("без rename"), "resume-оговорка");
    }

    #[test]
    fn confirm_and_help_survive_degenerate_areas() {
        render_frame(0, 0, |f, area| render_confirm(f, area, t(), tr()));
        render_frame(2, 2, |f, area| render_confirm(f, area, t(), tr()));
        render_frame(2, 2, |f, area| render_help(f, area, t(), tr()));
    }

    #[test]
    fn footer_shows_active_theme_name_after_summary() {
        let view = FooterView {
            summary: "ETA 04:12".into(),
            theme_name: "tokyo-night".into(),
        };
        let terminal = render_frame(140, 1, |f, area| render_footer(f, area, &view, t(), tr()));
        let text = buffer_text(&terminal);
        assert!(text.contains("ETA 04:12"), "сводка на месте: {text}");
        assert!(
            text.contains("· tokyo-night"),
            "имя темы после сводки: {text}"
        );
        assert!(text.contains("[s]тарт"), "подсказки влезают: {text}");

        // Пустая сводка: тема одна в хвосте, подсказки слева.
        let only_theme = FooterView {
            summary: String::new(),
            theme_name: "nord".into(),
        };
        let text = buffer_text(&render_frame(140, 1, |f, area| {
            render_footer(f, area, &only_theme, t(), tr())
        }));
        assert!(text.contains("nord"), "имя темы видно: {text}");
    }
}
