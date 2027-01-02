//! Состояние TUI: конечный автомат `Idle → Config → Running → Finished`
//! плюс модель прогона (таблица файлов, стадии/прогресс, огибающие, итог).
//!
//! Все переходы — чистая реакция на [`AppEvent`] (ввод crossterm + события
//! раннера); бизнес-логики пайплайна здесь нет. Управляющие решения
//! (cancel/pause/retry) фиксируются флагами — event loop снимает их и
//! передаёт раннеру (см. `runner::RunnerHandle`).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

use crate::engine::device::parse_device_choice;
use crate::envelope::StereoEnvelope;
use crate::install::InstallPlan;
use crate::pipeline::{FileStatus, EXPECTED_STEM_COUNT};
use crate::tui::devices::DeviceSnapshot;
use crate::tui::event::{
    AppEvent, BatchOutcome, InstallFailure, InstallSummary, PlanSummary, RunSpec, Stage,
};
use crate::tui::gpu::{GpuEvent, GpuInfo, GpuOption};
use crate::tui::i18n::{tr, Lang, StrTable};
use crate::tui::log::{format_hhmmss, now_unix_secs, LogBuffer, PAGE_LINES};
use crate::tui::pathmode::{dropped_path, mounted_input, normalize_pasted_path};
use crate::tui::persist::TuiSettings;
use crate::tui::popup::{PopupView, TextFieldView};
use crate::tui::sysinstall::OsFamily;
use crate::tui::widgets::{FileErrorDialog, GpuView, Tab, TABS};

/// Глубина истории утилизации GPU для спарклайна шапки (btop-стиль).
const GPU_HISTORY_CAP: usize = 40;

/// Поле попапа, провалившее быстрые проверки Enter'а: рендер привязывает
/// к нему текст ошибки и красит лейбл/значение красным.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldError {
    Host,
    Share,
    RemoteDir,
    LocalDir,
}

impl FieldError {
    /// Текст ошибки на языке интерфейса (маркер строки добавляет рендер).
    pub fn message(self, table: &StrTable) -> &'static str {
        match self {
            Self::Host => table.err_empty_host,
            Self::Share => table.err_empty_share,
            Self::RemoteDir => table.err_empty_remote,
            Self::LocalDir => table.err_empty_local,
        }
    }
}

/// Статус валидации полей попапа запуска.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidationStatus {
    /// Проверка ещё не запускалась.
    Idle,
    /// Идёт тяжёлая проверка (листинг шары в spawn_blocking).
    Checking,
    /// Проверки пройдены; `wav_count` — число аудиофайлов в выбранном источнике.
    /// Старт не блокируется даже при нуле, но факт виден до запуска:
    /// прогон подтверждается повторным Enter.
    Ok { wav_count: usize, single_file: bool },
    /// Ошибка (текст показывается в попапе); `field` — поле, к которому
    /// привязана ошибка быстрых проверок (`None` — тяжёлая валидация/сеть:
    /// конкретное поле по тексту ошибки не определяется).
    Failed {
        message: String,
        field: Option<FieldError>,
    },
}

impl ValidationStatus {
    /// Поле с ошибкой для подсветки (`None` — ошибки или привязки нет).
    pub fn failed_field(&self) -> Option<FieldError> {
        match self {
            Self::Failed { field, .. } => *field,
            _ => None,
        }
    }
}

/// Вид прогресса на вкладке файлов в текущем сеансе.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProgressMode {
    #[default]
    Wave,
    Bar,
    Braille,
}

/// Экраны приложения.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum State {
    /// Стартовый экран.
    #[default]
    Idle,
    /// Настройка прогона (позже — попап с полями).
    Config,
    /// Идёт прогон пайплайна.
    Running,
    /// Прогон завершён (сводка ok/fail/dup; возможны retry'и).
    Finished,
}

/// Почему файл пропущен без обработки (из плана батча).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipReason {
    /// Уже обработан ранее (`CONVERTED_*`).
    Converted,
    /// Ранее признан дублем (`DUPLICATE_*`).
    DuplicatePrefix,
    /// Resume: все стемы уже на NAS.
    Done,
}

/// Терминальный исход файла в UI. `Duplicate.kept == ""` — хранитель ещё
/// не известен (событие до итога); после `BatchFinished` заполняется.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileOutcome {
    /// Полный цикл прошёл.
    Ok,
    /// Отказ на одной из стадий.
    Failed { error: String },
    /// Дубль: обработан хранитель `kept`.
    Duplicate { kept: String },
    /// Пропущен планом (см. [`SkipReason`]).
    Skipped { reason: SkipReason },
}

/// Строка таблицы файлов: имя, стадия, прогресс, огибающая, исход.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FileView {
    /// Имя файла на шаре.
    pub name: String,
    /// Текущая стадия.
    pub stage: Stage,
    /// Процент отдельной стадии (Separate/Download); `estimated` — оценка.
    pub pct: Option<f64>,
    /// `true` — pct оценочный (движок на separate даёт честный процент,
    /// поллер — нет), UI помечает такой процент тильдой «~NN%».
    pub estimated: bool,
    /// Стерео-огибающая RMS для графика разделения.
    pub envelope: Option<Arc<StereoEnvelope>>,
    /// Терминальный исход (Ok/Failed/Duplicate/Skipped).
    pub outcome: Option<FileOutcome>,
    /// Готовых стемов (факт от движка); `None` — счётчик неизвестен:
    /// колонка STEMS рисует «—», а не врущее «0/6».
    pub stems_done: Option<u8>,
    /// Момент входа в текущую стадию: тикающий таймер стадии в UI.
    pub stage_started: Option<Instant>,
}

/// Текстовое поле ввода с курсором (индекс в СИМВОЛАХ — unicode-safe).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TextField {
    value: String,
    cursor: usize,
}

impl TextField {
    pub fn new(value: impl Into<String>) -> Self {
        let value = value.into();
        let cursor = value.chars().count();
        Self { value, cursor }
    }

    pub fn as_str(&self) -> &str {
        &self.value
    }

    /// Позиция курсора в символах (для рендера и тестов).
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn insert(&mut self, c: char) {
        let byte = byte_index(&self.value, self.cursor);
        self.value.insert(byte, c);
        self.cursor += 1;
    }

    /// Вставка фрагмента (bracketed paste): символы добавляются по одному,
    /// границы строки не ломаются.
    pub fn insert_str(&mut self, text: &str) {
        for c in text.chars() {
            self.insert(c);
        }
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let byte = byte_index(&self.value, self.cursor - 1);
        self.value.remove(byte);
        self.cursor -= 1;
    }

    pub fn delete(&mut self) {
        if self.cursor < self.value.chars().count() {
            let byte = byte_index(&self.value, self.cursor);
            self.value.remove(byte);
        }
    }

    pub fn left(&mut self) {
        self.cursor = self.cursor.saturating_sub(1);
    }

    pub fn right(&mut self) {
        self.cursor = (self.cursor + 1).min(self.value.chars().count());
    }

    pub fn to_start(&mut self) {
        self.cursor = 0;
    }

    pub fn to_end(&mut self) {
        self.cursor = self.value.chars().count();
    }
}

/// Байтовый индекс символа с номером `char_index` (для `String::insert`).
fn byte_index(value: &str, char_index: usize) -> usize {
    value
        .char_indices()
        .nth(char_index)
        .map_or(value.len(), |(byte, _)| byte)
}

/// Фокус попапа запуска: текстовые поля, устройство и переключатели.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Focus {
    #[default]
    Host,
    Share,
    RemoteDir,
    LocalDir,
    Device,
    Normalize,
    Dedup,
    LocalMode,
}

/// Порядок обхода фокуса Tab/Shift-Tab (кольцевой).
const FOCUS_ORDER: [Focus; 8] = [
    Focus::Host,
    Focus::Share,
    Focus::RemoteDir,
    Focus::LocalDir,
    Focus::Device,
    Focus::Normalize,
    Focus::Dedup,
    Focus::LocalMode,
];

impl Focus {
    pub fn next(self) -> Self {
        let index = FOCUS_ORDER
            .iter()
            .position(|f| *f == self)
            .unwrap_or_default();
        FOCUS_ORDER[(index + 1) % FOCUS_ORDER.len()]
    }

    pub fn prev(self) -> Self {
        let index = FOCUS_ORDER
            .iter()
            .position(|f| *f == self)
            .unwrap_or_default();
        FOCUS_ORDER[(index + FOCUS_ORDER.len() - 1) % FOCUS_ORDER.len()]
    }

    /// Активный элемент — текстовое поле (принимает ввод/вставку).
    pub fn is_text(self) -> bool {
        matches!(
            self,
            Self::Host | Self::Share | Self::RemoteDir | Self::LocalDir
        )
    }
}

/// Состояние попапа запуска: поля ввода, переключатели, фокус, валидация.
#[derive(Debug, Clone)]
pub struct ConfigState {
    pub host: TextField,
    pub share: TextField,
    pub remote_dir: TextField,
    pub local_dir: TextField,
    pub normalize: bool,
    pub dedup: bool,
    pub local_mode: bool,
    /// Выбранное устройство (`auto`/`cpu`/`GPU-<uuid>`) — цикл пробелом/←→.
    pub device: String,
    device_options: Option<Vec<GpuOption>>,
    pub focus: Focus,
    pub validation: ValidationStatus,
    /// Статус-строка распознанного SMB/GVFS-paste (`None` — обычная вставка).
    pub hint: Option<String>,
}

impl ConfigState {
    /// Преффилл из пресета (`~/.config/hexastem/tui.toml`).
    pub fn from_preset(preset: &TuiSettings) -> Self {
        Self {
            host: TextField::new(preset.host.clone()),
            share: TextField::new(preset.share.clone()),
            remote_dir: TextField::new(preset.remote_dir.clone()),
            local_dir: TextField::new(preset.local_dir.clone()),
            normalize: preset.normalize,
            dedup: preset.dedup,
            local_mode: preset.local_mode,
            device: parse_device_choice(&preset.device)
                .map(|choice| choice.as_setting())
                .unwrap_or_else(|_| preset.device.clone()),
            device_options: None,
            focus: if preset.local_mode {
                Focus::RemoteDir
            } else {
                Focus::Host
            },
            validation: ValidationStatus::Idle,
            hint: None,
        }
    }

    /// Вставка в открытом диалоге и перенос на главный экран используют один разбор.
    pub fn paste_text(&mut self, text: &str, smb_hint: &'static str) {
        self.apply_paste(text, smb_hint, false);
    }

    fn apply_paste(&mut self, text: &str, smb_hint: &'static str, prefill: bool) {
        let raw = unquote_path(text);
        if raw.contains(['\n', '\r']) {
            self.invalidate_validation();
            return;
        }
        if self.apply_smb_hint(raw, smb_hint) {
            return;
        }
        let Some(path) = dropped_path(raw) else {
            // Некорректный file:// не должен подтверждать старый источник из пресета.
            self.remote_dir = TextField::new("");
            self.focus = Focus::RemoteDir;
            self.hint = None;
            self.invalidate_validation();
            return;
        };
        let input = Path::new(&path);
        self.hint = None;
        if input.is_absolute() {
            if !prefill && self.focus == Focus::LocalDir && !input.is_file() {
                self.local_dir = TextField::new(path);
            } else if !prefill
                && self.focus == Focus::RemoteDir
                && !self.local_mode
                && !raw.starts_with("file://")
                && !input.exists()
            {
                // Вручную вставленный /records может быть каталогом внутри SMB-шары.
                self.remote_dir = TextField::new(path);
            } else {
                self.set_local_input(&path);
            }
        } else if prefill {
            self.remote_dir = TextField::new(path);
            self.focus = Focus::RemoteDir;
        } else if let Some(field) = self.focused_field_mut() {
            field.insert_str(text.trim_end_matches(['\n', '\r']));
        }
        self.invalidate_validation();
    }

    /// При перетаскивании предлагаем отдельную рабочую папку. Проверка
    /// канонических путей (включая симлинки) остаётся обязательной.
    fn set_local_input(&mut self, path: &str) {
        let work = self.local_dir.as_str().trim();
        let input = Path::new(path);
        let parent = super::input_dir(input, input.is_file());
        let previous = Path::new(self.remote_dir.as_str());
        let previous_default =
            super::input_dir(previous, previous.is_file()).join(".hexastem-work");
        if work.is_empty()
            || Path::new(work) == input
            || Path::new(work) == parent
            || Path::new(work) == previous_default
        {
            self.local_dir = TextField::new(parent.join(".hexastem-work").to_string_lossy());
        }
        self.remote_dir = TextField::new(path);
        self.local_mode = true;
        self.focus = Focus::RemoteDir;
    }

    /// Распознать SMB/GVFS-путь и заполнить поля. `true` — распознан.
    /// Текст статус-строки приходит снаружи (язык знает App, не ConfigState).
    pub fn apply_smb_hint(&mut self, text: &str, hint: &'static str) -> bool {
        let Some(found) = normalize_pasted_path(text) else {
            return false;
        };
        let mounted = mounted_input(text.trim(), &found);
        self.host = TextField::new(found.host);
        self.share = TextField::new(found.share);
        self.local_mode = mounted.is_some();
        if let Some(path) = mounted {
            // Сохраняем путь FUSE в пресете. Если ресурс отключится, не
            // подключаемся повторно через smbclient от другого пользователя.
            self.remote_dir = TextField::new(path.to_string_lossy());
            if self.local_dir.as_str().trim().is_empty() {
                if let Some(home) = std::env::home_dir() {
                    self.local_dir =
                        TextField::new(home.join(".cache/hexastem/work").to_string_lossy());
                }
            }
            self.hint = None;
        } else {
            self.remote_dir = TextField::new(if found.remote_dir.is_empty() {
                ".".to_string()
            } else {
                found.remote_dir
            });
            self.hint = Some(hint.to_string());
        }
        self.focus = Focus::RemoteDir;
        self.invalidate_validation();
        true
    }

    /// Успешная валидация устаревает при любом изменении полей: следующий
    /// Enter перепроверит факты, подтверждённого старта не будет. Подсветка
    /// поля с ошибкой гаснет при правке (сообщение остаётся до следующего
    /// ENTER-провера).
    fn invalidate_validation(&mut self) {
        match &mut self.validation {
            ValidationStatus::Checking | ValidationStatus::Ok { .. } => {
                self.validation = ValidationStatus::Idle
            }
            ValidationStatus::Failed { field, .. } if field.is_some() => *field = None,
            _ => {}
        }
    }

    pub fn focused_field_mut(&mut self) -> Option<&mut TextField> {
        match self.focus {
            Focus::Host => Some(&mut self.host),
            Focus::Share => Some(&mut self.share),
            Focus::RemoteDir => Some(&mut self.remote_dir),
            Focus::LocalDir => Some(&mut self.local_dir),
            Focus::Device | Focus::Normalize | Focus::Dedup | Focus::LocalMode => None,
        }
    }

    pub fn focused_field(&self) -> Option<&TextField> {
        match self.focus {
            Focus::Host => Some(&self.host),
            Focus::Share => Some(&self.share),
            Focus::RemoteDir => Some(&self.remote_dir),
            Focus::LocalDir => Some(&self.local_dir),
            Focus::Device | Focus::Normalize | Focus::Dedup | Focus::LocalMode => None,
        }
    }

    /// Быстрые проверки до тяжёлой валидации (spawn_blocking с сетью):
    /// директории указаны, в SMB-режиме заданы хост и шара. Возвращает
    /// конкретное незаполненное поле — попап показывает его текст ошибки
    /// и подсвечивает лейбл/значение красным.
    pub fn local_error(&self) -> Option<FieldError> {
        if self.remote_dir.as_str().trim().is_empty() {
            return Some(FieldError::RemoteDir);
        }
        if self.local_dir.as_str().trim().is_empty() {
            return Some(FieldError::LocalDir);
        }
        if !self.local_mode {
            if self.host.as_str().trim().is_empty() {
                return Some(FieldError::Host);
            }
            if self.share.as_str().trim().is_empty() {
                return Some(FieldError::Share);
            }
        }
        None
    }

    /// Снимок значений полей для валидации/старта.
    pub fn to_spec(&self) -> RunSpec {
        RunSpec {
            host: self.host.as_str().trim().to_string(),
            share: self.share.as_str().trim().to_string(),
            remote_dir: PathBuf::from(self.remote_dir.as_str().trim()),
            local_dir: PathBuf::from(self.local_dir.as_str().trim()),
            normalize: self.normalize,
            dedup: self.dedup,
            local_mode: self.local_mode,
            device: self.device.clone(),
        }
    }

    /// Клавиатура попапа: навигация фокуса, редактирование, переключатели.
    fn on_key(&mut self, key: KeyEvent) {
        if key
            .modifiers
            .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
        {
            return; // системные комбинации в поля не вводим
        }
        match key.code {
            KeyCode::BackTab | KeyCode::Tab => {
                let back =
                    key.code == KeyCode::BackTab || key.modifiers.contains(KeyModifiers::SHIFT);
                self.focus = match (self.local_mode, self.focus, back) {
                    (true, Focus::RemoteDir, true) => Focus::LocalMode,
                    (true, Focus::LocalMode, false) => Focus::RemoteDir,
                    (_, _, true) => self.focus.prev(),
                    _ => self.focus.next(),
                };
            }
            KeyCode::Backspace => {
                if let Some(field) = self.focused_field_mut() {
                    field.backspace();
                }
                self.invalidate_validation();
            }
            KeyCode::Delete => {
                if let Some(field) = self.focused_field_mut() {
                    field.delete();
                }
                self.invalidate_validation();
            }
            KeyCode::Left => self.on_horizontal(false),
            KeyCode::Right => self.on_horizontal(true),
            KeyCode::Home => {
                if let Some(field) = self.focused_field_mut() {
                    field.to_start();
                }
            }
            KeyCode::End => {
                if let Some(field) = self.focused_field_mut() {
                    field.to_end();
                }
            }
            KeyCode::Char(c) => {
                self.on_char(c);
                self.invalidate_validation();
            }
            _ => {}
        }
    }

    /// Left/Right: в текстовом поле — курсор, на «Устройство» — цикл.
    fn on_horizontal(&mut self, forward: bool) {
        if self.focus == Focus::Device {
            self.cycle_device(forward);
            return;
        }
        if matches!(
            self.focus,
            Focus::LocalMode | Focus::Normalize | Focus::Dedup
        ) {
            self.on_char(' ');
            self.invalidate_validation();
            return;
        }
        if let Some(field) = self.focused_field_mut() {
            if forward {
                field.right();
            } else {
                field.left();
            }
        }
    }

    fn on_char(&mut self, c: char) {
        match self.focus {
            Focus::Device if c == ' ' => self.cycle_device(true),
            Focus::Normalize if c == ' ' => self.normalize = !self.normalize,
            Focus::Dedup if c == ' ' => self.dedup = !self.dedup,
            Focus::LocalMode if c == ' ' => self.local_mode = !self.local_mode,
            _ => {
                if let Some(field) = self.focused_field_mut() {
                    field.insert(c);
                }
            }
        }
    }

    /// Подпись — только для экрана. В пресет и в движок идёт исходный выбор.
    fn device_label(&self, tr: &StrTable) -> (String, Option<String>) {
        if self.device == "cpu" {
            return ("CPU".into(), None);
        }
        let auto = self.device == "auto";
        let prefix = if auto {
            format!("{} · ", tr.device_auto)
        } else {
            String::new()
        };
        let Some(cards) = &self.device_options else {
            return (format!("{prefix}{}", tr.device_scanning), None);
        };
        let uuid = self.device.strip_prefix("GPU-");
        let Some(card) = cards.iter().find(|card| {
            if auto {
                card.automatic
            } else {
                uuid.is_some_and(|id| id.eq_ignore_ascii_case(&card.gpu.uuid))
            }
        }) else {
            let message = if auto {
                tr.auto_unavailable
            } else {
                tr.device_missing
            };
            return (format!("{prefix}{message}"), None);
        };
        (format!("{prefix}{}", card.label()), Some(card.memory(tr)))
    }

    /// Клавиши перебирают снимок, не запуская nvidia-smi на каждое нажатие.
    fn cycle_device(&mut self, forward: bool) {
        let cards = self.device_options.as_deref().unwrap_or_default();
        let mut options = vec!["auto".to_string()];
        options.extend(cards.iter().map(|card| format!("GPU-{}", card.gpu.uuid)));
        options.push("cpu".into());
        let next = match options
            .iter()
            .position(|o| o.eq_ignore_ascii_case(&self.device))
        {
            None => 0,
            Some(i) if forward => (i + 1) % options.len(),
            Some(i) => (i + options.len() - 1) % options.len(),
        };
        self.device = options.swap_remove(next);
        self.invalidate_validation();
    }
}

/// Живёт уведомление панели устройств (мигание «уже установлено»/итогов):
/// тиков при 250 мс ≈ 3 с.
const INSTALL_NOTICE_TICKS: u64 = 12;

/// Фаза установщика CUDA-библиотек (клавиша `i` на табе «Устройства»).
#[derive(Debug, Clone, PartialEq, Default)]
pub enum InstallPhase {
    /// Установщик неактивен.
    #[default]
    Idle,
    /// Собирается план установки (сеть: оба редист-JSON).
    Planning,
    /// Открыт модальный попап-предупреждение: Enter=установить, Esc=отмена.
    Confirm(InstallPlan),
    /// Скачивание/распаковка идёт; `total` — суммарный объём плана, байт.
    Running { total: u64 },
}

/// Прогресс установки для панели устройств: текущий компонент плюс
/// аккумулированный объём уже завершённых компонентов («всего»).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct InstallProgressView {
    /// Имя компонента из плана (`cublas`, …); пусто — ещё не пришёл прогресс.
    pub component: String,
    /// Скачано байт текущего компонента.
    pub done: u64,
    /// Размер текущего компонента (Content-Length или оценка из JSON).
    pub total: u64,
    /// Байты завершённых компонентов (для общего процента).
    pub overall_done: u64,
}

/// Одноразовое уведомление панели устройств (мигание в течение
/// [`INSTALL_NOTICE_TICKS`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InstallNotice {
    /// Манифест уже полный — устанавливать нечего.
    Already,
    /// Установка завершилась успехом.
    Done,
    /// Пользователь отменил (Esc в прогрессе).
    Cancelled,
}

/// Состояние приложения: экран, модель прогона, управляющие флаги.
#[derive(Debug, Default)]
pub struct App {
    state: State,
    /// Язык интерфейса (переключается клавишей `l`, хранится в пресете).
    lang: Lang,
    /// Язык переключён и ещё не сохранён в пресет (drain event loop'ом).
    lang_dirty: bool,
    /// Индекс активной темы в `theme::ALL` (переключается `t`/`T`).
    theme_index: usize,
    /// Тема переключена и ещё не сохранена в пресет (drain event loop'ом).
    theme_dirty: bool,
    quit_requested: bool,
    /// Запрошена отмена прогона (кооперативная — на границах стадий).
    cancel_requested: bool,
    /// Пауза между файлами (переключается в Running).
    paused: bool,
    /// Прогресс загрузки модели (глобальный, из стадии `load` драйвера).
    model_pct: Option<f64>,
    /// Таблица файлов в порядке плана.
    files: Vec<FileView>,
    /// Последний файл, о котором пришли события стадии, независимо от курсора.
    active_file: Option<usize>,
    /// Выбор файла для повтора не зависит от навигации по парам дублей.
    selected: usize,
    selected_pair: usize,
    /// Итог последнего завершённого прогона.
    outcome: Option<BatchOutcome>,
    /// Текст ошибки, если прогон не состоялся (скан/сеть/отмена до старта).
    run_error: Option<String>,
    /// Запрошенные retry'и (drain'ится event loop'ом в RunnerHandle).
    retry_requests: Vec<String>,
    /// Попап запуска: `Some` пока открыты настройки (State::Config).
    config: Option<ConfigState>,
    /// Запрос на старт прогона (drain'ится event loop'ом → валидация).
    pending_start: Option<RunSpec>,
    /// Снимок GPU-поллера для шапки.
    gpu: Option<GpuView>,
    /// Имя вычислительного устройства движка (событие `device`):
    /// шапка показывает «Считает: <name>»; пока не пришло — `None`.
    gpu_device_name: Option<String>,
    /// История утилизации GPU (%) для спарклайна в шапке (btop-стиль).
    gpu_history: VecDeque<u8>,
    /// Снимок устройств (таб Devices); `None` — скан ещё не делали.
    devices: Option<DeviceSnapshot>,
    /// Идёт сканирование устройств (запрос или ожидание события).
    devices_scanning: bool,
    /// Запрошен рескан (drain'ится event loop'ом → spawn_devices_scan).
    devices_rescan: bool,
    /// Активный таб нижней навигации.
    active_tab: Tab,
    progress_mode: ProgressMode,
    /// Таб, из которого открыли Help (для возврата повторным `?`).
    tab_before_help: Option<Tab>,
    /// Открыт модальный диалог выхода во время прогона.
    confirm_quit: bool,
    /// Снимок ошибки выбранной строки. Обработка других файлов продолжается.
    file_error: Option<FileErrorDialog>,
    /// Идёт мягкая отмена: баннер «Прерывание…», выход — после BatchFinished.
    cancelling: bool,
    /// Подтверждён форс: убить движок немедленно (drain event loop'ом).
    force_kill: bool,
    /// Paste вне попапа: путь для преффилла Remote dir (drain event loop'ом).
    paste_prefill: Option<String>,
    /// Подтверждённый старт (повторный Enter после успешной валидации):
    /// спека для event loop'а — запустить прогон (drain).
    confirmed_start: Option<(RunSpec, bool)>,
    /// Момент старта прогона: общий таймер и ETA в футере.
    run_started_at: Option<Instant>,
    /// Счётчик тиков: анимация indeterminate-баров и спиннеров.
    tick_count: u64,
    /// Кольцевой буфер журнала (таб Log).
    log: LogBuffer,
    /// Режим ввода фильтра журнала (`Some` — клавиши идут в поле).
    log_filter_input: Option<TextField>,
    /// Установщик CUDA: фаза (Idle/Planning/Confirm/Running).
    install_phase: InstallPhase,
    /// Прогресс текущего компонента установки (только в фазе Running).
    install_progress: Option<InstallProgressView>,
    /// Одноразовое уведомление + тик, когда оно появилось.
    install_notice: Option<(InstallNotice, u64)>,
    /// Текст последней ошибки установки (до следующей попытки).
    install_error: Option<String>,
    /// Запрошен сбор плана (drain → spawn_install_plan).
    install_plan_requested: bool,
    /// Подтверждённый план (drain → spawn_install).
    install_confirm: Option<InstallPlan>,
    /// Запрошена отмена установки (drain → AtomicBool для загрузчика).
    install_cancel_requested: bool,
    /// Открыт read-only попап «Системная инсталляция» (`o`, таб Devices):
    /// модален — Esc закрывает, остальные клавиши глотаются.
    system_install_open: bool,
    /// Семейство ОС для попапа (лениво детектится при первом открытии
    /// и кешируется: os-release не меняется в течение сессии).
    system_install_family: Option<OsFamily>,
}

impl App {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn state(&self) -> State {
        self.state
    }

    /// Язык интерфейса (таблица строк — `tr(self.lang())`).
    pub fn lang(&self) -> Lang {
        self.lang
    }

    /// Установить язык без пометки «сохранить» (стартовая загрузка пресета).
    pub fn set_lang(&mut self, lang: Lang) {
        self.lang = lang;
    }

    /// Переключить язык (клавиша `l`): мгновенно влияет на все рендеры,
    /// event loop сохранит выбор в пресет (`take_lang_dirty`).
    pub fn toggle_lang(&mut self) {
        self.lang = self.lang.toggle();
        self.lang_dirty = true;
    }

    /// Язык переключён со времени прошлого drain'а (очищается).
    pub fn take_lang_dirty(&mut self) -> bool {
        std::mem::take(&mut self.lang_dirty)
    }

    /// Индекс активной темы (в `theme::ALL`).
    pub fn theme_index(&self) -> usize {
        self.theme_index
    }

    /// Установить тему без пометки «сохранить» (стартовое разрешение темы).
    pub fn set_theme_index(&mut self, index: usize) {
        self.theme_index = index;
    }

    /// Переключить тему по кругу (клавиши `t`/`T`); event loop сохранит выбор
    /// в пресет (`take_theme_dirty`).
    pub fn cycle_theme(&mut self, dir: i32) {
        let count = (crate::tui::theme::SYSTEM_INDEX + 1) as i32;
        self.theme_index = (self.theme_index as i32 + dir).rem_euclid(count) as usize;
        self.theme_dirty = true;
    }

    /// Тема переключена со времени прошлого drain'а (очищается).
    pub fn take_theme_dirty(&mut self) -> bool {
        std::mem::take(&mut self.theme_dirty)
    }

    pub fn should_quit(&self) -> bool {
        self.quit_requested
    }

    pub fn cancel_requested(&self) -> bool {
        self.cancel_requested
    }

    /// Идёт мягкая отмена (баннер «Прерывание…», движок доигрывает файл).
    pub fn cancelling(&self) -> bool {
        self.cancelling
    }

    /// Общий счётчик тиков (анимация баров/спиннеров).
    pub fn tick_count(&self) -> u64 {
        self.tick_count
    }

    /// Момент старта прогона (`None` — прогон не начат).
    pub fn run_started_at(&self) -> Option<Instant> {
        self.run_started_at
    }

    /// Забрать путь из paste вне попапа (преффилл Remote dir попапа).
    pub fn take_paste_prefill(&mut self) -> Option<String> {
        std::mem::take(&mut self.paste_prefill)
    }

    /// Забрать подтверждённую спеку (event loop запускает по ней прогон).
    pub fn take_confirmed_start(&mut self) -> Option<(RunSpec, bool)> {
        self.confirmed_start.take()
    }

    /// Забрать запрос форс-kill'а (drain: event loop дёргает RunnerHandle).
    pub fn take_force_kill(&mut self) -> bool {
        std::mem::take(&mut self.force_kill)
    }

    /// Перенос с главного экрана всегда выбирает источник, независимо от пресета.
    pub fn prefill_remote_dir(&mut self, dir: &str) {
        if let Some(cfg) = self.config.as_mut() {
            cfg.apply_paste(dir, tr(self.lang).smb_hint, true);
        }
    }

    /// Ручная очистка списка файлов (Idle/Finished, клавиша `x`).
    pub fn clear_files(&mut self) {
        self.files.clear();
        self.active_file = None;
        self.selected = 0;
    }

    pub fn paused(&self) -> bool {
        self.paused
    }

    pub fn model_pct(&self) -> Option<f64> {
        self.model_pct
    }

    pub fn files(&self) -> &[FileView] {
        &self.files
    }

    pub(super) fn current_index(&self) -> Option<usize> {
        if self.state != State::Running || self.model_pct.is_some() {
            return None;
        }
        let i = self
            .active_file
            .or_else(|| (self.files.len() == 1).then_some(0))?;
        self.files.get(i)?.outcome.is_none().then_some(i)
    }

    pub fn selected_index(&self) -> usize {
        self.selected
    }

    pub(super) fn selected_pair(&self) -> usize {
        self.selected_pair
    }

    pub fn selected_file(&self) -> Option<&FileView> {
        self.files.get(self.selected)
    }

    pub(super) fn file_error(&self) -> Option<&FileErrorDialog> {
        self.file_error.as_ref()
    }

    pub fn outcome(&self) -> Option<&BatchOutcome> {
        self.outcome.as_ref()
    }

    pub fn run_error(&self) -> Option<&str> {
        self.run_error.as_deref()
    }

    /// Забрать накопленные запросы retry (очередь очищается).
    pub fn take_retry_requests(&mut self) -> Vec<String> {
        std::mem::take(&mut self.retry_requests)
    }

    /// Попап запуска, пока открыты настройки.
    pub fn config(&self) -> Option<&ConfigState> {
        self.config.as_ref()
    }

    /// Открыть попап с преффиллом из пресета (вызывает event loop).
    pub fn open_config(&mut self, preset: TuiSettings) {
        self.config = Some(ConfigState::from_preset(&preset));
    }

    /// Фоновый ответ не должен менять пресет или выбор, сделанный во время опроса.
    pub(super) fn set_gpu_options(&mut self, cards: Vec<GpuOption>) {
        if let Some(cfg) = self.config.as_mut() {
            cfg.device_options = Some(cards);
        }
    }

    /// Вид попапа для рендера (`None` — настройки не открыты).
    pub fn popup_view(&self) -> Option<PopupView> {
        let cfg = self.config.as_ref()?;
        let field = |f: &TextField| TextFieldView {
            value: f.as_str().to_string(),
            cursor: f.cursor(),
        };
        let (device, memory) = cfg.device_label(tr(self.lang));
        Some(PopupView {
            host: field(&cfg.host),
            share: field(&cfg.share),
            remote_dir: field(&cfg.remote_dir),
            local_dir: field(&cfg.local_dir),
            normalize: cfg.normalize,
            dedup: cfg.dedup,
            local_mode: cfg.local_mode,
            device,
            focus: cfg.focus,
            validation: cfg.validation.clone(),
            hint: if cfg.focus == Focus::Device {
                memory
            } else {
                cfg.hint.clone().or(memory)
            },
        })
    }

    /// Запрос на старт прогона (очищается: валидация — в event loop).
    pub fn take_start_request(&mut self) -> Option<RunSpec> {
        std::mem::take(&mut self.pending_start)
    }

    /// Снимок GPU для шапки (`None` — «GPU: n/a»).
    pub fn gpu(&self) -> Option<&GpuView> {
        self.gpu.as_ref()
    }

    /// Имя вычислительного устройства движка (`None` — движок ещё не сообщил).
    pub fn gpu_device_name(&self) -> Option<&str> {
        self.gpu_device_name.as_deref()
    }

    /// Активный таб (для рендера и кликов по строке табов).
    pub fn active_tab(&self) -> Tab {
        self.active_tab
    }

    pub(super) fn progress_mode(&self) -> ProgressMode {
        self.progress_mode
    }

    /// Снимок устройств (таб Devices; `None` — скан ещё не делали).
    pub fn devices(&self) -> Option<&DeviceSnapshot> {
        self.devices.as_ref()
    }

    /// Идёт сканирование устройств.
    pub fn devices_scanning(&self) -> bool {
        self.devices_scanning
    }

    /// Запрошенный рескан (очищается: скан — в event loop).
    pub fn take_devices_rescan(&mut self) -> bool {
        std::mem::take(&mut self.devices_rescan)
    }

    /// Запрос рескана устройств (клавиша `r` на табе): флаг для event loop
    /// + индикатор «Сканирование…» в панели.
    pub fn request_devices_rescan(&mut self) {
        // Повторное `r` во время скана не создаёт второй задачи.
        if self.devices_scanning {
            return;
        }
        self.devices_scanning = true;
        self.devices_rescan = true;
    }

    /// Фаза установщика CUDA (рендер панели устройств и попапа).
    pub fn install_phase(&self) -> &InstallPhase {
        &self.install_phase
    }

    /// Установка активна (планирование/попап/загрузка): модальный режим —
    /// клавиатура и мышь принадлежат установщику, остальной UI недоступен
    /// (гонки «Enter утёк в попап запуска» больше нет).
    pub fn install_active(&self) -> bool {
        !matches!(self.install_phase, InstallPhase::Idle)
    }

    /// План в модальном попапе (`Some` — рисуем предупреждение поверх).
    pub fn install_confirm_plan(&self) -> Option<&InstallPlan> {
        match &self.install_phase {
            InstallPhase::Confirm(plan) => Some(plan),
            _ => None,
        }
    }

    /// Прогресс установки (`None` — не идёт).
    pub fn install_progress(&self) -> Option<&InstallProgressView> {
        self.install_progress.as_ref()
    }

    /// Текст последней ошибки установки (до следующей попытки).
    pub fn install_error(&self) -> Option<&str> {
        self.install_error.as_deref()
    }

    /// Текст одноразового уведомления панели (`None` — истёк/нет).
    pub fn install_notice_text(&self) -> Option<&'static str> {
        let (kind, started) = self.install_notice?;
        if self.tick_count.saturating_sub(started) >= INSTALL_NOTICE_TICKS {
            return None;
        }
        let table = tr(self.lang);
        Some(match kind {
            InstallNotice::Already => table.install_already,
            InstallNotice::Done => table.install_done_notice,
            InstallNotice::Cancelled => table.install_cancelled,
        })
    }

    /// Клавиша `i`: попросить установку. Гварды: фаза занята — нет; нет
    /// снимка/GPU — нет (панель не предлагает); полный манифест — мигнуть
    /// «уже установлено»; иначе фаза Planning + запрос плана (drain).
    pub fn request_install(&mut self) {
        if !matches!(self.install_phase, InstallPhase::Idle) {
            return; // планирование/попап/загрузка уже идут
        }
        let Some(snapshot) = self.devices.as_ref() else {
            return; // скана ещё не было — клавиша ничего не обещает
        };
        if snapshot.gpu.is_none() {
            return; // нет NVIDIA GPU — устанавливать не для чего
        }
        if snapshot.cuda_installed_full() {
            self.install_notice = Some((InstallNotice::Already, self.tick_count));
            return;
        }
        self.install_phase = InstallPhase::Planning;
        self.install_plan_requested = true;
    }

    /// Запрошен сбор плана установки (очищается).
    pub fn take_install_plan_request(&mut self) -> bool {
        std::mem::take(&mut self.install_plan_requested)
    }

    /// Подтверждённый план установки (очищается: скачивание — event loop).
    pub fn take_install_confirm(&mut self) -> Option<InstallPlan> {
        self.install_confirm.take()
    }

    /// Запрошена отмена установки (очищается: выставить AtomicBool).
    pub fn take_install_cancel(&mut self) -> bool {
        std::mem::take(&mut self.install_cancel_requested)
    }

    /// Открыт ли модальный confirm выхода (рендер поверх экрана).
    pub fn confirm_open(&self) -> bool {
        self.confirm_quit
    }

    /// Открыт ли read-only попап «Системная инсталляция» (рендер поверх).
    pub fn system_install_open(&self) -> bool {
        self.system_install_open
    }

    /// Семейство ОС для попапа (`None` после детекта — Unknown).
    pub fn system_install_family(&self) -> OsFamily {
        self.system_install_family.unwrap_or(OsFamily::Unknown)
    }

    /// Клавиша `o`: открыть попап системной установки. Информационный —
    /// без гвардов на скан/GPU (смотреть можно всегда); семейство
    /// детектится один раз и кешируется.
    fn open_system_install(&mut self) {
        if self.system_install_family.is_none() {
            self.system_install_family = Some(crate::tui::sysinstall::detect_system_family());
        }
        self.system_install_open = true;
    }

    /// Буфер журнала (рендер таба Log).
    pub fn log(&self) -> &LogBuffer {
        &self.log
    }

    /// Мутабельный доступ для event loop: дописать события пайплайна.
    pub fn log_mut(&mut self) -> &mut LogBuffer {
        &mut self.log
    }

    /// Ввод фильтра журнала в активном режиме (`None` — режим выключен).
    pub fn log_filter_input(&self) -> Option<&TextField> {
        self.log_filter_input.as_ref()
    }

    /// Единственная точка изменения состояния: чистый переход по событию.
    pub fn handle(&mut self, event: &AppEvent) {
        match event {
            AppEvent::Key(key) => self.on_key(*key),
            // Геометрия кадра App не знает: клики мышью маршрутизирует
            // event loop (`mod.rs::handle_mouse`) через set_tab/select_row.
            AppEvent::Mouse(_) => {}
            AppEvent::Paste { text } => self.on_paste(text),
            AppEvent::Gpu(event) => self.on_gpu(event.clone()),
            AppEvent::DevicesScanned { snapshot } => {
                // handle получает &AppEvent: клонируем снимок из Box.
                self.devices = Some((**snapshot).clone());
                self.devices_scanning = false;
            }
            AppEvent::ValidationFinished {
                spec,
                error,
                wav_count,
                single_file,
            } => {
                self.on_validation_finished(spec.clone(), error.clone(), *wav_count, *single_file);
            }
            AppEvent::RunStarted { plan } => self.on_run_started(plan),
            AppEvent::RunFailed { error } => {
                self.run_error = Some(error.clone());
                self.state = State::Finished;
                self.model_pct = None; // индикатор загрузки модели — только на время прогона
                                       // Форс-отмена: раннер упал из-за kill — выходим не дожидаясь.
                if self.cancelling {
                    self.quit_requested = true;
                }
            }
            AppEvent::FileStage { name, stage } => {
                if *stage == Stage::Download
                    && self.state == State::Finished
                    && self.files.iter().any(|f| {
                        f.name == *name && matches!(f.outcome, Some(FileOutcome::Failed { .. }))
                    })
                {
                    // Retry запускается без повторного RunStarted, с прежней таблицей.
                    self.state = State::Running;
                    self.outcome = None;
                    self.run_started_at = Some(Instant::now());
                    self.update_file(name, |file| {
                        file.outcome = None;
                        file.stems_done = None;
                        file.stage_started = None;
                        file.envelope = None;
                    });
                }
                self.track_stage(name, *stage, None, false);
            }
            AppEvent::FileProgress {
                name,
                stage,
                pct,
                estimated,
            } => self.track_stage(name, *stage, Some(*pct), *estimated),
            // Загрузка модели глобальна: по завершении (100%) индикатор гаснет.
            AppEvent::ModelProgress { pct } => {
                self.model_pct = if *pct >= 100.0 { None } else { Some(*pct) };
            }
            // Устройство движка (после загрузки модели) — для шапки.
            AppEvent::Device { name } => self.gpu_device_name = Some(name.clone()),
            // Живой счётчик стемов (список пришёл от движка).
            AppEvent::FileStems { name, count } => {
                self.update_file(name, |file| file.stems_done = Some(*count));
            }
            AppEvent::FileDone { name } => self.update_file(name, |file| {
                file.outcome = Some(FileOutcome::Ok);
                file.pct = Some(100.0);
                file.stage_started = None;
            }),
            AppEvent::FileFailed { name, error } => self.update_file(name, |file| {
                file.outcome = Some(FileOutcome::Failed {
                    error: error.clone(),
                });
                file.stage_started = None;
            }),
            AppEvent::FileDuplicate { name } => self.update_file(name, |file| {
                file.outcome = Some(FileOutcome::Duplicate {
                    kept: String::new(),
                });
                file.stage_started = None;
            }),
            AppEvent::DuplicatesKnown { names } => {
                for name in names {
                    self.update_file(name, |file| {
                        file.outcome = Some(FileOutcome::Duplicate {
                            kept: String::new(),
                        });
                        file.pct = None;
                        file.stage_started = None;
                    });
                }
            }
            // Строки stderr движка не меняют состояние: их в таб Log пишет
            // event loop (`log_event`).
            AppEvent::EngineLog { .. } => {}
            AppEvent::BatchFinished { outcome } => self.on_batch_finished(outcome),
            AppEvent::Envelope { path, envelope } => self.on_envelope(path, envelope.clone()),
            // --- установщик CUDA (клавиша i, таб «Устройства») ---
            AppEvent::InstallPlanned { outcome } => {
                // Принимаем план только в фазе Planning (пользователь мог
                // уже уйти — поздний ответ игнорируем).
                if matches!(self.install_phase, InstallPhase::Planning) {
                    match outcome {
                        Ok(plan) => self.install_phase = InstallPhase::Confirm((**plan).clone()),
                        Err(error) => {
                            self.install_phase = InstallPhase::Idle;
                            self.install_error = Some(error.clone());
                        }
                    }
                }
            }
            AppEvent::InstallProgress {
                component,
                done,
                total,
            } => {
                self.on_install_progress(component, *done, *total);
            }
            AppEvent::InstallDone { outcome } => self.on_install_done(outcome),
            // Тик двигает анимации; Resize/Ignored на автомат не влияют.
            AppEvent::Tick => self.tick_count += 1,
            AppEvent::Resize { .. } | AppEvent::Ignored => {}
        }
    }

    /// Прогресс установки: смена компонента закрывает предыдущий целиком
    /// (overall_done += его total) — общий процент монотонен без скорости.
    fn on_install_progress(&mut self, component: &str, done: u64, total: u64) {
        let Some(view) = self.install_progress.as_mut() else {
            return; // прогресс вне фазы Running игнорируем
        };
        if view.component != component {
            view.overall_done += view.total;
            view.component = component.to_string();
            view.done = 0;
            view.total = 0;
        }
        view.done = done;
        view.total = total;
    }

    /// Итог установки: успех — уведомление + автоскан устройств (панель
    /// должна показать «установлены»); отмена — уведомление; ошибка — строка
    /// в панели. Манифест при отмене/ошибке не писался (см. install.rs).
    fn on_install_done(&mut self, outcome: &Result<InstallSummary, InstallFailure>) {
        match outcome {
            Ok(_) => {
                self.install_phase = InstallPhase::Idle;
                self.install_progress = None;
                self.install_error = None;
                self.install_notice = Some((InstallNotice::Done, self.tick_count));
                self.request_devices_rescan();
            }
            Err(InstallFailure::Cancelled) => {
                self.install_phase = InstallPhase::Idle;
                self.install_progress = None;
                self.install_notice = Some((InstallNotice::Cancelled, self.tick_count));
            }
            Err(InstallFailure::Failed(error)) => {
                self.install_phase = InstallPhase::Idle;
                self.install_progress = None;
                self.install_error = Some(error.clone());
            }
        }
    }

    fn on_key(&mut self, key: KeyEvent) {
        // Release/Repeat не переключают экраны (важно для Windows-раскладок).
        if key.kind != KeyEventKind::Press {
            return;
        }
        if self.state == State::Config {
            self.on_key_config(key);
            return;
        }
        if let Some(dialog) = &mut self.file_error {
            if key.code == KeyCode::Esc {
                self.file_error = None;
            } else {
                dialog.navigate(key.code);
            }
            return;
        }
        // Confirm-диалог модален: поглощает все клавиши.
        if self.confirm_quit {
            self.on_key_confirm(key);
            return;
        }
        // Ввод фильтра журнала — тоже модальный режим.
        if self.log_filter_input.is_some() {
            self.on_key_log_filter(key);
            return;
        }
        // Модальный попап установки: Enter=установить, Esc=отмена, остальные
        // клавиши поглощаются (как confirm выхода).
        if let InstallPhase::Confirm(plan) = self.install_phase.clone() {
            match key.code {
                KeyCode::Enter => {
                    let total = plan.total_bytes();
                    self.install_confirm = Some(plan);
                    self.install_phase = InstallPhase::Running { total };
                    self.install_progress = Some(InstallProgressView::default());
                    self.install_error = None;
                }
                KeyCode::Esc => self.install_phase = InstallPhase::Idle,
                _ => {}
            }
            return;
        }
        // Фазы Planning/Running тоже модальны ([`Self::install_active`]):
        // клавиатура принадлежит установке. Иначе Enter при Planning утекал
        // в State::Idle и открывал попап запуска ПОВЕРХ установщика (гонка
        // боя: план ещё не пришёл — Enter уже в настроечном попапе).
        // Исключение — активный прогон: его клавиши (Esc/q → confirm
        // выхода, p, r) в приоритете, установке при прогоне — ничего.
        if self.install_active() && self.state != State::Running {
            // Esc — отмена: Planning — перестать ждать план (поздний ответ
            // игнорируется гвардом фазы в InstallPlanned), Running — флаг
            // отмены между чанками загрузки. Остальные клавиши (Enter,
            // табы, l/t/T, q) поглощаются: State::Config и старт прогона
            // недостижимы.
            if key.code == KeyCode::Esc {
                if matches!(self.install_phase, InstallPhase::Planning) {
                    self.install_phase = InstallPhase::Idle;
                }
                self.install_cancel_requested = true;
            }
            return;
        }
        // Read-only попап системной установки модален: Esc закрывает,
        // остальные клавиши (q, t, Tab, …) поглощаются — как confirm выхода.
        if self.system_install_open {
            if key.code == KeyCode::Esc {
                self.system_install_open = false;
            }
            return;
        }
        if self.on_key_global(key) {
            return;
        }
        match self.state {
            // Config обработан ранним выходом (on_key_config).
            State::Config => {}
            State::Idle => match key.code {
                KeyCode::Enter | KeyCode::Char('s') => self.state = State::Config,
                KeyCode::Char('x') => self.clear_files(),
                KeyCode::Char('q') | KeyCode::Esc => self.quit_requested = true,
                _ => {}
            },
            State::Running => match key.code {
                // Баннер «Прерывание…»: Enter/q повторно — форс-остановка.
                KeyCode::Enter if self.cancelling => self.request_force_kill(),
                KeyCode::Char('q') if self.cancelling => self.request_force_kill(),
                // q/Esc — confirm выхода: отмена применяется на границе
                // файлов, решение остаётся за пользователем (Enter в диалоге).
                KeyCode::Char('q') | KeyCode::Esc => self.confirm_quit = true,
                // Стартовые клавиши во время прогона — запрещены (страж).
                KeyCode::Enter | KeyCode::Char('s') => self.log_start_guard(),
                KeyCode::Char('v')
                    if self.active_tab == Tab::Files
                        && key.modifiers.is_empty()
                        && !self.cancelling =>
                {
                    self.progress_mode = match self.progress_mode {
                        ProgressMode::Wave => ProgressMode::Bar,
                        ProgressMode::Bar => ProgressMode::Braille,
                        ProgressMode::Braille => ProgressMode::Wave,
                    };
                }
                KeyCode::Char('p') => self.paused = !self.paused,
                KeyCode::Char('r') => self.request_retry_selected(),
                KeyCode::Up | KeyCode::Char('k') => self.move_selection(-1),
                KeyCode::Down | KeyCode::Char('j') => self.move_selection(1),
                _ => {}
            },
            State::Finished => match key.code {
                KeyCode::Enter => self.state = State::Idle,
                KeyCode::Char('q') | KeyCode::Esc => self.quit_requested = true,
                KeyCode::Char('x') => self.clear_files(),
                KeyCode::Char('r') => self.request_retry_selected(),
                KeyCode::Up | KeyCode::Char('k') => self.move_selection(-1),
                KeyCode::Down | KeyCode::Char('j') => self.move_selection(1),
                _ => {}
            },
        }
    }

    /// Страж старта: прогон уже идёт — клавиша не меняет состояние.
    fn log_start_guard(&mut self) {
        let message = tr(self.lang).start_guard_log;
        self.push_log(message);
    }

    /// Форс-отмена: убить движок немедленно и выйти (текущий файл останется
    /// без rename — resume подберёт его в следующем прогоне).
    fn request_force_kill(&mut self) {
        self.force_kill = true;
        self.cancel_requested = true;
        self.quit_requested = true;
        let message = tr(self.lang).force_kill_log;
        self.push_log(message);
    }

    /// Строка в журнал с меткой времени (системные отказы UI, стражи).
    fn push_log(&mut self, message: &str) {
        self.log.push(format_hhmmss(now_unix_secs()), message);
    }

    /// Глобальные клавиши вне попапа: Help, табы, клавиши журнала.
    /// Возвращает `true`, если клавиша поглощена.
    fn on_key_global(&mut self, key: KeyEvent) -> bool {
        match key.code {
            KeyCode::Char('?') => {
                self.toggle_help();
                return true;
            }
            // Язык интерфейса — в любом немодальном состоянии.
            KeyCode::Char('l') => {
                self.toggle_lang();
                return true;
            }
            // Тема оформления — в любом немодальном состоянии (попап Config
            // обрабатывается раньше, клавиши уходят в текстовые поля).
            KeyCode::Char('t') => {
                self.cycle_theme(1);
                return true;
            }
            KeyCode::Char('T') => {
                self.cycle_theme(-1);
                return true;
            }
            // Esc на табе Help закрывает справку, а не выходит из TUI.
            KeyCode::Esc if self.active_tab == Tab::Help => {
                self.close_help();
                return true;
            }
            KeyCode::Char('e') if self.active_tab == Tab::Files && !self.cancelling => {
                if let Some(FileView {
                    name,
                    outcome: Some(FileOutcome::Failed { error }),
                    ..
                }) = self.selected_file()
                {
                    self.file_error = Some(FileErrorDialog::new(name, error, tr(self.lang)));
                }
                return true;
            }
            // Рескан устройств — на своём табе (глобально `r` не занята:
            // retry в Running/Finished обрабатывается позже, только не на Devices).
            KeyCode::Char('r') if self.active_tab == Tab::Devices => {
                self.request_devices_rescan();
                return true;
            }
            // Установка CUDA-библиотек — на своём табе (i вне модальных
            // состояний: попап Config/confirm/фильтр журнала обработаны выше).
            KeyCode::Char('i') if self.active_tab == Tab::Devices => {
                self.request_install();
                return true;
            }
            // Системная установка (пакетный менеджер) — read-only попап
            // с командами по семейству ОС; модальность обрабатывается выше.
            KeyCode::Char('o') if self.active_tab == Tab::Devices => {
                self.open_system_install();
                return true;
            }
            KeyCode::Tab => {
                self.cycle_tab(1);
                return true;
            }
            KeyCode::BackTab => {
                self.cycle_tab(-1);
                return true;
            }
            KeyCode::Char(c @ '1'..='5') => {
                let index = c as usize - '1' as usize;
                if let Some(tab) = Tab::from_index(index) {
                    self.select_tab(tab);
                }
                return true;
            }
            _ => {}
        }
        match self.active_tab {
            Tab::Dedup => self.navigate_pairs(key.code),
            Tab::Log => self.on_key_log(key),
            _ => false,
        }
    }

    /// Даже в пустой таблице не передаём стрелки скрытому списку файлов.
    pub(super) fn navigate_pairs(&mut self, code: KeyCode) -> bool {
        let last = self
            .outcome
            .as_ref()
            .map_or(0, |outcome| outcome.dedup.pairs.len().saturating_sub(1));
        self.selected_pair = match code {
            KeyCode::Up | KeyCode::Char('k') => self.selected_pair.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => (self.selected_pair + 1).min(last),
            KeyCode::Home => 0,
            KeyCode::End => last,
            _ => return false,
        };
        true
    }

    /// `?` открывает Help поверх текущего таба и возвращает обратно.
    fn toggle_help(&mut self) {
        if self.active_tab == Tab::Help {
            self.close_help();
        } else {
            self.tab_before_help = Some(self.active_tab);
            self.active_tab = Tab::Help;
        }
    }

    /// Закрыть справку: исходный таб, а если Help открыт «напрямую»
    /// (клавишей 4) — Files.
    fn close_help(&mut self) {
        self.active_tab = self.tab_before_help.take().unwrap_or_default();
    }

    fn select_tab(&mut self, tab: Tab) {
        self.tab_before_help = None;
        // Первый вход на Devices — автоскан; повторный — нет (данные уже есть).
        if tab == Tab::Devices && self.devices.is_none() && !self.devices_scanning {
            self.request_devices_rescan();
        }
        self.active_tab = tab;
    }

    /// Таб кликом мыши (маршрутизация `handle_mouse`): поведение как у
    /// клавиш 1–5 (вход в Help из него же вернёт прежний таб по Esc).
    pub fn set_tab(&mut self, tab: Tab) {
        self.select_tab(tab);
    }

    /// Строка таблицы кликом мыши; индекс обрезается в диапазон,
    /// пустая таблица — игнор.
    pub fn select_row(&mut self, index: usize) {
        if self.files.is_empty() {
            return;
        }
        self.selected = index.min(self.files.len() - 1);
    }

    /// Циклический сдвиг по табам (Tab вперёд, BackTab назад); через
    /// `select_tab` — чтобы вход на Devices автосканировался, как по цифре.
    fn cycle_tab(&mut self, delta: isize) {
        let count = TABS.len() as isize;
        let current = self.active_tab as isize;
        let next = (current + delta).rem_euclid(count) as usize;
        self.select_tab(Tab::from_index(next).unwrap_or_default());
    }

    /// Клавиши журнала (активен таб Log): фильтр, очистка, прокрутка.
    /// Нераспознанные отдаются состоянию (False).
    fn on_key_log(&mut self, key: KeyEvent) -> bool {
        match key.code {
            KeyCode::Char('f') => {
                self.log_filter_input = Some(TextField::default());
                true
            }
            KeyCode::Char('c') => {
                self.log.clear();
                true
            }
            KeyCode::PageUp => {
                self.log.scroll_up(PAGE_LINES);
                true
            }
            KeyCode::PageDown => {
                self.log.scroll_down(PAGE_LINES);
                true
            }
            _ => false,
        }
    }

    /// Модальный ввод фильтра журнала: Enter — применить, Esc — отменить.
    fn on_key_log_filter(&mut self, key: KeyEvent) {
        if key
            .modifiers
            .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
        {
            return; // системные комбинации в поле не вводим
        }
        match key.code {
            KeyCode::Enter => {
                let filter = self.log_filter_input.take().map(|t| t.as_str().to_string());
                self.log.set_filter(filter);
                return;
            }
            KeyCode::Esc => {
                self.log_filter_input = None;
                return;
            }
            _ => {}
        }
        let Some(input) = self.log_filter_input.as_mut() else {
            return;
        };
        match key.code {
            KeyCode::Backspace => input.backspace(),
            KeyCode::Delete => input.delete(),
            KeyCode::Left => input.left(),
            KeyCode::Right => input.right(),
            KeyCode::Home => input.to_start(),
            KeyCode::End => input.to_end(),
            KeyCode::Char(c) => input.insert(c),
            _ => {}
        }
    }

    /// Confirm выхода во время прогона, шаг 1 (мягко): Enter — кооперативная
    /// отмена + баннер «Прерывание…», цикл живёт; выход — после BatchFinished.
    /// Повторный Enter/q (в баннере) — форс. Esc/q в диалоге — остаться.
    fn on_key_confirm(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Enter => {
                self.cancel_requested = true;
                self.cancelling = true;
                self.confirm_quit = false;
            }
            KeyCode::Char('q') | KeyCode::Esc => self.confirm_quit = false,
            _ => {}
        }
    }

    /// Засев таблицы из плана; сброс состояния прошлого прогона.
    fn on_run_started(&mut self, plan: &PlanSummary) {
        self.files = plan
            .pending
            .iter()
            .map(|name| FileView {
                name: name.clone(),
                ..FileView::default()
            })
            .chain(
                plan.skipped_converted
                    .iter()
                    .map(|name| skipped_view(name, SkipReason::Converted)),
            )
            // Известные заранее дубли (`DUPLICATE_*`) — сразу DUP-строки,
            // а не «мёртвый» download 0%.
            .chain(plan.skipped_duplicate.iter().map(|name| FileView {
                name: name.clone(),
                outcome: Some(FileOutcome::Duplicate {
                    kept: String::new(),
                }),
                ..FileView::default()
            }))
            .chain(
                plan.skipped_done
                    .iter()
                    .map(|name| skipped_view(name, SkipReason::Done)),
            )
            .collect();
        self.selected = 0;
        self.active_file = None;
        self.state = State::Running;
        self.cancel_requested = false;
        self.cancelling = false;
        self.force_kill = false;
        self.paused = false;
        self.model_pct = None;
        self.outcome = None;
        self.run_error = None;
        self.retry_requests.clear();
        self.confirm_quit = false;
        self.file_error = None;
        self.log_filter_input = None;
        self.paste_prefill = None;
        self.run_started_at = Some(Instant::now());
        self.tick_count = 0;
        // Имя устройства придёт от движка после загрузки модели.
        self.gpu_device_name = None;
    }

    /// Авторитетная сверка статусов из [`BatchResult`] (в т.ч. kept дублей)
    /// и переход в Finished. Счётчик стемов сверяется там же: Ok —
    /// гарантированно полный набор; дубль — «—» (файл снят с обработки);
    /// отказ — живой факт не перезаписывается (стемы могли быть созданы
    /// до сбоя upload/rename). Строки без результата в итоге (отменённые
    /// до обработки) сверка не трогает. При нескольких прогонах (retry) —
    /// итог последнего.
    fn on_batch_finished(&mut self, outcome: &BatchOutcome) {
        for result in &outcome.results {
            self.update_file(&result.name, |file| {
                file.outcome = Some(match &result.status {
                    FileStatus::Ok => FileOutcome::Ok,
                    FileStatus::Failed => FileOutcome::Failed {
                        error: result.error.clone().unwrap_or_default(),
                    },
                    FileStatus::Duplicate { kept } => FileOutcome::Duplicate { kept: kept.clone() },
                });
                file.stems_done = match &result.status {
                    FileStatus::Ok => Some(u8::try_from(EXPECTED_STEM_COUNT).unwrap_or(u8::MAX)),
                    FileStatus::Failed => file.stems_done,
                    FileStatus::Duplicate { .. } => None,
                };
                file.stage_started = None;
            });
        }
        self.selected_pair = 0;
        self.outcome = Some(outcome.clone());
        self.state = State::Finished;
        self.model_pct = None; // индикатор загрузки модели — только на время прогона
                               // Мягкая отмена доиграла текущий файл — штатный быстрый выход.
        if self.cancelling {
            self.quit_requested = true;
        }
    }

    /// Огибающая принимается только для известного файла без терминального
    /// исхода (отмена при FAIL/SKIP/DUP — данные уже не нужны виджету).
    fn on_envelope(&mut self, path: &Path, envelope: Arc<StereoEnvelope>) {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            return;
        };
        self.update_file(name, |file| {
            if file.outcome.is_none() {
                file.envelope = Some(envelope.clone());
            }
        });
    }

    fn track_stage(&mut self, name: &str, stage: Stage, pct: Option<f64>, estimated: bool) {
        let Some((index, file)) = self
            .files
            .iter_mut()
            .enumerate()
            .find(|(_, f)| f.name == name)
        else {
            return;
        };
        if file.outcome.is_some() {
            return;
        }
        // Поздний тик поллера загрузки не должен откатывать этап или
        // возвращать уже скачанный файл на место активного.
        if stage == Stage::Download
            && pct.is_some()
            && (matches!(file.stage, Stage::Separate | Stage::Upload | Stage::Rename)
                || (file.stage == Stage::Download && self.active_file != Some(index)))
        {
            return;
        }
        if estimated && file.stage == stage && pct < file.pct {
            return;
        }
        self.active_file = Some(index);
        if file.stage != stage || file.stage_started.is_none() {
            file.stage = stage;
            file.stage_started = Some(Instant::now());
        }
        if pct.is_some() || stage != Stage::Separate {
            file.pct = pct;
            file.estimated = estimated;
        }
    }

    fn update_file(&mut self, name: &str, update: impl FnOnce(&mut FileView)) {
        if let Some(file) = self.files.iter_mut().find(|file| file.name == name) {
            update(file);
        }
    }

    /// Retry доступен только выбранному упавшему файлу.
    fn request_retry_selected(&mut self) {
        if let Some(file) = self.files.get(self.selected) {
            if matches!(file.outcome, Some(FileOutcome::Failed { .. })) {
                self.retry_requests.push(file.name.clone());
            }
        }
    }

    fn move_selection(&mut self, delta: isize) {
        let len = self.files.len() as isize;
        if len == 0 {
            return;
        }
        self.selected = (self.selected as isize + delta).clamp(0, len - 1) as usize;
    }

    /// Клавиатура попапа запуска: Enter — старт, Esc — отмена, остальное —
    /// редактирование активного элемента.
    fn on_key_config(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc => {
                self.config = None;
                self.pending_start = None;
                self.state = State::Idle;
            }
            KeyCode::Enter => self.begin_start(),
            _ => {
                if let Some(cfg) = self.config.as_mut() {
                    cfg.on_key(key);
                }
            }
        }
    }

    /// Enter в попапе: без валидации — быстрые проверки → запрос проверки;
    /// после успешной проверки (факт уже показан) — подтверждение старта.
    /// Повторный Enter во время проверки игнорируется.
    fn begin_start(&mut self) {
        let Some(cfg) = self.config.as_ref() else {
            return;
        };
        if cfg.validation == ValidationStatus::Checking {
            return;
        }
        if let ValidationStatus::Ok { single_file, .. } = cfg.validation {
            self.confirm_start(single_file);
            return;
        }
        let (validation, pending) = match cfg.local_error() {
            Some(field) => (
                ValidationStatus::Failed {
                    message: field.message(tr(self.lang)).to_string(),
                    field: Some(field),
                },
                None,
            ),
            None => (ValidationStatus::Checking, Some(cfg.to_spec())),
        };
        if let Some(cfg) = self.config.as_mut() {
            cfg.validation = validation;
        }
        self.pending_start = pending;
    }

    /// Повторный Enter после успешной валидации: спека снимается и уходит
    /// event loop'у на запуск (`take_confirmed_start`).
    fn confirm_start(&mut self, single_file: bool) {
        let Some(cfg) = self.config.as_ref() else {
            return;
        };
        self.confirmed_start = Some((cfg.to_spec(), single_file));
        self.clear_files();
        // Подготовка устройства асинхронна: прежняя отмена не должна
        // прервать новый запуск до события RunStarted.
        self.cancel_requested = false;
        self.cancelling = false;
        self.force_kill = false;
        self.run_error = None;
        self.outcome = None;
        // Поллер может прислать снимок до RunStarted, а при ошибке выбора
        // RunStarted не будет вовсе. Не показываем прежнюю карту.
        self.gpu_device_name = None;
        self.gpu = None;
        self.gpu_history.clear();
        self.state = State::Running;
    }

    /// Вставка из буфера (bracketed paste):
    /// — в попапе — в активное текстовое поле;
    /// — вне попапа (Idle/Finished) — одиночная строка = путь: открыть
    ///   попап с преффиллом Remote dir;
    /// — во время прогона — отказ (строка в журнале).
    fn on_paste(&mut self, text: &str) {
        // Модальные состояния глотают и paste: иначе под попапом откроется Config.
        if self.confirm_quit
            || self.file_error.is_some()
            || self.install_active()
            || self.system_install_open
        {
            return;
        }
        if self.state == State::Running {
            let message = tr(self.lang).paste_rejected_log;
            self.push_log(message);
            return;
        }
        if self.state == State::Config {
            if let Some(cfg) = self.config.as_mut() {
                let hint = tr(self.lang).smb_hint;
                cfg.paste_text(text, hint);
            }
            return;
        }
        // Idle/Finished: одиночный непустой путь — преффилл нового прогона.
        let trimmed = text.trim();
        if trimmed.is_empty() || trimmed.contains('\n') || trimmed.contains('\r') {
            return;
        }
        self.paste_prefill = Some(trimmed.to_string());
        self.state = State::Config;
    }

    /// Снимок GPU-поллера: `None` — GPU недоступна («GPU: n/a» в шапке).
    /// Утилизация копится в историю для спарклайна (cap [`GPU_HISTORY_CAP`]).
    fn on_gpu(&mut self, event: GpuEvent) {
        let GpuEvent::Info(info) = event;
        if let Some(util) = info.as_ref().and_then(|i| i.util_percent) {
            self.gpu_history.push_back(util);
            while self.gpu_history.len() > GPU_HISTORY_CAP {
                self.gpu_history.pop_front();
            }
        }
        self.gpu = info.as_ref().map(|i| gpu_view(i, &self.gpu_history));
    }

    /// Итог валидации: факт (число .wav) показывается в попапе, старт —
    /// повторным Enter; ошибка — остаёмся в попапе с сообщением. Пока шла
    /// проверка, попап могли закрыть — устаревший результат игнорируется.
    fn on_validation_finished(
        &mut self,
        spec: RunSpec,
        error: Option<String>,
        wav_count: usize,
        single_file: bool,
    ) {
        if self.state != State::Config {
            return;
        }
        let Some(cfg) = self.config.as_mut() else {
            return;
        };
        if cfg.validation != ValidationStatus::Checking || cfg.to_spec() != spec {
            return;
        }
        self.pending_start = None;
        match error {
            Some(message) => {
                cfg.validation = ValidationStatus::Failed {
                    message,
                    field: None,
                };
            }
            None => {
                cfg.validation = ValidationStatus::Ok {
                    wav_count,
                    single_file,
                }
            }
        }
    }
}

/// Строка пропущенного файла (терминальный исход сразу).
fn skipped_view(name: &str, reason: SkipReason) -> FileView {
    FileView {
        name: name.to_string(),
        outcome: Some(FileOutcome::Skipped { reason }),
        ..FileView::default()
    }
}

/// Терминал может окружить перетаскиваемый путь с пробелами кавычками.
fn unquote_path(text: &str) -> &str {
    let path = text.trim();
    for quote in ['\'', '"'] {
        if let Some(inner) = path.strip_prefix(quote).and_then(|s| s.strip_suffix(quote)) {
            return inner;
        }
    }
    path
}

/// Снимок nvidia-smi → view шапки (MiB → GiB; утилизация — `None` если n/a).
fn gpu_view(info: &GpuInfo, history: &VecDeque<u8>) -> GpuView {
    GpuView {
        name: info.name.clone(),
        used_gib: info.mem_used_mib as f32 / 1024.0,
        total_gib: info.mem_total_mib as f32 / 1024.0,
        util_pct: info.util_percent.map(f64::from),
        util_history: history.iter().copied().collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::FileResult;
    use crate::tui::devices::{CpuInfo, CudaInstall, DeviceGpu, ModelInfo};
    use crate::tui::event::BatchOutcome;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use std::path::PathBuf;
    use std::time::Duration;

    fn press(code: KeyCode) -> AppEvent {
        AppEvent::Key(KeyEvent::new(code, KeyModifiers::empty()))
    }

    fn start_run(app: &mut App) {
        app.handle(&AppEvent::RunStarted {
            plan: PlanSummary {
                pending: ["a.wav", "b.wav"].iter().map(|s| s.to_string()).collect(),
                skipped_converted: vec!["CONVERTED_old.wav".to_string()],
                skipped_duplicate: vec!["DUPLICATE_z.wav".to_string()],
                skipped_done: vec!["done.wav".to_string()],
            },
        });
    }

    fn file_result(name: &str, status: FileStatus) -> FileResult {
        FileResult {
            name: name.to_string(),
            status,
            error: None,
            elapsed: Duration::from_secs(1),
        }
    }

    fn outcome_fixture() -> BatchOutcome {
        BatchOutcome {
            total: 2,
            ok: 1,
            failed: 1,
            results: vec![
                file_result("a.wav", FileStatus::Ok),
                FileResult {
                    name: "b.wav".to_string(),
                    status: FileStatus::Failed,
                    error: Some("engine boom".to_string()),
                    elapsed: Duration::ZERO,
                },
            ],
            dedup: Default::default(),
            elapsed: Duration::from_secs(5),
        }
    }

    // --- скелет: переходы экранов -------------------------------------------

    #[test]
    fn new_app_starts_idle_without_quit() {
        let app = App::new();
        assert_eq!(app.state(), State::Idle);
        assert!(!app.should_quit());
    }

    #[test]
    fn idle_enter_opens_config() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Enter));
        assert_eq!(app.state(), State::Config);
    }

    #[test]
    fn idle_q_requests_quit() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('q')));
        assert!(app.should_quit());
        assert_eq!(app.state(), State::Idle);
    }

    #[test]
    fn idle_esc_requests_quit() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Esc));
        assert!(app.should_quit());
    }

    #[test]
    fn idle_other_keys_do_nothing() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('x')));
        app.handle(&press(KeyCode::Tab));
        assert_eq!(app.state(), State::Idle);
        assert!(!app.should_quit());
    }

    #[test]
    fn auto_preview_names_the_card_without_changing_the_setting() {
        let mut app = App::new();
        app.open_config(TuiSettings::default());
        app.set_gpu_options(crate::tui::gpu::menu_options(
            "0, GTX 1050 Ti, GPU-small, 3000, 4096\n1, NVIDIA GeForce RTX 3060 Laptop GPU, GPU-big, 5801, 6144",
            &["small".into(), "big".into()],
        ));
        let view = app.popup_view().unwrap();
        assert!(view.device.contains("Авто") && view.device.contains("RTX 3060"));
        assert_eq!(app.config().unwrap().to_spec().device, "auto");
        assert_eq!(view.hint.as_deref(), Some("Свободно VRAM: 5801 / 6144 МиБ"));
        app.config.as_mut().unwrap().cycle_device(true);
        assert_eq!(app.config().unwrap().to_spec().device, "GPU-small");
        assert_eq!(app.popup_view().unwrap().device, "#0 GTX 1050 Ti");
        app.set_lang(Lang::En);
        app.set_gpu_options(vec![]);
        assert!(app.popup_view().unwrap().device.contains("GPU unavailable"));
        assert_eq!(app.config().unwrap().to_spec().device, "GPU-small");
    }

    #[test]
    fn dropped_local_folder_uses_local_mode_and_keeps_work_folder() {
        let mut app = App::new();
        app.open_config(TuiSettings {
            local_dir: "/work".into(),
            ..TuiSettings::default()
        });
        app.prefill_remote_dir("'/music/Новая папка' ");
        let cfg = app.config.as_mut().unwrap();
        assert!(cfg.local_mode);
        assert_eq!(cfg.remote_dir.as_str(), "/music/Новая папка");
        assert_eq!(cfg.local_dir.as_str(), "/work");
        cfg.on_key(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT));
        assert_eq!(cfg.focus, Focus::LocalMode);
        cfg.on_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(cfg.focus, Focus::RemoteDir);
        cfg.on_key(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT));
        cfg.on_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        cfg.on_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(cfg.focus, Focus::Host);
    }

    #[test]
    fn luciole_file_uri_selects_a_local_folder_or_file_even_with_an_smb_preset() {
        let root = crate::local_fs::StagedDir::new(&std::env::temp_dir()).unwrap();
        let folder = root.path().join("Микс 1");
        std::fs::create_dir(&folder).unwrap();
        let file = folder.join("100%20.wav");
        std::fs::write(&file, b"fixture").unwrap();
        for path in [&folder, &file] {
            let uri = format!(
                "file://{}/%D0%9C%D0%B8%D0%BA%D1%81%201{}\r\n",
                root.path().display(),
                if path == &folder {
                    "/"
                } else {
                    "/100%2520.wav"
                }
            );
            for focus in [None, Some(Focus::RemoteDir), Some(Focus::Device)] {
                let mut app = App::new();
                let event = AppEvent::Paste { text: uri.clone() };
                if focus.is_none() {
                    app.handle(&event);
                } else {
                    app.handle(&press(KeyCode::Enter));
                }
                app.open_config(TuiSettings {
                    host: "nas".into(),
                    share: "public".into(),
                    remote_dir: "old".into(),
                    ..Default::default()
                });
                if let Some(focus) = focus {
                    app.config.as_mut().unwrap().focus = focus;
                    app.handle(&event);
                } else {
                    let text = app.take_paste_prefill().unwrap();
                    app.prefill_remote_dir(&text);
                }
                let cfg = app.config().unwrap();
                assert_eq!(cfg.focus, Focus::RemoteDir);
                let spec = cfg.to_spec();
                assert!(spec.local_mode, "{spec:?}");
                assert_eq!(&spec.remote_dir, path);
                assert_eq!(spec.local_dir, folder.join(".hexastem-work"));
                assert_eq!(crate::tui::validate_spec(&spec, Lang::Ru), Ok(1));
            }
        }
    }

    #[test]
    fn invalid_file_uri_cannot_confirm_previous_source() {
        let mut cfg = ConfigState::from_preset(&TuiSettings {
            remote_dir: "/old".into(),
            ..Default::default()
        });
        cfg.validation = ValidationStatus::Ok {
            wav_count: 1,
            single_file: true,
        };
        cfg.paste_text("file://other/track.wav", "network");
        assert_eq!(cfg.validation, ValidationStatus::Idle);
        assert_eq!(cfg.local_error(), Some(FieldError::RemoteDir));
    }

    #[test]
    fn kitty_plain_drop_while_on_a_toggle_updates_source_and_keeps_custom_work() {
        let mut cfg = ConfigState::from_preset(&TuiSettings {
            local_dir: "/custom".into(),
            ..Default::default()
        });
        cfg.focus = Focus::Normalize;
        cfg.paste_text("/tmp/Audio Session", "network");
        assert_eq!(cfg.remote_dir.as_str(), "/tmp/Audio Session");
        assert_eq!(cfg.local_dir.as_str(), "/custom");
        assert!(cfg.local_mode);
    }

    #[test]
    fn smb_drop_replaces_local_source_before_and_after_opening_setup() {
        for (text, expected) in [
            ("'smb://nas/Studio%20A/%D0%9C%D0%B8%D0%BA%D1%81%201/' ", "Микс 1"),
            ("file:///run/user/1000/gvfs/smb-share%3Aserver%3Dnas%2Cshare%3DStudio%20A/Take%202/\r\n", "Take 2"),
            ("/run/user/1000/gvfs/smb-share:server=nas,share=Studio A/Take 3", "Take 3"),
            ("smb://nas/Studio%20A/", "."),
        ] {
            for already_open in [false, true] {
                let mut app = App::new();
                let paste = AppEvent::Paste { text: text.into() };
                if already_open {
                    app.handle(&press(KeyCode::Enter));
                } else {
                    app.handle(&paste);
                }
                app.open_config(TuiSettings {
                    local_mode: true,
                    remote_dir: "/music/old".into(),
                    local_dir: "/work".into(),
                    ..Default::default()
                });
                if already_open {
                    app.handle(&paste);
                } else {
                    let dir = app.take_paste_prefill().unwrap();
                    app.prefill_remote_dir(&dir);
                }
                app.handle(&press(KeyCode::Enter));
                let spec = app.take_start_request().expect("SMB validation requested");
                assert!(!spec.local_mode, "{text}");
                assert_eq!(spec.host, "nas");
                assert_eq!(spec.share, "Studio A");
                assert_eq!(spec.remote_dir, Path::new(expected));
                assert_eq!(spec.local_dir, Path::new("/work"));
            }
        }
    }

    #[test]
    fn drop_suggests_separate_work_dir_and_ignores_stale_validation() {
        for work in ["", "/rec/"] {
            let mut app = App::new();
            app.handle(&AppEvent::Key(KeyEvent::new(
                KeyCode::Enter,
                KeyModifiers::NONE,
            )));
            app.open_config(TuiSettings {
                local_dir: work.into(),
                ..TuiSettings::default()
            });
            app.handle(&AppEvent::Paste {
                text: "'/rec' ".into(),
            });
            app.begin_start();
            let spec = app.take_start_request().unwrap();
            assert_eq!(spec.local_dir, Path::new("/rec/.hexastem-work"));
            app.handle(&AppEvent::Paste {
                text: "/new".into(),
            });
            app.handle(&AppEvent::ValidationFinished {
                spec,
                error: None,
                wav_count: 7,
                single_file: false,
            });
            assert_eq!(app.config().unwrap().validation, ValidationStatus::Idle);
            assert_eq!(app.config().unwrap().remote_dir.as_str(), "/new");
        }
    }

    #[test]
    fn next_drop_moves_only_the_suggested_work_folder() {
        let mut app = App::new();
        app.open_config(TuiSettings::default());
        app.prefill_remote_dir("/music/old");
        app.prefill_remote_dir("/music/new");
        assert_eq!(
            app.config().unwrap().local_dir.as_str(),
            "/music/new/.hexastem-work"
        );
    }

    #[test]
    fn normalization_toggle_invalidates_validation_and_changes_run_spec() {
        let mut cfg = ConfigState::from_preset(&TuiSettings::default());
        cfg.focus = Focus::Device.next();
        assert_eq!(cfg.focus, Focus::Normalize);
        assert!(cfg.to_spec().normalize);
        cfg.validation = ValidationStatus::Ok {
            wav_count: 1,
            single_file: false,
        };
        cfg.on_key(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE));
        assert!(!cfg.to_spec().normalize);
        assert_eq!(cfg.validation, ValidationStatus::Idle);
        cfg.on_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE));
        assert!(cfg.to_spec().normalize);
    }

    #[test]
    fn device_keys_use_popup_snapshot_without_overwriting_pending_choice() {
        let mut app = App::new();
        app.open_config(TuiSettings::default());
        app.config.as_mut().unwrap().cycle_device(true);
        assert_eq!(app.config().unwrap().device, "cpu");
        app.set_gpu_options(crate::tui::gpu::menu_options(
            "0, Test, GPU-abcd, 100, 200",
            &["abcd".into()],
        ));
        let cfg = app.config.as_mut().unwrap();
        assert_eq!(cfg.device, "cpu");
        cfg.cycle_device(false);
        assert_eq!(cfg.device, "GPU-abcd");
        cfg.cycle_device(false);
        assert_eq!(cfg.device, "auto");
    }

    #[test]
    fn config_enter_without_open_popup_stays_in_config() {
        // Попап открывает event loop (преффилл из пресета); без него Enter
        // в Config — no-op, из настроек не выходим.
        let mut app = App::new();
        app.handle(&press(KeyCode::Enter));
        app.handle(&press(KeyCode::Enter));
        assert_eq!(app.state(), State::Config);
    }

    #[test]
    fn config_esc_returns_to_idle() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Enter));
        app.handle(&press(KeyCode::Esc));
        assert_eq!(app.state(), State::Idle);
    }

    #[test]
    fn config_q_does_not_quit_reserved_for_input() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Enter));
        app.handle(&press(KeyCode::Char('q')));
        assert!(!app.should_quit());
        assert_eq!(app.state(), State::Config);
    }

    #[test]
    fn running_q_opens_quit_confirm() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&press(KeyCode::Char('q')));
        assert!(app.confirm_open());
        assert!(!app.should_quit(), "выход только после подтверждения");
        assert!(!app.cancel_requested(), "отмена только после подтверждения");
        assert_eq!(app.state(), State::Running);
    }

    #[test]
    fn finished_enter_starts_new_cycle() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Enter));
        app.handle(&press(KeyCode::Enter));
        app.handle(&AppEvent::BatchFinished {
            outcome: outcome_fixture(),
        });
        app.handle(&press(KeyCode::Enter));
        assert_eq!(app.state(), State::Idle);
    }

    #[test]
    fn finished_q_requests_quit() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Enter));
        app.handle(&press(KeyCode::Enter));
        app.handle(&AppEvent::BatchFinished {
            outcome: outcome_fixture(),
        });
        app.handle(&press(KeyCode::Char('q')));
        assert!(app.should_quit());
    }

    #[test]
    fn tick_and_resize_do_not_change_state() {
        let mut app = App::new();
        app.handle(&AppEvent::Tick);
        app.handle(&AppEvent::Resize {
            width: 100,
            height: 30,
        });
        app.handle(&AppEvent::Ignored);
        assert_eq!(app.state(), State::Idle);
    }

    #[test]
    fn non_press_key_events_are_ignored() {
        let release = AppEvent::Key(KeyEvent::new_with_kind(
            KeyCode::Enter,
            KeyModifiers::empty(),
            KeyEventKind::Release,
        ));
        let mut app = App::new();
        app.handle(&release);
        assert_eq!(app.state(), State::Idle);
    }

    // --- план прогона --------------------------------------------------------

    #[test]
    fn run_started_seeds_files_and_enters_running() {
        let mut app = App::new();
        start_run(&mut app);

        assert_eq!(app.state(), State::Running);
        let names: Vec<&str> = app.files().iter().map(|f| f.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "a.wav",
                "b.wav",
                "CONVERTED_old.wav",
                "DUPLICATE_z.wav",
                "done.wav"
            ]
        );
        assert_eq!(app.files()[0].stage, Stage::Queued);
        assert_eq!(app.files()[0].outcome, None);
        assert_eq!(
            app.files()[2].outcome,
            Some(FileOutcome::Skipped {
                reason: SkipReason::Converted
            })
        );
        // Известный заранее дубль — сразу DUP-строка (не SKIP, не download).
        assert_eq!(
            app.files()[3].outcome,
            Some(FileOutcome::Duplicate {
                kept: String::new()
            })
        );
        assert_eq!(
            app.files()[4].outcome,
            Some(FileOutcome::Skipped {
                reason: SkipReason::Done
            })
        );
    }

    #[test]
    fn run_started_resets_previous_run_state() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&press(KeyCode::Esc));
        app.handle(&press(KeyCode::Char('p')));
        app.handle(&AppEvent::BatchFinished {
            outcome: outcome_fixture(),
        });

        start_run(&mut app);

        assert!(!app.cancel_requested());
        assert!(!app.paused());
        assert_eq!(app.outcome(), None);
        assert_eq!(app.run_error(), None);
        assert_eq!(app.model_pct(), None);
    }

    // --- стадии и прогресс ---------------------------------------------------

    #[test]
    fn file_stage_transitions_and_pct_resets_outside_separate() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&AppEvent::FileStage {
            name: "a.wav".into(),
            stage: Stage::Download,
        });
        assert_eq!(app.files()[0].stage, Stage::Download);

        app.handle(&AppEvent::FileProgress {
            name: "a.wav".into(),
            stage: Stage::Separate,
            pct: 40.0,
            estimated: false,
        });
        assert_eq!(app.files()[0].stage, Stage::Separate);
        assert_eq!(app.files()[0].pct, Some(40.0));

        app.handle(&AppEvent::FileStage {
            name: "a.wav".into(),
            stage: Stage::Upload,
        });
        assert_eq!(app.files()[0].stage, Stage::Upload);
        assert_eq!(
            app.files()[0].pct,
            None,
            "вне separate процент сбрасывается"
        );
    }

    #[test]
    fn retry_reopens_only_the_failed_row_and_model_load_hides_file_progress() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&AppEvent::BatchFinished {
            outcome: outcome_fixture(),
        });
        for name in ["a.wav", "b.wav"] {
            app.handle(&AppEvent::FileStage {
                name: name.into(),
                stage: Stage::Download,
            });
            if name == "a.wav" {
                assert_eq!(app.state(), State::Finished);
            }
        }
        assert_eq!(app.state(), State::Running);
        assert_eq!(app.current_index(), Some(1));
        assert_eq!(app.files()[0].outcome, Some(FileOutcome::Ok));
        assert!(app.files()[1].outcome.is_none() && app.files()[1].pct.is_none());
        app.handle(&AppEvent::ModelProgress { pct: 0.0 });
        assert_eq!(app.current_index(), None);
        app.handle(&AppEvent::ModelProgress { pct: 100.0 });
        app.handle(&AppEvent::FileProgress {
            name: "b.wav".into(),
            stage: Stage::Separate,
            pct: 20.0,
            estimated: false,
        });
        assert_eq!(app.current_index(), Some(1));
        assert_eq!(app.files()[1].pct, Some(20.0));
    }

    #[test]
    fn queue_ignores_late_download_and_capped_estimates() {
        let mut app = App::new();
        start_run(&mut app);
        for (stage, pct, estimated) in [
            (Stage::Separate, 97.0, false),
            (Stage::Download, 100.0, false),
            (Stage::Separate, 95.0, true),
        ] {
            app.handle(&AppEvent::FileProgress {
                name: "a.wav".into(),
                stage,
                pct,
                estimated,
            });
        }
        assert_eq!(app.files()[0].stage, Stage::Separate);
        assert_eq!(app.files()[0].pct, Some(97.0));
        assert!(!app.files()[0].estimated);
    }

    #[test]
    fn model_progress_is_global() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&AppEvent::ModelProgress { pct: 75.0 });

        assert_eq!(app.model_pct(), Some(75.0));
        assert_eq!(
            app.files()[0].pct,
            None,
            "загрузка модели — не прогресс файла"
        );
    }

    #[test]
    fn download_progress_sets_stage_and_real_flag() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&AppEvent::FileProgress {
            name: "a.wav".into(),
            stage: Stage::Download,
            pct: 35.0,
            estimated: false,
        });
        assert_eq!(app.files()[0].stage, Stage::Download);
        assert_eq!(app.files()[0].pct, Some(35.0));
        assert!(!app.files()[0].estimated, "поллер шлёт фактический процент");

        app.handle(&AppEvent::FileProgress {
            name: "a.wav".into(),
            stage: Stage::Separate,
            pct: 42.0,
            estimated: true,
        });
        assert_eq!(app.files()[0].stage, Stage::Separate);
        assert!(
            app.files()[0].estimated,
            "est-прогресс помечается оценочным"
        );

        app.handle(&AppEvent::FileStage {
            name: "a.wav".into(),
            stage: Stage::Upload,
        });
        assert!(
            !app.files()[0].estimated,
            "смена стадии сбрасывает оценочность"
        );
    }

    #[test]
    fn gpu_utilization_history_is_capped() {
        let mut app = App::new();
        for pct in 0..60u8 {
            app.handle(&AppEvent::Gpu(GpuEvent::Info(Some(GpuInfo {
                name: "RTX".into(),
                util_percent: Some(pct),
                mem_used_mib: 1024,
                mem_total_mib: 8192,
            }))));
        }

        let gpu = app.gpu().expect("gpu snapshot present");
        assert_eq!(gpu.util_history.len(), 40, "история ограничена cap'ом");
        assert_eq!(
            gpu.util_history.first(),
            Some(&20),
            "старые значения вытеснены"
        );
        assert_eq!(gpu.util_history.last(), Some(&59));
        assert_eq!(gpu.util_pct, Some(59.0));
    }

    #[test]
    fn new_run_drops_previous_gpu_snapshot_and_history() {
        let mut app = App::new();
        let sample = |pct| {
            AppEvent::Gpu(GpuEvent::Info(Some(GpuInfo {
                name: "RTX".into(),
                util_percent: Some(pct),
                mem_used_mib: 1024,
                mem_total_mib: 8192,
            })))
        };
        app.handle(&sample(70));
        app.open_config(TuiSettings::default());
        app.confirm_start(false);
        assert!(app.gpu().is_none());
        app.handle(&sample(10));
        start_run(&mut app);
        assert_eq!(app.gpu().expect("новая карта").util_history, vec![10]);
    }

    #[test]
    fn unknown_files_in_events_are_ignored() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&AppEvent::FileProgress {
            name: "ghost.wav".into(),
            stage: Stage::Separate,
            pct: 50.0,
            estimated: false,
        });
        app.handle(&AppEvent::FileDone {
            name: "ghost.wav".into(),
        });

        assert!(app.files().iter().all(|f| f.name != "ghost.wav"));
        assert_eq!(app.files()[0].outcome, None);
    }

    // --- терминальные исходы --------------------------------------------------

    #[test]
    fn file_done_marks_ok_with_full_progress() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&AppEvent::FileProgress {
            name: "a.wav".into(),
            stage: Stage::Separate,
            pct: 80.0,
            estimated: false,
        });
        app.handle(&AppEvent::FileDone {
            name: "a.wav".into(),
        });

        assert_eq!(app.files()[0].outcome, Some(FileOutcome::Ok));
        assert_eq!(app.files()[0].pct, Some(100.0));
    }

    // --- честный счётчик стемов (FileStems + сверка) ---------------------------

    #[test]
    fn file_stems_updates_live_counter() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&AppEvent::FileStems {
            name: "a.wav".into(),
            count: 6,
        });

        assert_eq!(
            app.files()[0].stems_done,
            Some(6),
            "живой счётчик от движка"
        );
        assert_eq!(app.files()[0].outcome, None, "терминальный исход не тронут");
    }

    #[test]
    fn file_stems_for_unknown_file_is_noop() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&AppEvent::FileStems {
            name: "ghost.wav".into(),
            count: 6,
        });

        assert!(app.files().iter().all(|file| file.stems_done.is_none()));
    }

    #[test]
    fn batch_finished_reconciles_stem_counters() {
        let mut app = App::new();
        start_run(&mut app);
        // b.wav: separate прошёл (6 стемов создано), upload упал.
        app.handle(&AppEvent::FileStems {
            name: "b.wav".into(),
            count: 6,
        });

        app.handle(&AppEvent::BatchFinished {
            outcome: outcome_fixture(),
        }); // a ok, b failed

        assert_eq!(
            app.files()[0].stems_done,
            Some(6),
            "Ok — авторитетно полный набор"
        );
        assert_eq!(
            app.files()[1].stems_done,
            Some(6),
            "Failed — живой факт не перезаписан"
        );
    }

    #[test]
    fn batch_finished_marks_dup_stems_unknown() {
        let mut app = App::new();
        start_run(&mut app);
        let mut outcome = outcome_fixture();
        outcome.results[1] = file_result(
            "b.wav",
            FileStatus::Duplicate {
                kept: "a.wav".to_string(),
            },
        );

        app.handle(&AppEvent::BatchFinished { outcome });

        assert_eq!(app.files()[1].stems_done, None, "дубль — «—», а не 0/6");
    }

    #[test]
    fn reconcile_does_not_touch_live_rows_of_current_run() {
        let mut app = App::new();
        app.handle(&AppEvent::RunStarted {
            plan: PlanSummary {
                pending: ["a.wav", "b.wav", "c.wav"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                ..PlanSummary::default()
            },
        });
        app.handle(&AppEvent::FileStems {
            name: "c.wav".into(),
            count: 6,
        });

        // В итог попали только a (ok) и b (failed): c отменён до результата —
        // строка живая, авторитетной сверке она не принадлежит.
        app.handle(&AppEvent::BatchFinished {
            outcome: outcome_fixture(),
        });

        assert_eq!(app.files()[2].outcome, None, "живая строка остаётся живой");
        assert_eq!(
            app.files()[2].stems_done,
            Some(6),
            "счётчик живой строки не сброшен"
        );
        assert_eq!(app.state(), State::Finished);
    }

    #[test]
    fn reconcile_serial_run_starts_with_clean_counters() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&AppEvent::BatchFinished {
            outcome: outcome_fixture(),
        });

        start_run(&mut app); // новая серия — строки пересеяны

        assert!(
            app.files().iter().all(|file| file.stems_done.is_none()),
            "счётчики не тянутся из прошлого прогона"
        );
    }

    // --- i18n: переключатель языка ---------------------------------------------

    #[test]
    fn l_toggles_language_without_state_reset() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&AppEvent::FileStage {
            name: "a.wav".into(),
            stage: Stage::Download,
        });

        app.handle(&press(KeyCode::Char('l')));

        assert_eq!(app.lang(), Lang::En);
        assert_eq!(app.state(), State::Running, "состояние не сброшено");
        assert_eq!(app.files()[0].stage, Stage::Download, "модель прогона жива");
        assert_eq!(app.files().len(), 5, "строки таблицы на месте");
        assert!(app.take_lang_dirty(), "event loop сохранит выбор в пресет");

        app.handle(&press(KeyCode::Char('l')));
        assert_eq!(app.lang(), Lang::Ru, "переключение работает в обе стороны");
    }

    #[test]
    fn l_is_ignored_in_modal_states() {
        // Попап запуска (Config): клавиша идёт в текстовое поле.
        let mut popup = App::new();
        popup.handle(&press(KeyCode::Enter));
        popup.handle(&press(KeyCode::Char('l')));
        assert_eq!(popup.lang(), Lang::Ru, "попап модален");
        assert!(!popup.take_lang_dirty());

        // Confirm выхода.
        let mut confirm = App::new();
        start_run(&mut confirm);
        confirm.handle(&press(KeyCode::Esc));
        confirm.handle(&press(KeyCode::Char('l')));
        assert_eq!(confirm.lang(), Lang::Ru, "confirm модален");
        assert!(confirm.confirm_open());

        // Модальный ввод фильтра журнала.
        let mut filter = App::new();
        filter.handle(&press(KeyCode::Char('3')));
        filter.handle(&press(KeyCode::Char('f')));
        filter.handle(&press(KeyCode::Char('l')));
        assert_eq!(filter.lang(), Lang::Ru, "ввод фильтра модален");
        assert!(filter.log_filter_input().is_some());
        let letter = filter
            .log_filter_input()
            .map(|field| field.as_str().to_string());
        assert_eq!(
            letter.as_deref(),
            Some("l"),
            "клавиша дошла до поля фильтра"
        );
    }

    #[test]
    fn t_and_t_cycle_themes_wrap_and_mark_dirty() {
        let mut app = App::new();
        assert_eq!(app.theme_index(), 0, "старт — terminal-default");

        // `t` — следующая тема.
        app.handle(&press(KeyCode::Char('t')));
        assert_eq!(app.theme_index(), 1);
        assert!(app.take_theme_dirty(), "event loop сохранит выбор в пресет");
        assert!(!app.take_theme_dirty(), "drain одноразовый");

        // `T` — предыдущая, с заворачиванием через край.
        app.handle(&press(KeyCode::Char('t'))); // 2
        app.handle(&press(KeyCode::Char('T'))); // 1
        app.handle(&press(KeyCode::Char('T'))); // 0
        app.handle(&press(KeyCode::Char('T'))); // system (wrap)
        assert_eq!(app.theme_index(), crate::tui::theme::SYSTEM_INDEX);
        app.handle(&press(KeyCode::Char('t')));
        assert_eq!(app.theme_index(), 0);
        assert!(app.take_theme_dirty());
    }

    #[test]
    fn t_key_is_ignored_in_modal_states() {
        // Попап запуска (Config): клавиша идёт в текстовое поле, тема не меняется.
        let mut popup = App::new();
        popup.handle(&press(KeyCode::Enter));
        popup.handle(&press(KeyCode::Char('t')));
        assert_eq!(popup.theme_index(), 0, "попап модален");
        assert!(!popup.take_theme_dirty());

        // Confirm выхода.
        let mut confirm = App::new();
        start_run(&mut confirm);
        confirm.handle(&press(KeyCode::Esc));
        confirm.handle(&press(KeyCode::Char('t')));
        assert_eq!(confirm.theme_index(), 0, "confirm модален");
        assert!(confirm.confirm_open());
        assert!(!confirm.take_theme_dirty());

        // Модальный ввод фильтра журнала.
        let mut filter = App::new();
        filter.handle(&press(KeyCode::Char('3')));
        filter.handle(&press(KeyCode::Char('f')));
        filter.handle(&press(KeyCode::Char('t')));
        assert!(filter.log_filter_input().is_some());
        let letter = filter
            .log_filter_input()
            .map(|field| field.as_str().to_string());
        assert_eq!(
            letter.as_deref(),
            Some("t"),
            "клавиша дошла до поля фильтра"
        );
        assert!(!filter.take_theme_dirty());
    }

    // --- быстрые проверки: привязка ошибки к полю -------------------------------
    /// Валидация возвращает конкретное поле для каждого пустого обязательного
    /// в обоих режимах: SMB — все четыре, локальный — только папки.
    #[test]
    fn local_error_points_at_each_required_field_in_both_modes() {
        // SMB-режим: исходная папка → рабочая папка → хост → шара.
        let mut smb = ConfigState::from_preset(&TuiSettings::default());
        smb.local_mode = false;
        assert_eq!(smb.local_error(), Some(FieldError::RemoteDir));
        smb.remote_dir = TextField::new("/rec");
        assert_eq!(smb.local_error(), Some(FieldError::LocalDir));
        smb.local_dir = TextField::new("/tmp/work");
        assert_eq!(smb.local_error(), Some(FieldError::Host));
        smb.host = TextField::new("nas");
        assert_eq!(smb.local_error(), Some(FieldError::Share));
        smb.share = TextField::new("media");
        assert_eq!(smb.local_error(), None);

        // Локальный режим: папки обязательны, пустые хост/шара не мешают.
        let mut local = ConfigState::from_preset(&TuiSettings::default());
        local.local_mode = true;
        assert_eq!(local.local_error(), Some(FieldError::RemoteDir));
        local.remote_dir = TextField::new("/rec");
        assert_eq!(local.local_error(), Some(FieldError::LocalDir));
        local.local_dir = TextField::new("/tmp/work");
        assert_eq!(local.local_error(), None);
    }

    /// Тексты ошибок полей — синхронно в обеих локалях.
    #[test]
    fn field_error_messages_in_both_locales() {
        let ru = tr(Lang::Ru);
        let en = tr(Lang::En);
        assert_eq!(FieldError::RemoteDir.message(ru), "укажите источник");
        assert_eq!(FieldError::LocalDir.message(ru), "укажите рабочую папку");
        assert_eq!(FieldError::Host.message(ru), "укажите хост");
        assert_eq!(FieldError::Share.message(ru), "укажите шару");
        assert_eq!(FieldError::RemoteDir.message(en), "specify the source");
        assert_eq!(
            FieldError::LocalDir.message(en),
            "specify the working directory"
        );
        assert_eq!(FieldError::Host.message(en), "specify the host");
        assert_eq!(FieldError::Share.message(en), "specify the share");
    }

    /// Enter с пустым обязательным полем — Failed с привязкой к полю; правка
    /// гасит подсветку (сообщение живёт до следующего ENTER-провера).
    #[test]
    fn enter_binds_error_to_field_and_edit_clears_binding() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Enter));
        app.open_config(TuiSettings {
            local_mode: true,
            ..TuiSettings::default()
        });

        app.handle(&press(KeyCode::Enter));

        assert!(
            app.take_start_request().is_none(),
            "ошибка — валидация не запрошена"
        );
        let validation = app.config().expect("попап открыт").validation.clone();
        assert_eq!(validation.failed_field(), Some(FieldError::RemoteDir));
        assert_eq!(
            validation,
            ValidationStatus::Failed {
                message: "укажите источник".into(),
                field: Some(FieldError::RemoteDir),
            }
        );

        // Любая правка поля снимает привязку к полю, статус остаётся Failed.
        app.handle(&press(KeyCode::Char('x')));
        let validation = app.config().expect("попап открыт").validation.clone();
        assert_eq!(validation.failed_field(), None, "правка гасит подсветку");
        assert!(matches!(validation, ValidationStatus::Failed { .. }));
    }

    #[test]
    fn file_failed_marks_terminal_with_error() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&AppEvent::FileFailed {
            name: "b.wav".into(),
            error: "disk full".into(),
        });

        assert_eq!(
            app.files()[1].outcome,
            Some(FileOutcome::Failed {
                error: "disk full".to_string()
            })
        );
    }

    #[test]
    fn file_duplicate_marks_dup_before_keeper_known() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&AppEvent::FileDuplicate {
            name: "b.wav".into(),
        });

        assert_eq!(
            app.files()[1].outcome,
            Some(FileOutcome::Duplicate {
                kept: String::new()
            })
        );
    }

    // --- огибающая -------------------------------------------------------------

    #[test]
    fn envelope_stored_for_running_file() {
        let mut app = App::new();
        start_run(&mut app);
        let envelope = Arc::new(StereoEnvelope {
            left: vec![0.5],
            right: vec![0.25],
        });
        let expected = envelope.clone();

        app.handle(&AppEvent::Envelope {
            path: PathBuf::from("/work/local/a.wav"),
            envelope,
        });

        assert_eq!(app.files()[0].envelope, Some(expected));
    }

    #[test]
    fn envelope_discarded_for_terminal_file() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&AppEvent::FileFailed {
            name: "a.wav".into(),
            error: "boom".into(),
        });
        let envelope = Arc::new(StereoEnvelope {
            left: vec![0.5],
            right: vec![0.5],
        });

        app.handle(&AppEvent::Envelope {
            path: PathBuf::from("/work/a.wav"),
            envelope,
        });

        assert_eq!(
            app.files()[0].envelope,
            None,
            "FAIL отменяет приём огибающей"
        );
    }

    #[test]
    fn envelope_discarded_for_unknown_file() {
        let mut app = App::new();
        start_run(&mut app);

        let envelope = Arc::new(StereoEnvelope {
            left: vec![0.5],
            right: vec![0.5],
        });
        app.handle(&AppEvent::Envelope {
            path: PathBuf::from("/work/ghost.wav"),
            envelope,
        });

        assert!(app.files().iter().all(|f| f.envelope.is_none()));
    }

    // --- устройство движка (шапка «Считает:») -----------------------------------

    #[test]
    fn device_event_sets_engine_name() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&AppEvent::Device {
            name: "NVIDIA GeForce RTX 4090".into(),
        });

        assert_eq!(app.gpu_device_name(), Some("NVIDIA GeForce RTX 4090"));
    }

    #[test]
    fn device_name_resets_on_new_run_until_engine_reports() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&AppEvent::Device { name: "RTX".into() });
        app.handle(&AppEvent::BatchFinished {
            outcome: outcome_fixture(),
        });

        start_run(&mut app);

        assert_eq!(
            app.gpu_device_name(),
            None,
            "новый прогон — старое имя не тянется"
        );
    }

    #[test]
    fn rejected_start_does_not_show_previous_device() {
        let mut app = App::new();
        app.handle(&AppEvent::Device { name: "RTX".into() });
        app.open_config(TuiSettings::default());
        app.confirm_start(false);
        app.handle(&AppEvent::RunFailed {
            error: "выбранная карта недоступна".into(),
        });
        assert_eq!(app.gpu_device_name(), None);
    }

    #[test]
    fn device_event_without_name_state_stays_none() {
        let mut app = App::new();

        app.handle(&AppEvent::RunStarted {
            plan: PlanSummary {
                pending: ["a.wav".to_string()].into_iter().collect(),
                ..Default::default()
            },
        });

        assert_eq!(
            app.gpu_device_name(),
            None,
            "до события device шапка без «Считает:»"
        );
    }

    // --- итог батча и ошибка прогона -------------------------------------------

    #[test]
    fn batch_finished_reconciles_statuses_and_finishes() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&AppEvent::FileDuplicate {
            name: "b.wav".into(),
        });

        app.handle(&AppEvent::BatchFinished {
            outcome: outcome_fixture(),
        });

        assert_eq!(app.state(), State::Finished);
        assert_eq!(app.files()[0].outcome, Some(FileOutcome::Ok));
        assert_eq!(
            app.files()[1].outcome,
            Some(FileOutcome::Failed {
                error: "engine boom".into()
            })
        );
        assert_eq!(app.outcome().map(|o| o.ok), Some(1));
        assert_eq!(app.outcome().map(|o| o.failed), Some(1));
    }

    #[test]
    fn batch_finished_fills_keeper_of_duplicate() {
        let mut app = App::new();
        start_run(&mut app);
        let mut outcome = outcome_fixture();
        outcome.results[1] = file_result(
            "b.wav",
            FileStatus::Duplicate {
                kept: "a.wav".to_string(),
            },
        );

        app.handle(&AppEvent::BatchFinished { outcome });

        assert_eq!(
            app.files()[1].outcome,
            Some(FileOutcome::Duplicate {
                kept: "a.wav".to_string()
            })
        );
    }

    #[test]
    fn run_failed_finishes_with_error() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&AppEvent::RunFailed {
            error: "share unreachable".into(),
        });

        assert_eq!(app.state(), State::Finished);
        assert_eq!(app.run_error(), Some("share unreachable"));
    }

    // --- cancel / pause / retry / выбор -----------------------------------------

    #[test]
    fn running_esc_opens_quit_confirm() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&press(KeyCode::Esc));

        assert!(app.confirm_open());
        assert!(!app.cancel_requested(), "отмена — только через confirm");
        assert_eq!(app.state(), State::Running);
    }

    #[test]
    fn confirm_enter_starts_soft_cancel_without_quit() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&press(KeyCode::Esc));
        assert!(app.confirm_open());

        app.handle(&press(KeyCode::Enter));

        assert!(
            app.cancel_requested(),
            "раннер доигрывает файл и останавливается"
        );
        assert!(app.cancelling(), "баннер «Прерывание…» виден");
        assert!(!app.should_quit(), "цикл живёт до BatchFinished");
        assert!(!app.confirm_open());
    }

    #[test]
    fn soft_cancel_finishes_batch_then_quits() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&press(KeyCode::Esc));
        app.handle(&press(KeyCode::Enter));
        assert!(app.cancelling());

        // Тик/мышь/лог обрабатываются, пока доигрывает текущий файл.
        app.handle(&AppEvent::Tick);
        assert_eq!(app.tick_count(), 1);

        app.handle(&AppEvent::BatchFinished {
            outcome: outcome_fixture(),
        });

        assert_eq!(app.state(), State::Finished);
        assert!(app.should_quit(), "после штатного завершения — выход");
    }

    #[test]
    fn cancelling_enter_forces_kill_and_quit() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&press(KeyCode::Esc));
        app.handle(&press(KeyCode::Enter));
        assert!(app.cancelling());

        app.handle(&press(KeyCode::Enter));

        assert!(app.take_force_kill(), "раннер должен убить движок");
        assert!(app.should_quit());
    }

    #[test]
    fn cancelling_q_also_forces_kill() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&press(KeyCode::Esc));
        app.handle(&press(KeyCode::Enter));

        app.handle(&press(KeyCode::Char('q')));

        assert!(app.take_force_kill());
        assert!(app.should_quit());
    }

    #[test]
    fn run_failed_during_cancelling_quits() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&press(KeyCode::Esc));
        app.handle(&press(KeyCode::Enter));
        assert!(app.cancelling());

        app.handle(&AppEvent::RunFailed {
            error: "engine killed by user".to_string(),
        });

        assert_eq!(app.state(), State::Finished);
        assert!(app.should_quit());
    }

    #[test]
    fn cancelling_state_resets_on_new_run() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&press(KeyCode::Esc));
        app.handle(&press(KeyCode::Enter));
        assert!(app.cancelling());

        start_run(&mut app);

        assert!(!app.cancelling());
        assert!(!app.take_force_kill());
    }

    #[test]
    fn duplicates_known_marks_rows_before_engine_starts() {
        let mut app = App::new();
        start_run(&mut app);
        // b.wav качался (download 0%) — дедуп признал его дублем до separate.
        app.handle(&AppEvent::FileStage {
            name: "b.wav".to_string(),
            stage: Stage::Download,
        });

        app.handle(&AppEvent::DuplicatesKnown {
            names: vec!["b.wav".to_string()],
        });

        let b = app.files().iter().find(|f| f.name == "b.wav").unwrap();
        assert_eq!(
            b.outcome,
            Some(FileOutcome::Duplicate {
                kept: String::new()
            })
        );
        assert_eq!(b.pct, None, "без мёртвого «download 0%»");
        assert_eq!(b.stage_started, None);
    }

    #[test]
    fn start_keys_in_running_are_guarded_with_log_line() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&press(KeyCode::Char('s')));
        assert_eq!(app.state(), State::Running, "страж: состояние не меняется");
        assert!(app
            .log()
            .visible()
            .iter()
            .any(|e| e.message.contains("прогон уже идёт")));

        app.handle(&press(KeyCode::Enter));
        assert_eq!(app.state(), State::Running);
    }

    #[test]
    fn paste_outside_popup_prefills_remote_dir() {
        let mut app = App::new();
        app.handle(&AppEvent::Paste {
            text: "/nas/music/inbox\n".to_string(),
        });

        assert_eq!(app.state(), State::Config, "paste пути открывает попап");
        let dir = app.take_paste_prefill().expect("путь в преффилле");
        assert_eq!(dir, "/nas/music/inbox");
    }

    #[test]
    fn paste_multiline_or_empty_outside_popup_is_ignored() {
        let mut app = App::new();
        app.handle(&AppEvent::Paste {
            text: "одна\nвторая\n".to_string(),
        });
        assert_eq!(app.state(), State::Idle);
        assert_eq!(app.take_paste_prefill(), None);

        app.handle(&AppEvent::Paste {
            text: "   \n".to_string(),
        });
        assert_eq!(app.state(), State::Idle);
        assert_eq!(app.take_paste_prefill(), None);
    }

    #[test]
    fn paste_during_run_is_rejected_with_log_line() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&AppEvent::Paste {
            text: "/nas/music/inbox".to_string(),
        });

        assert_eq!(app.state(), State::Running);
        assert_eq!(app.take_paste_prefill(), None);
        assert!(app
            .log()
            .visible()
            .iter()
            .any(|e| e.message.contains("paste отклонён")));
    }

    #[test]
    fn paste_is_swallowed_while_system_install_popup_is_open() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5'))); // таб Devices
        app.handle(&press(KeyCode::Char('o'))); // read-only попап системной установки
        assert!(app.system_install_open());

        app.handle(&AppEvent::Paste {
            text: "/nas/music/inbox".to_string(),
        });

        // Paste не протекает под попапом: State::Idle, преффилл не создаётся.
        assert_eq!(app.state(), State::Idle);
        assert!(app.system_install_open());
        assert!(app.take_paste_prefill().is_none());
    }

    #[test]
    fn x_key_clears_file_list_in_idle_and_finished() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&AppEvent::BatchFinished {
            outcome: outcome_fixture(),
        });
        assert!(!app.files().is_empty());

        app.handle(&press(KeyCode::Char('x')));
        assert!(app.files().is_empty(), "очистка в Finished");

        // Finished → Enter → Idle: список переживает смену экрана.
        start_run(&mut app);
        app.handle(&AppEvent::BatchFinished {
            outcome: outcome_fixture(),
        });
        app.handle(&press(KeyCode::Enter));
        assert_eq!(app.state(), State::Idle);
        assert!(!app.files().is_empty());

        app.handle(&press(KeyCode::Char('x')));
        assert!(app.files().is_empty(), "очистка в Idle");
    }

    #[test]
    fn model_progress_hides_at_hundred_percent() {
        let mut app = App::new();
        app.handle(&AppEvent::ModelProgress { pct: 42.0 });
        assert_eq!(app.model_pct(), Some(42.0));

        app.handle(&AppEvent::ModelProgress { pct: 100.0 });
        assert_eq!(
            app.model_pct(),
            None,
            "загрузка завершена — индикатор погас"
        );
    }

    #[test]
    fn file_stage_sets_stage_timer_and_terminal_clears_it() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&AppEvent::FileStage {
            name: "a.wav".to_string(),
            stage: Stage::Download,
        });
        let a = app.files().iter().find(|f| f.name == "a.wav").unwrap();
        assert!(a.stage_started.is_some(), "таймер стадии стартовал");

        app.handle(&AppEvent::FileDone {
            name: "a.wav".to_string(),
        });
        let a = app.files().iter().find(|f| f.name == "a.wav").unwrap();
        assert_eq!(a.stage_started, None, "терминальный исход гасит таймер");
    }

    #[test]
    fn confirm_esc_dismisses_and_stays_running() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&press(KeyCode::Char('q')));

        app.handle(&press(KeyCode::Esc));

        assert!(!app.confirm_open());
        assert!(!app.should_quit());
        assert!(!app.cancel_requested());
        assert_eq!(app.state(), State::Running);
    }

    #[test]
    fn confirm_q_dismisses_and_absorbs_other_keys() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&press(KeyCode::Esc));

        app.handle(&press(KeyCode::Char('p'))); // поглощена: не пауза
        assert!(app.confirm_open());
        assert!(!app.paused());

        app.handle(&press(KeyCode::Char('q')));
        assert!(!app.confirm_open());
        assert!(!app.should_quit());
    }

    #[test]
    fn confirm_state_resets_on_new_run() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&press(KeyCode::Char('q')));
        assert!(app.confirm_open());

        start_run(&mut app);

        assert!(!app.confirm_open());
    }

    // --- табы / help / журнал -----------------------------------------------------

    #[test]
    fn number_keys_switch_tabs() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('2')));
        assert_eq!(app.active_tab(), Tab::Dedup);
        app.handle(&press(KeyCode::Char('3')));
        assert_eq!(app.active_tab(), Tab::Log);
        app.handle(&press(KeyCode::Char('1')));
        assert_eq!(app.active_tab(), Tab::Files);
    }

    #[test]
    fn tab_key_cycles_forward_and_backtab_backward() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Tab));
        assert_eq!(app.active_tab(), Tab::Dedup);
        app.handle(&press(KeyCode::Tab));
        assert_eq!(app.active_tab(), Tab::Log);
        app.handle(&press(KeyCode::Tab));
        assert_eq!(app.active_tab(), Tab::Help);
        app.handle(&press(KeyCode::Tab));
        assert_eq!(app.active_tab(), Tab::Devices);
        app.handle(&press(KeyCode::Tab));
        assert_eq!(app.active_tab(), Tab::Files);

        app.handle(&press(KeyCode::BackTab));
        assert_eq!(app.active_tab(), Tab::Devices);
    }

    /// Мок-снимок устройств для тестов событий (CPU+GPU+CUDA+модель).
    fn device_snapshot_fixture() -> DeviceSnapshot {
        DeviceSnapshot {
            cards: vec![],
            cpu: CpuInfo {
                model: Some("Test CPU".into()),
                cores: 8,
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
                path: PathBuf::from("/tmp/model.onnx"),
                present: true,
                size_gb: Some(1.2),
            },
        }
    }

    // --- установщик CUDA (клавиша i, попап, прогресс, отмена) ---------------------

    fn install_plan_fixture() -> InstallPlan {
        InstallPlan::from_components(vec![
            crate::install::ComponentPlan {
                name: "cuda_cudart".to_string(),
                version: "12.9".to_string(),
                url: String::new(),
                size: 1_400_000,
                sha256: None,
            },
            crate::install::ComponentPlan {
                name: "cublas".to_string(),
                version: "12.9".to_string(),
                url: String::new(),
                size: 890_000_000,
                sha256: None,
            },
        ])
    }

    fn inject_devices(app: &mut App) {
        app.handle(&AppEvent::DevicesScanned {
            snapshot: Box::new(device_snapshot_fixture()),
        });
    }

    fn open_confirm(app: &mut App) {
        app.handle(&AppEvent::InstallPlanned {
            outcome: Ok(Box::new(install_plan_fixture())),
        });
    }

    #[test]
    fn install_key_without_gpu_is_noop() {
        let mut app = App::new();
        // Снимка ещё нет.
        app.handle(&press(KeyCode::Char('i')));
        assert_eq!(*app.install_phase(), InstallPhase::Idle);
        assert!(!app.take_install_plan_request());
        // Скан есть, GPU нет — клавиша недоступна (панель не предлагает).
        let mut snap = device_snapshot_fixture();
        snap.gpu = None;
        app.handle(&AppEvent::DevicesScanned {
            snapshot: Box::new(snap),
        });
        app.handle(&press(KeyCode::Char('i')));
        assert_eq!(*app.install_phase(), InstallPhase::Idle);
        assert!(!app.take_install_plan_request());
    }

    #[test]
    fn install_key_with_full_manifest_blinks_already() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        let mut snap = device_snapshot_fixture();
        snap.cuda_install = CudaInstall::Installed(vec![
            crate::tui::devices::InstalledLib {
                name: "cuda_cudart".into(),
                version: "12.9".into(),
            },
            crate::tui::devices::InstalledLib {
                name: "cublas".into(),
                version: "12.9".into(),
            },
            crate::tui::devices::InstalledLib {
                name: "curand".into(),
                version: "10.3".into(),
            },
            crate::tui::devices::InstalledLib {
                name: "cudnn".into(),
                version: "9.10".into(),
            },
        ]);
        app.handle(&AppEvent::DevicesScanned {
            snapshot: Box::new(snap),
        });
        app.handle(&press(KeyCode::Char('i')));

        assert_eq!(*app.install_phase(), InstallPhase::Idle);
        assert!(!app.take_install_plan_request());
        assert_eq!(
            app.install_notice_text(),
            Some("CUDA-библиотеки уже установлены")
        );
    }

    #[test]
    fn install_key_opens_planning_and_popup_on_plan() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5'))); // таб Devices (автоскан)
        inject_devices(&mut app);
        app.handle(&press(KeyCode::Char('i')));

        assert_eq!(*app.install_phase(), InstallPhase::Planning);
        assert!(app.take_install_plan_request());
        // Планирование идёт — повторное i не создаёт второй запрос.
        app.handle(&press(KeyCode::Char('i')));
        assert!(!app.take_install_plan_request());

        open_confirm(&mut app);
        assert_eq!(
            *app.install_phase(),
            InstallPhase::Confirm(install_plan_fixture())
        );
        assert!(app.install_confirm_plan().is_some());
    }

    #[test]
    fn install_planned_error_shows_in_panel() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        inject_devices(&mut app);
        app.handle(&press(KeyCode::Char('i')));
        app.handle(&AppEvent::InstallPlanned {
            outcome: Err("сеть недоступна".to_string()),
        });

        assert_eq!(*app.install_phase(), InstallPhase::Idle);
        assert_eq!(app.install_error(), Some("сеть недоступна"));
    }

    #[test]
    fn install_popup_enter_confirms_and_esc_cancels() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        inject_devices(&mut app);
        app.handle(&press(KeyCode::Char('i')));
        open_confirm(&mut app);

        // Enter: фаза Running + план уходит в event loop (drain).
        app.handle(&press(KeyCode::Enter));
        assert_eq!(
            *app.install_phase(),
            InstallPhase::Running {
                total: install_plan_fixture().total_bytes()
            }
        );
        assert_eq!(app.take_install_confirm(), Some(install_plan_fixture()));
        assert!(app.install_progress().is_some());

        // Повторный попап: Esc — откат в Idle, план не уходит.
        app.install_phase = InstallPhase::Confirm(install_plan_fixture());
        app.handle(&press(KeyCode::Esc));
        assert_eq!(*app.install_phase(), InstallPhase::Idle);
        assert!(app.take_install_confirm().is_none());
    }

    #[test]
    fn install_popup_is_modal_and_swallows_keys() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        inject_devices(&mut app);
        app.handle(&press(KeyCode::Char('i')));
        open_confirm(&mut app);

        // 'q' в модальном попапе НЕ выходит, 'l' НЕ переключает язык.
        app.handle(&press(KeyCode::Char('q')));
        assert!(!app.should_quit());
        app.handle(&press(KeyCode::Char('l')));
        assert_eq!(app.lang(), Lang::Ru);
        assert_eq!(
            *app.install_phase(),
            InstallPhase::Confirm(install_plan_fixture())
        );
    }

    #[test]
    fn install_planning_is_modal_enter_does_not_open_config() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        inject_devices(&mut app);
        app.handle(&press(KeyCode::Char('i')));
        assert_eq!(*app.install_phase(), InstallPhase::Planning);

        // Боевой гонки больше нет: Enter при незрелом плане НЕ открывает
        // попап запуска (State::Config) и не меняет фазу.
        app.handle(&press(KeyCode::Enter));
        assert_eq!(app.state(), State::Idle);
        assert!(app.config().is_none());
        assert!(app.take_start_request().is_none());
        assert!(app.take_confirmed_start().is_none());
        assert_eq!(*app.install_phase(), InstallPhase::Planning);

        // Табы/l/q тоже поглощаются: клавиатура принадлежит установке.
        app.handle(&press(KeyCode::Tab));
        assert_eq!(app.active_tab(), Tab::Devices);
        app.handle(&press(KeyCode::Char('l')));
        assert_eq!(app.lang(), Lang::Ru);
        app.handle(&press(KeyCode::Char('q')));
        assert!(!app.should_quit());
        assert_eq!(*app.install_phase(), InstallPhase::Planning);
    }

    #[test]
    fn install_active_swallows_system_install_key() {
        // Planning: 'o' НЕ открывает системный попап поверх установщика.
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        inject_devices(&mut app);
        app.handle(&press(KeyCode::Char('i')));
        assert_eq!(*app.install_phase(), InstallPhase::Planning);

        app.handle(&press(KeyCode::Char('o')));
        assert!(!app.system_install_open());
        assert_eq!(*app.install_phase(), InstallPhase::Planning);

        // Confirm: 'o' тоже поглощается модальным попапом установщика.
        open_confirm(&mut app);
        assert_eq!(
            *app.install_phase(),
            InstallPhase::Confirm(install_plan_fixture())
        );
        app.handle(&press(KeyCode::Char('o')));
        assert!(!app.system_install_open());
        assert_eq!(
            *app.install_phase(),
            InstallPhase::Confirm(install_plan_fixture())
        );
    }

    #[test]
    fn system_install_opens_on_devices_tab() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        assert!(!app.system_install_open());

        app.handle(&press(KeyCode::Char('o')));
        assert!(app.system_install_open());
        // Семейство детектится сразу (на тестовой машине — что угодно,
        // но не паникуем: это read-only попап).
        let _ = app.system_install_family();
    }

    #[test]
    fn system_install_popup_is_modal_and_swallows_keys() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        app.handle(&press(KeyCode::Char('o')));

        // 'q' НЕ выходит, 'l' НЕ переключает язык, Tab НЕ меняет таб,
        // 'i' НЕ открывает установку — клавиатура принадлежит попапу.
        app.handle(&press(KeyCode::Char('q')));
        assert!(!app.should_quit());
        app.handle(&press(KeyCode::Char('l')));
        assert_eq!(app.lang(), Lang::Ru);
        app.handle(&press(KeyCode::Tab));
        assert_eq!(app.active_tab(), Tab::Devices);
        app.handle(&press(KeyCode::Char('i')));
        assert_eq!(*app.install_phase(), InstallPhase::Idle);
        assert!(app.system_install_open());
    }

    #[test]
    fn system_install_esc_closes_then_next_esc_quits() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        app.handle(&press(KeyCode::Char('o')));
        assert!(app.system_install_open());

        // Esc закрывает попап; следующий Esc (Idle) — уже выход из TUI.
        app.handle(&press(KeyCode::Esc));
        assert!(!app.system_install_open());
        app.handle(&press(KeyCode::Esc));
        assert!(app.should_quit());
    }

    #[test]
    fn system_install_key_only_on_devices_tab() {
        let mut app = App::new(); // стартовый таб — Files
        app.handle(&press(KeyCode::Char('o')));
        assert!(!app.system_install_open());
    }

    #[test]
    fn install_planning_esc_cancels_and_ignores_late_plan() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        inject_devices(&mut app);
        app.handle(&press(KeyCode::Char('i')));

        // Esc при Planning — не ждать план: фаза Idle, флаг отмены поднят.
        app.handle(&press(KeyCode::Esc));
        assert_eq!(*app.install_phase(), InstallPhase::Idle);
        assert!(app.take_install_cancel());

        // Поздний сетевой план попап не открывает (гвард фазы).
        app.handle(&AppEvent::InstallPlanned {
            outcome: Ok(Box::new(install_plan_fixture())),
        });
        assert_eq!(*app.install_phase(), InstallPhase::Idle);
        assert!(app.install_confirm_plan().is_none());
        assert!(app.take_install_confirm().is_none());
    }

    #[test]
    fn install_running_is_modal_until_done() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        inject_devices(&mut app);
        app.handle(&press(KeyCode::Char('i')));
        open_confirm(&mut app);
        app.handle(&press(KeyCode::Enter));

        // Повторный Enter в фазе загрузки не открывает попап запуска.
        app.handle(&press(KeyCode::Enter));
        assert!(matches!(app.install_phase(), InstallPhase::Running { .. }));
        assert_eq!(app.state(), State::Idle);
        assert!(app.config().is_none());

        // Таб-переключение поглощено; Esc — отмена (флаг для загрузчика,
        // фаза Running держится до InstallDone).
        app.handle(&press(KeyCode::Tab));
        assert_eq!(app.active_tab(), Tab::Devices);
        app.handle(&press(KeyCode::Esc));
        assert!(app.take_install_cancel());
        assert!(matches!(app.install_phase(), InstallPhase::Running { .. }));
    }

    #[test]
    fn install_progress_accumulates_overall_across_components() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        inject_devices(&mut app);
        app.handle(&press(KeyCode::Char('i')));
        open_confirm(&mut app);
        app.handle(&press(KeyCode::Enter));

        app.handle(&AppEvent::InstallProgress {
            component: "cuda_cudart".to_string(),
            done: 700_000,
            total: 1_400_000,
        });
        let view = app.install_progress().unwrap();
        assert_eq!(view.component, "cuda_cudart");
        assert_eq!(view.overall_done, 0);

        // Смена компонента: предыдущий закрыт целиком.
        app.handle(&AppEvent::InstallProgress {
            component: "cublas".to_string(),
            done: 445_000_000,
            total: 890_000_000,
        });
        let view = app.install_progress().unwrap();
        assert_eq!(view.component, "cublas");
        assert_eq!(view.overall_done, 1_400_000);
        assert_eq!(view.done, 445_000_000);
        assert_eq!(view.total, 890_000_000);
    }
    #[test]
    fn install_done_triggers_notice_and_devices_rescan() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        inject_devices(&mut app);
        app.handle(&press(KeyCode::Char('i')));
        open_confirm(&mut app);
        app.handle(&press(KeyCode::Enter));
        app.handle(&AppEvent::InstallProgress {
            component: "cublas".to_string(),
            done: 1,
            total: 2,
        });
        app.handle(&AppEvent::InstallDone {
            outcome: Ok(InstallSummary {
                components: 2,
                total_bytes: 891_400_000,
            }),
        });

        assert_eq!(*app.install_phase(), InstallPhase::Idle);
        assert!(app.install_progress().is_none());
        assert!(app.install_error().is_none());
        assert_eq!(
            app.install_notice_text(),
            Some("готово — CUDA будет использована при следующем прогоне")
        );
        // Автоскан: панель перерисует состояния из нового манифеста.
        assert!(app.devices_scanning());
        assert!(app.take_devices_rescan());
    }

    #[test]
    fn install_cancel_and_failure_reset_phase() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        inject_devices(&mut app);
        app.handle(&press(KeyCode::Char('i')));
        open_confirm(&mut app);
        app.handle(&press(KeyCode::Enter));

        // Esc в фазе Running (вне прогона) — запрос отмены (drain event loop'ом).
        app.handle(&press(KeyCode::Esc));
        assert!(app.take_install_cancel());

        app.handle(&AppEvent::InstallDone {
            outcome: Err(InstallFailure::Cancelled),
        });
        assert_eq!(*app.install_phase(), InstallPhase::Idle);
        assert_eq!(app.install_notice_text(), Some("установка отменена"));

        // Ошибка сети: строка в панели, манифест не писался (install.rs).
        app.handle(&press(KeyCode::Char('i')));
        open_confirm(&mut app);
        app.handle(&press(KeyCode::Enter));
        app.handle(&AppEvent::InstallDone {
            outcome: Err(InstallFailure::Failed("connection refused".to_string())),
        });
        assert_eq!(*app.install_phase(), InstallPhase::Idle);
        assert_eq!(app.install_error(), Some("connection refused"));
        // Уведомление «отменено» ещё живёт (свои 12 тиков) — ошибка видна строкой.
        assert_eq!(app.install_notice_text(), Some("установка отменена"));
    }

    #[test]
    fn install_notice_expires_after_ticks() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        inject_devices(&mut app);
        let mut snap = device_snapshot_fixture();
        snap.cuda_install = CudaInstall::Installed(vec![
            crate::tui::devices::InstalledLib {
                name: "cuda_cudart".into(),
                version: "1".into(),
            },
            crate::tui::devices::InstalledLib {
                name: "cublas".into(),
                version: "1".into(),
            },
            crate::tui::devices::InstalledLib {
                name: "curand".into(),
                version: "1".into(),
            },
            crate::tui::devices::InstalledLib {
                name: "cudnn".into(),
                version: "1".into(),
            },
        ]);
        app.handle(&AppEvent::DevicesScanned {
            snapshot: Box::new(snap),
        });
        app.handle(&press(KeyCode::Char('i')));
        assert!(app.install_notice_text().is_some());

        for _ in 0..INSTALL_NOTICE_TICKS {
            app.handle(&AppEvent::Tick);
        }
        assert!(app.install_notice_text().is_none());
    }

    #[test]
    fn key_five_switches_to_devices_and_autoscans() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        assert_eq!(app.active_tab(), Tab::Devices);
        // Первый вход — автоскан запрошен, панель в состоянии «Сканирование…».
        assert!(app.devices_scanning());
        assert!(app.take_devices_rescan());
    }

    #[test]
    fn devices_scanned_event_fills_snapshot() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        app.handle(&AppEvent::DevicesScanned {
            snapshot: Box::new(device_snapshot_fixture()),
        });
        assert!(!app.devices_scanning());
        let snapshot = app.devices().expect("снимок заполнен");
        assert_eq!(snapshot.cpu.cores, 8);
        assert_eq!(snapshot.gpu.as_ref().unwrap().name, "RTX 4090");
    }

    #[test]
    fn devices_rescan_key_r_on_devices_tab() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        assert!(app.take_devices_rescan());
        app.handle(&AppEvent::DevicesScanned {
            snapshot: Box::new(device_snapshot_fixture()),
        });
        // `r` поверх готовых данных — повторный запрос рескана.
        app.handle(&press(KeyCode::Char('r')));
        assert!(app.devices_scanning());
        assert!(app.take_devices_rescan());
    }

    #[test]
    fn devices_rescan_key_r_ignored_on_other_tabs() {
        let mut app = App::new(); // Files
        app.handle(&press(KeyCode::Char('r')));
        assert!(!app.take_devices_rescan());
    }

    #[test]
    fn devices_autoscan_only_on_first_entry() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        assert!(app.take_devices_rescan());
        app.handle(&AppEvent::DevicesScanned {
            snapshot: Box::new(device_snapshot_fixture()),
        });
        // Повторный вход: данные есть — автоскан не нужен.
        app.handle(&press(KeyCode::Char('1')));
        app.handle(&press(KeyCode::Char('5')));
        assert!(!app.take_devices_rescan());
        assert!(!app.devices_scanning());
    }

    #[test]
    fn devices_double_rescan_collapses_to_one_request() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('5')));
        app.handle(&press(KeyCode::Char('r')));
        app.handle(&press(KeyCode::Char('r')));
        assert!(app.take_devices_rescan());
        // Сканирование уже идёт — дубли не плодим.
        assert!(!app.take_devices_rescan());
    }

    #[test]
    fn devices_retry_r_still_works_on_files_tab() {
        // Регресс: `r`-retry не сломан глобальной веткой Devices (таб Files).
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&AppEvent::FileFailed {
            name: "a.wav".into(),
            error: "boom".into(),
        });
        app.handle(&press(KeyCode::Char('r')));
        assert_eq!(app.take_retry_requests(), vec!["a.wav".to_string()]);
    }

    #[test]
    fn help_toggle_opens_and_returns_to_previous_tab() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('2'))); // Dedup

        app.handle(&press(KeyCode::Char('?')));
        assert_eq!(app.active_tab(), Tab::Help);

        app.handle(&press(KeyCode::Char('?')));
        assert_eq!(app.active_tab(), Tab::Dedup);
    }

    #[test]
    fn help_esc_closes_instead_of_quitting() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('4')));
        assert_eq!(app.active_tab(), Tab::Help);

        app.handle(&press(KeyCode::Esc));

        assert_eq!(app.active_tab(), Tab::Files, "вернулись на исходный таб");
        assert!(!app.should_quit(), "Esc на справке не выходит из TUI");
    }

    #[test]
    fn help_number_key_switches_out_and_clears_return() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('4')));
        assert_eq!(app.active_tab(), Tab::Help);

        app.handle(&press(KeyCode::Char('1')));

        assert_eq!(app.active_tab(), Tab::Files);
        app.handle(&press(KeyCode::Char('?')));
        assert_eq!(
            app.active_tab(),
            Tab::Help,
            "возврат на Files, а не на старый Help"
        );
    }

    #[test]
    fn idle_s_alias_opens_config() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('s')));
        assert_eq!(app.state(), State::Config);
    }

    #[test]
    fn log_clear_with_c_on_log_tab() {
        let mut app = App::new();
        app.log_mut().push("00:00:00", "event");
        app.handle(&press(KeyCode::Char('3')));

        app.handle(&press(KeyCode::Char('c')));

        assert!(app.log().is_empty());
    }

    #[test]
    fn log_keys_ignored_on_other_tabs() {
        let mut app = App::new();
        app.log_mut().push("00:00:00", "event");

        app.handle(&press(KeyCode::Char('c'))); // таб Files — не очистка

        assert_eq!(app.log().len(), 1);
    }

    #[test]
    fn log_filter_input_flow_apply_and_cancel() {
        let mut app = App::new();
        app.log_mut().push("00:00:01", "download a.wav");
        app.log_mut().push("00:00:02", "separate b.wav");
        app.handle(&press(KeyCode::Char('3')));

        app.handle(&press(KeyCode::Char('f')));
        assert!(app.log_filter_input().is_some(), "режим ввода открыт");
        app.handle(&press(KeyCode::Char('d')));
        app.handle(&press(KeyCode::Char('o')));
        app.handle(&press(KeyCode::Backspace));
        app.handle(&press(KeyCode::Char('o')));
        app.handle(&press(KeyCode::Char('w')));
        app.handle(&press(KeyCode::Char('n')));
        app.handle(&press(KeyCode::Enter));

        assert!(app.log_filter_input().is_none());
        assert_eq!(app.log().filter(), Some("down"));
        assert_eq!(app.log().visible_len(), 1);

        // Повторный Esc без режима ввода — поведение состояния (Idle: выход).
        let mut idle = App::new();
        idle.handle(&press(KeyCode::Enter));
        idle.handle(&press(KeyCode::Esc));
        assert_eq!(idle.state(), State::Idle);
    }

    #[test]
    fn log_filter_input_esc_cancels_without_applying() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('3')));
        app.handle(&press(KeyCode::Char('f')));
        app.handle(&press(KeyCode::Char('x')));

        app.handle(&press(KeyCode::Esc));

        assert!(app.log_filter_input().is_none());
        assert_eq!(app.log().filter(), None);
    }

    #[test]
    fn log_scroll_pgup_pgdn() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Char('3')));

        app.handle(&press(KeyCode::PageUp));
        assert_eq!(app.log().scroll(), PAGE_LINES);

        app.handle(&press(KeyCode::PageDown));
        assert_eq!(app.log().scroll(), 0);
    }

    #[test]
    fn p_toggles_pause_in_running_only() {
        let mut app = App::new();
        start_run(&mut app);

        app.handle(&press(KeyCode::Char('p')));
        assert!(app.paused());
        app.handle(&press(KeyCode::Char('p')));
        assert!(!app.paused());

        let mut idle = App::new();
        idle.handle(&press(KeyCode::Char('p')));
        assert!(!idle.paused(), "вне Running пауза не переключается");
    }

    #[test]
    fn r_on_failed_selected_file_queues_retry() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&AppEvent::FileFailed {
            name: "a.wav".into(),
            error: "boom".into(),
        });
        // выбран 0-й файл (a.wav, Failed).

        app.handle(&press(KeyCode::Char('r')));

        assert_eq!(app.take_retry_requests(), vec!["a.wav".to_string()]);
        assert_eq!(
            app.take_retry_requests(),
            Vec::<String>::new(),
            "очередь drain'ится"
        );
    }

    #[test]
    fn r_on_ok_or_skipped_file_does_nothing() {
        let mut app = App::new();
        start_run(&mut app);
        app.handle(&AppEvent::FileDone {
            name: "a.wav".into(),
        });

        app.handle(&press(KeyCode::Char('r')));

        assert!(app.take_retry_requests().is_empty());
    }

    #[test]
    fn selection_moves_within_bounds() {
        let mut app = App::new();
        start_run(&mut app); // 5 строк

        app.handle(&press(KeyCode::Up));
        assert_eq!(app.selected_index(), 0, "верхняя граница");

        app.handle(&press(KeyCode::Down));
        app.handle(&press(KeyCode::Char('j')));
        assert_eq!(app.selected_index(), 2);

        for _ in 0..10 {
            app.handle(&press(KeyCode::Down));
        }
        assert_eq!(app.selected_index(), 4, "нижняя граница");
    }

    #[test]
    fn empty_table_selection_is_safe() {
        let mut app = App::new();
        app.handle(&press(KeyCode::Down));
        app.handle(&press(KeyCode::Char('r')));

        assert_eq!(app.selected_index(), 0);
        assert!(app.take_retry_requests().is_empty());
        assert_eq!(app.selected_file(), None);
    }
}
