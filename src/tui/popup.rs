//! Попап старта прогона: view + рендер поверх основного экрана.
//!
//! Контракт как у `widgets`: чистые функции рендера над view-структурой —
//! без знания об `App` и раннере (состояние → view маппирует `app.rs`,
//! композицию кадра делает `mod.rs`: `render_screen` + оверлей попапа).
//!
//! Вставка из буфера: crossterm-событие `Event::Paste` (bracketed paste —
//! drag&drop пути из ФМ приходит текстом) попадает в АКТИВНОЕ ТЕКСТОВОЕ
//! ПОЛЕ попапа: курсор из [`cursor_position`] показывает точку вставки,
//! окно скролла (`visible_value`) держит её в кадре. Сам приём Paste —
//! в `app.rs` (`App::on_paste`), рендер здесь отвечает за то, чтобы поле
//! ввода и курсор были видны.
//!
//! Поля: Host / Share / Remote dir / Local dir (текст с курсором),
//! Dedup и Local mode (переключатели пробелом). Таб/Shift-Tab
//! — фокус, Enter — проверка и старт, Esc — отмена. Для сфокусированного
//! текстового поля ставится терминальный курсор; длинные значения скроллятся
//! так, чтобы курсор оставался виден. Обязательные поля помечены `*`
//! (зависят от режима: в SMB — все четыре, в локальном — только папки);
//! поле, к которому привязана ошибка быстрых проверок, рисуется красным.

use crossterm::event::KeyCode;

use ratatui::layout::Position;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

use crate::tui::app::{FieldError, Focus, ValidationStatus};
use crate::tui::i18n::StrTable;
use crate::tui::theme::Theme;
use crate::tui::widgets::{
    accent, commands, error, filled, header, hint, icon, modal_area, modal_frame, visible_tail,
};

const LABEL_WIDTH: usize = 21;
const POPUP_WIDTH: u16 = 96;
const POPUP_HEIGHT: u16 = 20;

/// Значение текстового поля (снимок из [`crate::tui::app::TextField`]).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TextFieldView {
    /// Текст поля.
    pub value: String,
    /// Курсор в символах.
    pub cursor: usize,
}

/// Вид попапа запуска: значения полей + фокус + статус валидации.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PopupView {
    pub host: TextFieldView,
    pub share: TextFieldView,
    pub remote_dir: TextFieldView,
    pub local_dir: TextFieldView,
    /// Дедупликация включена.
    pub dedup: bool,
    pub normalize: bool,
    /// Локальная папка вместо SMB.
    pub local_mode: bool,
    /// Локализованная подпись устройства, не идентификатор пресета.
    pub device: String,
    /// Активный элемент попапа.
    pub focus: Focus,
    /// Статус валидации.
    pub validation: ValidationStatus,
    /// Сведения о VRAM или подсказка распознанного SMB/GVFS-пути.
    pub hint: Option<String>,
}

/// Прямоугольник попапа: по центру экрана, не больше [`POPUP_WIDTH`]×[`POPUP_HEIGHT`].
pub fn popup_area(area: Rect) -> Rect {
    modal_area(area, POPUP_WIDTH, POPUP_HEIGHT)
}

/// Рендер попапа поверх экрана: очистка фона, рамка, поля, статус, курсор.
pub fn render_popup(frame: &mut Frame, area: Rect, view: &PopupView, t: &Theme, tr: &StrTable) {
    let popup = popup_area(area);
    let inner = modal_frame(frame, popup, tr.popup_title, " \u{f1de} ", t);
    if inner.is_empty() {
        return;
    }
    let active = field_row(view.focus, view.local_mode);
    for (row, line) in field_rows(inner, view, t, tr).into_iter().enumerate() {
        let y = inner.y + row as u16;
        if y >= inner.y + inner.height {
            break;
        }
        if row == active {
            frame.render_widget(
                Paragraph::new("▸").style(header(t)),
                Rect::new(inner.x.saturating_sub(2), y, 1, 1),
            );
        }
        let style = if row == active {
            Style::new().bg(crate::tui::theme::surface(t))
        } else {
            Style::new()
        };
        frame.render_widget(
            Paragraph::new(line).style(style),
            Rect::new(inner.x, y, inner.width, 1),
        );
    }
    if let Some(position) = cursor_position(inner, view) {
        frame.set_cursor_position(position);
    }
}

/// Общие координаты для полей, фокуса и терминального курсора.
fn field_row(focus: Focus, local: bool) -> usize {
    let (disk, smb) = match focus {
        Focus::Host => (1, 1),
        Focus::Share => (2, 2),
        Focus::RemoteDir => (2, 5),
        Focus::LocalDir => (5, 8),
        Focus::Device => (7, 9),
        Focus::Normalize => (10, 11),
        Focus::Dedup => (11, 12),
        Focus::LocalMode => (12, 13),
    };
    if local {
        disk
    } else {
        smb
    }
}

fn navigation(focus: Focus, width: u16, t: &Theme, tr: &StrTable) -> Line<'static> {
    let (key, action) = match focus {
        Focus::Device => ("← →", tr.popup_device),
        Focus::Normalize | Focus::Dedup | Focus::LocalMode => ("Space", tr.popup_toggle),
        Focus::Host | Focus::Share | Focus::RemoteDir | Focus::LocalDir => ("← →", tr.popup_cursor),
    };
    let mut fields = commands::shortcut("Tab", tr.popup_next, t);
    fields.spans.push(Span::raw("      "));
    fields
        .spans
        .extend(commands::shortcut("Shift+Tab", tr.popup_previous, t).spans);
    commands::edges(fields, commands::shortcut(key, action, t), width)
}

/// Поля, результат проверки, навигация и отдельная строка действий.
fn field_rows(inner: Rect, view: &PopupView, t: &Theme, tr: &StrTable) -> Vec<Line<'static>> {
    let value_width = (inner.width as usize).saturating_sub(LABEL_WIDTH);
    let hint_row = view
        .hint
        .as_ref()
        .map(|text| {
            let indent = if text.chars().count() <= value_width {
                LABEL_WIDTH
            } else {
                0
            };
            Line::from(Span::styled(format!("{:indent$}{text}", ""), accent(t)))
        })
        .unwrap_or_default();
    let failed = view.validation.failed_field();
    let row = |focus| field_row(focus, view.local_mode);
    let mut rows = vec![Line::default(); usize::from(POPUP_HEIGHT - 2)];
    if !view.local_mode {
        for (focus, label, field, err) in [
            (Focus::Host, tr.label_host, &view.host, FieldError::Host),
            (Focus::Share, tr.label_share, &view.share, FieldError::Share),
        ] {
            let style = if failed == Some(err) {
                error(t)
            } else {
                hint(t)
            };
            rows[row(focus)] = Line::from(vec![
                Span::styled(format!("{:<LABEL_WIDTH$}", format!("{label}*")), style),
                Span::styled(
                    visible_value(field, value_width).0,
                    if failed == Some(err) {
                        error(t)
                    } else {
                        Style::new()
                    },
                ),
            ]);
        }
    }
    for (focus, glyph, label, field, err) in [
        (
            Focus::RemoteDir,
            "\u{f07c}  ",
            tr.label_remote_dir,
            &view.remote_dir,
            FieldError::RemoteDir,
        ),
        (
            Focus::LocalDir,
            "\u{f0a0}  ",
            tr.label_local_dir,
            &view.local_dir,
            FieldError::LocalDir,
        ),
    ] {
        let invalid = failed == Some(err);
        let y = row(focus);
        let title = Line::styled(
            format!("{}{label}*", icon(glyph)),
            if invalid { error(t) } else { header(t) },
        );
        rows[y - 1] = if focus == Focus::RemoteDir {
            commands::edges(
                title,
                Line::styled(tr.popup_required_hint, hint(t)),
                inner.width,
            )
        } else {
            title
        };
        rows[y] = Line::from(Span::styled(
            visible_value(field, inner.width.into()).0,
            if invalid { error(t) } else { Style::new() },
        ));
    }
    rows[row(Focus::Device)] = device_row(
        tr.label_device,
        &view.device,
        view.focus == Focus::Device,
        t,
    );
    rows[row(Focus::Device) + 1] = hint_row;
    rows[row(Focus::Normalize)] = toggle_row(
        tr.label_normalize,
        view.normalize,
        &format!("{} · −18 LUFS / −1 dBTP", tr.device_auto),
        tr.toggle_off,
        view.focus == Focus::Normalize,
        t,
    );
    rows[row(Focus::Dedup)] = toggle_row(
        tr.label_dedup,
        view.dedup,
        tr.toggle_on,
        tr.toggle_off,
        view.focus == Focus::Dedup,
        t,
    );
    rows[row(Focus::LocalMode)] = toggle_row(
        tr.label_local_mode,
        view.local_mode,
        if crate::local_fs::is_gvfs(std::path::Path::new(&view.remote_dir.value)) {
            "GVFS"
        } else {
            tr.local_mode_desc
        },
        tr.smb_mode_desc,
        view.focus == Focus::LocalMode,
        t,
    );
    rows[14] = status_row(&view.validation, inner.width.into(), t, tr).centered();
    rows[15] = navigation(view.focus, inner.width, t, tr);
    rows[16] = commands::divider(inner.width, t);
    let enter = match view.validation {
        ValidationStatus::Checking => None,
        ValidationStatus::Ok { .. } => Some(tr.popup_start),
        ValidationStatus::Idle | ValidationStatus::Failed { .. } => Some(tr.popup_check),
    };
    rows[17] = commands::actions(inner.width, enter, tr.popup_cancel, t);
    rows.truncate(inner.height as usize);
    rows
}

/// Переключатель: маркер и явное текстовое состояние.
fn toggle_row(
    label: &str,
    on: bool,
    on_text: &str,
    off_text: &str,
    focused: bool,
    t: &Theme,
) -> Line<'static> {
    let (mark, mark_style, text) = if on {
        ("●", filled(t), on_text)
    } else {
        ("○", hint(t), off_text)
    };
    Line::from(vec![
        Span::styled(
            format!("{label:<LABEL_WIDTH$}"),
            if focused { header(t) } else { hint(t) },
        ),
        Span::styled(format!("{mark} "), mark_style),
        Span::raw(text.to_string()),
    ])
}

/// Строка выбора устройства: Авто, видимые карты и CPU;
/// активное значение выделено акцентом.
fn device_row(label: &str, value: &str, focused: bool, t: &Theme) -> Line<'static> {
    let value_style = if focused { header(t) } else { filled(t) };
    Line::from(vec![
        Span::styled(
            format!("{label:<LABEL_WIDTH$}"),
            if focused { header(t) } else { hint(t) },
        ),
        Span::styled(format!("‹ {value} ›"), value_style),
    ])
}

/// Строка статуса валидации: после успешного листинга — факт (сколько аудиофайлов
/// найдено); ноль — жёлтый варнинг (старт не блокируется, но путь под вопросом).
fn status_row(
    validation: &ValidationStatus,
    width: usize,
    t: &Theme,
    tr: &StrTable,
) -> Line<'static> {
    match validation {
        ValidationStatus::Idle => Line::default(),
        ValidationStatus::Checking => {
            Line::from(Span::styled(tr.checking_dirs.to_string(), accent(t)))
        }
        ValidationStatus::Ok {
            single_file: true, ..
        } => Line::from(Span::styled(tr.validation_single, Style::new().fg(t.ok))),
        ValidationStatus::Ok { wav_count, .. } if *wav_count > 0 => Line::from(Span::styled(
            (tr.validation_ok)(*wav_count),
            Style::new().fg(t.ok),
        )),
        ValidationStatus::Ok { .. } => {
            Line::from(Span::styled(tr.validation_ok_zero.to_string(), filled(t)))
        }
        ValidationStatus::Failed { message, .. } => {
            let text = message.replace(['\n', '\r', '\t'], " ");
            let reason = visible_tail(&text, width.saturating_sub(2));
            Line::from(Span::styled(format!("✗ {reason}"), error(t)))
        }
    }
}

/// Видимое значение и колонка курсора: окно скроллится, курсор всегда в кадре.
fn visible_value(field: &TextFieldView, width: usize) -> (String, usize) {
    let split = field
        .value
        .char_indices()
        .nth(field.cursor)
        .map_or(field.value.len(), |(i, _)| i);
    let mut visible = visible_tail(&field.value[..split], width.saturating_sub(1));
    let cursor_col = Span::raw(&visible).width();
    visible.push_str(&field.value[split..]);
    (visible, cursor_col)
}

/// Позиция терминального курсора для сфокусированного текстового поля.
fn cursor_position(inner: Rect, view: &PopupView) -> Option<Position> {
    let (field, indent) = match view.focus {
        Focus::Host if !view.local_mode => (&view.host, LABEL_WIDTH),
        Focus::Share if !view.local_mode => (&view.share, LABEL_WIDTH),
        Focus::Host | Focus::Share => return None,
        Focus::RemoteDir => (&view.remote_dir, 0),
        Focus::LocalDir => (&view.local_dir, 0),
        Focus::Device | Focus::Normalize | Focus::Dedup | Focus::LocalMode => return None,
    };
    let value_width = (inner.width as usize).checked_sub(indent)?;
    let (_, cursor_col) = visible_value(field, value_width);
    let x = inner.x + indent as u16 + cursor_col as u16;
    let y = inner.y + field_row(view.focus, view.local_mode) as u16;
    (x < inner.x + inner.width && y < inner.y + inner.height).then_some(Position { x, y })
}

/// Клавиша-переключатель элемента (для подсказок и тестов фокуса).
pub fn is_toggle_key(code: KeyCode) -> bool {
    matches!(code, KeyCode::Char(' ') | KeyCode::Left | KeyCode::Right)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::i18n::{self, Lang};
    use ratatui::backend::TestBackend;

    /// Дефолтная (русская) таблица строк.
    fn tr() -> &'static i18n::StrTable {
        i18n::tr(Lang::Ru)
    }
    use ratatui::Terminal;

    use crate::tui::app::ValidationStatus;
    use crate::tui::theme;
    use crate::tui::widgets::{self, FooterView, HeaderView, ScreenView};

    /// Активная тема в golden-тестах: terminal-default (прежний вид).
    fn t() -> &'static theme::Theme {
        &theme::TERMINAL_DEFAULT
    }

    /// Рендер попапа в TestBackend: текст буфера + терминал для проверок ячеек.
    fn render_popup_frame(width: u16, height: u16, view: &PopupView) -> Terminal<TestBackend> {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal
            .draw(|frame| render_popup(frame, frame.area(), view, t(), tr()))
            .unwrap();
        terminal
    }

    fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
        terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect()
    }

    fn field(value: &str) -> TextFieldView {
        TextFieldView {
            value: value.into(),
            cursor: value.chars().count(),
        }
    }

    /// Попап с заполненными полями (фокус — Remote dir).
    fn view() -> PopupView {
        PopupView {
            host: field("nas.local"),
            share: field("media"),
            remote_dir: field("/recordings"),
            local_dir: field("/tmp/work"),
            normalize: true,
            dedup: true,
            local_mode: false,
            device: "auto".to_string(),
            focus: Focus::RemoteDir,
            validation: ValidationStatus::Idle,
            hint: None,
        }
    }

    // --- геометрия ---

    #[test]
    fn popup_area_is_centered_and_capped() {
        let area = popup_area(Rect::new(0, 0, 100, 30));
        assert_eq!(area, Rect::new(2, 5, POPUP_WIDTH, POPUP_HEIGHT));

        let small = popup_area(Rect::new(0, 0, 40, 10));
        assert_eq!((small.width, small.height), (40, 10), "не больше экрана");
    }

    // --- golden-рендеры ---

    #[test]
    fn popup_renders_title_labels_and_values() {
        let terminal = render_popup_frame(100, 30, &view());
        let text = buffer_text(&terminal);
        assert!(text.contains("Запуск прогона"));
        assert!(text.contains("Хост:"));
        assert!(text.contains("Шара:"));
        assert!(text.contains("Источник:"));
        assert!(text.contains("Рабочая папка:"));
        assert!(text.contains("nas.local"));
        assert!(text.contains("/recordings"));
        assert!(text.contains("/tmp/work"));
        assert!(text.contains("Enter  Проверить"));
        assert!(text.contains("Esc  Отмена"));
    }

    #[test]
    fn shortcuts_match_the_focused_field_at_minimum_size() {
        for (focus, shortcut) in [
            (Focus::RemoteDir, "← →  Курсор"),
            (Focus::Device, "← →  Выбрать"),
            (Focus::Normalize, "Space  Переключить"),
            (Focus::Dedup, "Space  Переключить"),
            (Focus::LocalMode, "Space  Переключить"),
        ] {
            let terminal = render_popup_frame(80, 24, &PopupView { focus, ..view() });
            let buffer = terminal.backend().buffer();
            let lines: Vec<String> = buffer
                .content()
                .chunks(80)
                .map(|row| row.iter().map(|cell| cell.symbol()).collect())
                .collect();
            let navigation = lines
                .iter()
                .position(|line| line.contains("Shift+Tab"))
                .unwrap();
            let actions = lines
                .iter()
                .position(|line| line.contains("Enter"))
                .unwrap();
            assert!(
                lines[navigation].contains("Tab  Следующее поле")
                    && lines[navigation].contains("Shift+Tab  Предыдущее поле")
                    && lines[navigation].contains(&format!("    {shortcut}")),
                "{lines:#?}"
            );
            assert!(actions > navigation + 1);
            assert!(lines[actions].contains("Проверить") && lines[actions].contains("Esc  Отмена"));
            assert!(lines
                .iter()
                .any(|line| line.contains("Источник:*") && line.contains("* — обязательные поля")));
        }
    }

    #[test]
    fn toggles_reflect_state_with_mark_and_label() {
        let mut local = view();
        local.local_mode = true;
        local.dedup = false;
        let text = buffer_text(&render_popup_frame(100, 30, &local));
        assert!(text.contains("● локальный файл или папка"));
        assert!(text.contains("○ выкл"), "dedup выключен");
        assert!(!text.contains("Хост:") && !text.contains("Шара:"));
        assert!(!text.contains("nas.local"));

        let text = buffer_text(&render_popup_frame(100, 30, &view()));
        assert!(text.contains("● Авто · −18 LUFS / −1 dBTP"));
        assert!(text.contains("● вкл"));
        assert!(text.contains("○ smb-шара"));
    }

    #[test]
    fn status_row_shows_checking_ok_and_error() {
        let mut checking = view();
        checking.validation = ValidationStatus::Checking;
        let text = buffer_text(&render_popup_frame(100, 30, &checking));
        assert!(text.contains("проверка источника…") && text.contains("Esc  Отмена"));
        assert!(
            !text.contains("Enter"),
            "повторный Enter недоступен: {text}"
        );

        let mut failed = view();
        failed.validation = ValidationStatus::Failed {
            message: "NT_STATUS_LOGON_FAILURE: logon failure".into(),
            field: None,
        };
        let text = buffer_text(&render_popup_frame(100, 30, &failed));
        assert!(text.contains("✗ NT_STATUS_LOGON_FAILURE"));

        let mut ok = view();
        ok.validation = ValidationStatus::Ok {
            wav_count: 1,
            single_file: false,
        };
        assert!(buffer_text(&render_popup_frame(100, 30, &ok)).contains("директория доступна"));

        // Idle — строка статуса пуста (подсказки на месте).
        let text = buffer_text(&render_popup_frame(100, 30, &view()));
        assert!(!text.contains("✗") && !text.contains("проверка"));
    }

    /// Успешная валидация показывает факт: сколько .wav нашлось в директории.
    #[test]
    fn status_row_reports_wav_count_after_validation() {
        let mut ok = view();
        ok.validation = ValidationStatus::Ok {
            wav_count: 47,
            single_file: false,
        };
        let text = buffer_text(&render_popup_frame(100, 30, &ok));
        assert!(
            text.contains("✓ директория доступна · аудиофайлов: 47"),
            "{text}"
        );
        assert!(
            text.contains("Enter  Запустить") && text.contains("Esc  Отмена"),
            "{text}"
        );
    }

    /// Ноль .wav — жёлтый варнинг до запуска: путь, скорее всего, неверный.
    #[test]
    fn status_row_warns_when_no_wav_found() {
        let mut empty = view();
        empty.validation = ValidationStatus::Ok {
            wav_count: 0,
            single_file: false,
        };
        let text = buffer_text(&render_popup_frame(100, 30, &empty));
        assert!(text.contains("Аудиофайлов: 0"), "{text}");
        assert!(text.contains("проверьте папку"), "{text}");
    }

    /// Распознанный SMB/GVFS-paste виден статус-строкой (на месте пустой
    /// строки-разделителя, подсказки клавиш не уезжают).
    #[test]
    fn hint_line_reports_recognized_smb_path() {
        let mut hinted = view();
        hinted.hint = Some("Распознан SMB/GVFS путь — host/share/папка заполнены".into());
        let text = buffer_text(&render_popup_frame(100, 30, &hinted));
        assert!(text.contains("Распознан SMB/GVFS путь"), "{text}");
        assert!(
            text.contains("Enter  Проверить") && text.contains("Esc  Отмена"),
            "{text}"
        );

        let text = buffer_text(&render_popup_frame(100, 30, &view()));
        assert!(!text.contains("Распознан"), "без hint строки нет");
    }

    #[test]
    fn focus_marker_tracks_path_in_both_modes_at_minimum_size() {
        for (local_mode, y) in [(true, 7), (false, 10)] {
            let terminal = render_popup_frame(
                80,
                24,
                &PopupView {
                    local_mode,
                    ..view()
                },
            );
            let buf = terminal.backend().buffer();
            assert_eq!(buf[(1, y)].symbol(), "▸");
            assert_eq!(buf[(3, y)].symbol(), "/");
            assert_eq!(buf[(1, y + 3)].symbol(), " ");
            let text = buffer_text(&terminal);
            assert!(text.contains("Enter  Проверить") && text.contains("Esc  Отмена"));
        }
    }

    /// Обязательные поля помечены `*` по режиму (SMB — все четыре, локальный
    /// — только папки); легенда обязательности — рядом с источником.
    #[test]
    fn required_marks_follow_mode_and_legend_is_in_hints() {
        let text = buffer_text(&render_popup_frame(100, 30, &view()));
        for label in ["Хост:*", "Шара:*", "Источник:*", "Рабочая папка:*"]
        {
            assert!(text.contains(label), "{label}: {text}");
        }
        assert!(
            text.contains("* — обязательные поля"),
            "легенда в подсказках: {text}"
        );

        let mut local = view();
        local.local_mode = true;
        let text = buffer_text(&render_popup_frame(100, 30, &local));
        assert!(text.contains("Источник:*"), "исходная обязательна: {text}");
        assert!(
            text.contains("Рабочая папка:*"),
            "рабочая обязательна: {text}"
        );
        assert!(
            !text.contains("Хост:*"),
            "хост в локальном режиме не обязателен: {text}"
        );
        assert!(
            !text.contains("Шара:*"),
            "шара в локальном режиме не обязательна: {text}"
        );
    }

    /// Поле, привязанное к ошибке, красное целиком (лейбл и значение —
    /// приоритетнее реверса фокуса); соседние поля не красятся.
    #[test]
    fn failed_field_label_and_value_are_red() {
        let mut failed = view();
        failed.validation = ValidationStatus::Failed {
            message: "укажите источник".into(),
            field: Some(FieldError::RemoteDir),
        };
        let terminal = render_popup_frame(100, 30, &failed);
        let label_cell = terminal.backend().buffer()[(8, 10)].clone();
        assert_eq!(label_cell.fg, t().err, "лейбл «Источник:*» красный");
        let value_cell = terminal.backend().buffer()[(5, 11)].clone();
        assert_eq!(value_cell.fg, t().err, "значение поля красное");
        let host_cell = terminal.backend().buffer()[(26, 7)].clone();
        assert_ne!(host_cell.fg, t().err, "соседнее поле не красится");
    }

    #[test]
    fn terminal_cursor_sits_inside_focused_text_field() {
        use ratatui::backend::Backend;

        let mut terminal = render_popup_frame(100, 30, &view());
        let position = terminal.backend_mut().get_cursor_position().unwrap();
        // Путь занимает всю строку с x=5, курсор после /recordings.
        assert_eq!(position, Position { x: 16, y: 11 });

        // Фокус на переключателе — курсор не рисуется.
        let mut toggles = view();
        toggles.focus = Focus::Dedup;
        let mut terminal = render_popup_frame(100, 30, &toggles);
        assert_eq!(
            terminal.backend_mut().get_cursor_position().unwrap(),
            Position::ORIGIN
        );
    }

    #[test]
    fn long_value_scrolls_so_cursor_stays_visible() {
        // Уникальные голова/хвост: повторяющаяся середина не годится для
        // проверки «начала за левым краем» (паттерн самоподобен).
        let long =
            format!("голова-уникальная/{}", "/very/long/".repeat(10)) + "хвост-уникальный.wav";
        let mut scrolled = view();
        scrolled.remote_dir = field(&long);
        let terminal = render_popup_frame(100, 30, &scrolled);
        let text = buffer_text(&terminal);
        // Хвост пути виден, уникальное начало — за левым краем окна.
        assert!(text.contains("хвост-уникальный.wav"));
        assert!(!text.contains("голова-уникальная"));
    }

    #[test]
    fn wide_path_and_error_keep_their_end_at_minimum_size() {
        let path = format!("/music/{}финал.m4a", "｜界".repeat(50));
        let mut popup = view();
        popup.local_mode = true;
        popup.remote_dir = field(&path);
        for (lang, reason) in [(Lang::Ru, "Нет доступа"), (Lang::En, "Permission denied")]
        {
            popup.validation = ValidationStatus::Failed {
                message: format!("{path}: {reason}"),
                field: None,
            };
            let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
            terminal
                .draw(|f| render_popup(f, f.area(), &popup, t(), i18n::tr(lang)))
                .unwrap();
            let text = buffer_text(&terminal);
            assert!(text.contains("✗ …") && text.contains(reason), "{text}");
            assert_eq!(text.matches("финал.m4a").count(), 2, "{text}");
            assert!(text.contains("Enter"));
        }
    }

    #[test]
    fn popup_overlays_screen_keeping_surrounding_content() {
        let screen = ScreenView {
            header: HeaderView::default(),
            tab: widgets::Tab::Files,
            files: Vec::new(),
            selected: None,
            details: None,
            footer: FooterView::default(),
            ..Default::default()
        };
        let mut terminal = Terminal::new(TestBackend::new(100, 30)).unwrap();
        terminal
            .draw(|frame| {
                widgets::render_screen(frame, frame.area(), &screen, t(), tr());
                render_popup(frame, frame.area(), &view(), t(), tr());
            })
            .unwrap();
        let text = buffer_text(&terminal);
        assert!(text.contains("Хост:"), "попап поверх экрана");
        assert!(text.contains("1 Файлы"), "экран за пределами попапа жив");
        assert!(text.contains("?  Справка"), "footer виден");
    }

    #[test]
    fn degenerate_areas_do_not_panic() {
        let small = view();
        render_popup_frame(10, 4, &small);
        render_popup_frame(0, 0, &small);
    }

    // --- чистые хелперы ---

    #[test]
    fn visible_value_keeps_cursor_inside_window() {
        let (visible, cursor) = visible_value(&field("abcdef"), 4);
        assert_eq!(visible, "…ef", "окно обозначает скрытую часть пути");
        assert_eq!(cursor, 3, "курсор в последней колонке окна");

        let (_, cursor) = visible_value(
            &TextFieldView {
                value: "abcdef".into(),
                cursor: 1,
            },
            4,
        );
        assert_eq!(cursor, 1, "курсор в начале — окно от начала");
    }

    #[test]
    fn cursor_position_outside_text_fields_is_none() {
        let mut toggles = view();
        toggles.focus = Focus::LocalMode;
        let area = Rect::new(0, 0, 100, 30);
        assert_eq!(cursor_position(popup_area(area), &toggles), None);
    }

    #[test]
    fn toggle_keys_cover_space_and_arrows() {
        assert!(is_toggle_key(KeyCode::Char(' ')));
        assert!(is_toggle_key(KeyCode::Left));
        assert!(is_toggle_key(KeyCode::Right));
        assert!(!is_toggle_key(KeyCode::Char('a')));
    }
}
