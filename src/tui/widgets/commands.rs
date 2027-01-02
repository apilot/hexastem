//! Единая строка команд для вкладок и диалогов. Клавиши не входят в перевод.
use super::{
    accent, border_dim, filled, hint, install_offer_available, primary_key, FileBadge,
    InstallPhaseUi, ProgressMode, ScreenView, ScreenZones, State, StrTable, Tab, Theme,
};
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::Frame;

pub(crate) fn divider(width: u16, t: &Theme) -> Line<'static> {
    Line::styled("─".repeat(width.into()), border_dim(t))
}

pub(crate) fn shortcut(key: &'static str, label: &str, t: &Theme) -> Line<'static> {
    Line::from(vec![
        Span::styled(key, filled(t)),
        Span::styled(format!("  {label}"), hint(t)),
    ])
}

fn primary(label: &str, t: &Theme) -> Line<'static> {
    Line::from(vec![
        primary_key("Enter", t),
        Span::styled(format!(" {label}"), hint(t)),
    ])
}

/// Правое действие не обрезается, даже если у левой группы мало места.
pub(crate) fn edges(mut left: Line<'static>, right: Line<'static>, width: u16) -> Line<'static> {
    let gap = usize::from(width).saturating_sub(left.width() + right.width());
    if gap < 2 && left.width() != 0 {
        return right.right_aligned();
    }
    left.spans.push(Span::raw(" ".repeat(gap)));
    left.spans.extend(right.spans);
    left
}

pub(crate) fn actions(width: u16, enter: Option<&str>, escape: &str, t: &Theme) -> Line<'static> {
    let left = enter.map(|label| primary(label, t)).unwrap_or_default();
    edges(left, shortcut("Esc", escape, t), width)
}

/// Сводка и команды не делят строку. Эту же геометрию использует мышь.
pub(in crate::tui) fn reserve(zones: &mut ScreenZones, summary: &str) {
    let extra = (1 + u16::from(!summary.is_empty())).min(zones.content.height);
    zones.content.height -= extra;
    zones.footer.y -= extra;
    zones.footer.height += extra;
}

fn file_keys(view: &ScreenView, t: &Theme, tr: &StrTable) -> Vec<Line<'static>> {
    let mut keys = Vec::new();
    let failed = view
        .selected
        .and_then(|i| view.files.get(i))
        .is_some_and(|file| file.badge == FileBadge::Fail);
    if view.footer.state == State::Idle {
        if !view.files.is_empty() {
            keys.push(primary(tr.no_files_hint, t));
            if failed {
                keys.push(shortcut("e", tr.key_error, t));
            }
            keys.push(shortcut("x", tr.key_clear, t));
        }
        return keys;
    }
    let finished = view.footer.state == State::Finished;
    if finished {
        keys.push(primary(tr.key_new_run, t));
    }
    if view.files.len() > 1 {
        keys.push(shortcut("↑ ↓", tr.key_select, t));
    } else if !finished {
        keys.push(shortcut("Tab", tr.key_tabs, t));
    }
    if view.footer.state == State::Running {
        let mode = match view.progress_mode {
            ProgressMode::Wave => tr.progress_wave,
            ProgressMode::Bar => tr.progress_bar,
            ProgressMode::Braille => tr.progress_braille,
        };
        keys.push(shortcut("v", mode, t));
        if view.paused {
            keys.push(shortcut("p", tr.key_no_pause, t));
        } else if view
            .files
            .iter()
            .filter(|file| file.badge == FileBadge::Run)
            .nth(1)
            .is_some()
        {
            let pause = (tr.key_pause)(crate::tui::PAUSE_WHEN_PAUSED.as_secs());
            keys.push(shortcut("p", &pause, t));
        }
    }
    if failed {
        keys.push(shortcut("e", tr.key_error, t));
        keys.push(shortcut("r", tr.key_retry, t));
    }
    keys
}

fn tab_keys(view: &ScreenView, t: &Theme, tr: &StrTable) -> Vec<Line<'static>> {
    let mut keys = match view.tab {
        Tab::Files => file_keys(view, t, tr),
        Tab::Dedup if view.dedup_pairs.len() > 1 => vec![
            shortcut("↑ ↓", tr.key_pairs, t),
            shortcut("Home/End", tr.key_ends, t),
        ],
        Tab::Log => vec![
            shortcut("f", tr.key_filter, t),
            shortcut("c", tr.key_clear, t),
            shortcut("PgUp/PgDn", tr.key_scroll, t),
        ],
        Tab::Devices => {
            let mut keys = vec![shortcut("r", tr.devices_rescan_hint, t)];
            if view.install.phase == InstallPhaseUi::Idle
                && view.devices.as_ref().is_some_and(install_offer_available)
            {
                keys.push(shortcut("i", tr.devices_install_hint, t));
            }
            keys.push(shortcut("o", tr.devices_sysinstall_hint, t));
            keys
        }
        Tab::Help | Tab::Dedup => Vec::new(),
    };
    if keys.is_empty() {
        keys.push(shortcut("Tab", tr.key_tabs, t));
    }
    keys
}

fn bar(view: &ScreenView, width: u16, t: &Theme, tr: &StrTable) -> Line<'static> {
    if view.log_filter_input.is_some() {
        return actions(width, Some(tr.key_apply), tr.popup_cancel, t);
    }
    let running = view.footer.state == State::Running;
    if !running
        && matches!(
            view.install.phase,
            InstallPhaseUi::Planning | InstallPhaseUi::Running
        )
    {
        return actions(width, None, tr.popup_cancel, t);
    }
    if running && view.banner.is_some() {
        return shortcut("Enter / q", tr.key_force, t).right_aligned();
    }
    let right = match view.tab {
        Tab::Help => shortcut("Esc", tr.help_back, t),
        _ if running => shortcut("q", tr.popup_cancel, t),
        _ => shortcut("q", tr.key_quit, t),
    };
    let keys = tab_keys(view, t, tr);
    let gap = if width >= 100 {
        "      "
    } else if keys.len() >= 5 {
        "  " // Выбор, вид, пауза, ошибка и повтор должны поместиться в 80 колонок.
    } else {
        "   "
    };
    let mut left = group(keys, gap);
    let fits = |a: usize, b: usize| a + gap.len() + b <= usize::from(width);
    // В узком окне причина ошибки и повтор важнее очистки очереди.
    if view.tab == Tab::Files && view.footer.state == State::Finished && !view.files.is_empty() {
        let clear = shortcut("x", tr.key_clear, t);
        if fits(left.width() + gap.len() + clear.width(), right.width()) {
            left = group([left, clear], gap);
        }
    }
    if view.tab != Tab::Help {
        let help = shortcut("?", tr.help_title.trim(), t);
        if fits(left.width() + gap.len() + help.width(), right.width()) {
            left = group([left, help], gap);
        }
    }
    // Настройки — отдельная группа справа. Не вытесняем команды вкладки.
    let theme = &view.footer.theme_name;
    if !theme.is_empty() {
        let settings = group(
            [
                shortcut("t", &format!("{}: {theme}", tr.key_theme), t),
                shortcut("l", tr.key_language, t),
                right.clone(),
            ],
            gap,
        );
        if fits(left.width(), settings.width()) {
            return edges(left, settings, width);
        }
    }
    edges(left, right, width)
}

fn group(keys: impl IntoIterator<Item = Line<'static>>, gap: &'static str) -> Line<'static> {
    let mut line = Line::default();
    for key in keys {
        if !line.spans.is_empty() {
            line.spans.push(Span::raw(gap));
        }
        line.spans.extend(key.spans);
    }
    line
}

pub(super) fn render(frame: &mut Frame, area: Rect, view: &ScreenView, t: &Theme, tr: &StrTable) {
    if area.is_empty() {
        return;
    }
    let summary = &view.footer.summary;
    let row = |y| Rect::new(area.x, y, area.width, 1);
    let last = area.bottom() - 1;
    if area.height >= 2 && !summary.is_empty() {
        frame.render_widget(
            Line::styled(summary.as_str(), accent(t)).centered(),
            row(area.y),
        );
    }
    if area.height >= 3 || (area.height == 2 && summary.is_empty()) {
        frame.render_widget(divider(area.width, t), row(last - 1));
    }
    let inset = 2.min(area.width / 2);
    let controls = Rect::new(area.x + inset, last, area.width - 2 * inset, 1);
    let mut commands_area = controls;
    if area.height == 1 && !summary.is_empty() {
        let line = Line::styled(summary.as_str(), accent(t)).right_aligned();
        let reserved = u16::try_from(line.width() + 3).unwrap_or(u16::MAX);
        commands_area.width = controls.width.saturating_sub(reserved);
        frame.render_widget(line, controls);
    }
    frame.render_widget(bar(view, commands_area.width, t, tr), commands_area);
}
