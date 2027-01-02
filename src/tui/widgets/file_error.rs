//! Просмотр ошибки без переключения в общий журнал.
use super::{commands, error, header, modal_area, modal_frame, word_wrap, StrTable, Theme};
use crossterm::event::KeyCode;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

// Даже в 80×24 оставляем видимыми шапку и вкладки. При изменении размера
// строки не переносятся заново и позиция чтения не меняется.
const WIDTH: u16 = 78;
const PAGE: usize = 12;

#[derive(Debug)]
pub(in crate::tui) struct FileErrorDialog {
    lines: Vec<String>,
    name_lines: usize,
    offset: usize,
}

impl FileErrorDialog {
    pub(in crate::tui) fn new(name: &str, message: &str, tr: &StrTable) -> Self {
        let mut lines = wrapped(name);
        let name_lines = lines.len();
        lines.push(String::new());
        lines.extend(wrapped(if message.trim().is_empty() {
            tr.file_error_missing
        } else {
            message
        }));
        Self {
            lines,
            name_lines,
            offset: 0,
        }
    }

    pub(in crate::tui) fn navigate(&mut self, key: KeyCode) {
        let last = self.lines.len().saturating_sub(PAGE);
        self.offset = match key {
            KeyCode::Up | KeyCode::Char('k') => self.offset.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => (self.offset + 1).min(last),
            KeyCode::PageUp => self.offset.saturating_sub(PAGE),
            KeyCode::PageDown => (self.offset + PAGE).min(last),
            KeyCode::Home => 0,
            KeyCode::End => last,
            _ => self.offset,
        };
    }

    pub(in crate::tui) fn render(&self, frame: &mut Frame, area: Rect, t: &Theme, tr: &StrTable) {
        let end = (self.offset + PAGE).min(self.lines.len());
        let popup = modal_area(area, WIDTH, (end - self.offset) as u16 + 6);
        let inner = modal_frame(frame, popup, tr.file_error_title, " \u{f071} ", t);
        let mut body = vec![Line::default()];
        for i in self.offset..end {
            let style = if i < self.name_lines {
                header(t)
            } else {
                error(t)
            };
            body.push(Line::styled(self.lines[i].as_str(), style));
        }
        body.push(Line::default());
        body.push(commands::divider(inner.width, t));
        let scroll = if self.lines.len() > PAGE {
            let label = format!(
                "{}  {}–{}/{}",
                tr.key_scroll,
                self.offset + 1,
                end,
                self.lines.len()
            );
            commands::shortcut("↑ ↓  PgUp/PgDn", &label, t)
        } else {
            Line::default()
        };
        let close = commands::shortcut("Esc", tr.sysinstall_close_hint, t);
        body.push(commands::edges(scroll, close, inner.width));
        frame.render_widget(Paragraph::new(body), inner);
    }
}

fn wrapped(text: &str) -> Vec<String> {
    let width = usize::from(WIDTH - 6); // рамка и поля modal_frame
    let mut rows = Vec::new();
    for line in text.lines() {
        let line = line.replace(char::is_control, " ");
        if line.trim().is_empty() {
            rows.push(String::new());
        }
        for row in word_wrap(&line, width) {
            // word_wrap считает символы, а широким символам нужны две ячейки.
            let mut start = 0;
            let mut used = 0;
            for (i, ch) in row.char_indices() {
                let cells = Span::raw(&row[i..i + ch.len_utf8()]).width();
                if used + cells > width {
                    rows.push(row[start..i].to_string());
                    start = i;
                    used = 0;
                }
                used += cells;
            }
            rows.push(row[start..].to_string());
        }
    }
    rows
}
