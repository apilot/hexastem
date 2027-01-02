//! Общие режимы прогресса для одиночной записи и активной строки очереди.
use super::{
    accent, dim, filled, format_mmss, header, hint, icon, panel, spinner, stems_cell, theme,
    visible_tail, CurrentFileView, FileBadge, ProgressMode, ScreenView, StrTable, Theme,
    BADGE_WIDTH,
};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::Frame;

/// Сохраняем номер трека в начале и дату/расширение в конце.
fn track_name(name: &str, width: usize) -> String {
    if width < 4 || Span::raw(name).width() <= width {
        return visible_tail(name, width);
    }
    let mut used = 0;
    let mut end = 0;
    for (i, ch) in name.char_indices() {
        let next = i + ch.len_utf8();
        let cells = Span::raw(&name[i..next]).width();
        if used + cells > width / 2 {
            break;
        }
        used += cells;
        end = next;
    }
    format!(
        "{}{}",
        &name[..end],
        visible_tail(&name[end..], width - used)
    )
}

fn percentage(file: &CurrentFileView) -> String {
    match file.pct {
        None => spinner(file.phase).to_string(),
        Some(pct) => format!("{}{pct:.0}%", if file.estimated { "~" } else { "" }),
    }
}

/// Без измерения показываем движущуюся точку, не выдуманный процент.
fn timeline(file: &CurrentFileView, width: usize, t: &Theme) -> Line<'static> {
    if width == 0 {
        return Line::default();
    }
    let last = width - 1;
    let (position, passed) = match file.pct {
        Some(pct) => {
            let pos = (pct.clamp(0.0, 100.0) * last as f64 / 100.0).round() as usize;
            (pos, pos)
        }
        None => {
            let step = file.phase as usize % (2 * last.max(1));
            (last.saturating_sub(last.abs_diff(step)), 0)
        }
    };
    Line::from(vec![
        Span::styled("━".repeat(passed), accent(t)),
        Span::styled("─".repeat(position - passed), dim(t)),
        Span::styled("●", Style::new().fg(t.dup)),
        Span::styled("─".repeat(last - position), dim(t)),
    ])
}

/// Объединяем RMS соседних интервалов по энергии, а не по самому громкому пику.
fn levels(channel: &[f32], bars: usize) -> Vec<f32> {
    (0..bars)
        .map(|i| {
            let start = i * channel.len() / bars;
            let end = ((i + 1) * channel.len() / bars).max(start + 1);
            let bin = &channel[start..end];
            (bin.iter().map(|x| x * x).sum::<f32>() / bin.len() as f32).sqrt()
        })
        .collect()
}

pub(in crate::tui) fn graph_height(file: Option<&CurrentFileView>, mode: ProgressMode) -> u16 {
    let Some(file) = file else { return 0 };
    let data = &file.waveform.envelope;
    if mode == ProgressMode::Bar || data.left.is_empty() || data.right.is_empty() {
        1
    } else {
        5
    }
}

fn graph(frame: &mut Frame, area: Rect, file: &CurrentFileView, mode: ProgressMode, t: &Theme) {
    let bars = usize::from(area.width).div_ceil(2);
    let data = &file.waveform.envelope;
    let middle = area.height / 2;
    if middle == 0 || bars < 2 {
        frame.render_widget(
            timeline(file, area.width.into(), t),
            Rect::new(area.x, area.y + middle, area.width, 1),
        );
        return;
    }
    if mode == ProgressMode::Braille {
        braille(frame, area, file, t);
        return;
    }
    let left = levels(&data.left, bars);
    let right = levels(&data.right, bars);
    // Единый масштаб сохраняет баланс L/R. Нормализация только на экране.
    let max = left
        .iter()
        .chain(&right)
        .copied()
        .fold(f32::EPSILON, f32::max);
    let cursor = super::fill_columns(file.waveform.pct, bars);
    for row in 0..area.height {
        let channel = if row < middle { &left } else { &right };
        let depth = row.abs_diff(middle) * 2;
        let spans = channel.iter().enumerate().map(|(i, value)| {
            if i == cursor {
                return Span::styled("┃ ", Style::new().fg(t.dup));
            }
            let h = (value / max * f32::from(middle * 2)).round() as u16;
            let glyph = if row == middle && left[i].max(right[i]) == 0.0 {
                "· "
            } else if h >= depth {
                "█ "
            } else if h + 1 == depth {
                if row < middle {
                    "▄ "
                } else {
                    "▀ "
                }
            } else {
                "  "
            };
            Span::styled(glyph, if i < cursor { filled(t) } else { dim(t) })
        });
        frame.render_widget(
            Line::from(spans.collect::<Vec<_>>()),
            Rect::new(area.x, area.y + row, area.width, 1),
        );
    }
}

fn braille(frame: &mut Frame, area: Rect, file: &CurrentFileView, t: &Theme) {
    // Тихие записи тоже занимают высоту графика. Масштаб общий для L и R.
    let data = &file.waveform.envelope;
    let peak = data
        .left
        .iter()
        .chain(&data.right)
        .copied()
        .fold(f32::EPSILON, f32::max);
    frame.render_widget(
        super::envelope_canvas(&file.waveform, t, area, peak.recip()),
        area,
    );
    let cursor = super::fill_columns(file.waveform.pct, area.width.into()) as u16;
    if cursor < area.width {
        for y in area.y..area.bottom() {
            frame.render_widget(
                Span::styled("┃", Style::new().fg(t.dup)),
                Rect::new(area.x + cursor, y, 1, 1),
            );
        }
    }
}

pub(super) fn solo(
    frame: &mut Frame,
    area: Rect,
    file: &CurrentFileView,
    mode: ProgressMode,
    t: &Theme,
    tr: &StrTable,
) {
    let title = format!(" {}{} ", icon("\u{f001}  "), tr.processing);
    let block = panel("", t).title(Line::styled(title, header(t)).left_aligned());
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.is_empty() {
        return;
    }
    let row = |y| Rect::new(inner.x, y, inner.width, 1);
    let name = track_name(&file.name, inner.width.into());
    frame.render_widget(
        Line::styled(name, Style::new().add_modifier(Modifier::BOLD)),
        row(inner.y),
    );
    let height = graph_height(Some(file), mode).min(match inner.height {
        7.. => 5,
        5.. => 3,
        _ => 1,
    });
    let track = Rect::new(
        inner.x,
        inner.y + (inner.height - height) / 2,
        inner.width,
        height,
    );
    graph(frame, track, file, mode, t);
    let status = Line::from(vec![
        Span::styled(format!("▶  {}   ", file.stage), header(t)),
        Span::styled(
            percentage(file),
            Style::new().fg(t.dup).add_modifier(Modifier::BOLD),
        ),
    ]);
    let mut time = format!("{}  {}", tr.stage_time, format_mmss(file.stage_elapsed));
    // Время этапа не равно длительности аудио. Не прогнозируем по первому чанку.
    if let Some(pct) = file.pct.filter(|p| (5.0..99.5).contains(p)) {
        if file.stage == tr.stage_separate && file.stage_elapsed >= 15.0 && !file.estimated {
            let eta = file.stage_elapsed * (100.0 - pct) / pct;
            time.push_str(&format!("   {} ≈ {}", tr.wf_left, format_mmss(eta)));
        }
    }
    let bottom = row(inner.bottom() - 1);
    if status.width() + time.chars().count() + 1 < inner.width.into() {
        frame.render_widget(Line::styled(time, hint(t)).right_aligned(), bottom);
    }
    frame.render_widget(status, bottom);
}

/// Индекс файла для каждой видимой строки, включая строки графика.
/// При ручной прокрутке за границы окна закрепляем активный файл сверху.
pub(in crate::tui) fn queue_rows(
    area: Rect,
    count: usize,
    selected: usize,
    active: Option<usize>,
    graph_rows: u16,
) -> Vec<usize> {
    let height = usize::from(area.height.saturating_sub(3));
    let extra = usize::from(graph_rows);
    let capacity = height.saturating_sub(extra);
    let start = (selected + 1).saturating_sub(capacity);
    let mut indices = Vec::with_capacity(height);
    if let Some(i) = active.filter(|i| !(start..start + capacity).contains(i)) {
        indices.resize(1 + extra, i);
    }
    let available = capacity.saturating_sub(usize::from(!indices.is_empty()));
    let first = (selected + 1).saturating_sub(available);
    for i in first..count.min(first + available) {
        indices.push(i);
        if Some(i) == active {
            indices.resize(indices.len() + extra, i);
        }
    }
    indices.truncate(height);
    indices
}

pub(super) fn queue(frame: &mut Frame, area: Rect, view: &ScreenView, t: &Theme, tr: &StrTable) {
    let active = view
        .current
        .as_ref()
        .and_then(|current| view.files.iter().position(|f| f.name == current.name));
    let graph_rows = graph_height(view.current.as_ref(), view.progress_mode);
    let rows = queue_rows(
        area,
        view.files.len(),
        view.selected.unwrap_or_default(),
        active,
        graph_rows,
    );
    let title = format!(" {}{} ", icon("\u{f15b}  "), tr.files_title.trim());
    let block = panel("", t).title(Line::styled(title, header(t)).left_aligned());
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width < 48 || inner.height < 2 {
        return;
    }
    let name = inner.x + BADGE_WIDTH + 4;
    let stems = inner.right() - 6;
    let running = view.footer.state == super::State::Running;
    let stage = if running { stems - 20 } else { stems };
    let cell = |x, end, y| Rect::new(x, y, end - x, 1);
    for (x, label) in [
        (inner.x + 2, tr.th_st),
        (name, tr.th_file),
        (stage, if running { tr.th_stage } else { "" }),
        (stems, tr.th_stems),
    ] {
        frame.render_widget(
            Span::styled(label, header(t)),
            cell(x, inner.right(), inner.y),
        );
    }
    let mut next = inner.y + 1;
    for group in rows.chunk_by(|a, b| a == b) {
        let i = group[0];
        let y = next;
        next += group.len() as u16;
        let file = &view.files[i];
        if group.len() > 1 {
            if let Some(current) = &view.current {
                let track = Rect {
                    height: group.len() as u16 - 1,
                    ..cell(name, inner.right() - 16, y + 1)
                };
                graph(frame, track, current, view.progress_mode, t);
                let info = Line::from(vec![
                    Span::styled(
                        percentage(current),
                        Style::new().fg(t.dup).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(format!("  {}", format_mmss(current.stage_elapsed)), hint(t)),
                ]);
                frame.render_widget(
                    info.right_aligned(),
                    cell(track.right(), inner.right(), track.y + track.height / 2),
                );
            }
        }
        if view.selected == Some(i) {
            frame.render_widget(
                Line::raw("▸").style(Style::new().bg(theme::surface(t))),
                cell(inner.x, inner.right(), y),
            );
        }
        let (badge, style) = if file.badge == FileBadge::Run && Some(i) != active {
            (format!("○ {}", tr.stage_queued), hint(t))
        } else {
            (file.badge.cell(tr), file.badge.style(t))
        };
        frame.render_widget(Span::styled(badge, style), cell(inner.x + 2, name - 1, y));
        let slot = cell(name, stage - 2, y);
        frame.render_widget(Span::raw(track_name(&file.name, slot.width.into())), slot);
        if Some(i) == active {
            frame.render_widget(
                Span::styled(&file.stage, accent(t)),
                cell(stage, stems - 1, y),
            );
        }
        frame.render_widget(
            Span::raw(stems_cell(file.stems_done, tr)),
            cell(stems, inner.right(), y),
        );
    }
}
