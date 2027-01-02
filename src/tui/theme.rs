//! Темы оформления TUI: системная палитра Noctalia/kitty и 10 встроенных.
//!
//! Состав слотов выведен из фактического использования цветов рендерами
//! (задача T2): хардкод `Color::*` в `widgets.rs`/`popup.rs` запрещён —
//! весь цвет берётся из активной [`Theme`].
//!
//! Источник каждой палитры указан в комментарии к ней.

use std::fs;

use ratatui::style::Color;

use crate::tui::persist::TuiSettings;

/// Семантические слоты темы оформления.
///
/// Роли (состав выведен из фактического использования цветов):
/// - `bg`/`fg` — фон/передний план всего экрана (`Color::Reset` — «как в терминале»);
/// - `dim` — приглушённый текст, пустые бары, вторичные подписи;
/// - `hint` — подсказки клавиш (footer, help, popup);
/// - `accent` — акцент: заголовки, выбранная вкладка, сводка, подпись волны;
/// - `highlight` — заполненные бары, активные элементы (прежний «жёлтый» fill);
/// - `ok`/`warn`/`err` — семантика статусов;
/// - `border`/`border_dim` — рамки панелей и приглушённые рамки;
/// - `selection` — выделенная строка (рисуется с `REVERSED`);
/// - `dup` — бейдж «дубликат».
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Theme {
    /// ASCII-идентификатор для `tui.toml` (`theme = "..."`).
    pub name: &'static str,
    pub bg: Color,
    pub fg: Color,
    pub dim: Color,
    pub hint: Color,
    pub accent: Color,
    pub highlight: Color,
    pub ok: Color,
    pub warn: Color,
    pub err: Color,
    pub border: Color,
    pub border_dim: Color,
    pub selection: Color,
    pub dup: Color,
}

/// Дефолт: прозрачные роли поверх палитры терминала — вписывается в любой
/// терминал и сохраняет прежний вид TUI.
pub static TERMINAL_DEFAULT: Theme = Theme {
    name: "terminal-default",
    bg: Color::Reset,
    fg: Color::Reset,
    dim: Color::DarkGray,
    hint: Color::Gray,
    accent: Color::Cyan,
    highlight: Color::Yellow,
    ok: Color::Green,
    warn: Color::Yellow,
    err: Color::Red,
    border: Color::Reset,
    border_dim: Color::DarkGray,
    selection: Color::Reset,
    dup: Color::Magenta,
};

/// Catppuccin Mocha — <https://github.com/catppuccin/catppuccin>.
pub static CATPPUCCIN_MOCHA: Theme = Theme {
    name: "catppuccin-mocha",
    bg: Color::Rgb(0x1e, 0x1e, 0x2e),         // base
    fg: Color::Rgb(0xcd, 0xd6, 0xf4),         // text
    dim: Color::Rgb(0x6c, 0x70, 0x86),        // overlay0
    hint: Color::Rgb(0x93, 0x99, 0xb2),       // overlay1
    accent: Color::Rgb(0x94, 0xe2, 0xd5),     // teal
    highlight: Color::Rgb(0xf9, 0xe2, 0xaf),  // yellow
    ok: Color::Rgb(0xa6, 0xe3, 0xa1),         // green
    warn: Color::Rgb(0xfa, 0xb3, 0x87),       // peach
    err: Color::Rgb(0xf3, 0x8b, 0xa8),        // red
    border: Color::Rgb(0x45, 0x47, 0x5a),     // surface1
    border_dim: Color::Rgb(0x31, 0x32, 0x44), // surface0
    selection: Color::Rgb(0x89, 0xb4, 0xfa),  // blue
    dup: Color::Rgb(0xf5, 0xc2, 0xe7),        // pink
};

/// Tokyo Night (night) — <https://github.com/folke/tokyonight.nvim>.
pub static TOKYO_NIGHT: Theme = Theme {
    name: "tokyo-night",
    bg: Color::Rgb(0x1a, 0x1b, 0x26),
    fg: Color::Rgb(0xc0, 0xca, 0xf5),
    dim: Color::Rgb(0x56, 0x5f, 0x89),       // comment
    hint: Color::Rgb(0xa9, 0xb1, 0xd6),      // fg_dark
    accent: Color::Rgb(0x7d, 0xcf, 0xff),    // cyan
    highlight: Color::Rgb(0xe0, 0xaf, 0x68), // yellow
    ok: Color::Rgb(0x9e, 0xce, 0x6a),        // green
    warn: Color::Rgb(0xff, 0x9e, 0x64),      // orange
    err: Color::Rgb(0xf7, 0x76, 0x8e),       // red
    border: Color::Rgb(0x29, 0x2e, 0x42),
    border_dim: Color::Rgb(0x1f, 0x23, 0x35),
    selection: Color::Rgb(0x7a, 0xa2, 0xf7), // blue
    dup: Color::Rgb(0xbb, 0x9a, 0xf7),       // purple
};

/// Dracula — <https://draculatheme.com>.
pub static DRACULA: Theme = Theme {
    name: "dracula",
    bg: Color::Rgb(0x28, 0x2a, 0x36),         // background
    fg: Color::Rgb(0xf8, 0xf8, 0xf2),         // foreground
    dim: Color::Rgb(0x62, 0x72, 0xa4),        // comment
    hint: Color::Rgb(0x62, 0x72, 0xa4),       // comment
    accent: Color::Rgb(0x8b, 0xe9, 0xfd),     // cyan
    highlight: Color::Rgb(0xf1, 0xfa, 0x8c),  // yellow
    ok: Color::Rgb(0x50, 0xfa, 0x7b),         // green
    warn: Color::Rgb(0xff, 0xb8, 0x6c),       // orange
    err: Color::Rgb(0xff, 0x55, 0x55),        // red
    border: Color::Rgb(0x44, 0x47, 0x5a),     // selection (line)
    border_dim: Color::Rgb(0x21, 0x22, 0x2c), // background darker
    selection: Color::Rgb(0xbd, 0x93, 0xf9),  // purple
    dup: Color::Rgb(0xff, 0x79, 0xc6),        // pink
};

/// Nord — <https://nordtheme.com>.
pub static NORD: Theme = Theme {
    name: "nord",
    bg: Color::Rgb(0x2e, 0x34, 0x40),         // nord0
    fg: Color::Rgb(0xec, 0xef, 0xf4),         // nord6
    dim: Color::Rgb(0x4c, 0x56, 0x6a),        // nord3
    hint: Color::Rgb(0xd8, 0xde, 0xe9),       // nord4
    accent: Color::Rgb(0x88, 0xc0, 0xd0),     // nord8 (frost)
    highlight: Color::Rgb(0xeb, 0xcb, 0x8b),  // nord13
    ok: Color::Rgb(0xa3, 0xbe, 0x8c),         // nord14
    warn: Color::Rgb(0xd0, 0x87, 0x70),       // nord12
    err: Color::Rgb(0xbf, 0x61, 0x6a),        // nord11
    border: Color::Rgb(0x43, 0x4c, 0x5e),     // nord1
    border_dim: Color::Rgb(0x3b, 0x42, 0x52), // nord1 dark
    selection: Color::Rgb(0x5e, 0x81, 0xac),  // nord10
    dup: Color::Rgb(0xb4, 0x8e, 0xad),        // nord15
};

/// Gruvbox dark — <https://github.com/morhetz/gruvbox>.
pub static GRUVBOX_DARK: Theme = Theme {
    name: "gruvbox-dark",
    bg: Color::Rgb(0x28, 0x28, 0x28),         // bg0
    fg: Color::Rgb(0xeb, 0xdb, 0xb2),         // fg1
    dim: Color::Rgb(0x92, 0x83, 0x74),        // gray
    hint: Color::Rgb(0xa8, 0x99, 0x84),       // fg4
    accent: Color::Rgb(0x8e, 0xc0, 0x7c),     // aqua
    highlight: Color::Rgb(0xfa, 0xbd, 0x2f),  // yellow
    ok: Color::Rgb(0xb8, 0xbb, 0x26),         // green
    warn: Color::Rgb(0xfe, 0x80, 0x19),       // orange
    err: Color::Rgb(0xfb, 0x49, 0x34),        // red
    border: Color::Rgb(0x50, 0x49, 0x45),     // bg2
    border_dim: Color::Rgb(0x3c, 0x38, 0x36), // bg1
    selection: Color::Rgb(0x45, 0x85, 0x88),  // blue
    dup: Color::Rgb(0xd3, 0x86, 0x9b),        // purple
};

/// Solarized Dark — <https://ethanschoonover.com/solarized>.
pub static SOLARIZED_DARK: Theme = Theme {
    name: "solarized-dark",
    bg: Color::Rgb(0x00, 0x2b, 0x36),        // base03
    fg: Color::Rgb(0x83, 0x94, 0x96),        // base00
    dim: Color::Rgb(0x58, 0x6e, 0x75),       // base01
    hint: Color::Rgb(0x65, 0x7b, 0x83),      // base02
    accent: Color::Rgb(0x2a, 0xa1, 0x98),    // cyan
    highlight: Color::Rgb(0xb5, 0x89, 0x00), // yellow
    ok: Color::Rgb(0x85, 0x99, 0x00),        // green
    warn: Color::Rgb(0xcb, 0x4b, 0x16),      // orange
    err: Color::Rgb(0xdc, 0x32, 0x2f),       // red
    border: Color::Rgb(0x07, 0x36, 0x42),    // base02
    border_dim: Color::Rgb(0x07, 0x36, 0x42),
    selection: Color::Rgb(0x26, 0x8b, 0xd2), // blue
    dup: Color::Rgb(0xd3, 0x36, 0x82),       // magenta
};

/// One Dark (Atom) — <https://github.com/atom/one-dark-syntax>.
pub static ONE_DARK: Theme = Theme {
    name: "one-dark",
    bg: Color::Rgb(0x28, 0x2c, 0x34),
    fg: Color::Rgb(0xab, 0xb2, 0xbf),
    dim: Color::Rgb(0x5c, 0x63, 0x70),       // comment
    hint: Color::Rgb(0x7f, 0x84, 0x8e),      // fg darker
    accent: Color::Rgb(0x56, 0xb6, 0xc2),    // cyan
    highlight: Color::Rgb(0xe5, 0xc0, 0x7b), // yellow
    ok: Color::Rgb(0x98, 0xc3, 0x79),        // green
    warn: Color::Rgb(0xd1, 0x9a, 0x66),      // orange
    err: Color::Rgb(0xe0, 0x6c, 0x75),       // red
    border: Color::Rgb(0x3e, 0x44, 0x51),
    border_dim: Color::Rgb(0x21, 0x25, 0x2b),
    selection: Color::Rgb(0x61, 0xaf, 0xef), // blue
    dup: Color::Rgb(0xc6, 0x78, 0xdd),       // purple
};

/// Rosé Pine (main) — <https://rosepinetheme.com>.
pub static ROSE_PINE: Theme = Theme {
    name: "rose-pine",
    bg: Color::Rgb(0x19, 0x17, 0x24),         // base
    fg: Color::Rgb(0xe0, 0xde, 0xf4),         // text
    dim: Color::Rgb(0x6e, 0x6a, 0x86),        // muted
    hint: Color::Rgb(0x90, 0x8c, 0xaa),       // subtle
    accent: Color::Rgb(0x9c, 0xcf, 0xd8),     // foam
    highlight: Color::Rgb(0xeb, 0xbc, 0xba),  // rose
    ok: Color::Rgb(0x31, 0x74, 0x8f),         // pine
    warn: Color::Rgb(0xf6, 0xc1, 0x77),       // gold
    err: Color::Rgb(0xeb, 0x6f, 0x92),        // love
    border: Color::Rgb(0x26, 0x23, 0x3a),     // overlay
    border_dim: Color::Rgb(0x1f, 0x1d, 0x2e), // highlightMed
    selection: Color::Rgb(0x9c, 0xcf, 0xd8),  // foam
    dup: Color::Rgb(0xc4, 0xa7, 0xe7),        // iris
};

/// Everforest (dark medium) — <https://github.com/sainnhe/everforest>.
pub static EVERFOREST: Theme = Theme {
    name: "everforest",
    bg: Color::Rgb(0x2d, 0x35, 0x3b),         // bg0
    fg: Color::Rgb(0xd3, 0xc6, 0xaa),         // fg
    dim: Color::Rgb(0x7a, 0x84, 0x78),        // grey0
    hint: Color::Rgb(0x9d, 0xa9, 0xa0),       // grey2
    accent: Color::Rgb(0x83, 0xc0, 0x92),     // aqua
    highlight: Color::Rgb(0xdb, 0xbc, 0x7f),  // yellow
    ok: Color::Rgb(0xa7, 0xc0, 0x80),         // green
    warn: Color::Rgb(0xe6, 0x98, 0x75),       // orange
    err: Color::Rgb(0xe6, 0x7e, 0x80),        // red
    border: Color::Rgb(0x41, 0x4b, 0x50),     // bg3
    border_dim: Color::Rgb(0x34, 0x3f, 0x44), // bg1
    selection: Color::Rgb(0x7f, 0xbb, 0xb3),  // blue
    dup: Color::Rgb(0xd6, 0x99, 0xb6),        // purple
};

/// Встроенные темы. Последняя позиция в цикле — динамическая система.
pub static ALL: [&Theme; 10] = [
    &TERMINAL_DEFAULT,
    &CATPPUCCIN_MOCHA,
    &TOKYO_NIGHT,
    &DRACULA,
    &NORD,
    &GRUVBOX_DARK,
    &SOLARIZED_DARK,
    &ONE_DARK,
    &ROSE_PINE,
    &EVERFOREST,
];

/// Тема по ASCII-имени (из `tui.toml`); неизвестное имя → `None`.
pub fn by_name(name: &str) -> Option<&'static Theme> {
    ALL.into_iter().find(|t| t.name == name)
}

pub const SYSTEM_INDEX: usize = ALL.len();

pub fn index_of(name: &str) -> Option<usize> {
    if name == "system" {
        return Some(SYSTEM_INDEX);
    }
    ALL.iter().position(|t| t.name == name)
}

/// Системные файлы читаются при старте и выборе темы, не при перерисовке.
pub fn at_index(index: usize) -> Theme {
    if index == SYSTEM_INDEX {
        let base = kitty_theme().unwrap_or(TERMINAL_DEFAULT);
        let palette = std::env::home_dir()
            .and_then(|home| fs::read_to_string(home.join(".config/noctalia/colors.json")).ok())
            .and_then(|text| from_noctalia(&text, base))
            .unwrap_or(base);
        return Theme {
            name: "system",
            ..palette
        };
    }
    *ALL[index]
}

/// Старые версии сохраняли вычисленное имя `kitty` вместо автоматического режима.
pub fn resolve_initial(settings: &TuiSettings) -> Theme {
    match settings.theme.as_deref() {
        None | Some("system" | "kitty") => at_index(SYSTEM_INDEX),
        Some(name) => by_name(name).copied().unwrap_or(TERMINAL_DEFAULT),
    }
}

fn from_noctalia(text: &str, base: Theme) -> Option<Theme> {
    let colors: serde_json::Value = serde_json::from_str(text).ok()?;
    let color = |key: &str| parse_hex(colors.get(key)?.as_str()?);
    Some(Theme {
        bg: color("mSurface")?,
        fg: color("mOnSurface")?,
        accent: color("mPrimary")?,
        hint: color("mOnSurfaceVariant")?,
        highlight: color("mTertiary")?,
        selection: color("mHover")?,
        dup: color("mSecondary")?,
        err: color("mError")?,
        border: color("mOutline")?,
        border_dim: color("mSurfaceVariant")?,
        ..base
    })
}

/// Подложка выделения: в ANSI-режиме не предполагаем цвет фона терминала.
pub(crate) fn surface(t: &Theme) -> Color {
    if t.bg == Color::Reset {
        t.bg
    } else {
        t.border_dim
    }
}

/// Тема из `~/.config/kitty/current-theme.conf`; нет файла или он не
/// распарсился → `None`.
pub fn kitty_theme() -> Option<Theme> {
    let home = std::env::home_dir()?;
    let text = fs::read_to_string(home.join(".config/kitty/current-theme.conf")).ok()?;
    theme_from_kitty(&text)
}

/// Чистый парсер конфига kitty (`color0  #1d2021`, `foreground #fbf1f7`).
///
/// Без `foreground`/`background` тема «не распарсилась» → `None`;
/// отсутствующие ANSI-слоты падают в базовую 16-цветную палитру.
pub fn theme_from_kitty(src: &str) -> Option<Theme> {
    let mut ansi = [const { None }; 16];
    let mut fg = None;
    let mut bg = None;
    for line in src.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(key), Some(value)) = (parts.next(), parts.next()) else {
            continue;
        };
        match key {
            "foreground" => fg = parse_hex(value).or(fg),
            "background" => bg = parse_hex(value).or(bg),
            _ => {
                if let Some(i @ 0..=15) = key
                    .strip_prefix("color")
                    .and_then(|n| n.parse::<usize>().ok())
                {
                    if let Some(c) = parse_hex(value) {
                        ansi[i] = Some(c);
                    }
                }
            }
        }
    }
    let fg = fg?;
    let bg = bg?;
    let slot = |i: usize| ansi[i].unwrap_or(BASE_ANSI[i]);
    Some(Theme {
        name: "kitty",
        bg,
        fg,
        dim: slot(8),
        hint: slot(7),
        accent: slot(6),
        highlight: slot(11),
        ok: slot(2),
        warn: slot(3),
        err: slot(1),
        border: fg,
        border_dim: slot(8),
        selection: slot(6),
        dup: slot(5),
    })
}

/// `#rrggbb` → `Color::Rgb`.
fn parse_hex(value: &str) -> Option<Color> {
    let hex = value.strip_prefix('#')?;
    if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let channel = |range: std::ops::Range<usize>| u8::from_str_radix(&hex[range], 16).ok();
    Some(Color::Rgb(channel(0..2)?, channel(2..4)?, channel(4..6)?))
}

/// Базовая ANSI-16 палитра: слоты kitty-файла, которых нет, падают в неё.
static BASE_ANSI: [Color; 16] = [
    Color::Black,
    Color::Red,
    Color::Green,
    Color::Yellow,
    Color::Blue,
    Color::Magenta,
    Color::Cyan,
    Color::Gray,
    Color::DarkGray,
    Color::LightRed,
    Color::LightGreen,
    Color::LightYellow,
    Color::LightBlue,
    Color::LightMagenta,
    Color::LightCyan,
    Color::White,
];

/// Приблизительный RGB именованного цвета (для смешивания градиента).
/// `Reset`/`Indexed` — нейтральный серый: точный цвет неизвестен.
pub fn rgb_of(color: Color) -> [u8; 3] {
    match color {
        Color::Rgb(r, g, b) => [r, g, b],
        Color::Black => [0, 0, 0],
        Color::Red => [205, 0, 0],
        Color::Green => [0, 205, 0],
        Color::Yellow => [205, 205, 0],
        Color::Blue => [0, 0, 238],
        Color::Magenta => [205, 0, 205],
        Color::Cyan => [0, 205, 205],
        Color::Gray => [229, 229, 229],
        Color::DarkGray => [127, 127, 127],
        Color::LightRed => [255, 95, 95],
        Color::LightGreen => [95, 255, 95],
        Color::LightYellow => [255, 255, 95],
        Color::LightBlue => [95, 175, 255],
        Color::LightMagenta => [255, 95, 255],
        Color::LightCyan => [95, 255, 255],
        Color::White => [255, 255, 255],
        Color::Reset | Color::Indexed(_) => [128, 128, 128],
    }
}

/// Серый трейс конверта: цвет темы, амплитуда не влияет.
pub fn gray_color(t: &Theme, _amplitude: f32) -> Color {
    t.dim
}

/// Цвет амплитуды волны: плавный градиент ok → warn → err по RGB
/// (0.0..0.5 — микс ok/warn, 0.5..1.0 — warn/err).
pub fn amplitude_color(t: &Theme, amplitude: f32) -> Color {
    let a = amplitude.clamp(0.0, 1.0);
    let (from, to, frac) = if a <= 0.5 {
        (rgb_of(t.ok), rgb_of(t.warn), a / 0.5)
    } else {
        (rgb_of(t.warn), rgb_of(t.err), (a - 0.5) / 0.5)
    };
    let mix = |i: usize| {
        (f32::from(from[i]) + (f32::from(to[i]) - f32::from(from[i])) * frac).round() as u8
    };
    Color::Rgb(mix(0), mix(1), mix(2))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_theme() -> Theme {
        Theme {
            name: "fixture",
            bg: Color::Reset,
            fg: Color::Reset,
            dim: Color::DarkGray,
            hint: Color::Gray,
            accent: Color::Cyan,
            highlight: Color::Yellow,
            ok: Color::Rgb(0, 192, 0),
            warn: Color::Rgb(192, 192, 0),
            err: Color::Rgb(192, 0, 0),
            border: Color::Reset,
            border_dim: Color::DarkGray,
            selection: Color::Reset,
            dup: Color::Magenta,
        }
    }

    #[test]
    fn registry_contains_ten_unique_ascii_themes() {
        assert_eq!(ALL.len(), 10);
        for (i, t) in ALL.iter().enumerate() {
            assert!(!t.name.is_empty());
            assert!(t
                .name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-'));
            assert_eq!(index_of(t.name), Some(i), "index_of({})", t.name);
            assert_eq!(by_name(t.name).map(|x| x.name), Some(t.name));
        }
        let names: Vec<_> = ALL.iter().map(|t| t.name).collect();
        assert_eq!(
            names.len(),
            names.iter().collect::<std::collections::HashSet<_>>().len()
        );
    }

    #[test]
    fn every_theme_fills_semantic_slots() {
        for t in ALL {
            // Ролевые слоты всегда конкретные (Reset не имеет смысла).
            for slot in [
                t.dim,
                t.hint,
                t.accent,
                t.highlight,
                t.ok,
                t.warn,
                t.err,
                t.dup,
            ] {
                assert_ne!(slot, Color::Reset, "сброс в ролевом слоте {}", t.name);
            }
            // bg/fg/border/border_dim/selection — Reset только у terminal-default.
            let plain = [t.bg, t.fg, t.border, t.border_dim, t.selection];
            if t.name == TERMINAL_DEFAULT.name {
                assert!(plain.contains(&Color::Reset));
            } else {
                for slot in plain {
                    assert_ne!(slot, Color::Reset, "сброс в слоте темы {}", t.name);
                }
            }
        }
    }

    #[test]
    fn resolve_initial_prefers_preset_and_falls_back() {
        let settings = TuiSettings {
            theme: Some("nord".into()),
            ..TuiSettings::default()
        };
        assert_eq!(resolve_initial(&settings), NORD);

        let bogus = TuiSettings {
            theme: Some("no-such-theme".into()),
            ..TuiSettings::default()
        };
        assert_eq!(resolve_initial(&bogus), TERMINAL_DEFAULT);
    }

    const KITTY_FIXTURE: &str = "\
foreground #c0caf5
background #1a1b26
color0  #15161e
color1  #f7768e
color2  #9ece6a
color3  #e0af68
color4  #7aa2f7
color5  #bb9af7
color6  #7dcfff
color7  #a9b1d6
color8  #414868
color9  #ff7a93
color10 #b9f27c
color11 #ff9e64
color12 #7da6ff
color13 #bb9af7
color14 #0db9d7
color15 #c0caf5
";

    #[test]
    fn system_palette_maps_semantic_roles_and_rejects_broken_input() {
        let json = r##"{"mSurface":"#1e1e2e","mOnSurface":"#cdd6f4","mPrimary":"#b4befe",
            "mOnSurfaceVariant":"#a3b4eb","mTertiary":"#c6a0f6","mHover":"#c6a0f6",
            "mSecondary":"#f5bde6","mError":"#f38ba8","mOutline":"#4c4f69","mSurfaceVariant":"#313244"}"##;
        let t = from_noctalia(json, CATPPUCCIN_MOCHA).unwrap();
        assert_eq!(t.accent, Color::Rgb(180, 190, 254));
        assert_eq!(surface(&t), Color::Rgb(49, 50, 68));
        assert_eq!(t.ok, CATPPUCCIN_MOCHA.ok);
        assert!(from_noctalia("{}", NORD).is_none());
        assert!(from_noctalia(&json.replace("#b4befe", "bad"), NORD).is_none());
        assert_eq!(index_of(at_index(SYSTEM_INDEX).name), Some(SYSTEM_INDEX));
    }

    #[test]
    fn kitty_parser_reads_full_palette() {
        let t = theme_from_kitty(KITTY_FIXTURE).expect("полный fixture парсится");
        assert_eq!(t.name, "kitty");
        assert_eq!(t.bg, Color::Rgb(0x1a, 0x1b, 0x26));
        assert_eq!(t.fg, Color::Rgb(0xc0, 0xca, 0xf5));
        assert_eq!(t.dim, Color::Rgb(0x41, 0x48, 0x68));
        assert_eq!(t.hint, Color::Rgb(0xa9, 0xb1, 0xd6));
        assert_eq!(t.accent, Color::Rgb(0x7d, 0xcf, 0xff));
        assert_eq!(t.highlight, Color::Rgb(0xff, 0x9e, 0x64));
        assert_eq!(t.ok, Color::Rgb(0x9e, 0xce, 0x6a));
        assert_eq!(t.warn, Color::Rgb(0xe0, 0xaf, 0x68));
        assert_eq!(t.err, Color::Rgb(0xf7, 0x76, 0x8e));
        assert_eq!(t.border, t.fg);
        assert_eq!(t.border_dim, t.dim);
        assert_eq!(t.selection, t.accent);
        assert_eq!(t.dup, Color::Rgb(0xbb, 0x9a, 0xf7));
    }

    #[test]
    fn kitty_parser_requires_foreground_and_background() {
        assert_eq!(theme_from_kitty("color0 #101010\n"), None);
        assert_eq!(theme_from_kitty("foreground #ffffff\n"), None);
        assert_eq!(theme_from_kitty("background #000000\n"), None);
        assert_eq!(theme_from_kitty(""), None);
    }

    #[test]
    fn kitty_parser_falls_back_to_base_ansi() {
        let t = theme_from_kitty("foreground #ffffff\nbackground #000000\n")
            .expect("минимальный fixture");
        assert_eq!(t.ok, BASE_ANSI[2]);
        assert_eq!(t.err, BASE_ANSI[1]);
        assert_eq!(t.warn, BASE_ANSI[3]);
        assert_eq!(t.dup, BASE_ANSI[5]);
    }

    #[test]
    fn kitty_parser_tolerates_comments_and_garbage() {
        let src = "\
# комментарий
   color1 #ff0000
color1zz #ffffff
notacolor
foreground #eeeeee
background
color2 bad
color3 #00ff00
background #111111
";
        let t = theme_from_kitty(src).expect("fg/bg найдены");
        assert_eq!(t.err, Color::Rgb(0xff, 0x00, 0x00));
        assert_eq!(t.warn, Color::Rgb(0x00, 0xff, 0x00), "color3 распарсен");
        assert_eq!(t.ok, BASE_ANSI[2], "color2 'bad' — fallback в базу");
        assert_eq!(t.bg, Color::Rgb(0x11, 0x11, 0x11));
        assert_eq!(t.fg, Color::Rgb(0xee, 0xee, 0xee));
    }

    #[test]
    fn parse_hex_rejects_malformed_values() {
        assert_eq!(parse_hex(""), None);
        assert_eq!(parse_hex("fff"), None);
        assert_eq!(parse_hex("#fff"), None);
        assert_eq!(parse_hex("#gggggg"), None);
        assert_eq!(parse_hex("#12345"), None);
        assert_eq!(parse_hex("#1234567"), None);
        assert_eq!(parse_hex("#a1b2c3"), Some(Color::Rgb(0xa1, 0xb2, 0xc3)));
    }

    #[test]
    fn amplitude_gradient_endpoints_and_midpoint() {
        let t = fixture_theme();
        assert_eq!(amplitude_color(&t, 0.0), Color::Rgb(0, 192, 0));
        assert_eq!(amplitude_color(&t, 0.5), Color::Rgb(192, 192, 0));
        assert_eq!(amplitude_color(&t, 1.0), Color::Rgb(192, 0, 0));
    }

    #[test]
    fn amplitude_gradient_interpolates_linearly() {
        let t = fixture_theme();
        assert_eq!(amplitude_color(&t, 0.25), Color::Rgb(96, 192, 0));
        assert_eq!(amplitude_color(&t, 0.75), Color::Rgb(192, 96, 0));
    }

    #[test]
    fn amplitude_gradient_clamps_and_red_channel_monotonic() {
        let t = fixture_theme();
        assert_eq!(amplitude_color(&t, -1.0), amplitude_color(&t, 0.0));
        assert_eq!(amplitude_color(&t, 2.0), amplitude_color(&t, 1.0));
        let mut prev = 0;
        for step in 0u8..=20 {
            let a = f32::from(step) / 20.0;
            let Color::Rgb(r, _, _) = amplitude_color(&t, a) else {
                panic!("градиент возвращает Rgb");
            };
            assert!(r >= prev, "красный канал монотонно растёт: a={a}");
            prev = r;
        }
        assert_eq!(prev, 192);
    }

    #[test]
    fn gray_color_ignores_amplitude() {
        let t = fixture_theme();
        assert_eq!(gray_color(&t, 0.0), t.dim);
        assert_eq!(gray_color(&t, 0.9), t.dim);
    }

    #[test]
    fn rgb_of_maps_named_and_reset_colors() {
        assert_eq!(rgb_of(Color::Rgb(1, 2, 3)), [1, 2, 3]);
        assert_eq!(rgb_of(Color::Green), [0, 205, 0]);
        assert_eq!(rgb_of(Color::DarkGray), [127, 127, 127]);
        assert_eq!(rgb_of(Color::Reset), [128, 128, 128]);
        assert_eq!(rgb_of(Color::Indexed(7)), [128, 128, 128]);
    }
}
