//! TUI-бинарник `hexastem_tui` (ratatui + crossterm + tokio).
//!
//! Вся логика — в модуле `hexastem::tui`; здесь только парсинг аргументов
//! (флагов нет — движок один) и запуск. Код выхода — итог последнего
//! прогона (`runner::exit_code`: 0 — без отказов, 1 — есть отказы/прогон
//! не состоялся; 0 — прогонов не было).

use clap::Parser as _;

#[tokio::main]
async fn main() -> std::io::Result<()> {
    // Самое первое: каталог CUDA-установки в LD_LIBRARY_PATH (re-exec,
    // если дописали) — dlopen("libcudnn.so") ищет пути, зафиксированные
    // при старте процесса.
    hexastem::install::ensure_cuda_ld_path();
    let _args = hexastem::tui::TuiArgs::parse();
    let exit_code = hexastem::tui::run().await?;
    std::process::exit(exit_code);
}
