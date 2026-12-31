//! hexastem — SMB batch stem-separation pipeline.
//!
//! Пайплайн: скан SMB-директории → download → separation → upload стемов
//! → rename `CONVERTED_*` → отчёт. Инференс — нативный движок (ONNX) в Rust.

pub mod config;
pub mod dedup;
pub mod engine;
pub mod envelope;
pub mod error;
pub mod install;
pub mod local_fs;
pub mod paths;
pub mod pipeline;
pub mod report;
pub mod smb;
pub mod tui;

pub use config::{default_onnx_model, Config};
pub use error::AppError;
