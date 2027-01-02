//! Separate WAV, M4A, MP3 and FLAC recordings into six 24-bit FLAC stems.
//!
//! The CLI and terminal UI share a batch pipeline for local files and SMB shares.
//! Inference uses BS-Roformer SW through ONNX Runtime on CUDA or CPU.
//! See the [README](https://github.com/apilot/hexastem#quick-start) for setup.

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
