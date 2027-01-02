//! Измеряем запись целиком. В тракте сигнала нет компрессора или лимитера.
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};

use super::flac_stream::FlacStreamWriter;
use super::input::wait_ffmpeg;
use super::NUM_STEMS;
use crate::local_fs::StagedDir;
use crate::pipeline::StderrSink;
use crate::AppError;

const TARGET: f64 = -18.0;
// Отчёт ebur128 округляется до 0.1 дБ. Оставляем запас на округление и PCM24.
const CEILING: f64 = -1.06;
const MAX_BOOST: f64 = 18.0;
const QUIET_FLOOR: f64 = -60.0;

struct Levels {
    integrated: f64,
    peak: f64,
}

impl Levels {
    fn gain_db(&self) -> f64 {
        let correction = if self.integrated <= QUIET_FLOOR {
            0.0 // тишина, фоновый шум или нет полного окна измерения
        } else {
            (TARGET - self.integrated).min(MAX_BOOST)
        };
        correction.min(CEILING - self.peak)
    }

    fn parse(report: &str) -> Result<Self, AppError> {
        let invalid = || AppError::Dsp("FFmpeg: неполный отчёт ebur128".into());
        let (_, summary) = report.rsplit_once("Summary:").ok_or_else(invalid)?;
        let value = |section: &str, key: &str| {
            let (_, rest) = summary.split_once(section)?;
            let line = rest.trim_start().lines().next()?;
            let v = line
                .strip_prefix(key)?
                .split_whitespace()
                .next()?
                .parse::<f64>()
                .ok()?;
            (v.is_finite() || v == f64::NEG_INFINITY).then_some(v)
        };
        let integrated = value("Integrated loudness:", "I:").ok_or_else(invalid)?;
        let sample = value("Sample peak:", "Peak:").ok_or_else(invalid)?;
        let true_peak = value("True peak:", "Peak:").ok_or_else(invalid)?;
        Ok(Self {
            integrated,
            peak: sample.max(true_peak),
        })
    }
}

fn io_error(path: &Path) -> impl Fn(std::io::Error) -> AppError + '_ {
    |source| AppError::Io {
        path: path.into(),
        source,
    }
}

/// Проверка до загрузки записей с NAS и инициализации модели.
pub(crate) fn meter_available() -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-filters"])
        .output()
        .is_ok_and(|out| {
            out.status.success()
                && String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .any(|line| line.split_whitespace().nth(1) == Some("ebur128"))
        })
}

/// FFmpeg только измеряет: его выходное аудио не используется. Хвост тишины
/// даёт фильтру интерполяции обработать последний пик перед EOF.
fn measure(
    path: &Path,
    raw_rate: Option<u32>,
    dir: &Path,
    cancel: &AtomicBool,
) -> Result<Levels, AppError> {
    let log = dir.join("meter.log");
    let stderr = File::create(&log).map_err(io_error(&log))?;
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-nostdin",
        "-hide_banner",
        "-nostats",
        "-xerror",
        "-protocol_whitelist",
        "file",
    ]);
    if let Some(rate) = raw_rate {
        cmd.args(["-f", "f32le", "-ac", "2", "-ar"])
            .arg(rate.to_string());
    } else {
        cmd.args(["-f", "wav"]);
    }
    let child = cmd
        .arg("-i")
        .arg(path.canonicalize().map_err(io_error(path))?)
        .args([
            "-map",
            "0:a:0",
            "-af",
            "apad=pad_len=64,ebur128=peak=sample+true:dualmono=true:framelog=verbose",
            "-f",
            "null",
            "-",
        ])
        .env("AV_LOG_FORCE_NOCOLOR", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(stderr)
        .spawn()
        .map_err(|e| AppError::Dsp(format!("Нормализация: нужен FFmpeg с ebur128 ({e})")))?;
    wait_ffmpeg(child, cancel, "анализ громкости ebur128")?;
    let mut file = File::open(&log).map_err(io_error(&log))?;
    let start = file
        .metadata()
        .map_err(io_error(&log))?
        .len()
        .saturating_sub(8192);
    let mut tail = Vec::new();
    file.seek(SeekFrom::Start(start))
        .and_then(|_| file.read_to_end(&mut tail))
        .map_err(io_error(&log))?;
    Levels::parse(&String::from_utf8_lossy(&tail))
}

pub(super) fn input_gain(
    pcm: &Path,
    work: &Path,
    cancel: &AtomicBool,
    log: &StderrSink,
) -> Result<f64, AppError> {
    let scratch = StagedDir::new(work)?;
    log("[engine] Auto · measuring input loudness / true peak");
    let levels = measure(pcm, None, scratch.path(), cancel)?;
    let db = levels.gain_db();
    log(&format!(
        "[engine] Auto · {:.1} LUFS · {:.1} dBTP · input gain {db:+.2} dB",
        levels.integrated, levels.peak
    ));
    Ok(10.0_f64.powf(db / 20.0))
}

/// Пик последнего чанка может изменить уровень всех предыдущих. До решения
/// храним f32 без квантования на диске, а не весь концерт в памяти.
pub(super) struct StemSpool {
    files: Vec<(PathBuf, File)>,
    scratch: StagedDir,
    rate: u32,
    remaining: usize,
    log: StderrSink,
}

impl StemSpool {
    pub(super) fn new(
        work: &Path,
        rate: u32,
        frames: usize,
        log: StderrSink,
    ) -> Result<Self, AppError> {
        let scratch = StagedDir::new(work)?;
        let files = (0..NUM_STEMS)
            .map(|i| {
                let path = scratch.path().join(format!("{i}.f32le"));
                let file = File::create_new(&path).map_err(io_error(&path))?;
                Ok((path, file))
            })
            .collect::<Result<_, AppError>>()?;
        Ok(Self {
            files,
            scratch,
            rate,
            remaining: frames,
            log,
        })
    }

    pub(super) fn push(&mut self, portion: &[[Vec<f32>; 2]]) -> Result<(), AppError> {
        let frames = portion[0][0].len();
        let take = frames.min(self.remaining);
        let mut bytes = Vec::with_capacity(take * 8);
        for ((path, file), [left, right]) in self.files.iter_mut().zip(portion) {
            if left.len() != frames || right.len() != frames {
                return Err(AppError::Dsp("Не совпадают длины стемов".into()));
            }
            bytes.clear();
            for (&l, &r) in left.iter().zip(right).take(take) {
                if !l.is_finite() || !r.is_finite() {
                    return Err(AppError::Dsp("NaN/Inf в стеме".into()));
                }
                bytes.extend(l.to_le_bytes());
                bytes.extend(r.to_le_bytes());
            }
            file.write_all(&bytes).map_err(io_error(path))?;
        }
        self.remaining -= take;
        Ok(())
    }

    pub(super) fn encode(
        self,
        writers: &mut [FlacStreamWriter],
        cancel: &AtomicBool,
    ) -> Result<(), AppError> {
        if self.remaining != 0 {
            return Err(AppError::Dsp(format!(
                "Недостающие кадры стемов: {}",
                self.remaining
            )));
        }
        (self.log)("[engine] Auto · measuring stem peaks");
        let mut peak = f64::NEG_INFINITY;
        for (path, _) in &self.files {
            peak = peak.max(measure(path, Some(self.rate), self.scratch.path(), cancel)?.peak);
        }
        let db = (CEILING - peak).min(0.0);
        (self.log)(&format!("[engine] Auto · max stem peak {peak:.1} dBTP · shared gain {db:+.2} dB · encoding FLAC"));
        let gain = 10.0_f64.powf(db / 20.0);
        for (index, ((path, file), writer)) in self.files.into_iter().zip(writers).enumerate() {
            (self.log)(&format!(
                "[engine] FLAC {}/{NUM_STEMS} · {}",
                index + 1,
                super::STEM_NAMES[index]
            ));
            drop(file);
            encode_stem(&path, writer, gain, cancel)?;
            fs::remove_file(&path).map_err(io_error(&path))?;
        }
        Ok(())
    }
}

fn encode_stem(
    path: &Path,
    writer: &mut FlacStreamWriter,
    gain: f64,
    cancel: &AtomicBool,
) -> Result<(), AppError> {
    let mut file = File::open(path).map_err(io_error(path))?;
    let mut remaining = file.metadata().map_err(io_error(path))?.len();
    let mut bytes = vec![0; 128 * 1024];
    let mut channels = [Vec::new(), Vec::new()];
    while remaining > 0 {
        if cancel.load(Ordering::Relaxed) {
            return Err(AppError::Dsp("FLAC: отменено".into()));
        }
        let n = remaining.min(bytes.len() as u64) as usize;
        file.read_exact(&mut bytes[..n]).map_err(io_error(path))?;
        remaining -= n as u64;
        for (i, ch) in channels.iter_mut().enumerate() {
            ch.clear();
            ch.extend(
                bytes[..n]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .skip(i)
                    .step_by(2)
                    .map(|&b| {
                        let sample = f32::from_le_bytes(b);
                        (f64::from(sample) * gain) as f32
                    }),
            );
        }
        writer.push(&channels[0], &channels[1])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gain_is_static_peak_limited_and_does_not_lift_the_noise_floor() {
        for (integrated, peak, expected) in [
            (-34.2, -19.8, 16.2),
            (-8.0, 0.1, -10.0),
            (-18.0, -4.0, 0.0),
            (-43.0, -23.0, 18.0),
            (-65.0, -45.0, 0.0),
            (-70.0, f64::NEG_INFINITY, 0.0),
            (-33.0, -3.0, 1.94),
            (-70.0, 2.0, -3.06),
        ] {
            let actual = Levels { integrated, peak }.gain_db();
            assert!(
                (actual - expected).abs() < 1e-8,
                "{integrated} LUFS / {peak} dBTP: {actual}"
            );
        }
    }

    #[test]
    fn true_peak_takes_priority_over_sample_peak_and_bad_reports_fail_closed() {
        let report = "Summary:\n Integrated loudness:\n I: -32.0 LUFS\n Sample peak:\n Peak: -3.0 dBFS\n True peak:\n Peak: 0.2 dBFS";
        assert_eq!(Levels::parse(report).unwrap().peak, 0.2);
        assert!(Levels::parse(&report.replace("0.2", "NaN")).is_err());
        assert!(Levels::parse("Summary:").is_err());
    }
}
