//! Временный PCM для одного трека. Имя в событиях и при публикации — исходное.
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::local_fs::StagedDir;
use crate::AppError;

/// Явный демультиплексор: не позволяем файлу с NAS подменить аудио плейлистом.
pub(crate) fn demuxer(path: &Path) -> Option<&'static str> {
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "mp3" => Some("mp3"),
        "m4a" => Some("mov"),
        "flac" => Some("flac"),
        _ => None,
    }
}

pub(super) struct Decoded {
    pub path: PathBuf,
    _dir: StagedDir,
}

/// WAV не требует FFmpeg. Для остальных форматов сохраняем частоту исходника;
/// seekable WAV даёт движку точное число кадров без оценки по битрейту.
pub(super) fn decode(
    file: &Path,
    work: &Path,
    normalize: bool,
    cancelled: &AtomicBool,
) -> Result<Option<Decoded>, AppError> {
    let Some(format) = demuxer(file) else {
        return Ok(None);
    };
    if cancelled.load(Ordering::Relaxed) {
        return Err(AppError::Dsp("FFmpeg: отменено".into()));
    }
    let dir = StagedDir::new(work)?;
    let path = dir.path().join("input.wav");
    let source = file.canonicalize().map_err(|source| AppError::Io {
        path: file.into(),
        source,
    })?;
    let child = Command::new("ffmpeg")
        .current_dir(dir.path())
        .args([
            "-nostdin",
            "-n",
            "-v",
            "error",
            "-xerror",
            "-abort_on",
            "empty_output",
            "-protocol_whitelist",
            "file",
            "-f",
            format,
            "-i",
        ])
        .arg(source)
        .args([
            "-map",
            "0:a:0",
            "-map_metadata",
            "-1",
            "-af",
            "aformat=channel_layouts=stereo|mono",
            "-c:a",
            // До замера пиков сохраняем выбросы декодера выше 0 dBFS.
            if normalize { "pcm_f32le" } else { "pcm_s24le" },
            "-rf64",
            "auto",
            "input.wav",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| {
            AppError::Dsp(format!(
                "FFmpeg: установите ffmpeg для M4A, MP3 и FLAC ({e})"
            ))
        })?;
    wait_ffmpeg(
        child,
        cancelled,
        &format!(
            "декодирование `{}`",
            file.file_name().unwrap_or_default().to_string_lossy()
        ),
    )?;
    // RF64 сохраняет длину без переполнения, но hound читает только RIFF.
    let size = path
        .metadata()
        .map_err(|source| AppError::Io {
            path: path.clone(),
            source,
        })?
        .len();
    if size > u64::from(u32::MAX) {
        return Err(AppError::Dsp(
            "Декодированный WAV достиг 4 ГиБ. RF64 не поддерживается.".into(),
        ));
    }
    Ok(Some(Decoded { path, _dir: dir }))
}

pub(super) fn wait_ffmpeg(
    mut child: std::process::Child,
    cancelled: &AtomicBool,
    operation: &str,
) -> Result<(), AppError> {
    loop {
        if cancelled.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(AppError::Dsp("FFmpeg: отменено".into()));
        }
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(Some(status)) => {
                return Err(AppError::Dsp(format!("FFmpeg: {operation} ({status})")))
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(AppError::Dsp(format!("FFmpeg: {e}")));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::wav::WavBlockReader;
    use crate::envelope::wav_stereo_envelope;

    #[test]
    #[ignore = "requires ffmpeg with AAC, ALAC, libmp3lame and FLAC encoders"]
    fn ffmpeg_decodes_supported_inputs_and_cleans_up() {
        let root = StagedDir::new(&std::env::temp_dir()).unwrap();
        let work = root.path().join("work");
        let cancel = AtomicBool::new(false);
        for (name, codec, channels) in [
            ("AAC трек.M4A", "aac", "1"),
            ("ALAC.m4a", "alac", "2"),
            ("test.Mp3", "libmp3lame", "1"),
            ("test.FLAC", "flac", "6"),
        ] {
            let src = root.path().join(name);
            assert!(Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=48000:duration=1",
                    "-ac",
                    channels,
                    "-c:a",
                    codec
                ])
                .arg(&src)
                .status()
                .unwrap()
                .success());
            let original = std::fs::read(&src).unwrap();
            let decoded = decode(&src, &work, false, &cancel).unwrap().unwrap();
            let pcm = WavBlockReader::open(&decoded.path).unwrap();
            assert_eq!(pcm.sample_rate(), 48_000);
            assert!((48_000..=49_024).contains(&pcm.num_frames()));
            let waveform = wav_stereo_envelope(&decoded.path, 10).unwrap();
            assert!(waveform.left.iter().all(|v| *v > 0.01));
            assert_eq!(waveform.left, waveform.right);
            drop(pcm);
            drop(decoded);
            let float = decode(&src, &work, true, &cancel).unwrap().unwrap();
            assert_eq!(WavBlockReader::open(&float.path).unwrap().bits, 32);
            let envelope = wav_stereo_envelope(&float.path, 10).unwrap();
            assert_eq!(envelope.left, envelope.right);
            if channels == "6" {
                // В float FFmpeg не уменьшает матрицу сведения 5.1 во избежание
                // целочисленного клипа. В этом сигнале звучит только центр (−3 dB).
                let expected = 0.125 * std::f32::consts::FRAC_1_SQRT_2;
                assert!(envelope.left.iter().all(|v| (v - expected).abs() < 0.001));
            } else {
                assert!(envelope
                    .left
                    .iter()
                    .zip(waveform.left)
                    .all(|(a, b)| (a - b).abs() < 1e-5));
            }
            drop(float);
            assert_eq!(std::fs::read(&src).unwrap(), original);
            assert_eq!(std::fs::read_dir(&work).unwrap().count(), 0);
        }
        let bad = root.path().join("bad.mp3");
        std::fs::write(&bad, b"corrupt").unwrap();
        assert!(decode(&bad, &work, false, &cancel).is_err());
        assert_eq!(std::fs::read_dir(&work).unwrap().count(), 0);
    }
}
