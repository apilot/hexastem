//! Нативный движок разделения: трейт [`EngineOps`] поверх DSP-конвейера
//! крейта (`wav` → `resample` → `chunker` → `stft` → инференс → iSTFT →
//! кроссфейд → FLAC 24-bit), целиком в Rust.
//!
//! События прогресса (`progress`/`device`/`file_done`/`file_error`/
//! `batch_done`), ретрай per-file 1+1, «model hot» (одна сессия ONNX
//! на батч), раскладка стемов `<output_dir>/<file_stem>/<stem>.flac`.
//!
//! # DI (SOLID)
//!
//! Инференс изолирован трейтом [`InferenceBackend`] ([`OrtSession`] —
//! продакшн, моки — тесты); трейт-объект создаётся фабрикой
//! [`BackendFactory`] ([`default_backend_factory`] — CUDA→CPU fallback,
//! [`NativeEngine::with_backend_factory`] — инжекция в тестах). Весь
//! конвейер, кроме самого инференса, — чистые функции, проверяемые
//! юнит-тестами без GPU.
//!
//! # Прогресс и отмена
//!
//! Прогресс честный, по чанкам: `pct = (files_done + chunks_done/total)
//! / total_files` (`est: false`). Между чанками (пока идёт инференс в
//! воркер-потоке) главный поток тикает оценку `est: true` по скользящему
//! среднему времени чанка (кап 95%). `on_event` остаётся
//! в вызывающем потоке (он `&mut dyn FnMut`, не `Send`).
//!
//! [`NativeEngine::kill_current_engine`] взводит [`AtomicBool`]; проверка —
//! между чанками (мягкая отмена, флаг-«защёлка»): текущий файл получает
//! `file_error` «cancelled», ретрай не выполняется, оставшиеся файлы
//! получают `file_error` сразу, батч завершается `batch_done`. Экземпляр
//! движка — на один прогон, сброс флага не нужен.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::engine::flac_stream::FlacStreamWriter;
use crate::engine::loudness::{input_gain, StemSpool};

use crate::engine::chunker::num_chunks;
use crate::engine::device::{self, DeviceChoice, DevicePlan};
use crate::engine::ort_session::{Ep, OrtSession};
use crate::engine::resample::{expected_len, StereoResampler};
use crate::engine::stft::Stft;
use crate::engine::wav::WavBlockReader;
use crate::engine::{
    CHUNK_SAMPLES, MODEL_SAMPLE_RATE, NUM_STEMS, OVERLAP_SAMPLES, SPEC_BINS, SPEC_FRAMES,
    STEM_NAMES, STEP_SAMPLES,
};
use crate::error::AppError;
use crate::local_fs::StagedDir;
use crate::pipeline::{EngineEvent, EngineOps, StderrSink};

// Только тесты: эталон прежнего пути (весь трек в памяти) для паритета.
#[cfg(test)]
use crate::engine::chunker::chunk_copy;
#[cfg(test)]
use crate::engine::resample::resample_stereo;
#[cfg(test)]
use crate::engine::wav::read_stereo_f32;

/// Период est-тиков прогресса между чанками.
const EST_TICK: Duration = Duration::from_millis(1000);
/// Оценка не заявляет завершение.
const EST_CAP_PCT: f64 = 95.0;
/// Попыток на файл: 1 проба + 1 ретрай.
const ATTEMPTS_PER_FILE: u32 = 2;
/// Текст мягкой отмены (виден в отчёте пайплайна).
const CANCELLED: &str = "native engine cancelled by user";

// --- бэкенд инференса (DIP) ------------------------------------------------------

/// Инференс чанка: спектры `[1,2,1025,345]` → спектры `[1,6,2,1025,345]`
/// (плоские, freq-major, f32). `Send + Sync` — вызывается из воркер-потока.
pub trait InferenceBackend: Send + Sync {
    /// Один прогон графа: (spec_real, spec_imag) → (out_spec_real, out_spec_imag).
    ///
    /// # Errors
    /// [`AppError::Dsp`]: неверные длины входа или сбой инференса.
    fn run(&self, spec_real: &[f32], spec_imag: &[f32]) -> Result<(Vec<f32>, Vec<f32>), AppError>;
}

impl InferenceBackend for OrtSession {
    fn run(&self, spec_real: &[f32], spec_imag: &[f32]) -> Result<(Vec<f32>, Vec<f32>), AppError> {
        OrtSession::run(self, spec_real, spec_imag)
    }
}

/// blanket: `Arc<B>` несёт трейт своего содержимого (и `Arc<OrtSession>`,
/// и `Arc<dyn InferenceBackend>` идут в конвейер без распаковки).
impl<B: InferenceBackend + ?Sized> InferenceBackend for Arc<B> {
    fn run(&self, spec_real: &[f32], spec_imag: &[f32]) -> Result<(Vec<f32>, Vec<f32>), AppError> {
        (**self).run(spec_real, spec_imag)
    }
}

/// Собранный бэкенд: сессия + имя устройства для события `Device`.
pub struct BuiltBackend {
    /// Сессия инференса («model hot» на весь батч).
    pub backend: Arc<dyn InferenceBackend>,
    /// `cuda` | `cpu` | имя устройства — для события `Device` (шапка TUI).
    pub device: String,
}

/// Фабрика бэкенда (вызывается один раз на батч).
pub type BackendFactory = Arc<dyn Fn(&Path) -> Result<BuiltBackend, AppError> + Send + Sync>;

/// Короткая человекочитаемая причина недоступности CUDA для журнала:
/// без ort-простыни и абсолютных путей машины (баннер читает человек).
/// Полный текст ошибки сохраняется для отчёта.
fn short_cuda_reason(err: &AppError) -> String {
    let text = err.to_string();
    for (needle, reason) in [
        ("cannot open shared object", "CUDA-библиотеки не найдены"),
        ("ARCH_MISMATCH", "GPU не поддерживается этой сборкой CUDA"),
        ("CUDA_ERROR_NO_DEVICE", "CUDA-устройство не найдено"),
        ("no CUDA-capable device", "CUDA-устройство не найдено"),
        // ORT отклонил CUDA EP на инициализации: в тексте имя типа провайдера
        // (`onnxruntime::CUDAExecutionProvider` / `CUDAExecution` — покрывает
        // оба написания). По существу: провайдер не смог инициализироваться
        // (драйвер/библиотеки), сессия не собрана.
        (
            "CUDAExecution",
            "провайдер CUDA не инициализировался (драйвер/библиотеки)",
        ),
    ] {
        if text.contains(needle) {
            return reason.to_string();
        }
    }
    // Незнакомый кейс: сегмент без ort-деталей, пути маскируются, хвост — с «…».
    let head = text.split(" : ").next().unwrap_or(&text);
    let masked = head
        .split_whitespace()
        .map(|word| if word.contains('/') { "<path>" } else { word })
        .collect::<Vec<_>>()
        .join(" ");
    if masked.chars().count() <= 60 {
        masked
    } else {
        let cut: String = masked.chars().take(57).collect();
        format!("{cut}…")
    }
}

/// Дефолтный stderr-приёмник: `eprintln!` (CLI в обычном терминале; TUI
/// подставляет канальный sink — см. [`NativeEngine::on_stderr`]).
fn eprintln_sink() -> StderrSink {
    Arc::new(|line| eprintln!("{line}"))
}

/// Сборка бэкенда по плану: CUDA EP с номером из драйвера либо явный CPU. Фолбэка
/// CUDA→CPU нет: Авто без рабочей CUDA — понятная ошибка, CPU — только
/// явный выбор (диагностика через `sink`, не молча).
///
/// # Errors
/// [`AppError::OrtRuntime`]: общая библиотека ORT; [`AppError::Dsp`]: сбой сессии.
fn build_backend_with_plan(
    plan: &DevicePlan,
    model_path: &Path,
    sink: &StderrSink,
) -> Result<BuiltBackend, AppError> {
    build_session(plan, sink, |ep| OrtSession::new(model_path, ep, sink))
}

fn build_session(
    plan: &DevicePlan,
    sink: &StderrSink,
    create: impl FnOnce(Ep) -> Result<OrtSession, AppError>,
) -> Result<BuiltBackend, AppError> {
    let (ep, device) = match plan {
        DevicePlan::Cpu => {
            sink("[engine] устройство: CPU (явно выбран)");
            (Ep::Cpu, "cpu".to_string())
        }
        DevicePlan::Cuda { device_id, gpu } => (
            Ep::Cuda {
                device_id: *device_id,
            },
            format!("{} (GPU-{})", gpu.name, gpu.uuid),
        ),
    };
    let session = create(ep).map_err(|err| match err {
        AppError::OrtRuntime(_) => {
            sink(&format!("[engine] {err}"));
            err
        }
        _ if ep == Ep::Cpu => AppError::Dsp(format!("model load failed: CPU: {err}")),
        _ => {
            sink(&format!(
                "[engine] CUDA недоступен: {}",
                short_cuda_reason(&err)
            ));
            AppError::Dsp(format!("model load failed: CUDA: {err}"))
        }
    })?;
    if matches!(ep, Ep::Cuda { .. }) {
        sink(&format!("[engine] устройство: CUDA, {device}"));
    }
    Ok(BuiltBackend {
        backend: Arc::new(session),
        device,
    })
}

/// Разрешить выбор устройства в план по реальному перечислению карт.
///
/// # Errors
/// [`AppError::Dsp`]: выбранная карта отсутствует в `nvidia-smi`
/// (явное сообщение, тихого CPU-фолбэка нет).
pub fn plan_for(choice: &DeviceChoice) -> Result<DevicePlan, AppError> {
    device::plan_for(choice, |_| {}).map_err(|reason| AppError::Dsp(format!("device: {reason}")))
}

/// Продакшн-фабрика с приёмником диагностики и выбором устройства:
/// все `[engine]`-строки (выбор, недоступность карты, отказ EP) идут
/// в `sink`, не в stderr (TUI — канальный sink, чтобы не рвать alt-screen).
pub fn default_backend_factory_with(sink: StderrSink, choice: DeviceChoice) -> BackendFactory {
    Arc::new(move |model_path| match plan_for(&choice) {
        Ok(plan) => build_backend_with_plan(&plan, model_path, &sink),
        Err(err) => {
            sink(&format!("[engine] CUDA недоступен: {err}"));
            Err(err)
        }
    })
}

/// CLI-обёртка: авто-выбор, диагностика — в stderr (обычный терминал).
///
/// # Errors
/// [`AppError::Dsp`]: карта не выбрана или CUDA недоступна.
pub fn default_backend_factory(model_path: &Path) -> Result<BuiltBackend, AppError> {
    let plan = plan_for(&DeviceChoice::Auto)?;
    build_backend_with_plan(&plan, model_path, &eprintln_sink())
}

// --- чистые функции конвейера ----------------------------------------------------

/// Де-интерлив фреймов `[L, R]` в планарные каналы.
fn deinterleave(frames: &[[f32; 2]]) -> [Vec<f32>; 2] {
    let mut left = Vec::with_capacity(frames.len());
    let mut right = Vec::with_capacity(frames.len());
    for frame in frames {
        left.push(frame[0]);
        right.push(frame[1]);
    }
    [left, right]
}

/// Длина спектра одного знака (real/imag) одного канала.
const SPEC_LEN: usize = SPEC_BINS * SPEC_FRAMES;

/// Инференс одного чанка: STFT обоих каналов → бэкенд → iSTFT всех стемов.
///
/// Лейаут входа `[1,2,1025,345]`: канал — ось 1, спектр freq-major
/// (`bin*SPEC_FRAMES + frame`) — конкатенация `[L | R]` без перестановок.
/// Лейаут выхода `[1,6,2,1025,345]`: слайс стема `s`, канала `c` —
/// `out[(s*2+c)*SPEC_LEN .. (s*2+c+1)*SPEC_LEN]`.
///
/// Возвращает `[NUM_STEMS]` планарных стерео-чанков по [`CHUNK_SAMPLES`].
fn separate_chunk(
    backend: &dyn InferenceBackend,
    stft: &Stft,
    chunk_l: &[f32],
    chunk_r: &[f32],
) -> Result<Vec<[Vec<f32>; 2]>, AppError> {
    let (real_l, imag_l) = stft.forward(chunk_l)?;
    let (real_r, imag_r) = stft.forward(chunk_r)?;
    let spec_real: Vec<f32> = real_l.into_iter().chain(real_r).collect();
    let spec_imag: Vec<f32> = imag_l.into_iter().chain(imag_r).collect();

    let (out_real, out_imag) = backend.run(&spec_real, &spec_imag)?;

    let mut stems = Vec::with_capacity(NUM_STEMS);
    for stem in 0..NUM_STEMS {
        let mut pair = [Vec::new(), Vec::new()];
        for (channel, samples) in pair.iter_mut().enumerate() {
            let base = (stem * 2 + channel) * SPEC_LEN;
            let mut chunk = vec![0.0f32; CHUNK_SAMPLES];
            stft.inverse(
                &out_real[base..base + SPEC_LEN],
                &out_imag[base..base + SPEC_LEN],
                &mut chunk,
            )?;
            *samples = chunk;
        }
        stems.push(pair);
    }
    Ok(stems)
}

/// Планарный стерео-чанк: `[L, R]`, каждый канал — [`CHUNK_SAMPLES`] сэмплов.
type StereoChunk = [Vec<f32>; 2];

/// Очередная готовая порция стемов: `[NUM_STEMS]` планарных стерео-фрагментов
/// равной длины — следующие по сигналу сэмплы каждого стема.
type StemPortion = Vec<StereoChunk>;

/// Источник для [`separate_signal_stream`] из планарного сигнала (частота
/// модели): чанк `seg` с zero-pad через [`chunk_copy`]. Только тесты —
/// эталон прежнего пути (весь трек в памяти) для паритета с [`WavChunkSource`].
#[cfg(test)]
fn planar_source(
    channels: &[Vec<f32>; 2],
) -> impl FnMut(usize) -> Result<StereoChunk, AppError> + '_ {
    |seg| Ok([chunk_copy(&channels[0], seg), chunk_copy(&channels[1], seg)])
}

/// Кадров исходника за одно чтение WAV: окно источника ограничено чанком
/// плюс блок чтения — независимо от длины трека.
const SOURCE_BLOCK_FRAMES: usize = 16_384;

/// Потоковый источник чанков для [`separate_signal_stream`] из [`WavBlockReader`]:
/// читает WAV блоками по [`SOURCE_BLOCK_FRAMES`] кадров, ресемплит push/finish
/// в частоту модели (44.1k — passthrough) и держит в памяти только скользящее
/// окно — текущий чанк с хвостом [`OVERLAP_SAMPLES`] для следующего. Длина
/// сигнала известна из заголовка до чтения данных ([`expected_len`]), поэтому
/// число чанков, прогресс и `StemSink` — как у прежнего пути с ресемплом всего
/// трека.
struct WavChunkSource {
    reader: WavBlockReader,
    gain: f64,
    /// `None` — вход исчерпан, `finish()` ресемплера уже в окне.
    resampler: Option<StereoResampler>,
    /// Кадры частоты модели, начиная с `window_start`.
    window: [Vec<f32>; 2],
    window_start: usize,
    num_samples: usize,
}

impl WavChunkSource {
    fn new(reader: WavBlockReader) -> Result<Self, AppError> {
        let resampler = StereoResampler::new(reader.sample_rate(), MODEL_SAMPLE_RATE)?;
        let num_samples =
            expected_len(reader.num_frames(), reader.sample_rate(), MODEL_SAMPLE_RATE);
        Ok(Self {
            resampler: Some(resampler),
            gain: 1.0,
            num_samples,
            window: [Vec::new(), Vec::new()],
            window_start: 0,
            reader,
        })
    }

    /// Длина сигнала в частоте модели (кадров) — как у офлайн-ресемла.
    fn num_samples(&self) -> usize {
        self.num_samples
    }

    /// Чанк `seg`: [`CHUNK_SAMPLES`] кадров частоты модели с начала
    /// `seg * STEP_SAMPLES`, недостающее — нули. Ошибка чтения WAV — наружу,
    /// а не тишина вместо недочитанных данных.
    fn chunk(&mut self, seg: usize) -> Result<StereoChunk, AppError> {
        let start = seg * STEP_SAMPLES;
        let end = (start + CHUNK_SAMPLES).min(self.num_samples);
        self.fill_until(end)?;
        let offset = start - self.window_start;
        let len = end - start;
        let mut chunk: StereoChunk = [vec![0.0; CHUNK_SAMPLES], vec![0.0; CHUNK_SAMPLES]];
        for (out, window) in chunk.iter_mut().zip(&self.window) {
            out[..len].copy_from_slice(&window[offset..offset + len]);
        }
        // До начала следующего чанка кадры больше не нужны; от этого начала
        // остаётся OVERLAP хвоста текущего — он войдёт и в следующий чанк.
        let release = ((seg + 1) * STEP_SAMPLES - self.window_start).min(self.window[0].len());
        for window in &mut self.window {
            window.drain(..release);
        }
        self.window_start += release;
        Ok(chunk)
    }

    /// Дополняет окно кадрами частоты модели до `need` (или до конца файла).
    fn fill_until(&mut self, need: usize) -> Result<(), AppError> {
        while self.window_end() < need {
            let Some(mut resampler) = self.resampler.take() else {
                break; // вход исчерпан, `finish()` уже в окне
            };
            let mut block = self.reader.read_block(SOURCE_BLOCK_FRAMES)?;
            // Один раз на входной кадр, до ресемплинга и перекрытия чанков.
            if self.gain != 1.0 {
                for sample in block.iter_mut().flatten() {
                    *sample = (f64::from(*sample) * self.gain) as f32;
                }
            }
            let frames = if block.is_empty() {
                resampler.finish()?
            } else {
                let planar = deinterleave(&block);
                let frames = resampler.push(&planar[0], &planar[1])?;
                self.resampler = Some(resampler);
                frames
            };
            self.window[0].extend_from_slice(&frames[0]);
            self.window[1].extend_from_slice(&frames[1]);
        }
        if self.window_end() < need {
            return Err(AppError::Dsp(format!(
                "`{}`: WAV короче заголовка: прочитано {} кадров, нужно {}",
                self.reader.path().display(),
                self.window_end(),
                need
            )));
        }
        Ok(())
    }

    fn window_end(&self) -> usize {
        self.window_start + self.window[0].len()
    }

    /// Кадров в окне — тест памяти: пик не зависит от числа чанков.
    #[cfg(test)]
    fn buffered_frames(&self) -> usize {
        self.window[0].len()
    }
}

/// Потоковое разделение: чанк за чанк, без материализации всех чанков и их
/// выходов (в памяти один чанк, его стемы и хвост [`OVERLAP_SAMPLES`]).
///
/// На каждый сегмент `seg` по порядку: проверка `cancel` → `source(seg)` (один
/// zero-pad чанк `[L, R]`) → инференс ([`separate_chunk`]) → overlap-add с
/// хвостом предыдущего чанка → `sink` с готовой порцией (первые
/// [`STEP_SAMPLES`] сэмплов чанка, у последнего — точный остаток сигнала) →
/// `on_chunk(chunks_done, chunk_secs)`. Ошибка `sink` останавливает конвейер:
/// следующий чанк у `source` не запрашивается.
///
/// # Errors
/// [`AppError::Dsp`]: пустой сигнал, чанк `source` не дополнен до
/// [`CHUNK_SAMPLES`], сбой инференса/STFT, ошибка `sink`; отмена —
/// [`AppError::Dsp`] с текстом [`CANCELLED`].
fn separate_signal_stream(
    backend: &dyn InferenceBackend,
    stft: &Stft,
    num_samples: usize,
    mut source: impl FnMut(usize) -> Result<StereoChunk, AppError>,
    mut sink: impl FnMut(StemPortion) -> Result<(), AppError>,
    cancel: &AtomicBool,
    mut on_chunk: impl FnMut(usize, f64),
) -> Result<(), AppError> {
    if num_samples == 0 {
        return Err(AppError::Dsp(
            "separate_signal_stream: пустой сигнал".to_string(),
        ));
    }
    let last = num_chunks(num_samples) - 1;
    // Взвешенный (fadeOut) хвост предыдущего чанка — доклеивается fadeIn'ом следующего.
    let mut tail: Option<Vec<StereoChunk>> = None;
    for seg in 0..=last {
        if cancel.load(Ordering::Relaxed) {
            return Err(AppError::Dsp(CANCELLED.to_string()));
        }
        let started = Instant::now();
        let chunk = source(seg)?;
        if chunk.iter().any(|channel| channel.len() != CHUNK_SAMPLES) {
            return Err(AppError::Dsp(format!(
                "separate_signal_stream: чанк {seg} не дополнен до {CHUNK_SAMPLES} сэмплов"
            )));
        }
        let stems = separate_chunk(backend, stft, &chunk[0], &chunk[1])?;
        let (portion, next_tail) = overlap_add(&stems, tail.as_deref(), seg, last, num_samples)?;
        sink(portion)?;
        on_chunk(seg + 1, started.elapsed().as_secs_f64());
        tail = next_tail;
    }
    Ok(())
}

/// Потоковый overlap-add одного чанка стемов — обёртка [`overlap_add_channel`]
/// по всем стемам и каналам.
///
/// # Errors
/// [`AppError::Dsp`]: длина канала стема не равна [`CHUNK_SAMPLES`].
fn overlap_add(
    stems: &[StereoChunk],
    tail: Option<&[StereoChunk]>,
    seg: usize,
    last: usize,
    num_samples: usize,
) -> Result<(StemPortion, Option<Vec<StereoChunk>>), AppError> {
    for (stem, pair) in stems.iter().enumerate() {
        for channel in pair {
            if channel.len() != CHUNK_SAMPLES {
                return Err(AppError::Dsp(format!(
                    "overlap_add: длина канала стема {stem} = {}, ожидается {CHUNK_SAMPLES}",
                    channel.len()
                )));
            }
        }
    }
    let tail = tail.unwrap_or(&[]);
    let mut portion = Vec::with_capacity(stems.len());
    let mut next_tail = Vec::with_capacity(stems.len());
    for (stem, cur) in stems.iter().enumerate() {
        let mut ready = [Vec::new(), Vec::new()];
        let mut rest = [Vec::new(), Vec::new()];
        for (ch, channel) in cur.iter().enumerate() {
            let prev = tail.get(stem).map(|t| t[ch].as_slice()).unwrap_or(&[]);
            let (r, t) = overlap_add_channel(channel, prev, seg, last, num_samples);
            ready[ch] = r;
            rest[ch] = t;
        }
        portion.push(ready);
        next_tail.push(rest);
    }
    // Хвост нужен только не-последнему чанку (у последнего нет fadeOut).
    Ok((portion, (seg < last).then_some(next_tail)))
}

/// Арифметика одного планарного канала — дословно [`crate::engine::chunker::merge_chunks`]
/// (`out += sample·w` из нуля; ко взвешенному хвосту предыдущего чанка
/// доклеивается fadeIn): `fadeIn = i/OVERLAP`,
/// `fadeOut = 1 − (i − (CHUNK − OVERLAP))/OVERLAP`. Поэтому потоковая склейка
/// бит-в-бит совпадает с эталонной.
///
/// Возвращает готовые сэмплы чанка (первые [`STEP_SAMPLES`], у последнего —
/// точный остаток сигнала) и хвост [`OVERLAP_SAMPLES`] с весом fadeOut для
/// следующего чанка (пустой у последнего).
fn overlap_add_channel(
    cur: &[f32],
    tail: &[f32],
    seg: usize,
    last: usize,
    num_samples: usize,
) -> (Vec<f32>, Vec<f32>) {
    debug_assert_eq!(cur.len(), CHUNK_SAMPLES);
    // Остаток сигнала от начала чанка ≥ 1: иначе чанка не было бы в num_chunks.
    let ready_len = if seg < last {
        STEP_SAMPLES
    } else {
        num_samples - seg * STEP_SAMPLES
    };
    debug_assert!((1..=CHUNK_SAMPLES).contains(&ready_len));
    let mut ready = Vec::with_capacity(ready_len);
    for (i, &sample) in cur.iter().take(ready_len).enumerate() {
        let fading_in = seg > 0 && i < OVERLAP_SAMPLES;
        let w = if fading_in {
            i as f32 / OVERLAP_SAMPLES as f32 // fadeIn[j] = j / OVERLAP
        } else {
            1.0
        };
        let mut acc = if fading_in { tail[i] } else { 0.0 };
        acc += sample * w;
        ready.push(acc);
    }
    let tail = if seg < last {
        // fadeOut[j] = 1 - j / OVERLAP, j = i - (CHUNK - OVERLAP)
        (STEP_SAMPLES..CHUNK_SAMPLES)
            .map(|i| {
                let w =
                    1.0 - (i - (CHUNK_SAMPLES - OVERLAP_SAMPLES)) as f32 / OVERLAP_SAMPLES as f32;
                0.0 + cur[i] * w
            })
            .collect()
    } else {
        Vec::new()
    };
    (ready, tail)
}

/// Разделение одного (планарного, в частоте модели) сигнала: тот же контракт,
/// что и раньше, но внутри — потоковый [`separate_signal_stream`].
///
/// Офлайн-эталон для тестов (бывший production): собирает готовые порции в
/// полные стемы в памяти; production пишет через потоковый [`StemSink`].
///
/// Возвращает `[NUM_STEMS]` планарных стерео-каналов длины входа. Между
/// чанками проверяется `cancel`; `on_chunk(chunks_done, chunk_secs)` зовётся
/// после каждого чанка (прогресс/est-статистика).
///
/// # Errors
/// [`AppError::Dsp`]: расхождение длин каналов, пустой вход, сбой
/// инференса/STFT; отмена — [`AppError::Dsp`] с текстом [`CANCELLED`].
#[cfg(test)]
fn separate_signal(
    backend: &dyn InferenceBackend,
    stft: &Stft,
    channels: &[Vec<f32>; 2],
    cancel: &AtomicBool,
    on_chunk: impl FnMut(usize, f64),
) -> Result<Vec<[Vec<f32>; 2]>, AppError> {
    let num_samples = channels[0].len();
    if channels[1].len() != num_samples {
        return Err(AppError::Dsp(format!(
            "separate_signal: длины каналов расходятся ({} и {})",
            channels[0].len(),
            channels[1].len()
        )));
    }
    if num_samples == 0 {
        return Err(AppError::Dsp("separate_signal: пустой сигнал".to_string()));
    }

    let mut stems: Vec<StereoChunk> = (0..NUM_STEMS)
        .map(|_| {
            [
                Vec::with_capacity(num_samples),
                Vec::with_capacity(num_samples),
            ]
        })
        .collect();
    let sink = |portion: StemPortion| {
        // assert страхует от регрессии separate_chunk (число стемов фиксировано).
        assert_eq!(
            portion.len(),
            NUM_STEMS,
            "separate_chunk обязан вернуть NUM_STEMS стемов"
        );
        for (acc, part) in stems.iter_mut().zip(portion) {
            acc[0].extend_from_slice(&part[0]);
            acc[1].extend_from_slice(&part[1]);
        }
        Ok(())
    };
    separate_signal_stream(
        backend,
        stft,
        num_samples,
        // Источник — по одному padded чанку, без материализации всех чанков.
        planar_source(channels),
        sink,
        cancel,
        on_chunk,
    )?;
    Ok(stems)
}

/// Encodes both stem channels into a 24-bit FLAC file of exactly `num_frames`
/// frames: a channel shorter than `num_frames` is padded with silence, and
/// samples beyond `num_frames` are dropped. Test-only reference writer for
/// the streamed output (production writes through [`StemSink`]).
#[cfg(test)]
fn write_stem_flac(
    path: &Path,
    sample_rate: u32,
    channels: &[Vec<f32>; 2],
    num_frames: usize,
) -> Result<(), AppError> {
    const SILENCE: [f32; 4096] = [0.0; 4096];
    let (left, right) = (&channels[0], &channels[1]);
    let shared = left.len().min(right.len());
    let (longer, shorter) = if left.len() < right.len() {
        (right, left.len())
    } else {
        (left, right.len())
    };
    let mut writer = FlacStreamWriter::new(path, sample_rate, num_frames)?;
    writer.push(&left[..shared], &right[..shared])?;
    for tail in longer[shorter..].chunks(SILENCE.len()) {
        writer.push(tail, &SILENCE[..tail.len()])?;
    }
    writer.finish()
}

/// Потоковый приёмник стемов — production sink для [`separate_signal_stream`]:
/// по [`FlacStreamWriter`] на стем (24-bit, ровно `num_frames` кадров:
/// излишек обрезан, недостающее — тишина) и, если частота источника отлична
/// от частоты модели, по [`StereoResampler`] на стем. Порция уходит на диск
/// сразу: в FLAC или во временный float32 для общей проверки пиков.
struct StemSink {
    writers: Vec<FlacStreamWriter>,
    spool: Option<StemSpool>,
    /// `None` — частота источника совпадает с частотой модели (без ресемплера).
    resamplers: Option<Vec<StereoResampler>>,
}

impl StemSink {
    /// Создаёт писатели в приватном каталоге текущей попытки.
    ///
    /// # Errors
    /// [`AppError::Io`]: каталог или файл не создаются; [`AppError::Dsp`]:
    /// ошибка инициализации FLAC или неподдерживаемая частота источника.
    fn new(dir: &Path, source_rate: u32, num_frames: usize) -> Result<Self, AppError> {
        let paths = stem_output_paths(dir);
        let writers = paths
            .iter()
            .map(|path| FlacStreamWriter::new(path, source_rate, num_frames))
            .collect::<Result<_, _>>()?;
        let resamplers = if source_rate == MODEL_SAMPLE_RATE {
            None
        } else {
            Some(
                paths
                    .iter()
                    .map(|_| StereoResampler::new(MODEL_SAMPLE_RATE, source_rate))
                    .collect::<Result<_, _>>()?,
            )
        };
        Ok(Self {
            writers,
            spool: None,
            resamplers,
        })
    }

    /// Записывает очередную порцию (по фрагменту на стем, в частоте модели):
    /// 44.1k — напрямую в FLAC, иначе через ресемплер стема.
    fn push(&mut self, portion: StemPortion) -> Result<(), AppError> {
        match self.resamplers.as_mut() {
            None => self.write(portion),
            Some(resamplers) => {
                let resampled = resamplers
                    .iter_mut()
                    .zip(portion)
                    .map(|(resampler, part)| resampler.push(&part[0], &part[1]))
                    .collect::<Result<Vec<_>, _>>()?;
                self.write(resampled)
            }
        }
    }

    /// Хвосты ресемплеров и финализация каждого писателя (заголовок, MD5):
    /// `Ok` — только после успешного `finish` всех файлов.
    fn finish(mut self, cancel: &AtomicBool) -> Result<u64, AppError> {
        if let Some(resamplers) = self.resamplers.take() {
            let tails = resamplers
                .into_iter()
                .map(StereoResampler::finish)
                .collect::<Result<_, _>>()?;
            self.write(tails)?;
        }
        if let Some(spool) = self.spool.take() {
            spool.encode(&mut self.writers, cancel)?;
        }
        self.writers
            .into_iter()
            .map(FlacStreamWriter::finish_stem)
            .sum()
    }

    fn write(&mut self, portion: StemPortion) -> Result<(), AppError> {
        assert_eq!(
            portion.len(),
            self.writers.len(),
            "separate_signal_stream обязан выдать по фрагменту на каждый стем"
        );
        if let Some(spool) = &mut self.spool {
            return spool.push(&portion);
        }
        for (writer, part) in self.writers.iter_mut().zip(portion) {
            writer.push(&part[0], &part[1])?;
        }
        Ok(())
    }
}

/// Локальные пути стемов файла — раскладка
/// `<output_dir>/<file_stem>/<stem>.flac` (сырой stem, без trim).
fn stem_output_paths(dir: &Path) -> Vec<PathBuf> {
    STEM_NAMES
        .iter()
        .map(|name| dir.join(format!("{name}.flac")))
        .collect()
}

/// Квантование pct события прогресса (1 знак).
fn round_pct(pct: f64) -> f64 {
    (pct * 10.0).round() / 10.0
}

/// Точный pct по чанкам: (files_done + chunks_done/total_chunks) / total_files.
fn exact_pct(
    files_done: usize,
    chunks_done: usize,
    total_chunks: usize,
    total_files: usize,
) -> f64 {
    if total_files == 0 || total_chunks == 0 {
        return 0.0;
    }
    (files_done as f64 + chunks_done as f64 / total_chunks as f64) / total_files as f64 * 100.0
}

// --- прогресс: общее состояние воркера и тикера ----------------------------------

/// Состояние чанк-лупа одного файла (воркер пишет, тикер читает).
struct ChunkState {
    total_chunks: usize,
    chunks_done: usize,
    /// Скользящее среднее времени чанка (кумулятивное); 0 — пока нет данных.
    avg_chunk_secs: f64,
    /// Момент старта текущего (незавершённого) чанка.
    cur_started: Option<Instant>,
}

impl ChunkState {
    fn new(total_chunks: usize) -> Self {
        Self {
            total_chunks,
            chunks_done: 0,
            avg_chunk_secs: 0.0,
            cur_started: None,
        }
    }

    /// Обновление воркером после завершения чанка (кумулятивное среднее).
    fn record_chunk(&mut self, secs: f64) {
        let done = self.chunks_done as f64;
        self.avg_chunk_secs = if done == 0.0 {
            secs
        } else {
            (self.avg_chunk_secs * done + secs) / (done + 1.0)
        };
        self.chunks_done += 1;
        self.cur_started = Some(Instant::now());
    }

    /// Оценочная доля текущего файла (0..1) по среднему времени чанка:
    /// завершённые чанки + доля «чанка в полёте» (кап по 1.0).
    fn estimated_file_frac(&self) -> f64 {
        if self.total_chunks == 0 {
            return 0.0;
        }
        let in_flight = self
            .cur_started
            .map(|t| (t.elapsed().as_secs_f64() / self.avg_chunk_secs).min(1.0))
            .unwrap_or(0.0);
        (self.chunks_done as f64 + in_flight) / self.total_chunks as f64
    }
}

// --- движок ------------------------------------------------------------------------

enum BackendSource {
    Choice(DeviceChoice),
    Planned(DevicePlan),
    Custom(BackendFactory),
}

/// Нативный движок разделения ([`EngineOps`]): DSP-конвейер крейта + ONNX
/// через [`InferenceBackend`]. Одна сессия на батч («model hot»), ретрай
/// per-file 1+1, мягкая отмена по [`AtomicBool`].
pub struct NativeEngine {
    /// Путь к ONNX-модели (граф bs_roformer_sw_6stem_fp32).
    model_path: PathBuf,
    source: BackendSource,
    per_file_progress: bool,
    normalize: bool,
    /// Флаг мягкой отмены (взводится `kill_current_engine`).
    cancelled: Arc<AtomicBool>,
    /// Приёмник `[engine]`-строк (диагностика ретраев). По умолчанию
    /// `eprintln!` (CLI); TUI подставляет канал событий.
    on_stderr: StderrSink,
}

impl std::fmt::Debug for NativeEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeEngine")
            .field("model_path", &self.model_path)
            .finish_non_exhaustive()
    }
}

impl NativeEngine {
    /// Движок из пути к ONNX-модели и выбора устройства (фабрика —
    /// продакшн, её диагностика — в тот же sink, что и строки ретраев).
    pub fn new(model_path: &Path, device: DeviceChoice) -> Self {
        Self::with_source(model_path, BackendSource::Choice(device))
    }

    /// CLI и TUI передают уже объявленный план, без повторного замера VRAM.
    pub fn from_plan(model_path: &Path, plan: DevicePlan) -> Self {
        Self::with_source(model_path, BackendSource::Planned(plan))
    }

    fn with_source(model_path: &Path, source: BackendSource) -> Self {
        Self {
            model_path: model_path.to_path_buf(),
            source,
            per_file_progress: false,
            normalize: false,
            cancelled: Arc::new(AtomicBool::new(false)),
            on_stderr: eprintln_sink(),
        }
    }

    fn build_backend(&self) -> Result<BuiltBackend, AppError> {
        match &self.source {
            BackendSource::Choice(choice) => default_backend_factory_with(
                Arc::clone(&self.on_stderr),
                choice.clone(),
            )(&self.model_path),
            BackendSource::Planned(plan) => {
                build_backend_with_plan(plan, &self.model_path, &self.on_stderr)
            }
            BackendSource::Custom(factory) => factory(&self.model_path),
        }
    }

    /// Builder: подмена фабрики бэкенда (тесты — моки без GPU).
    pub fn with_backend_factory(mut self, factory: BackendFactory) -> Self {
        self.source = BackendSource::Custom(factory);
        self
    }

    /// Один коэффициент на запись до разделения; баланс стемов сохраняется.
    pub fn with_normalization(mut self, enabled: bool) -> Self {
        self.normalize = enabled;
        self
    }

    /// В очереди TUI шкала относится к строке, а не ко всему батчу CLI.
    pub(crate) fn with_file_progress(mut self) -> Self {
        self.per_file_progress = true;
        self
    }

    /// Builder: приёмник `[engine]`-строк (диагностика в TUI/CLI).
    pub fn on_stderr(mut self, sink: Box<dyn Fn(&str) + Send + Sync>) -> Self {
        self.on_stderr = Arc::from(sink);
        self
    }
}

impl EngineOps for NativeEngine {
    /// Один вызов на батч: сборка бэкенда → per-file (ретрай 1+1) → `batch_done`.
    ///
    /// Сбой загрузки модели отказывает все файлы;
    /// отказ одного файла батч не останавливает. Отмена (`kill_current_engine`)
    /// завершает текущий файл и все оставшиеся `file_error`-ами.
    fn separate_batch(
        &self,
        files: &[PathBuf],
        output_dir: &Path,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<(), AppError> {
        if files.is_empty() {
            return Ok(());
        }

        let first = files[0].to_string_lossy().into_owned();
        on_event(progress(&first, "load", 0.0, false));

        let built = match self.build_backend() {
            Ok(built) => built,
            Err(err) => {
                // Сбой загрузки модели отказывает все файлы батча.
                let message = format!("model load failed: {err}");
                for file in files {
                    on_event(EngineEvent::FileError {
                        file: file.to_string_lossy().into_owned(),
                        error: message.clone(),
                    });
                }
                on_event(EngineEvent::BatchDone {
                    ok: 0,
                    failed: files.len() as u32,
                });
                return Ok(());
            }
        };
        on_event(progress(&first, "load", 100.0, false));
        on_event(EngineEvent::Device { name: built.device });

        let stft = Stft::new();
        let (mut ok, mut failed) = (0u32, 0u32);
        for (index, file) in files.iter().enumerate() {
            if self.cancelled.load(Ordering::Relaxed) {
                failed += 1;
                on_event(EngineEvent::FileError {
                    file: file.to_string_lossy().into_owned(),
                    error: CANCELLED.to_string(),
                });
                continue;
            }
            let path = file.to_string_lossy().into_owned();
            on_event(progress(&path, "separate", 0.0, false));
            let (completed, total) = if self.per_file_progress {
                (0, 1)
            } else {
                (index, files.len())
            };
            let (done, last_error) = self.separate_file_with_retry(
                &built.backend,
                &stft,
                file,
                &path,
                completed,
                total,
                output_dir,
                on_event,
            );
            if done {
                ok += 1;
            } else {
                failed += 1;
                on_event(EngineEvent::FileError {
                    file: path,
                    error: last_error,
                });
            }
        }
        on_event(EngineEvent::BatchDone { ok, failed });
        Ok(())
    }

    /// Мягкая отмена: флаг проверяется между чанками и перед ретраем.
    fn kill_current_engine(&self) {
        self.cancel_flag().store(true, Ordering::Relaxed);
    }
}

impl NativeEngine {
    /// Общий флаг отмены: тот же, что взводит [`EngineOps::kill_current_engine`]
    /// (TUI/тесты могут держать хендл и гасить чанк-луп извне).
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }
}

fn progress(file: &str, stage: &str, pct: f64, estimated: bool) -> EngineEvent {
    EngineEvent::Progress {
        file: file.to_string(),
        stage: stage.to_string(),
        pct: round_pct(pct),
        estimated,
    }
}

impl NativeEngine {
    /// Обработка одного файла с ретраем 1+1: `(успех, текст последней ошибки)`.
    /// Отмена прерывает ретрай-цикл сразу (повтор при отмене бессмыслен).
    #[allow(clippy::too_many_arguments)] // плоский контекст: файл + индексы прогресса + колбэк
    fn separate_file_with_retry(
        &self,
        backend: &Arc<dyn InferenceBackend>,
        stft: &Stft,
        file: &Path,
        path: &str,
        files_done: usize,
        total_files: usize,
        output_dir: &Path,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> (bool, String) {
        let Some(stem) = file.file_stem() else {
            return (false, format!("некорректное имя аудиофайла: {path}"));
        };
        let target = output_dir.join(stem);
        match target.symlink_metadata() {
            Ok(meta)
                if meta.is_dir()
                    && fs::read_dir(&target).is_ok_and(|mut dir| dir.next().is_none()) => {}
            Ok(_) => {
                return (
                    false,
                    format!(
                        "рабочий путь `{}` занят; выбери пустой рабочий каталог",
                        target.display()
                    ),
                )
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return (false, format!("{}: {e}", target.display())),
        }
        // Один временный PCM на текущий файл, в том числе при ретрае.
        let decoded = match super::input::decode(file, output_dir, self.normalize, &self.cancelled)
        {
            Ok(decoded) => decoded,
            Err(err) => return (false, err.to_string()),
        };
        let pcm = if let Some(decoded) = &decoded {
            on_event(EngineEvent::Decoded {
                file: file.into(),
                pcm: decoded.path.clone(),
            });
            decoded.path.as_path()
        } else {
            file
        };
        let gain = if self.normalize {
            match input_gain(pcm, output_dir, &self.cancelled, &self.on_stderr) {
                Ok(gain) => gain,
                Err(err) => return (false, err.to_string()),
            }
        } else {
            1.0
        };
        let mut last_error = "unknown error".to_string();
        for attempt in 1..=ATTEMPTS_PER_FILE {
            if self.cancelled.load(Ordering::Relaxed) {
                return (false, CANCELLED.to_string());
            }
            match self.separate_one(
                backend,
                stft,
                pcm,
                gain,
                path,
                files_done,
                total_files,
                &target,
                on_event,
            ) {
                Ok((stems, seconds)) => {
                    on_event(EngineEvent::FileDone {
                        file: path.to_string(),
                        stems,
                        seconds,
                    });
                    return (true, String::new());
                }
                Err(err) => {
                    last_error = err.to_string();
                    (self.on_stderr)(&format!(
                        "[engine] attempt {attempt}/{ATTEMPTS_PER_FILE} failed for {}: {last_error}",
                        file.display()
                    ));
                }
            }
        }
        (false, last_error)
    }

    /// Полный конвейер одного файла (одна попытка): WAV → ресемпл → чанк-луп
    /// (воркер-поток + est-тикер) с потоковой записью 6 FLAC 24-bit (ресемпл
    /// обратно — по стему в sink, без накопления выходов).
    /// Возвращает (пути стемов, секунды попытки).
    #[allow(clippy::too_many_arguments)]
    fn separate_one(
        &self,
        backend: &Arc<dyn InferenceBackend>,
        stft: &Stft,
        pcm: &Path,
        gain: f64,
        original: &str,
        files_done: usize,
        total_files: usize,
        target: &Path,
        on_event: &mut dyn FnMut(EngineEvent),
    ) -> Result<(Vec<String>, f64), AppError> {
        let started = Instant::now();
        // 1. Исходный или декодированный WAV читается блоками.
        let reader = WavBlockReader::open(pcm).map_err(|err| match err {
            AppError::Dsp(msg) => {
                AppError::Dsp(format!("{msg} (WAV: PCM 16/24/32 бит или float32)"))
            }
            other => other,
        })?;
        // 2. Из любой поддерживаемой частоты сразу в частоту модели.
        // Частоту выхода выбираем отдельно, длину считаем по исходным кадрам.
        let input_rate = reader.sample_rate();
        let mut source = WavChunkSource::new(reader)?;
        source.gain = gain;
        let stem_rate = match input_rate {
            48_000 | 96_000 | 192_000 => 48_000,
            _ => MODEL_SAMPLE_RATE,
        };
        let stem_frames = expected_len(source.reader.num_frames(), input_rate, stem_rate);
        let seconds = source.reader.num_frames() as f64 / f64::from(input_rate);
        let name = Path::new(original)
            .file_name()
            .unwrap_or_default()
            .to_string_lossy();
        (self.on_stderr)(&format!(
            "[engine] preflight: {name} · {seconds:.2} s · PCM {} ch / {} bit · {input_rate} Hz → model {MODEL_SAMPLE_RATE} Hz → FLAC {stem_rate} Hz / 24 bit",
            source.reader.channels, source.reader.bits
        ));

        // 3. Чанк-луп в воркер-потоке; главный поток тикает прогресс
        // (on_event не Send — события эмитятся только из вызывающего потока).
        // Длина стемов берётся до округления в частоте модели.
        let work = target.parent().expect("путь построен из каталога и имени");
        let stage = StagedDir::new(work)?;
        // Не блокируем сжимаемое аудио по наихудшей оценке размера FLAC.
        let pcm_bytes = stem_frames as u64 * 6 * NUM_STEMS as u64;
        let available = crate::local_fs::available_bytes(stage.path())?;
        (self.on_stderr)(&format!(
            "[engine] {}work: {} MiB free · PCM estimate for 6 stems: {} MiB · output: lossless FLAC",
            if available < pcm_bytes {
                "warning: "
            } else {
                ""
            },
            available >> 20,
            pcm_bytes.div_ceil(1 << 20)
        ));
        let mut sink = StemSink::new(stage.path(), stem_rate, stem_frames)?;
        if self.normalize {
            let scratch = stem_frames as u64 * 8 * NUM_STEMS as u64;
            crate::local_fs::check_space(work, scratch + stem_frames as u64 * 6, available)?;
            (self.on_stderr)(&format!(
                "[engine] Auto · temporary float stems: {} MiB",
                scratch.div_ceil(1 << 20)
            ));
            sink.spool = Some(StemSpool::new(
                work,
                stem_rate,
                stem_frames,
                Arc::clone(&self.on_stderr),
            )?);
        }
        let state = Arc::new(Mutex::new(ChunkState::new(num_chunks(
            source.num_samples(),
        ))));
        let clipped = run_with_progress(
            backend,
            stft,
            source,
            sink,
            &self.cancelled,
            state,
            files_done,
            total_files,
            original,
            on_event,
        )?;

        let check = || {
            if self.cancelled.load(Ordering::Relaxed) {
                Err(AppError::Dsp(CANCELLED.into()))
            } else {
                Ok(())
            }
        };
        if self.normalize && clipped != 0 {
            return Err(AppError::Dsp(format!("Auto: {clipped} clipped samples")));
        }
        (self.on_stderr)(&format!(
            "[engine] {}{name} · clipped samples: {clipped} · verifying FLAC",
            if clipped > 0 { "warning: " } else { "" }
        ));
        for path in stem_output_paths(stage.path()) {
            check()?;
            if super::flac_stream::verify_flac(&path, &check)? != (stem_rate, stem_frames as u64) {
                return Err(AppError::Dsp(format!(
                    "`{}`: неверная частота или длительность FLAC",
                    path.display()
                )));
            }
        }
        check()?;
        stage.publish(target)?;
        (self.on_stderr)(&format!(
            "[engine] {name} · 6 FLAC verified · {stem_frames} frames"
        ));
        let seconds = (started.elapsed().as_secs_f64() * 100.0).round() / 100.0;
        Ok((
            stem_output_paths(target)
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            seconds,
        ))
    }
}

/// Чанк-луп в воркер-потоке + тикер прогресса в главном потоке: `source` читает
/// WAV блоками и подаёт чанки частоты модели по одному, готовые порции стемов
/// сразу уходят в `sink` (без накопления выходов в памяти), после
/// последнего чанка — `sink.finish()`. `Ok` — только если и конвейер, и `finish`
/// успешны.
#[allow(clippy::too_many_arguments)]
fn run_with_progress(
    backend: &Arc<dyn InferenceBackend>,
    stft: &Stft,
    mut source: WavChunkSource,
    mut sink: StemSink,
    cancel: &AtomicBool,
    state: Arc<Mutex<ChunkState>>,
    files_done: usize,
    total_files: usize,
    file: &str,
    on_event: &mut dyn FnMut(EngineEvent),
) -> Result<u64, AppError> {
    let (tx, rx) = std::sync::mpsc::channel();
    let worker_state = Arc::clone(&state);
    // `move` обязателен: tx уходит воркеру — при его панике channel рвётся
    // (Disconnected), а тикер не зацикливается на живом sender'е.
    thread::scope(|scope| {
        scope.spawn(move || {
            let result = separate_signal_stream(
                backend,
                stft,
                source.num_samples(),
                |seg| source.chunk(seg),
                |portion| sink.push(portion),
                cancel,
                |_chunks_done, secs| {
                    if let Ok(mut snapshot) = worker_state.lock() {
                        snapshot.record_chunk(secs);
                    }
                },
            );
            // FileDone (выше по стеку) — только после finish всех писателей.
            let result = result.and_then(|()| sink.finish(cancel));
            let _ = tx.send(result);
        });
        let mut emitted_chunks = 0usize;
        loop {
            match rx.recv_timeout(EST_TICK) {
                Ok(result) => break result,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    break Err(AppError::Dsp("native engine worker panicked".to_string()));
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    let Ok(snapshot) = state.lock() else {
                        continue; // мьютекс отравлен — ниже придёт Disconnected
                    };
                    if snapshot.avg_chunk_secs == 0.0 {
                        continue; // ещё нет завершённых чанков — данных для событий нет
                    }
                    if snapshot.chunks_done != emitted_chunks {
                        // Точный прогресс: граница чанка только что пройдена.
                        emitted_chunks = snapshot.chunks_done;
                        let pct = exact_pct(
                            files_done,
                            snapshot.chunks_done,
                            snapshot.total_chunks,
                            total_files,
                        );
                        on_event(progress(file, "separate", pct, false));
                    } else if snapshot.chunks_done < snapshot.total_chunks {
                        // После последнего чанка идёт запись FLAC, не откатываем 100% к 95%.
                        // Оценка между чанками по скользящему среднему (est, кап 95%).
                        let pct = (files_done as f64 + snapshot.estimated_file_frac())
                            / total_files as f64
                            * 100.0;
                        on_event(progress(file, "separate", pct.min(EST_CAP_PCT), true));
                    }
                }
            }
        }
    })
}

/// `Vec<Vec<f32>>` (длина 2) → `[Vec<f32>; 2]` (контракт resample_stereo).
/// Только тесты: офлайн-эталон прежнего пути.
#[cfg(test)]
fn into_pair(mut channels: Vec<Vec<f32>>) -> [Vec<f32>; 2] {
    assert!(
        channels.len() == 2,
        "resample_stereo возвращает ровно 2 канала"
    );
    let right = channels.pop().expect("len == 2 проверен");
    let left = channels.pop().expect("len == 2 проверен");
    [left, right]
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::engine::chunker::{chunk_signal, merge_chunks};
    use crate::engine::STEP_SAMPLES;
    use std::cell::Cell;

    /// Детерминированный LCG-сигнал (без rand-крейта).
    fn lcg_signal(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let uniform = ((state >> 33) as f32) / (u32::MAX as f32);
                uniform * 2.0 - 1.0
            })
            .collect()
    }

    const OUT_LEN: usize = NUM_STEMS * 2 * SPEC_LEN;
    const IN_LEN: usize = 2 * SPEC_LEN;

    /// Сигнатура ответа мок-бэкенда: (spec_real, spec_imag) → (out_real, out_imag).
    type ResponseFn = dyn Fn(&[f32], &[f32]) -> (Vec<f32>, Vec<f32>) + Send + Sync;

    /// Мок-бэкенд: ответ из замыкания, счётчик вызовов, отказ после N успехов.
    struct MockBackend {
        response: Box<ResponseFn>,
        calls: AtomicUsize,
        fail_after: usize,
        seen_inputs: Mutex<Vec<(Vec<f32>, Vec<f32>)>>,
    }

    impl MockBackend {
        /// Ответ из замыкания (счётчик вызовов всегда ведётся).
        fn responding(
            f: impl Fn(&[f32], &[f32]) -> (Vec<f32>, Vec<f32>) + Send + Sync + 'static,
        ) -> Self {
            Self {
                response: Box::new(f),
                calls: AtomicUsize::new(0),
                fail_after: usize::MAX,
                seen_inputs: Mutex::new(Vec::new()),
            }
        }

        /// Тишина на выходе.
        fn zeros() -> Self {
            Self::responding(|_, _| (vec![0.0f32; OUT_LEN], vec![0.0f32; OUT_LEN]))
        }

        /// Отказ после `n` успешных вызовов (для ретрай-сценариев).
        fn failing_after(self, n: usize) -> Self {
            Self {
                fail_after: n,
                ..self
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl InferenceBackend for MockBackend {
        fn run(
            &self,
            spec_real: &[f32],
            spec_imag: &[f32],
        ) -> Result<(Vec<f32>, Vec<f32>), AppError> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            self.seen_inputs
                .lock()
                .expect("inputs lock")
                .push((spec_real.to_vec(), spec_imag.to_vec()));
            if call >= self.fail_after {
                return Err(AppError::Dsp("mock backend forced failure".to_string()));
            }
            Ok((self.response)(spec_real, spec_imag))
        }
    }

    /// Фабрика, отдающая единственный захваченный бэкенд.
    fn factory_of(backend: Arc<dyn InferenceBackend>) -> BackendFactory {
        let holder = Mutex::new(Some(backend));
        Arc::new(move |_| {
            holder
                .lock()
                .expect("factory lock")
                .take()
                .map(|backend| BuiltBackend {
                    backend,
                    device: "mock".to_string(),
                })
                .ok_or_else(|| AppError::Dsp("mock factory exhausted".to_string()))
        })
    }

    // --- чистые функции --------------------------------------------------------

    #[test]
    fn deinterleave_splits_frames_into_planar_channels() {
        let frames = vec![[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]];
        let [l, r] = deinterleave(&frames);
        assert_eq!(l, vec![0.1, 0.3, 0.5]);
        assert_eq!(r, vec![0.2, 0.4, 0.6]);
    }

    #[test]
    fn exact_pct_formula_matches_spec() {
        assert_eq!(exact_pct(0, 0, 4, 2), 0.0);
        assert_eq!(exact_pct(0, 2, 4, 2), 25.0);
        assert_eq!(exact_pct(0, 4, 4, 2), 50.0);
        assert_eq!(exact_pct(1, 4, 4, 2), 100.0);
    }

    #[test]
    fn round_pct_keeps_one_decimal() {
        assert_eq!(round_pct(12.34), 12.3);
        assert_eq!(round_pct(12.36), 12.4);
    }

    #[test]
    fn short_cuda_reason_missing_library() {
        let err = AppError::Dsp(
            "ort: /onnxruntime_src/.../provider_bridge_ort.cc:2043 [ONNXRuntimeError] : 1 : FAIL : \
             Failed to load library /home/someuser/.models/ort/libonnxruntime_providers_cuda.so \
             with error: libcublasLt.so.12: cannot open shared object file: No such file or directory"
                .into(),
        );
        assert_eq!(short_cuda_reason(&err), "CUDA-библиотеки не найдены");
    }

    #[test]
    fn short_cuda_reason_arch_mismatch() {
        let err = AppError::Dsp(
            "ort: CUDA failure 803: system has unsupported display driver / cuda driver combination \
             (CUBLAS ARCH_MISMATCH)".into(),
        );
        assert_eq!(
            short_cuda_reason(&err),
            "GPU не поддерживается этой сборкой CUDA"
        );
    }

    #[test]
    fn short_cuda_reason_no_device() {
        let err = AppError::Dsp("ort: no CUDA-capable device is detected".into());
        assert_eq!(short_cuda_reason(&err), "CUDA-устройство не найдено");
    }

    #[test]
    fn short_cuda_reason_provider_not_initialized() {
        // Боевой кейс: cuDNN-под-библиотеки не нашлись в рантайме — EP-фабрика
        // ORT отклонила сессию с именем типа провайдера в тексте (пути
        // маскируются). Причина — по существу: драйвер/библиотеки.
        let err = AppError::Dsp(
            "dsp error: ort: /models/ort/libonnxruntime.so static onnxruntime::CUDAExecutionProvider \
             initialization failed"
                .into(),
        );
        assert_eq!(
            short_cuda_reason(&err),
            "провайдер CUDA не инициализировался (драйвер/библиотеки)"
        );
    }

    #[test]
    fn short_cuda_reason_provider_forms_composed_journal_line() {
        // Оба написания имени типа (CUDAExecution*/CUDAExecutionProvider*)
        // дают один случай; собранная build_backend строка журнала —
        // ровно боевая формулировка.
        for text in [
            "ort: static onnxruntime::CUDAExecutionProvider init failed",
            "ort: CUDAExecution failure on session commit",
        ] {
            let reason = short_cuda_reason(&AppError::Dsp(text.into()));
            assert_eq!(
                format!("[engine] CUDA EP недоступен: {reason}; fallback на CPU EP"),
                "[engine] CUDA EP недоступен: провайдер CUDA не инициализировался \
                 (драйвер/библиотеки); fallback на CPU EP"
            );
        }
    }

    #[test]
    fn short_cuda_reason_unknown_masks_paths_and_truncates() {
        let err = AppError::Dsp(format!(
            "/home/someuser/very/long/path/segment_one/segment_two: weird failure {}",
            "x".repeat(120)
        ));
        let got = short_cuda_reason(&err);
        assert!(got.contains("<path>"), "путь замаскирован: {got}");
        assert!(got.ends_with('…'), "длинный текст обрезан с многоточием");
        assert!(got.chars().count() <= 60);
        assert!(!got.contains("someuser"), "без имён пользователя");
    }

    /// Коллектор `[engine]`-строк: общий Vec для sink-замыканий.
    fn line_collector() -> Arc<Mutex<Vec<String>>> {
        Arc::new(Mutex::new(Vec::new()))
    }

    #[test]
    fn auto_cuda_failure_is_error_without_cpu_fallback() {
        // Отказ EP проверяется независимо от наличия ORT и CUDA на машине.
        let lines = line_collector();
        let collector = Arc::clone(&lines);
        let sink: StderrSink = Arc::new(move |line: &str| {
            collector.lock().expect("sink mutex").push(line.to_string());
        });
        let plan = DevicePlan::Cuda {
            device_id: 1,
            gpu: device::GpuEntry {
                index: 0,
                name: "Test".into(),
                uuid: "test".into(),
                free_mib: Some(8192),
            },
        };
        let Err(err) = build_session(&plan, &sink, |ep| {
            assert_eq!(ep, Ep::Cuda { device_id: 1 });
            Err(AppError::Dsp("CUDAExecutionProvider: test failure".into()))
        }) else {
            panic!("CUDA обязан отказать");
        };
        let text = err.to_string();
        assert!(
            text.contains("model load failed: CUDA"),
            "ошибка CUDA: {text}"
        );
        assert!(!text.contains("; CPU"), "CPU EP не вызывался: {text}");
        let got = lines.lock().expect("sink mutex");
        assert!(
            got.iter().any(|l| l.contains("CUDA недоступен")),
            "диагностика отказа — в sink, реально: {got:?}"
        );
        assert!(
            !got.iter().any(|l| l.contains("fallback на CPU EP")),
            "строки фолбэка больше нет: {got:?}"
        );
    }

    #[test]
    fn explicit_cpu_plan_labels_device_cpu_without_cuda() {
        // Явный CPU: устройство помечено cpu, CUDA-путей нет ни в ошибке,
        // ни в sink-диагностике.
        let lines = line_collector();
        let collector = Arc::clone(&lines);
        let sink: StderrSink = Arc::new(move |line: &str| {
            collector.lock().expect("sink mutex").push(line.to_string());
        });
        let plan = DevicePlan::Cpu;
        let Err(err) = build_session(&plan, &sink, |ep| {
            assert_eq!(ep, Ep::Cpu);
            Err(AppError::Dsp("invalid model".into()))
        }) else {
            panic!("CPU обязан отказать");
        };
        let text = err.to_string();
        assert!(
            text.contains("model load failed: CPU"),
            "ошибка CPU: {text}"
        );
        assert!(!text.contains("CUDA"), "без упоминания CUDA: {text}");
        let got = lines.lock().expect("sink mutex");
        assert!(
            got.iter().any(|l| l.contains("устройство: CPU")),
            "диагностика CPU — в sink, реально: {got:?}"
        );
    }

    #[test]
    fn missing_ort_preserves_full_path_and_is_not_reported_as_cuda_failure() {
        let lines = line_collector();
        let collector = Arc::clone(&lines);
        let sink: StderrSink = Arc::new(move |line| collector.lock().unwrap().push(line.into()));
        let detail =
            "ORT_DYLIB_PATH указывает не на файл: /opt/missing/very-long-path/libonnxruntime.so";
        let plan = DevicePlan::Cuda {
            device_id: 0,
            gpu: device::GpuEntry {
                index: 0,
                name: "RTX".into(),
                uuid: "test".into(),
                free_mib: Some(4096),
            },
        };
        for choice in [plan, DevicePlan::Cpu] {
            let Err(err) =
                build_session(&choice, &sink, |_| Err(AppError::OrtRuntime(detail.into())))
            else {
                panic!("ожидалась ошибка ORT");
            };
            assert!(err.to_string().contains(detail));
            assert!(!err.to_string().contains("CUDA"));
        }
        let logs = lines.lock().unwrap();
        assert_eq!(logs.iter().filter(|line| line.contains(detail)).count(), 2);
        assert!(!logs.iter().any(|line| line.contains("CUDA недоступен")));
    }

    #[test]
    fn factory_with_missing_gpu_choice_fails_explicitly() {
        // Недоступный сохранённый UUID: фабрика отказывает до ORT с явным
        // сообщением (перечисление недоступно — фиктивный UUID не найдётся
        // ни на одной машине), диагностика — в sink, тихого CPU нет.
        let lines = line_collector();
        let collector = Arc::clone(&lines);
        let sink: StderrSink = Arc::new(move |line: &str| {
            collector.lock().expect("sink mutex").push(line.to_string());
        });
        let factory = default_backend_factory_with(
            sink,
            DeviceChoice::Cuda {
                uuid: "hexastem-fake-dead-beef".to_string(),
            },
        );
        let fake = std::env::temp_dir().join("hexastem_no_such_model.onnx");
        let Err(err) = factory(&fake) else {
            panic!("карта вне перечисления — явная ошибка");
        };
        assert!(err.to_string().contains("недоступна"), "{err}");
        let got = lines.lock().expect("sink mutex");
        assert!(
            got.iter().any(|l| l.contains("device:")),
            "диагностика выбора — в sink, реально: {got:?}"
        );
    }

    #[test]
    fn on_stderr_builder_rewires_factory_diagnostics() {
        // Builder on_stderr перепривязывает и дефолтную фабрику: прогон
        // с несуществующей моделью отказывает файлы, а диагностика отказа
        // CUDA идёт в sink движка (CPU-фолбэка нет).
        let lines = line_collector();
        let collector = Arc::clone(&lines);
        let engine = NativeEngine::new(
            Path::new("/hexastem/definitely_missing.onnx"),
            DeviceChoice::Auto,
        )
        .on_stderr(Box::new(move |line: &str| {
            collector.lock().expect("sink mutex").push(line.to_string());
        }));
        let out = std::env::temp_dir().join(format!("hexastem_sink_out_{}", std::process::id()));
        let mut events = Vec::new();
        let result =
            engine.separate_batch(&[PathBuf::from("take.wav")], &out, &mut |e| events.push(e));
        assert!(result.is_ok(), "сбой фабрики — отказы файлов, не паника");
        assert!(
            events
                .iter()
                .any(|e| matches!(e, EngineEvent::FileError { error, .. }
                if error.contains("model load failed"))),
            "файлы отказом из-за модели: {events:?}"
        );
        let got = lines.lock().expect("sink mutex");
        assert!(
            got.iter()
                .any(|l| l.contains("CUDA недоступен") || l.contains("ONNX Runtime:")),
            "диагностика отказа фабрики — в sink движка, реально: {got:?}"
        );
        assert!(
            !got.iter().any(|l| l.contains("fallback на CPU EP")),
            "CPU-фолбэка нет: {got:?}"
        );
    }

    #[test]
    fn stem_output_paths_follow_expected_layout() {
        let paths = stem_output_paths(Path::new("/tmp/out/song"));
        let actual: Vec<String> = paths
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let expected: Vec<String> = STEM_NAMES
            .iter()
            .map(|stem| format!("/tmp/out/song/{stem}.flac"))
            .collect();
        assert_eq!(actual, expected, "раскладка и имена стемов");
    }

    #[test]
    fn chunk_state_estimates_fraction_from_rolling_average() {
        let mut state = ChunkState::new(4);
        assert_eq!(state.estimated_file_frac(), 0.0);
        state.record_chunk(1.0);
        assert_eq!(state.chunks_done, 1);
        assert_eq!(state.avg_chunk_secs, 1.0);
        state.record_chunk(1.0);
        assert!(
            (state.avg_chunk_secs - 1.0).abs() < 1e-12,
            "среднее стабильно"
        );
        let frac = state.estimated_file_frac();
        assert!((0.5..=0.75).contains(&frac), "frac = {frac}");
    }

    // --- separate_chunk: лейаут тензора ------------------------------------------

    #[test]
    fn separate_chunk_input_is_channel_major_stft_concat() {
        let stft = Stft::new();
        let chunk_l: Vec<f32> = (0..CHUNK_SAMPLES)
            .map(|i| (i as f32 * 0.01).sin() * 0.3)
            .collect();
        let chunk_r: Vec<f32> = (0..CHUNK_SAMPLES)
            .map(|i| (i as f32 * 0.017).cos() * 0.2)
            .collect();

        let backend =
            MockBackend::responding(|_, _| (vec![0.0f32; OUT_LEN], vec![0.0f32; OUT_LEN]));
        let _ = separate_chunk(&backend, &stft, &chunk_l, &chunk_r).expect("chunk ok");

        let inputs = backend.seen_inputs.lock().expect("inputs");
        let (real, imag) = &inputs[0];
        assert_eq!(real.len(), IN_LEN, "вход [1,2,1025,345] в плоском виде");
        assert_eq!(imag.len(), IN_LEN);
        // Ось 1 — каналы: [0..SPEC_LEN) = STFT(L), [SPEC_LEN..2*SPEC_LEN) = STFT(R).
        let (expect_l_real, expect_l_imag) = stft.forward(&chunk_l).expect("forward L");
        let (expect_r_real, expect_r_imag) = stft.forward(&chunk_r).expect("forward R");
        assert_eq!(&real[..SPEC_LEN], &expect_l_real[..], "канал 0 = STFT(L)");
        assert_eq!(&real[SPEC_LEN..], &expect_r_real[..], "канал 1 = STFT(R)");
        assert_eq!(&imag[..SPEC_LEN], &expect_l_imag[..]);
        assert_eq!(&imag[SPEC_LEN..], &expect_r_imag[..]);
    }

    #[test]
    fn separate_chunk_slices_output_per_stem_and_channel() {
        // Бэкенд кладёт в каждый слайс (stem, channel) спектр СВОЕГО входного
        // канала с множителем (stem+1): после iSTFT стем s ≈ канал×(s+1) —
        // это проверяет индексацию выхода по обеим осям.
        let stft = Stft::new();
        let chunk_l: Vec<f32> = (0..CHUNK_SAMPLES)
            .map(|i| (i as f32 * 0.011).sin() * 0.25)
            .collect();
        let chunk_r: Vec<f32> = (0..CHUNK_SAMPLES)
            .map(|i| (i as f32 * 0.019).sin() * 0.25)
            .collect();
        let (l_real, l_imag) = stft.forward(&chunk_l).expect("forward");
        let (r_real, r_imag) = stft.forward(&chunk_r).expect("forward");

        let backend = MockBackend::responding(move |_real, _imag| {
            let mut out_real = vec![0.0f32; OUT_LEN];
            let mut out_imag = vec![0.0f32; OUT_LEN];
            for stem in 0..NUM_STEMS {
                let gain = (stem + 1) as f32;
                for (channel, (src_real, src_imag)) in [(&l_real, &l_imag), (&r_real, &r_imag)]
                    .into_iter()
                    .enumerate()
                {
                    let base = (stem * 2 + channel) * SPEC_LEN;
                    for i in 0..SPEC_LEN {
                        out_real[base + i] = src_real[i] * gain;
                        out_imag[base + i] = src_imag[i] * gain;
                    }
                }
            }
            (out_real, out_imag)
        });

        let stems = separate_chunk(&backend, &stft, &chunk_l, &chunk_r).expect("chunk ok");
        assert_eq!(stems.len(), NUM_STEMS);
        for (stem, pair) in stems.iter().enumerate() {
            let gain = (stem + 1) as f32;
            // iSTFT∘STFT ≈ identity (точность roundtrip ~1e-4, см. stft.rs);
            // края (±N_FFT) не проверяем, как в тестах stft.
            for (channel, source) in [&chunk_l, &chunk_r].into_iter().enumerate() {
                let out = &pair[channel];
                assert_eq!(out.len(), CHUNK_SAMPLES);
                for (i, (&a, &b)) in out.iter().zip(source).enumerate().skip(2_048).take(10_000) {
                    assert!(
                        (a - b * gain).abs() < 5e-3 * gain.max(1.0),
                        "stem {stem} ch {channel} pos {i}: {a} vs {}",
                        b * gain
                    );
                }
            }
        }
    }

    // --- separate_signal -----------------------------------------------------------

    #[test]
    fn separate_signal_zeros_backend_yields_silence_full_length() {
        let stft = Stft::new();
        let cancel = AtomicBool::new(false);
        let channels = [lcg_signal(50_000, 7), lcg_signal(50_000, 11)];
        let mut chunks_seen = Vec::new();
        let stems = separate_signal(
            &MockBackend::zeros(),
            &stft,
            &channels,
            &cancel,
            |done, _| chunks_seen.push(done),
        )
        .expect("separate ok");
        assert_eq!(stems.len(), NUM_STEMS);
        for pair in &stems {
            assert_eq!(pair[0].len(), 50_000, "длина = длине входа");
            assert_eq!(pair[1].len(), 50_000);
            assert!(
                pair.iter().all(|c| c.iter().all(|&s| s == 0.0)),
                "нули → тишина"
            );
        }
        assert_eq!(chunks_seen, vec![1], "один чанк на 50k сэмплов");
    }

    #[test]
    fn separate_signal_returns_input_through_two_chunks() {
        // Бэкенд возвращает каждому (stem, channel) спектр соответствующего
        // входного канала: полный конвейер (чанкер → STFT → iSTFT → кроссфейд)
        // обязан вернуть исходный сигнал во всех 6 стемах.
        let stft = Stft::new();
        let cancel = AtomicBool::new(false);
        let n = CHUNK_SAMPLES + STEP_SAMPLES;
        let mono = lcg_signal(n, 0x5EED);
        let channels = [mono.clone(), mono.clone()];
        let backend = MockBackend::responding(|real, imag| {
            let mut out_real = vec![0.0f32; OUT_LEN];
            let mut out_imag = vec![0.0f32; OUT_LEN];
            for stem in 0..NUM_STEMS {
                for channel in 0..2 {
                    let base = (stem * 2 + channel) * SPEC_LEN;
                    out_real[base..base + SPEC_LEN]
                        .copy_from_slice(&real[channel * SPEC_LEN..(channel + 1) * SPEC_LEN]);
                    out_imag[base..base + SPEC_LEN]
                        .copy_from_slice(&imag[channel * SPEC_LEN..(channel + 1) * SPEC_LEN]);
                }
            }
            (out_real, out_imag)
        });
        let stems =
            separate_signal(&backend, &stft, &channels, &cancel, |_, _| {}).expect("separate ok");
        assert_eq!(stems.len(), NUM_STEMS);
        // Края чанков (±N_FFT, reflect-пад + OLA-огибающая) шумят — сверяем
        // только «безопасные зоны»: interior неперекрытой части и центр
        // кроссфейда (оба вкладчика в своей надёжной зоне).
        let safe = |i: usize| {
            let local = i % STEP_SAMPLES;
            (8_192..132_300).contains(&local) || (140_492..168_208).contains(&local)
        };
        for pair in &stems {
            for channel in pair {
                for (i, &a) in channel.iter().enumerate().step_by(997) {
                    assert!(
                        !safe(i) || (a - mono[i]).abs() < 2e-3,
                        "pos {i}: {a} vs {}",
                        mono[i]
                    );
                }
            }
        }
    }

    #[test]
    fn separate_signal_mismatched_channels_is_error() {
        let stft = Stft::new();
        let cancel = AtomicBool::new(false);
        let channels = [vec![0.0; 10], vec![0.0; 9]];
        let err = separate_signal(&MockBackend::zeros(), &stft, &channels, &cancel, |_, _| {})
            .expect_err("расхождение каналов");
        assert!(matches!(err, AppError::Dsp(_)));
    }
    #[test]
    fn separate_signal_empty_input_is_error() {
        let stft = Stft::new();
        let cancel = AtomicBool::new(false);
        let err = separate_signal(
            &MockBackend::zeros(),
            &stft,
            &[Vec::new(), Vec::new()],
            &cancel,
            |_, _| (),
        )
        .expect_err("пустой вход");
        assert!(matches!(err, AppError::Dsp(_)));
    }

    #[test]
    fn separate_signal_cancel_checks_between_chunks() {
        let stft = Stft::new();
        let cancel = Arc::new(AtomicBool::new(false));
        let n = CHUNK_SAMPLES + 1; // ровно 2 чанка
        let mono = lcg_signal(n, 3);
        let channels = [mono.clone(), mono];
        // Отмена взводится после первого чанка → второй не должен стартовать.
        let flag = Arc::clone(&cancel);
        let mut chunks_run = 0usize;
        let result = separate_signal(&MockBackend::zeros(), &stft, &channels, &cancel, |_, _| {
            chunks_run += 1;
            flag.store(true, Ordering::SeqCst);
        });
        assert!(result.is_err(), "отмена должна прервать конвейер");
        assert!(
            matches!(result.unwrap_err(), AppError::Dsp(msg) if msg.contains("cancelled")),
            "текст отмены — в ошибке"
        );
        assert_eq!(chunks_run, 1, "после отмены новые чанки не запускаются");
    }

    #[test]
    fn separate_signal_backend_error_propagates() {
        let stft = Stft::new();
        let cancel = AtomicBool::new(false);
        let channels = [lcg_signal(1000, 1), lcg_signal(1000, 1)];
        let backend =
            Arc::new(MockBackend::responding(|_, _| (Vec::new(), Vec::new())).failing_after(0));
        let err = separate_signal(&*backend, &stft, &channels, &cancel, |_, _| ())
            .expect_err("бэкенд падает");
        assert!(matches!(err, AppError::Dsp(_)));
        assert_eq!(backend.call_count(), 1);
    }

    // --- TDD baseline (03 память/звук): эталон границ overlap-add ---------------
    // Фиксирует прежнее поведение ДО рефакторинга на потоковую обработку:
    // separate_signal == per-chunk separate_chunk + merge_chunks (веса и порядок
    // сложения по позиции обязаны совпасть бит-в-бит), поочерёдность чанков,
    // точная длина выхода. После рефакторинга тест адаптируется под потоковый
    // sink-API с тем же эталоном.

    /// Детерминированный ответ, зависящий от содержимого чанка: разные чанки
    /// дают разные стемы (склейка реально кроссфейдит, а не склеивает тишину).
    /// Лейаут входа/выхода — как у боевого бэкенда: канал-major `[L|R]` на входе,
    /// `(stem*2+channel)*SPEC_LEN`-слайсы на выходе.
    fn linear_response(spec_real: &[f32], spec_imag: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut out_r = Vec::with_capacity(OUT_LEN);
        let mut out_i = Vec::with_capacity(OUT_LEN);
        let per_ch = SPEC_LEN;
        for stem in 0..NUM_STEMS {
            for channel in 0..2 {
                let base = channel * per_ch;
                for (k, &v) in spec_real[base..base + per_ch].iter().enumerate() {
                    out_r.push(v * 0.5 + 0.125 + stem as f32 * 0.001 + k as f32 * 1e-9);
                }
                for &v in &spec_imag[base..base + per_ch] {
                    out_i.push(v * 0.5 - 0.125 + stem as f32 * 0.001);
                }
            }
        }
        (out_r, out_i)
    }

    #[test]
    fn separate_signal_matches_per_chunk_merge_at_boundaries() {
        let stft = Stft::new();
        let cancel = AtomicBool::new(false);
        // 2.5 чанка: обе внутренние границы перекрытия (STEP, CHUNK-OVERLAP) внутри сигнала.
        let n = CHUNK_SAMPLES + STEP_SAMPLES + 60_000;
        let channels = [lcg_signal(n, 0x2026_0330), lcg_signal(n, 0x2026_0331)];
        let backend = Arc::new(MockBackend::responding(linear_response));

        let mut chunk_times = Vec::new();
        let stems = separate_signal(&*backend, &stft, &channels, &cancel, |_, secs| {
            chunk_times.push(secs);
        })
        .expect("separate_signal ok");

        // Поочерёдность: ровно один вызов бэкенда на чанк, в порядке сегментов.
        let total = chunk_signal(&channels[0]).len();
        assert_eq!(backend.call_count(), total, "вызов бэкенда на каждый чанк");
        assert_eq!(chunk_times.len(), total, "on_chunk на каждый чанк");

        // Точная длина выхода для каждого стема и канала.
        for stem in &stems {
            assert_eq!(stem[0].len(), n, "длина выхода == длине входа");
            assert_eq!(stem[1].len(), n, "длина выхода == длине входа");
        }

        // Эталон: те же чанки через отдельные вызовы separate_chunk + merge_chunks.
        let chunks_l = chunk_signal(&channels[0]);
        let chunks_r = chunk_signal(&channels[1]);
        let mut per_stem: Vec<[Vec<Vec<f32>>; 2]> =
            (0..NUM_STEMS).map(|_| [Vec::new(), Vec::new()]).collect();
        for (chunk_l, chunk_r) in chunks_l.iter().zip(&chunks_r) {
            for (stem, pair) in separate_chunk(&*backend, &stft, chunk_l, chunk_r)
                .expect("separate_chunk ok")
                .into_iter()
                .enumerate()
            {
                let [left, right] = pair;
                per_stem[stem][0].push(left);
                per_stem[stem][1].push(right);
            }
        }
        for (stem, acc) in per_stem.into_iter().enumerate() {
            let expect_l = merge_chunks(&acc[0], n).expect("merge ok");
            let expect_r = merge_chunks(&acc[1], n).expect("merge ok");
            assert_eq!(
                stems[stem][0], expect_l,
                "стем {stem} L: склейка на границах расходится с merge_chunks"
            );
            assert_eq!(
                stems[stem][1], expect_r,
                "стем {stem} R: склейка на границах расходится с merge_chunks"
            );
        }
    }

    // --- 03c: потоковый separate_signal_stream (память O(чанк), без collected) ----

    #[test]
    fn overlap_add_stream_matches_merge_chunks_bitwise() {
        // Потоковый overlap_add по сегментам (хвост OVERLAP уходит в следующий
        // чанк) обязан бит-в-бит совпасть с эталонной склейкой merge_chunks.
        for n in [
            1usize,
            1_000,
            STEP_SAMPLES,
            CHUNK_SAMPLES,
            CHUNK_SAMPLES + 1,               // остаток 1 (< OVERLAP)
            CHUNK_SAMPLES + OVERLAP_SAMPLES, // остаток == OVERLAP (только fadeIn)
            CHUNK_SAMPLES + STEP_SAMPLES,    // остаток == STEP
            CHUNK_SAMPLES + STEP_SAMPLES + 60_000,
            3 * STEP_SAMPLES + OVERLAP_SAMPLES, // последний чанк ровно полный
        ] {
            let total = num_chunks(n);
            let last = total - 1;
            let stems: Vec<Vec<StereoChunk>> = (0..total)
                .map(|seg| {
                    (0..NUM_STEMS)
                        .map(|stem| {
                            let base = 0x2026_03C0 + seg as u64 * 100 + stem as u64 * 2;
                            [
                                lcg_signal(CHUNK_SAMPLES, base),
                                lcg_signal(CHUNK_SAMPLES, base + 1),
                            ]
                        })
                        .collect()
                })
                .collect();
            let mut got = vec![Vec::<f32>::new(); NUM_STEMS * 2];
            let mut tail: Option<Vec<StereoChunk>> = None;
            for (seg, chunk) in stems.iter().enumerate() {
                let (portion, next) =
                    overlap_add(chunk, tail.as_deref(), seg, last, n).expect("overlap_add ok");
                let expect_len = if seg < last {
                    STEP_SAMPLES
                } else {
                    n - seg * STEP_SAMPLES
                };
                for pair in &portion {
                    assert_eq!(pair[0].len(), expect_len, "n={n}, seg={seg}");
                    assert_eq!(pair[1].len(), expect_len, "n={n}, seg={seg}");
                }
                for (stem, pair) in portion.iter().enumerate() {
                    got[stem * 2].extend_from_slice(&pair[0]);
                    got[stem * 2 + 1].extend_from_slice(&pair[1]);
                }
                match (&next, seg < last) {
                    (Some(t), true) => {
                        assert!(
                            t.iter()
                                .all(|p| p[0].len() == OVERLAP_SAMPLES
                                    && p[1].len() == OVERLAP_SAMPLES),
                            "n={n}, seg={seg}: хвост — ровно OVERLAP"
                        )
                    }
                    (None, false) => {}
                    (_, _) => panic!("n={n}, seg={seg}: хвост есть только у не-последних чанков"),
                }
                tail = next;
            }
            for stem in 0..NUM_STEMS {
                for ch in 0..2 {
                    let chunks: Vec<Vec<f32>> =
                        stems.iter().map(|seg| seg[stem][ch].clone()).collect();
                    let expect = merge_chunks(&chunks, n).expect("merge ok");
                    for (i, (a, b)) in got[stem * 2 + ch].iter().zip(&expect).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "n={n}, stem={stem}, ch={ch}, pos={i}"
                        );
                    }
                    assert_eq!(got[stem * 2 + ch].len(), n, "n={n}: точная длина");
                }
            }
        }
    }

    #[test]
    fn separate_signal_stream_interleaves_source_sink_and_on_chunk_per_chunk() {
        let stft = Stft::new();
        let cancel = AtomicBool::new(false);
        // 3 чанка, последний неполный: остаток 104_100 сэмплов.
        let n = CHUNK_SAMPLES + STEP_SAMPLES + 60_000;
        let channels = [lcg_signal(n, 0x2026_03C0), lcg_signal(n, 0x2026_03C1)];
        let backend = Arc::new(MockBackend::zeros());
        let log = Arc::new(Mutex::new(Vec::<String>::new()));
        let note = {
            let log = Arc::clone(&log);
            move |tag: String| log.lock().expect("log lock").push(tag)
        };
        separate_signal_stream(
            &*backend,
            &stft,
            n,
            |seg| {
                note(format!("source {seg}"));
                Ok([chunk_copy(&channels[0], seg), chunk_copy(&channels[1], seg)])
            },
            |portion| {
                let len = portion[0][0].len();
                assert_eq!(portion.len(), NUM_STEMS, "порция — все стемы");
                assert!(
                    portion
                        .iter()
                        .all(|pair| pair[0].len() == len && pair[1].len() == len),
                    "каналы порции равной длины"
                );
                note(format!("sink {len}"));
                Ok(())
            },
            &cancel,
            |done, _| note(format!("chunk {done}")),
        )
        .expect("stream ok");

        let rem = n - 2 * STEP_SAMPLES;
        let mut expected = Vec::new();
        for seg in 0..3 {
            expected.push(format!("source {seg}"));
            expected.push(format!("sink {}", if seg < 2 { STEP_SAMPLES } else { rem }));
            expected.push(format!("chunk {}", seg + 1));
        }
        assert_eq!(
            *log.lock().expect("log lock"),
            expected,
            "порядок вызовов по кадрам"
        );
        assert_eq!(backend.call_count(), 3, "один инференс на чанк");
    }

    #[test]
    fn separate_signal_stream_stops_on_sink_error() {
        let stft = Stft::new();
        let cancel = AtomicBool::new(false);
        let n = CHUNK_SAMPLES + STEP_SAMPLES + 60_000; // 3 чанка
        let mono = lcg_signal(n, 0x2026_03C2);
        let backend = Arc::new(MockBackend::zeros());
        let source_calls = Cell::new(0usize);
        let sink_calls = Cell::new(0usize);
        let chunks_done = Cell::new(0usize);
        let err = separate_signal_stream(
            &*backend,
            &stft,
            n,
            |seg| {
                assert_eq!(seg, source_calls.get(), "источник — по порядку сегментов");
                source_calls.set(seg + 1);
                Ok([chunk_copy(&mono, seg), chunk_copy(&mono, seg)])
            },
            |_| {
                sink_calls.set(sink_calls.get() + 1);
                if sink_calls.get() == 2 {
                    Err(AppError::Dsp("sink forced failure".to_string()))
                } else {
                    Ok(())
                }
            },
            &cancel,
            |done, _| chunks_done.set(done),
        )
        .expect_err("ошибка sink останавливает конвейер");
        assert!(
            matches!(err, AppError::Dsp(ref msg) if msg == "sink forced failure"),
            "ошибка sink пробрасывается как есть: {err:?}"
        );
        assert_eq!(
            source_calls.get(),
            2,
            "после ошибки sink новый чанк не запрашивается"
        );
        assert_eq!(sink_calls.get(), 2);
        assert_eq!(
            chunks_done.get(),
            1,
            "on_chunk — только для принятых sink'ом чанков"
        );
        assert_eq!(backend.call_count(), 2);
    }

    #[test]
    fn separate_signal_stream_cancel_stops_before_next_source() {
        let stft = Stft::new();
        let cancel = AtomicBool::new(false);
        let n = CHUNK_SAMPLES + 1; // ровно 2 чанка
        let mono = lcg_signal(n, 3);
        let source_calls = Cell::new(0usize);
        let chunks_done = Cell::new(0usize);
        // Отмена взводится в sink первого чанка → второй источник не запрашивается.
        let result = separate_signal_stream(
            &MockBackend::zeros(),
            &stft,
            n,
            |seg| {
                source_calls.set(source_calls.get() + 1);
                Ok([chunk_copy(&mono, seg), chunk_copy(&mono, seg)])
            },
            |_| {
                cancel.store(true, Ordering::SeqCst);
                Ok(())
            },
            &cancel,
            |done, _| chunks_done.set(done),
        );
        assert!(
            matches!(result, Err(AppError::Dsp(ref msg)) if msg.contains("cancelled")),
            "текст отмены — в ошибке: {result:?}"
        );
        assert_eq!(
            source_calls.get(),
            1,
            "после отмены новый чанк не запрашивается"
        );
        assert_eq!(chunks_done.get(), 1);
    }

    #[test]
    fn separate_signal_stream_rejects_empty_input_and_undersized_chunk() {
        let stft = Stft::new();
        let cancel = AtomicBool::new(false);
        let backend = MockBackend::zeros();
        let err = separate_signal_stream(
            &backend,
            &stft,
            0,
            |_| -> Result<StereoChunk, AppError> { panic!("source на пустом входе") },
            |_| -> Result<(), AppError> { panic!("sink на пустом входе") },
            &cancel,
            |_, _| panic!("on_chunk на пустом входе"),
        )
        .expect_err("пустой вход");
        assert!(matches!(err, AppError::Dsp(_)));

        // Чанк без zero-pad до CHUNK_SAMPLES — ошибка до инференса.
        let err = separate_signal_stream(
            &backend,
            &stft,
            10,
            |_| Ok([vec![0.0; 10], vec![0.0; 10]]),
            |_| -> Result<(), AppError> { panic!("sink до ошибки длины") },
            &cancel,
            |_, _| (),
        )
        .expect_err("чанк без pad");
        assert!(matches!(err, AppError::Dsp(_)));
        assert_eq!(backend.call_count(), 0, "инференс не запускается");
    }

    // --- FLAC-запись ----------------------------------------------------------------

    #[test]
    fn write_stem_flac_roundtrip_24bit_via_claxon() {
        let dir = std::env::temp_dir().join(format!("native_flac_{}", std::process::id()));
        fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join("vocals.flac");
        let n = 4800;
        let left: Vec<f32> = (0..n).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let right: Vec<f32> = (0..n).map(|i| (i as f32 * 0.03).cos() * 0.25).collect();
        write_stem_flac(&path, 48_000, &[left.clone(), right.clone()], n).expect("write flac");

        let mut reader = claxon::FlacReader::open(&path).expect("читаемый FLAC");
        let info = reader.streaminfo();
        assert_eq!(info.sample_rate, 48_000);
        assert_eq!(info.bits_per_sample, 24, "FLAC 24-bit");
        assert_eq!(info.channels, 2);
        assert_eq!(info.samples, Some(n as u64), "StreamInfo — кадры на канал");

        let full_scale = 8_388_607.0_f32;
        for (frame, sample) in reader.samples().enumerate() {
            let sample = sample.expect("sample");
            let src = if frame % 2 == 0 { &left } else { &right };
            let expect = (src[frame / 2].clamp(-1.0, 1.0) * full_scale).round() as i32;
            assert_eq!(sample, expect, "квантование как в wav.rs, frame {frame}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_stem_flac_pads_missing_tail_with_silence() {
        let dir = std::env::temp_dir().join(format!("native_flac_pad_{}", std::process::id()));
        fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join("bass.flac");
        // Канал R короче num_frames: отсутствующий хвост — тишина (страховка
        // от расхождения длин; в основном пути длину держит FlacStreamWriter).
        // 40 кадров: короткие блоки < 16 сэмплов клаксон не читает.
        write_stem_flac(&path, 44_100, &[vec![0.5; 40], vec![-0.5; 33]], 40).expect("write");
        let mut reader = claxon::FlacReader::open(&path).expect("читаемый FLAC");
        let samples: Vec<i32> = reader.samples().map(|s| s.expect("sample")).collect();
        assert_eq!(samples.len(), 80);
        // R-канал: реальные кадры 0..33 (нечётные индексы), хвост — тишина.
        assert!(
            samples.iter().skip(67).step_by(2).all(|&s| s == 0),
            "хвост канала R — тишина"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    // --- NativeEngine: e2e на мок-бэкенде ---------------------------------------------

    /// WAV-фикстура (16 бит, стерео) через hound — вне тестируемого кода.
    fn write_wav(path: &Path, rate: u32, samples: &[f32]) {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).expect("fixture wav");
        for &s in samples {
            for channel in [s, -s] {
                writer
                    .write_sample((channel * 32_767.0).round() as i16)
                    .expect("fixture sample");
            }
        }
        writer.finalize().expect("fixture finalize");
    }

    /// Синус-стерео `seconds` секунд (LR противофазой — ненулевой RMS).
    fn sine_stereo(rate: u32, seconds: f32, freq: f64) -> Vec<f32> {
        sine_frames(rate, (rate as f32 * seconds) as usize, freq)
    }

    /// Синус ровно `n` кадров (точная длина — для сверки streaminfo).
    fn sine_frames(rate: u32, n: usize, freq: f64) -> Vec<f32> {
        (0..n)
            .map(|i| (0.4 * (std::f64::consts::TAU * freq * i as f64 / rate as f64).sin()) as f32)
            .collect()
    }

    /// Прогон батча со сбором всех событий.
    fn collect_events(engine: &NativeEngine, files: &[PathBuf], out: &Path) -> Vec<EngineEvent> {
        let mut events = Vec::new();
        engine
            .separate_batch(files, out, &mut |event| events.push(event))
            .expect("batch ok");
        events
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("native_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("tmp dir");
        dir
    }

    #[test]
    #[ignore = "requires FFmpeg with ebur128"]
    fn normalization_reaches_model_before_separation_and_preserves_stem_balance() {
        let root = StagedDir::new(&std::env::temp_dir()).unwrap();
        let wav = root.path().join("quiet.wav");
        let mut tone = sine_stereo(48_000, 1.0, 1000.0);
        for sample in &mut tone {
            *sample *= 0.05;
        }
        write_wav(&wav, 48_000, &tone);
        let original = fs::read(&wav).unwrap();
        let backend = Arc::new(MockBackend::responding(|real, imag| {
            let scale = |spec: &[f32]| {
                [1.0, 10.0, 0.0, 0.0, 0.0, 0.0]
                    .into_iter()
                    .flat_map(|gain| spec.iter().map(move |x| x * gain))
                    .collect()
            };
            (scale(real), scale(imag))
        }));
        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto)
            .with_backend_factory(factory_of(backend.clone()))
            .with_normalization(true);
        let events = collect_events(&engine, std::slice::from_ref(&wav), root.path());
        assert!(
            matches!(
                events.last(),
                Some(EngineEvent::BatchDone { ok: 1, failed: 0 })
            ),
            "{events:?}"
        );
        let seen = backend.seen_inputs.lock().unwrap();
        let max = seen[0]
            .0
            .iter()
            .chain(&seen[0].1)
            .map(|v| v.abs())
            .fold(0.0, f32::max);
        // 1 kHz stereo sine at −18 LUFS: amplitude ≈ 0.126, not 0.02.
        let reference = sine_stereo(44_100, 1.0, 1000.0);
        let mut padded = reference;
        padded.resize(CHUNK_SAMPLES, 0.0);
        let (re, im) = Stft::new().forward(&padded).unwrap();
        let reference_max = re.iter().chain(&im).map(|v| v.abs()).fold(0.0, f32::max);
        assert!(
            (max / reference_max - 0.315).abs() < 0.025,
            "{max} / {reference_max}"
        );
        let peak = |name: &str| {
            claxon::FlacReader::open(root.path().join("quiet").join(name))
                .unwrap()
                .samples()
                .map(|s| s.unwrap().abs())
                .max()
                .unwrap() as f64
                / 8_388_607.0
        };
        let loud = peak("drums.flac");
        assert!((0.84..=0.892).contains(&loud), "{loud}");
        assert!((loud / peak("bass.flac") - 10.0).abs() < 0.001);
        assert_eq!(fs::read(wav).unwrap(), original);
    }

    #[test]
    fn engine_e2e_44100_passthrough_writes_six_flacs_and_protocol_events() {
        let dir = temp_dir("e2e44k");
        let wav = dir.join("song.wav");
        write_wav(&wav, 44_100, &sine_stereo(44_100, 0.5, 220.0));

        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto)
            .with_backend_factory(factory_of(Arc::new(MockBackend::zeros())));
        let events = collect_events(&engine, std::slice::from_ref(&wav), &dir);

        // Протокол: load 0 → load 100 → device → separate 0 → file_done → batch_done.
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, EngineEvent::Progress { stage, .. } if stage == "load"))
                .count(),
            2,
            "load 0% и 100%: {events:?}"
        );
        assert!(events
            .iter()
            .any(|e| matches!(e, EngineEvent::Device { name } if name == "mock")));
        let Some((stems, seconds)) = events.iter().find_map(|e| match e {
            EngineEvent::FileDone { stems, seconds, .. } => Some((stems.clone(), *seconds)),
            _ => None,
        }) else {
            panic!("нет file_done: {events:?}");
        };
        assert!(seconds > 0.0, "секунды попытки фиксируются");
        assert_eq!(stems.len(), 6, "по стему на имя");
        for (i, stem) in stems.iter().enumerate() {
            assert!(Path::new(stem).is_file(), "{stem} записан");
            let name = Path::new(stem)
                .file_name()
                .expect("file name")
                .to_string_lossy()
                .into_owned();
            assert_eq!(
                name,
                format!("{}.flac", STEM_NAMES[i]),
                "имена в порядке STEM_NAMES"
            );
        }
        assert_eq!(
            stems[0],
            dir.join("song")
                .join("bass.flac")
                .to_string_lossy()
                .into_owned(),
            "раскладка <output_dir>/<file_stem>/<stem>.flac"
        );

        // Содержимое: sr, длина и разрядность как в контракте.
        let reader = claxon::FlacReader::open(&stems[0]).expect("flac");
        let info = reader.streaminfo();
        assert_eq!(info.sample_rate, 44_100, "passthrough: sr источника");
        assert_eq!(info.bits_per_sample, 24);
        assert_eq!(
            info.samples.expect("samples"),
            22_050,
            "0.5 c при 44.1k (кадры на канал)"
        );
        assert_eq!(
            events.last(),
            Some(&EngineEvent::BatchDone { ok: 1, failed: 0 }),
            "финал — batch_done: {events:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn engine_e2e_48000_resamples_back_to_source_rate_and_length() {
        let dir = temp_dir("e2e48k");
        let wav = dir.join("take.wav");
        write_wav(&wav, 48_000, &sine_stereo(48_000, 0.5, 330.0));

        let backend = Arc::new(MockBackend::zeros());
        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto)
            .with_backend_factory(factory_of(backend.clone()));
        let events = collect_events(&engine, std::slice::from_ref(&wav), &dir);
        let Some(stems) = events.iter().find_map(|e| match e {
            EngineEvent::FileDone { stems, .. } => Some(stems.clone()),
            _ => None,
        }) else {
            panic!("нет file_done: {events:?}");
        };

        let reader = claxon::FlacReader::open(&stems[0]).expect("flac");
        let info = reader.streaminfo();
        assert_eq!(info.sample_rate, 48_000, "стемы в частоте источника");
        assert_eq!(
            info.samples.expect("samples"),
            24_000,
            "длительность совпадает с исходником"
        );

        // Ресемпл туда-обратно действительно был: бэкенд получил чанк в 44.1k
        // (24_000·147/160 = 22_050 сэмплов — один чанк).
        assert_eq!(backend.call_count(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    // --- NativeEngine: потоковая запись (production sink) против офлайн-эталона ---

    /// Офлайн-эталон FLAC-стема (бывший production): полный стем в памяти →
    /// ресемпл назад (44.1k — passthrough) → [`write_stem_flac`] с обрезкой
    /// до `num_frames`.
    fn offline_stem_flac(path: &Path, source_rate: u32, stem: &[Vec<f32>; 2], num_frames: usize) {
        let stem = if source_rate == MODEL_SAMPLE_RATE {
            [stem[0].clone(), stem[1].clone()]
        } else {
            into_pair(resample_stereo(stem, MODEL_SAMPLE_RATE, source_rate).expect("upsample"))
        };
        write_stem_flac(path, source_rate, &stem, num_frames).expect("offline flac");
    }

    /// Production-путь (потоковый sink) против офлайн-эталона для WAV ровно
    /// из `n` кадров в `rate`: сценарий обязан пересекать границу чанков
    /// (2 чанка), каждый из 6 FLAC — байт-в-байт с эталоном, streaminfo =
    /// (частота и длина после подготовки входа, 24 bit).
    fn assert_streamed_flacs_match_offline(tag: &str, rate: u32, n: usize) {
        let dir = temp_dir(tag);
        let wav = dir.join("song.wav");
        write_wav(&wav, rate, &sine_frames(rate, n, 220.0));

        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto)
            .with_backend_factory(factory_of(Arc::new(MockBackend::responding(
                linear_response,
            ))));
        let events = collect_events(&engine, std::slice::from_ref(&wav), &dir);
        let Some(stems) = events.iter().find_map(|e| match e {
            EngineEvent::FileDone { stems, .. } => Some(stems.clone()),
            _ => None,
        }) else {
            panic!("нет file_done: {events:?}");
        };
        assert_eq!(stems.len(), NUM_STEMS, "по стему на имя");

        // Офлайн-эталон из того же WAV (тот же вход, что прочитал движок).
        let (wav_rate, frames) = read_stereo_f32(&wav).expect("fixture wav");
        assert_eq!(wav_rate, rate);
        let planar = deinterleave(&frames);
        let down: [Vec<f32>; 2] = if rate == MODEL_SAMPLE_RATE {
            planar
        } else {
            into_pair(resample_stereo(&planar, rate, MODEL_SAMPLE_RATE).expect("down"))
        };
        assert_eq!(
            num_chunks(down[0].len()),
            2,
            "сценарий пересекает границу чанков"
        );
        let stft = Stft::new();
        let backend = Arc::new(MockBackend::responding(linear_response));
        let offline = separate_signal(&*backend, &stft, &down, &AtomicBool::new(false), |_, _| {})
            .expect("offline separate");

        let (rate, n) = if rate == 96_000 {
            (48_000, n.div_ceil(2))
        } else {
            (rate, n)
        };
        for (stem, (produced, reference)) in stems.iter().zip(&offline).enumerate() {
            let reference_path = dir.join(format!("offline_{stem}.flac"));
            offline_stem_flac(&reference_path, rate, reference, n);
            assert!(
                fs::read(produced).expect("produced flac")
                    == fs::read(&reference_path).expect("reference flac"),
                "стем {stem}: потоковый FLAC байт-в-байт с офлайн"
            );
            let info = claxon::FlacReader::open(produced)
                .expect("flac")
                .streaminfo();
            assert_eq!(
                (info.sample_rate, info.bits_per_sample),
                (rate, 24),
                "частота после подготовки, 24-bit"
            );
            assert_eq!(info.samples, Some(n as u64), "ровно n кадров");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn engine_stream_two_chunks_44100_matches_offline_flac_bitwise() {
        // 2 чанка + 7 кадров: граница чанков (STEP) и точный остаток во втором.
        assert_streamed_flacs_match_offline("stream44k", 44_100, 2 * STEP_SAMPLES + 7);
    }

    #[test]
    fn engine_stream_two_chunks_48000_exact_length_and_parity_with_offline() {
        // 287_999 = 160·1799 + 159: офлайн-ресемпл даёт 288_000 кадров — хвост
        // в 1 кадр обрезается писателем; даунсэмпл → 264_600 = 2 чанка.
        assert_streamed_flacs_match_offline("stream48k", 48_000, 287_999);
    }

    #[test]
    fn engine_stream_96000_goes_directly_to_model_and_writes_48000() {
        // 575_997 → 264_599 → 287_999. Через 48 кГц на входе вышло бы 264_600 кадров модели.
        assert_streamed_flacs_match_offline("stream96k", 96_000, 575_997);
    }

    #[test]
    fn existing_work_stem_is_never_truncated_or_mixed_with_new_stems() {
        let dir = temp_dir("occupied");
        let wav = dir.join("song.wav");
        write_wav(&wav, 44_100, &sine_stereo(44_100, 0.1, 220.0));
        let target = dir.join("song");
        fs::create_dir(&target).unwrap();
        fs::write(target.join("bass.flac"), b"original bass").unwrap();
        let backend = Arc::new(MockBackend::zeros());
        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto)
            .with_backend_factory(factory_of(backend.clone()));
        let events = collect_events(&engine, &[wav], &dir);
        assert_eq!(backend.call_count(), 0);
        assert_eq!(
            fs::read(target.join("bass.flac")).unwrap(),
            b"original bass"
        );
        assert_eq!(fs::read_dir(target).unwrap().count(), 1);
        assert_eq!(
            events.last(),
            Some(&EngineEvent::BatchDone { ok: 0, failed: 1 })
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn engine_sink_failure_is_file_error_without_file_done() {
        let dir = temp_dir("sink_err");
        let wav = dir.join("song.wav");
        write_wav(&wav, 44_100, &sine_stereo(44_100, 0.1, 220.0));
        // Каталог на месте первого стема: писатель не создаётся — ошибка sink'а.
        fs::create_dir_all(dir.join("song").join("bass.flac")).expect("blocker");

        let backend = Arc::new(MockBackend::zeros());
        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto)
            .with_backend_factory(factory_of(Arc::clone(&backend) as Arc<dyn InferenceBackend>));
        let events = collect_events(&engine, std::slice::from_ref(&wav), &dir);

        assert!(
            events
                .iter()
                .all(|e| !matches!(e, EngineEvent::FileDone { .. })),
            "file_done только после finish всех писателей: {events:?}"
        );
        assert!(
            matches!(
                events
                    .iter()
                    .find(|e| matches!(e, EngineEvent::FileError { .. })),
                Some(EngineEvent::FileError { .. })
            ),
            "ошибка sink'а пробрасывается: {events:?}"
        );
        assert_eq!(backend.call_count(), 0, "писатели создаются до инференса");
        assert_eq!(
            events.last(),
            Some(&EngineEvent::BatchDone { ok: 0, failed: 1 }),
            "{events:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn engine_retries_failing_file_once_and_reports_file_error() {
        let dir = temp_dir("retry");
        let wav = dir.join("bad.wav");
        write_wav(&wav, 44_100, &sine_stereo(44_100, 0.2, 110.0));

        let backend = Arc::new(MockBackend::zeros().failing_after(0));
        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto)
            .with_backend_factory(factory_of(Arc::clone(&backend) as Arc<dyn InferenceBackend>));
        let events = collect_events(&engine, &[wav], &dir);

        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1, "остался только WAV");
        assert_eq!(backend.call_count(), 2, "1 проба + 1 ретрай");
        assert!(matches!(
            events.iter().find(|e| matches!(e, EngineEvent::FileError { .. })),
            Some(EngineEvent::FileError { error, .. }) if error.contains("forced failure")
        ));
        assert_eq!(
            events.last(),
            Some(&EngineEvent::BatchDone { ok: 0, failed: 1 })
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn engine_recovers_on_second_attempt_after_single_failure() {
        let dir = temp_dir("flaky");
        let wav = dir.join("flaky.wav");
        write_wav(&wav, 44_100, &sine_stereo(44_100, 0.2, 110.0));

        // Первый инференс падает, второй — успех (тишина): файл должен сойтись.
        let backend = Arc::new(
            MockBackend::responding(|_, _| (vec![0.0f32; OUT_LEN], vec![0.0f32; OUT_LEN]))
                .failing_after(1),
        );
        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto)
            .with_backend_factory(factory_of(backend));
        let events = collect_events(&engine, &[wav], &dir);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, EngineEvent::FileDone { .. })),
            "файл сошёлся со второй попытки: {events:?}"
        );
        assert_eq!(
            events.last(),
            Some(&EngineEvent::BatchDone { ok: 1, failed: 0 })
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn engine_cancel_before_batch_fails_all_files_without_inference() {
        let dir = temp_dir("cancel");
        let wav = dir.join("x.wav");
        write_wav(&wav, 44_100, &sine_stereo(44_100, 0.2, 110.0));

        let backend = Arc::new(MockBackend::zeros());
        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto)
            .with_backend_factory(factory_of(Arc::clone(&backend) as Arc<dyn InferenceBackend>));
        engine.kill_current_engine();
        let events = collect_events(&engine, &[wav, dir.join("y.wav")], &dir);

        assert_eq!(
            backend.call_count(),
            0,
            "инференс не запускается после отмены"
        );
        let errors = events
            .iter()
            .filter(|e| matches!(e, EngineEvent::FileError { .. }))
            .count();
        assert_eq!(errors, 2, "оба файла получили file_error: {events:?}");
        assert_eq!(
            events.last(),
            Some(&EngineEvent::BatchDone { ok: 0, failed: 2 })
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn engine_cancel_between_chunks_stops_without_retry() {
        let dir = temp_dir("cancel_mid");
        let wav = dir.join("long.wav");
        // 1.25 чанка: cancel взводится внутри первого инференса → второй чанк
        // не стартует, ретрай не выполняется.
        write_wav(&wav, 44_100, &sine_stereo(44_100, 5.0, 110.0));

        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto);
        let engine_flag = engine.cancel_flag(); // флаг самого движка
        let backend = Arc::new(MockBackend::responding(move |_, _| {
            engine_flag.store(true, Ordering::SeqCst);
            (vec![0.0f32; OUT_LEN], vec![0.0f32; OUT_LEN])
        }));
        let engine = engine.with_backend_factory(factory_of(backend.clone()));
        let events = collect_events(&engine, &[wav], &dir);

        assert_eq!(
            backend.call_count(),
            1,
            "после cancel следующий чанк/ретрай не идут"
        );
        assert!(matches!(
            events.iter().find(|e| matches!(e, EngineEvent::FileError { .. })),
            Some(EngineEvent::FileError { error, .. }) if error.contains("cancelled")
        ));
        assert_eq!(
            events.last(),
            Some(&EngineEvent::BatchDone { ok: 0, failed: 1 })
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancel_during_last_chunk_does_not_publish_stems() {
        let dir = temp_dir("cancel_last");
        let wav = dir.join("song.wav");
        write_wav(&wav, 44_100, &sine_stereo(44_100, 0.1, 110.0));
        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto);
        let flag = engine.cancel_flag();
        let backend = MockBackend::responding(move |_, _| {
            flag.store(true, Ordering::SeqCst);
            (vec![0.0; OUT_LEN], vec![0.0; OUT_LEN])
        });
        let engine = engine.with_backend_factory(factory_of(Arc::new(backend)));
        let events = collect_events(&engine, &[wav], &dir);
        assert!(events.iter().any(
            |e| matches!(e, EngineEvent::FileError { error, .. } if error.contains("cancelled"))
        ));
        assert!(!events
            .iter()
            .any(|e| matches!(e, EngineEvent::FileDone { .. })));
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1, "остался только WAV");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn engine_model_load_failure_fails_whole_batch() {
        let dir = temp_dir("loadfail");
        let wav = dir.join("a.wav");
        write_wav(&wav, 44_100, &sine_stereo(44_100, 0.2, 110.0));

        let factory: BackendFactory =
            Arc::new(|_| Err(AppError::Dsp("ORT_DYLIB_PATH не задан".to_string())));
        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto)
            .with_backend_factory(factory);
        let events = collect_events(&engine, &[wav, dir.join("b.wav")], &dir);

        let errors: Vec<&EngineEvent> = events
            .iter()
            .filter(|e| matches!(e, EngineEvent::FileError { .. }))
            .collect();
        assert_eq!(
            errors.len(),
            2,
            "сбой загрузки отказывает все файлы: {events:?}"
        );
        assert!(
            matches!(&errors[0], EngineEvent::FileError { error, .. } if error.contains("model load failed"))
        );
        assert_eq!(
            events.last(),
            Some(&EngineEvent::BatchDone { ok: 0, failed: 2 })
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn engine_non_wav_input_is_clear_dsp_error() {
        let dir = temp_dir("notwav");
        let file = dir.join("notes.wav");
        fs::write(&file, b"definitely not a wav file....").expect("fixture");

        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto)
            .with_backend_factory(factory_of(Arc::new(MockBackend::zeros())));
        let events = collect_events(&engine, &[file], &dir);
        assert!(
            matches!(
                events.iter().find(|e| matches!(e, EngineEvent::FileError { .. })),
                Some(EngineEvent::FileError { error, .. }) if error.contains("WAV: PCM")
            ),
            "внятное сообщение про WAV: {events:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn engine_empty_batch_is_noop() {
        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto)
            .with_backend_factory(factory_of(Arc::new(MockBackend::zeros())));
        let mut events = Vec::new();
        let result = engine.separate_batch(&[], Path::new("/tmp"), &mut |event| events.push(event));
        assert!(result.is_ok());
        assert!(events.is_empty(), "пустой батч не генерирует событий");
    }

    #[test]
    fn engine_emits_exact_progress_at_chunk_boundaries() {
        let dir = temp_dir("progress");
        let first = dir.join("first.wav");
        write_wav(&first, 44_100, &sine_stereo(44_100, 1.0, 220.0));
        let wav = dir.join("p.wav");
        write_wav(&wav, 44_100, &sine_stereo(44_100, 5.0, 220.0)); // 2 чанка

        // Второй чанк держит воркер дольше EST_TICK: тикер гарантированно
        // срабатывает между чанками (иначе гонка «чанки быстрее тика»).
        let call = Arc::new(AtomicUsize::new(0));
        let call_in_backend = Arc::clone(&call);
        let backend = Arc::new(MockBackend::responding(move |_, _| {
            if call_in_backend.fetch_add(1, Ordering::SeqCst) == 2 {
                thread::sleep(Duration::from_millis(1500));
            }
            (vec![0.0f32; OUT_LEN], vec![0.0f32; OUT_LEN])
        }));
        let engine = NativeEngine::new(Path::new("/unused.onnx"), DeviceChoice::Auto)
            .with_backend_factory(factory_of(backend))
            .with_file_progress();
        let events = collect_events(&engine, &[first, wav], &dir);
        let separate: Vec<(f64, bool)> = events
            .iter()
            .filter_map(|e| match e {
                EngineEvent::Progress {
                    stage,
                    pct,
                    estimated,
                    file,
                } if stage == "separate" && file.ends_with("p.wav") => Some((*pct, *estimated)),
                _ => None,
            })
            .collect();
        assert!(
            separate.iter().any(|(pct, est)| *pct == 0.0 && !est),
            "старт файла — точные 0%: {separate:?}"
        );
        assert!(
            separate
                .iter()
                .any(|(pct, est)| (*pct - 50.0).abs() < 0.1 && !est),
            "после первого чанка из двух — точные 50%: {separate:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    // --- WavChunkSource: потоковый источник WAV против прежнего пути (весь трек в down) ---

    /// Эталон — прежний путь целиком: WAV → планар → офлайн-ресемпл в частоту модели.
    fn offline_down(wav: &Path, rate: u32) -> [Vec<f32>; 2] {
        let (_, frames) = read_stereo_f32(wav).expect("fixture wav");
        let planar = deinterleave(&frames);
        if rate == MODEL_SAMPLE_RATE {
            planar
        } else {
            into_pair(resample_stereo(&planar, rate, MODEL_SAMPLE_RATE).expect("down"))
        }
    }

    /// Все чанки источника — байт-в-байт с `planar_source` прежнего пути,
    /// хвост последнего — нули, пик буфера ограничен чанком + блок чтения
    /// при любом числе чанков.
    fn assert_wav_source_matches_offline(tag: &str, rate: u32, n: usize) {
        let dir = temp_dir(tag);
        let wav = dir.join("song.wav");
        write_wav(&wav, rate, &sine_frames(rate, n, 220.0));

        let down = offline_down(&wav, rate);
        let total = num_chunks(down[0].len());
        let mut legacy = planar_source(&down);
        let mut source =
            WavChunkSource::new(WavBlockReader::open(&wav).expect("open wav")).expect("source");
        assert_eq!(
            source.num_samples(),
            down[0].len(),
            "длина — как у офлайн-ресемла"
        );

        let mut peak = 0usize;
        let mut last_chunk = None;
        for seg in 0..total {
            // Пик буфера — после дозаполнения окна до конца чанка, до среза старых кадров.
            let need = (seg * STEP_SAMPLES + CHUNK_SAMPLES).min(source.num_samples());
            source.fill_until(need).expect("fill window");
            peak = peak.max(source.buffered_frames());
            let streamed = source.chunk(seg).expect("chunk");
            assert_eq!(
                streamed,
                legacy(seg).expect("legacy chunk"),
                "чанк {seg} = прежний путь"
            );
            last_chunk = Some(streamed);
        }
        let last_chunk = last_chunk.expect("хотя бы один чанк");
        let real = source.num_samples() - (total - 1) * STEP_SAMPLES;
        assert!(
            last_chunk[0][real..]
                .iter()
                .chain(&last_chunk[1][real..])
                .all(|&s| s == 0.0),
            "за пределами сигнала — нули"
        );
        assert!(
            peak <= CHUNK_SAMPLES + 2 * SOURCE_BLOCK_FRAMES,
            "буфер не растёт с длиной трека: пик {peak}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wav_source_44100_matches_offline_at_chunk_boundaries() {
        // Ровно чанк; чанк+1 (1 кадр + zero-pad); 2 чанка + 7; 3 чанка, третий неполный.
        let sizes = [
            CHUNK_SAMPLES,
            CHUNK_SAMPLES + 1,
            2 * STEP_SAMPLES + 7,
            2 * STEP_SAMPLES + OVERLAP_SAMPLES + 5,
        ];
        for n in sizes {
            assert_wav_source_matches_offline(&format!("src44k{n}"), 44_100, n);
        }
    }

    #[test]
    fn wav_source_48000_matches_offline_at_chunk_boundaries() {
        // Даунсэмпл: 24_000 → 22_050 (1 чанк); 287_999 → 264_600 (2 чанка,
        // граница ceil вниз); 480_001 → 441_001 (3 чанка, в последнем 1 кадр).
        let sizes = [24_000, 287_999, 480_001];
        for n in sizes {
            assert_wav_source_matches_offline(&format!("src48k{n}"), 48_000, n);
        }
    }

    #[test]
    fn wav_source_normalizes_other_rates_directly_to_model() {
        for rate in [8_000, 11_025, 22_050, 32_000, 88_200, 96_000, 192_000] {
            assert_wav_source_matches_offline(&format!("src{rate}"), rate, rate as usize + 1);
        }
    }

    #[test]
    fn wav_source_truncated_wav_is_error_not_zero_padded_chunk() {
        let dir = temp_dir("src_trunc");
        let wav = dir.join("song.wav");
        write_wav(&wav, 44_100, &sine_frames(44_100, 1_000, 220.0));
        // Заголовок обещает 1_000 кадров, в файле — 300: ошибка чтения,
        // а не тишина вместо отсутствующих данных.
        let bytes = fs::read(&wav).expect("fixture bytes");
        fs::write(&wav, &bytes[..44 + 300 * 4]).expect("truncated fixture");
        let mut source =
            WavChunkSource::new(WavBlockReader::open(&wav).expect("open wav")).expect("source");
        let err = source
            .chunk(0)
            .expect_err("обрезанный WAV — ошибка источника");
        let _ = fs::remove_dir_all(&dir);
        assert!(
            matches!(err, AppError::Dsp(_) | AppError::Io { .. }),
            "{err:?}"
        );
    }
}
