//! Ресемплинг входа в частоту модели и стемов в частоту FLAC (rubato 5).
//! При совпадении частот сигнал передаётся без изменений.

use crate::error::AppError;
use rubato::audioadapter_buffers::direct::SequentialSliceOfSlices;
use rubato::{Fft, FixedSync, Indexing, Resampler, WindowFunction};

fn check_rates(src: u32, dst: u32) -> Result<(), AppError> {
    for rate in [src, dst] {
        // Не позволяем произвольному значению из заголовка задать размер FFT.
        if !(8_000..=192_000).contains(&rate) {
            return Err(AppError::Dsp(format!(
                "частота {rate} Гц не поддерживается (допустимо 8000–192000 Гц)"
            )));
        }
    }
    Ok(())
}

/// Чётное число минимальных блоков `src/НОД → dst/НОД` даёт целую
/// задержку в обеих сетках. Окно не короче 1/30 с сохраняет тон 21 кГц
/// на 96 → 44,1 (3200 → 1470) и 44,1 → 48 (1470 → 1600).
fn filter(src: u32, dst: u32) -> Result<Fft<f64>, AppError> {
    let (mut gcd, mut rest) = (src, dst);
    while rest != 0 {
        (gcd, rest) = (rest, gcd % rest);
    }
    let block = (src / gcd) * 2 * gcd.div_ceil(60);
    Fft::new_custom(
        src as usize,
        dst as usize,
        block as usize,
        1,
        2,
        WindowFunction::BlackmanHarris2,
        FixedSync::Both,
    )
    .map_err(|e| AppError::Dsp(format!("создание ресемплера: {e}")))
}

fn process(res: &mut Fft<f64>, frames: [&[f32]; 2], all: bool) -> Result<Vec<f32>, AppError> {
    let n = frames[0].len();
    let wide = frames.map(|ch| ch.iter().copied().map(f64::from).collect::<Vec<_>>());
    let slices = [wide[0].as_slice(), wide[1].as_slice()];
    let input = SequentialSliceOfSlices::new(&slices, 2, n)
        .map_err(|e| AppError::Dsp(format!("входной буфер ресемплера: {e}")))?;
    let out = if all {
        res.process_all(&input, n, None)
    } else {
        let indexing = (n < res.input_frames_next()).then(|| Indexing::new().partial_len(n));
        res.process(&input, indexing.as_ref())
    };
    out.map(|buf| buf.take_data().into_iter().map(|x| x as f32).collect())
        .map_err(|e| AppError::Dsp(format!("ресемплинг: {e}")))
}

/// Ресемплирует планарный стерео-буфер из `src_rate` в `dst_rate` (офлайн, весь буфер).
///
/// Контракт:
/// - возвращает 2 канала f32 (планарно);
/// - длина результата — `ceil(n * dst / src)` (целочисленный ceil; лишний кадр
///   от fp-арифметики rubato обрезается, см. тело функции);
/// - `src == dst` → passthrough (побитовое клонирование, без обработки);
/// - частоты вне диапазона 8000–192000 Гц → `AppError::Dsp`;
/// - внутренняя задержка ресемплера компенсируется автоматически: `process_all`
///   срезает `output_delay` кадров начала, поэтому выход фазово совпадает с входом.
pub fn resample_stereo(
    channels: &[Vec<f32>; 2],
    src_rate: u32,
    dst_rate: u32,
) -> Result<Vec<Vec<f32>>, AppError> {
    check_rates(src_rate, dst_rate)?;

    // Passthrough: побитовое клонирование без обработки.
    if src_rate == dst_rate {
        return Ok(channels.to_vec());
    }

    let n = channels[0].len();
    if channels[1].len() != n {
        return Err(AppError::Dsp(format!(
            "resample_stereo: длины каналов расходятся ({} и {})",
            channels[0].len(),
            channels[1].len()
        )));
    }
    if n == 0 {
        return Ok(vec![Vec::new(), Vec::new()]);
    }

    let mut filter = filter(src_rate, dst_rate)?;
    let interleaved = process(&mut filter, [&channels[0], &channels[1]], true)?;

    // Де-интерлив: layout InterleavedOwned — data[кадр * 2 + канал].
    // rubato возвращает fp-ceil(ratio * n); из-за ошибки f64 (например,
    // 160/147 * 44100) это бывает на 1 кадр больше целочисленного ceil —
    // лишний хвост накачки тишиной обрезаем до точного ceil(n * dst / src).
    let want = expected_len(n, src_rate, dst_rate);
    if interleaved.len() / 2 < want {
        return Err(AppError::Dsp(format!(
            "resample_stereo: rubato вернул {} кадров, требуется минимум {want}",
            interleaved.len() / 2
        )));
    }
    let interleaved = &interleaved[..want * 2];

    // Отдельная аллокация на канал: vec![x; 2] клонировал бы Vec без capacity.
    let mut result: Vec<Vec<f32>> = (0..2).map(|_| Vec::with_capacity(want)).collect();
    for (ch, dst) in result.iter_mut().enumerate() {
        dst.extend(interleaved[ch..].iter().step_by(2).copied());
    }
    Ok(result)
}

/// Ожидаемая длина результата: ceil(n * dst / src) в целочисленной арифметике.
///
/// Общий контракт офлайн [`resample_stereo`] и потокового [`StereoResampler`]:
/// столько кадров в сумме выдают `push` и `finish` для `n` входных.
pub(crate) fn expected_len(n: usize, src: u32, dst: u32) -> usize {
    (n as u64 * dst as u64).div_ceil(src as u64) as usize
}

/// Потоковый ресемплер стерео и passthrough (`src == dst`).
///
/// Тот же фильтр rubato, что и офлайн [`resample_stereo`];
/// последовательность обращений к rubato повторяет `process_all`, поэтому сумма
/// всех `push` и `finish` побитно совпадает с офлайн-результатом.
///
/// Контракт:
/// - `push` принимает любую длину (включая 0), длины каналов равны;
/// - `finish` потребляет ресемплер и выдаёт хвост; в сумме — ровно
///   [`expected_len`] кадров, задержка ресемплера скомпенсирована;
/// - память — входной сегмент плюс буфер короче одного чанка rubato.
pub struct StereoResampler {
    /// `None` — passthrough.
    resampler: Option<Fft<f64>>,
    src_rate: u32,
    dst_rate: u32,
    /// Задержка rubato (`output_delay`): отбрасывается один раз в начале потока.
    delay: usize,
    /// Кадры, ещё не отданные rubato (после `push` — не больше одного чанка).
    pending: [Vec<f32>; 2],
    /// Всего кадров принято.
    input_frames: usize,
    /// Всего кадров выдано rubato (до отбрасывания задержки и лишнего хвоста).
    raw_frames_out: usize,
}

impl StereoResampler {
    /// Создаёт ресемплер `src_rate → dst_rate`; прочие частоты → `AppError::Dsp`.
    pub fn new(src_rate: u32, dst_rate: u32) -> Result<Self, AppError> {
        check_rates(src_rate, dst_rate)?;
        let resampler = (src_rate != dst_rate)
            .then(|| filter(src_rate, dst_rate))
            .transpose()?;
        let delay = resampler.as_ref().map_or(0, Resampler::output_delay);
        Ok(Self {
            resampler,
            src_rate,
            dst_rate,
            delay,
            pending: [Vec::new(), Vec::new()],
            input_frames: 0,
            raw_frames_out: 0,
        })
    }

    /// Принимает очередные кадры (любая длина, каналы равной длины) и возвращает
    /// готовые кадры выхода (возможно, пустые). Passthrough отдаёт копии входа.
    pub fn push(&mut self, l: &[f32], r: &[f32]) -> Result<[Vec<f32>; 2], AppError> {
        if l.len() != r.len() {
            return Err(AppError::Dsp(format!(
                "StereoResampler::push: длины каналов расходятся ({} и {})",
                l.len(),
                r.len()
            )));
        }
        let Some(res) = self.resampler.as_mut() else {
            return Ok([l.to_vec(), r.to_vec()]);
        };
        self.pending[0].extend_from_slice(l);
        self.pending[1].extend_from_slice(r);
        self.input_frames += l.len();
        let chunk = res.input_frames_next();
        let mut raw = Vec::new();
        let mut pos = 0;
        // Как в process_all: полный чанк уходит в rubato, только если за ним есть
        // ещё кадры; последний (быть может, полный) чанк — дело finish.
        while self.pending[0].len() - pos > chunk {
            self.step(pos, chunk, &mut raw)?;
            pos += chunk;
        }
        for ch in &mut self.pending {
            ch.drain(..pos);
        }
        Ok(self.emit(&raw))
    }

    /// Завершает поток: досемплит остаток, докачивает тишиной до точной длины
    /// [`expected_len`] и возвращает хвост. Потребляет ресемплер.
    pub fn finish(mut self) -> Result<[Vec<f32>; 2], AppError> {
        let want = self.want();
        if want == 0 || self.resampler.is_none() {
            return Ok([Vec::new(), Vec::new()]);
        }
        let mut raw = Vec::new();
        if !self.pending[0].is_empty() {
            let rest = self.pending[0].len();
            self.step(0, rest, &mut raw)?;
        }
        // Хвост фильтра: rubato с partial_len = 0 читает тишину, как process_all.
        while self.raw_frames_out < want + self.delay {
            self.step(0, 0, &mut raw)?;
        }
        Ok(self.emit(&raw))
    }

    /// Ожидаемая суммарная длина выхода для принятых кадров.
    fn want(&self) -> usize {
        expected_len(self.input_frames, self.src_rate, self.dst_rate)
    }

    /// Один такт rubato: кадры `pending[pos..pos+n]` (`n == 0` — докачка тишиной),
    /// сырой выход дописывается в `raw`. Полный чанк идёт как `None`, короче — как
    /// `partial_len(n)`: та же последовательность, что у `process_all`.
    fn step(&mut self, pos: usize, n: usize, raw: &mut Vec<f32>) -> Result<(), AppError> {
        let res = self
            .resampler
            .as_mut()
            .ok_or_else(|| AppError::Dsp("StereoResampler::step: нет ресемплера".into()))?;
        let frames = [
            &self.pending[0][pos..pos + n],
            &self.pending[1][pos..pos + n],
        ];
        let data = process(res, frames, false)?;
        // Пустой выход означал бы бесконечную докачку в finish.
        if data.len() < 2 {
            return Err(AppError::Dsp(
                "StereoResampler: rubato вернул 0 кадров".into(),
            ));
        }
        self.raw_frames_out += data.len() / 2;
        raw.extend_from_slice(&data);
        Ok(())
    }

    /// Сырой выход rubato → планарный стерео: кадры `[delay, want + delay)` общего
    /// потока, то есть без задержки в начале и ровно до [`expected_len`] в конце.
    fn emit(&self, raw: &[f32]) -> [Vec<f32>; 2] {
        let frames = raw.len() / 2;
        let first = self.raw_frames_out - frames;
        let start = self.delay.saturating_sub(first).min(frames);
        let end = frames.min((self.want() + self.delay).saturating_sub(first));
        let mut out = [Vec::new(), Vec::new()];
        for &[left, right] in raw[start * 2..end * 2].as_chunks::<2>().0 {
            out[0].push(left);
            out[1].push(right);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// Синус `freq` Гц амплитуды `amp` на сетке частоты `rate`, `n` отсчётов.
    fn sine(rate: u32, n: usize, amp: f32, freq: f64) -> Vec<f32> {
        (0..n)
            .map(|i| (amp as f64 * (TAU * freq * i as f64 / rate as f64).sin()) as f32)
            .collect()
    }

    /// Планарный стерео-буфер из одинаковых моно-дорожек.
    fn stereo(mono: Vec<f32>) -> [Vec<f32>; 2] {
        [mono.clone(), mono]
    }

    /// SNR (дБ) факта против эталона. Края обрезаются по `edge` отсчёта с обеих
    /// сторон (переходные процессы фильтра), среди целочисленных сдвигов
    /// ±`max_shift` берётся лучший (выравнивание фазы). Возвращает (SNR, сдвиг).
    fn best_snr(actual: &[f32], reference: &[f32], edge: usize, max_shift: isize) -> (f64, isize) {
        let n = actual.len().min(reference.len()) as isize;
        let mut best = (f64::NEG_INFINITY, 0isize);
        for shift in -max_shift..=max_shift {
            let mut sig_sq = 0.0f64;
            let mut err_sq = 0.0f64;
            for i in edge as isize..(n - edge as isize) {
                let a = actual[i as usize] as f64;
                let r = reference[(i - shift) as usize] as f64;
                sig_sq += a * a;
                err_sq += (a - r) * (a - r);
            }
            let snr = 10.0 * (sig_sq / err_sq).log10();
            if snr > best.0 {
                best = (snr, shift);
            }
        }
        best
    }

    #[test]
    fn passthrough_44100_is_bitwise_identical() {
        let input = stereo(sine(44_100, 1000, 0.5, 1000.0));
        let input_copy = input.clone();
        let out = resample_stereo(&input, 44_100, 44_100).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], input_copy[0]);
        assert_eq!(out[1], input_copy[1]);
    }

    #[test]
    fn downsample_48k_to_44k1_snr_at_least_60db() {
        let n = 48_000;
        let src = stereo(sine(48_000, n, 0.5, 1000.0));
        let out = resample_stereo(&src, 48_000, 44_100).unwrap();
        let want = expected_len(n, 48_000, 44_100);
        assert_eq!(out[0].len(), want);
        assert_eq!(out[1].len(), want);
        let reference = sine(44_100, want, 0.5, 1000.0);
        for (ch, channel) in out.iter().enumerate() {
            let (snr, shift) = best_snr(channel, &reference, 64, 4);
            assert!(
                snr >= 60.0,
                "channel {ch}: SNR {snr:.2} dB < 60 dB (shift {shift})"
            );
        }
    }

    #[test]
    fn upsample_44k1_to_48k_snr_at_least_60db() {
        let n = 44_100;
        let src = stereo(sine(44_100, n, 0.5, 1000.0));
        let out = resample_stereo(&src, 44_100, 48_000).unwrap();
        let want = expected_len(n, 44_100, 48_000);
        assert_eq!(out[0].len(), want);
        assert_eq!(out[1].len(), want);
        let reference = sine(48_000, want, 0.5, 1000.0);
        for (ch, channel) in out.iter().enumerate() {
            let (snr, shift) = best_snr(channel, &reference, 64, 4);
            assert!(
                snr >= 60.0,
                "channel {ch}: SNR {snr:.2} dB < 60 dB (shift {shift})"
            );
        }
    }

    #[test]
    fn roundtrip_48_to_44k1_to_48_length_and_snr() {
        let n = 48_000;
        let src = stereo(sine(48_000, n, 0.5, 1000.0));
        let down = resample_stereo(&src, 48_000, 44_100).unwrap();
        let arr: [Vec<f32>; 2] = [down[0].clone(), down[1].clone()];
        let up = resample_stereo(&arr, 44_100, 48_000).unwrap();
        assert_eq!(up[0].len(), n);
        assert_eq!(up[1].len(), n);
        for ch in 0..2 {
            let (snr, shift) = best_snr(&up[ch], &src[ch], 64, 4);
            assert!(
                snr >= 55.0,
                "channel {ch}: roundtrip SNR {snr:.2} dB < 55 dB (shift {shift})"
            );
        }
    }

    #[test]
    fn preflight_96k_preserves_passband_without_sample_shift() {
        let tones = [997.0, 21_000.0];
        let input = tones.map(|freq| sine(96_000, 96_000, 0.8, freq));
        let down = run_stream(96_000, 44_100, &input, &[8191, 17]);
        let up = run_stream(44_100, 48_000, &down, &[4096]);
        for ch in 0..2 {
            assert_eq!(down[ch].len(), 44_100);
            assert_eq!(up[ch].len(), 48_000);
            // Срезаем только краевые переходы. Поиск лучшего сдвига отключён.
            let reference = sine(48_000, 48_000, 0.8, tones[ch]);
            let (snr, _) = best_snr(&up[ch], &reference, 2400, 0);
            assert!(snr > 130.0, "канал {ch}: SNR {snr:.2} дБ");
        }
    }

    #[test]
    fn downsample_96k_rejects_ultrasonic_aliases() {
        // Без фильтра тоны 22,1 и 30 кГц отразились бы в 22 и 14,1 кГц.
        let input = [
            sine(96_000, 96_000, 0.8, 22_100.0),
            sine(96_000, 96_000, 0.8, 30_000.0),
        ];
        for channel in run_stream(96_000, 44_100, &input, &[8192]) {
            let middle = &channel[2205..44_100 - 2205];
            let power =
                middle.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / middle.len() as f64;
            let rejection = 10.0 * (0.8 * 0.8 / 2.0 / power).log10();
            assert!(rejection > 130.0, "подавление {rejection:.2} дБ");
        }
    }

    #[test]
    fn unsupported_rate_returns_dsp_error() {
        let src = stereo(vec![0.0; 100]);
        let err = resample_stereo(&src, u32::MAX, 44_100).unwrap_err();
        assert!(matches!(err, AppError::Dsp(_)));
        let err = resample_stereo(&src, 0, 0).unwrap_err();
        assert!(matches!(err, AppError::Dsp(_)));
    }

    #[test]
    fn mismatched_channel_lengths_return_dsp_error() {
        let src = [vec![0.0f32; 100], vec![0.0f32; 99]];
        let err = resample_stereo(&src, 48_000, 44_100).unwrap_err();
        assert!(matches!(err, AppError::Dsp(_)));
    }

    // --- Потоковый StereoResampler: побитный паритет с офлайн resample_stereo ---

    fn stream_chunk(src: u32, dst: u32) -> usize {
        filter(src, dst).unwrap().input_frames_next()
    }

    /// Прогон потока: вход режется на куски по `sizes` (циклически, последний —
    /// остаток), все `push` и `finish` склеиваются в один буфер.
    fn run_stream(src: u32, dst: u32, input: &[Vec<f32>; 2], sizes: &[usize]) -> [Vec<f32>; 2] {
        assert!(
            sizes.iter().any(|&s| s > 0),
            "разбивка без ненулевых кусков зациклится"
        );
        let mut res = StereoResampler::new(src, dst).unwrap();
        let mut out = [Vec::new(), Vec::new()];
        let mut pos = 0;
        for &size in sizes.iter().cycle() {
            if pos >= input[0].len() {
                break;
            }
            let n = size.min(input[0].len() - pos);
            let part = res
                .push(&input[0][pos..pos + n], &input[1][pos..pos + n])
                .unwrap();
            out[0].extend_from_slice(&part[0]);
            out[1].extend_from_slice(&part[1]);
            pos += n;
        }
        let tail = res.finish().unwrap();
        out[0].extend_from_slice(&tail[0]);
        out[1].extend_from_slice(&tail[1]);
        out
    }

    /// Побитное сравнение планарных стерео-буферов.
    fn assert_bitwise(actual: &[Vec<f32>; 2], expected: &[Vec<f32>], what: &str) {
        for ch in 0..2 {
            assert_eq!(
                actual[ch].len(),
                expected[ch].len(),
                "{what}: канал {ch}, длина"
            );
            for (i, (a, e)) in actual[ch].iter().zip(&expected[ch]).enumerate() {
                assert_eq!(a.to_bits(), e.to_bits(), "{what}: канал {ch}, кадр {i}");
            }
        }
    }

    /// Синус `freq` Гц с импульсами в кадрах `impulses` (стыки кусков push).
    fn signal_with_impulses(rate: u32, n: usize, freq: f64, impulses: &[usize]) -> Vec<f32> {
        let mut v = sine(rate, n, 0.5, freq);
        for &i in impulses {
            if i < n {
                v[i] += 0.4;
            }
        }
        v
    }

    #[test]
    fn stream_matches_offline_bitwise_for_any_chunking() {
        for (src, dst, freq) in [
            (48_000, 44_100, 1000.0),
            (44_100, 48_000, 2000.0),
            (96_000, 44_100, 997.0),
        ] {
            let chunk = stream_chunk(src, dst);
            // 0, короткие, на границах блока, длинные с хвостом.
            let lengths = [
                0,
                1,
                2,
                7,
                chunk - 1,
                chunk,
                chunk + 1,
                2 * chunk,
                2 * chunk + 5,
                3 * chunk - 1,
                4 * chunk + chunk / 2 + 3,
            ];
            let chunkings: [&[usize]; 5] = [
                &[1],
                &[0, 1, 0],
                &[chunk - 1, 2, chunk + 1, 3, 1],
                &[usize::MAX],
                &[13, 1, chunk, 0, 29, 2],
            ];
            for n in lengths {
                let impulses = [
                    0,
                    1,
                    chunk - 1,
                    chunk,
                    chunk + 1,
                    2 * chunk,
                    n.saturating_sub(1),
                ];
                let input = [
                    signal_with_impulses(src, n, freq, &impulses),
                    signal_with_impulses(src, n, freq * 1.5, &impulses),
                ];
                let reference = resample_stereo(&input, src, dst).unwrap();
                for sizes in chunkings {
                    let out = run_stream(src, dst, &input, sizes);
                    assert_bitwise(
                        &out,
                        &reference,
                        &format!("{src}→{dst}, n={n}, pieces={sizes:?}"),
                    );
                }
            }
        }
    }

    #[test]
    fn stream_impulses_on_push_boundaries_match_offline() {
        for (src, dst) in [(48_000, 44_100), (44_100, 48_000)] {
            let chunk = stream_chunk(src, dst);
            // Куски push начинаются в кадрах bounds: импульсы стоят на последнем
            // кадре одного куска и первом кадре следующего.
            let bounds = [1, 2, chunk - 1, chunk, chunk + 1, 2 * chunk];
            let n = 2 * chunk + 1;
            let mut impulse = vec![0.0f32; n];
            for &b in &bounds {
                impulse[b - 1] = 0.5;
                impulse[b] = 0.5;
            }
            let input = stereo(impulse);
            let reference = resample_stereo(&input, src, dst).unwrap();
            let mut pieces = vec![1];
            pieces.extend(bounds.windows(2).map(|w| w[1] - w[0]));
            pieces.push(1);
            let out = run_stream(src, dst, &input, &pieces);
            assert_bitwise(
                &out,
                &reference,
                &format!("{src}→{dst}: импульсы на стыках push"),
            );
        }
    }

    #[test]
    fn stream_compensates_resampler_delay() {
        for (src, dst) in [(48_000, 44_100), (44_100, 48_000)] {
            let chunk = stream_chunk(src, dst);
            let delay = filter(src, dst).unwrap().output_delay();
            let mut impulse = vec![0.0f32; 2 * chunk];
            impulse[0] = 1.0;
            let out = run_stream(src, dst, &stereo(impulse), &[chunk]);
            let peak = (0..out[0].len())
                .max_by(|&a, &b| out[0][a].abs().total_cmp(&out[0][b].abs()))
                .unwrap();
            assert!(
                peak < delay / 2,
                "{src}→{dst}: пик импульса в кадре {peak} — задержка {delay} не скомпенсирована"
            );
        }
    }

    #[test]
    fn stream_long_input_keeps_pending_buffer_within_one_chunk() {
        let (src, dst) = (48_000, 44_100);
        let chunk = stream_chunk(src, dst);
        let n = 10 * chunk + 7;
        let input = stereo(sine(src, n, 0.5, 1000.0));
        let reference = resample_stereo(&input, src, dst).unwrap();
        let mut res = StereoResampler::new(src, dst).unwrap();
        let mut out = [Vec::new(), Vec::new()];
        let mut capacities = Vec::new();
        let mut pos = 0;
        while pos < n {
            // Сегменты до ~2.5 чанка — больше внутреннего буфера.
            let piece = ((pos % 5 + 1) * chunk / 2 + 1).min(n - pos);
            let part = res
                .push(&input[0][pos..pos + piece], &input[1][pos..pos + piece])
                .unwrap();
            assert!(
                res.pending[0].len() <= chunk,
                "pending {} > chunk {}",
                res.pending[0].len(),
                chunk
            );
            capacities.push(res.pending[0].capacity());
            out[0].extend_from_slice(&part[0]);
            out[1].extend_from_slice(&part[1]);
            pos += piece;
        }
        // После первого цикла сегментов накопитель не растёт с длиной входа.
        assert!(
            capacities[5..].iter().all(|&c| c == capacities[5]),
            "накопитель растёт: {capacities:?}"
        );
        let tail = res.finish().unwrap();
        out[0].extend_from_slice(&tail[0]);
        out[1].extend_from_slice(&tail[1]);
        assert_eq!(out[0].len(), expected_len(n, src, dst));
        assert_bitwise(&out, &reference, "длинный вход сегментами");
    }

    #[test]
    fn stream_passthrough_is_bitwise_and_finish_is_empty() {
        for rate in [44_100u32, 48_000, 96_000] {
            let input = stereo(sine(rate, 5000, 0.5, 1000.0));
            let out = run_stream(rate, rate, &input, &[0, 1, 7, 1000, 0, 3]);
            assert_bitwise(&out, &input, &format!("passthrough {rate}"));
        }
    }

    #[test]
    fn stream_without_input_returns_empty_output() {
        for (src, dst) in [(48_000, 44_100), (44_100, 48_000), (44_100, 44_100)] {
            let mut res = StereoResampler::new(src, dst).unwrap();
            let part = res.push(&[], &[]).unwrap();
            let tail = res.finish().unwrap();
            for buf in [&part, &tail] {
                assert!(
                    buf[0].is_empty() && buf[1].is_empty(),
                    "{src}→{dst}: пустой вход дал не-пустой выход"
                );
            }
        }
    }

    #[test]
    fn stream_new_rejects_unsupported_rates() {
        for (src, dst) in [
            (7_999, 44_100),
            (44_100, 192_001),
            (0, 48_000),
            (u32::MAX, u32::MAX),
        ] {
            let err = StereoResampler::new(src, dst)
                .err()
                .expect("ожидалась ошибка Dsp");
            assert!(matches!(err, AppError::Dsp(_)), "{src}→{dst}");
        }
    }

    #[test]
    fn stream_push_rejects_mismatched_channels_and_stays_consistent() {
        for (src, dst) in [(48_000, 44_100), (44_100, 44_100)] {
            let mut res = StereoResampler::new(src, dst).unwrap();
            let err = res
                .push(&[0.0; 100], &[0.0; 99])
                .expect_err("ожидалась ошибка Dsp");
            assert!(matches!(err, AppError::Dsp(_)), "{src}→{dst}");
            // Ошибка не портит состояние: дальнейший прогон совпадает с офлайн.
            let input = stereo(sine(src, 3000, 0.5, 1000.0));
            let mut out = res.push(&input[0], &input[1]).unwrap();
            let tail = res.finish().unwrap();
            out[0].extend_from_slice(&tail[0]);
            out[1].extend_from_slice(&tail[1]);
            assert_bitwise(
                &out,
                &resample_stereo(&input, src, dst).unwrap(),
                &format!("{src}→{dst}: после ошибки"),
            );
        }
    }
}
