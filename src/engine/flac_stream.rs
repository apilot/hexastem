//! Streaming FLAC writer: frames are pushed segment by segment and encoded
//! block by block, so stems never have to be fully materialized in memory.

use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use flacenc::bitsink::ByteSink;
use flacenc::component::{BitRepr, Frame, Stream};
use flacenc::config;
use flacenc::encode_fixed_size_frame;
use flacenc::error::{Verified, Verify};
use flacenc::source::{Context, Fill, FrameBuf};

use crate::error::AppError;

const CHANNELS: usize = 2;
const BITS_PER_SAMPLE: usize = 24;
/// Largest magnitude representable in 24-bit signed PCM.
const FULL_SCALE: f32 = 8_388_607.0;

fn quantize(sample: f32) -> i32 {
    (sample.clamp(-1.0, 1.0) * FULL_SCALE).round() as i32
}

/// Default flacenc configuration, verified once per process.
fn encoder_config() -> Result<Verified<config::Encoder>, AppError> {
    static CONFIG: OnceLock<Result<Verified<config::Encoder>, String>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            config::Encoder::default()
                .into_verified()
                .map_err(|(_, e)| e.to_string())
        })
        .clone()
        .map_err(|msg| AppError::Dsp(format!("flac encoder config: {msg}")))
}

/// Serializes a `BitRepr` into a fresh byte sink.
fn serialize<T: BitRepr>(value: &T) -> Result<ByteSink, AppError> {
    let mut sink = ByteSink::new();
    value
        .write(&mut sink)
        .map_err(|e| AppError::Dsp(format!("flac serialize: {e}")))?;
    Ok(sink)
}

fn create_file(path: &Path) -> Result<File, AppError> {
    File::create_new(path).map_err(|e| AppError::Io {
        path: path.to_path_buf(),
        source: e,
    })
}

/// Sets STREAMINFO min/max block size to the nominal encoder block size.
fn set_nominal_block_sizes(stream: &mut Stream, block_size: usize) -> Result<(), AppError> {
    stream
        .stream_info_mut()
        .set_block_sizes(block_size, block_size)
        .map_err(|e| AppError::Dsp(format!("flac block sizes: {e}")))
}

fn write_bytes<W: Write>(out: &mut W, path: &Path, bytes: &[u8]) -> Result<(), AppError> {
    out.write_all(bytes).map_err(|e| AppError::Io {
        path: path.to_path_buf(),
        source: e,
    })
}

/// Writes a two-channel 24-bit FLAC file incrementally.
///
/// The output length is fixed at construction: `push` truncates anything
/// beyond `total_frames` and `finish` pads the missing tail with silence.
pub struct FlacStreamWriter {
    path: PathBuf,
    out: BufWriter<File>,
    config: Verified<config::Encoder>,
    block_size: usize,
    total_frames: usize,
    written_frames: usize,
    clipped: u64,
    /// Interleaved L/R samples of the block being accumulated (< `block_size` frames).
    pending: Vec<i32>,
    framebuf: FrameBuf,
    ctx: Context,
    /// Metadata holder without frames; its header is rewritten in `finish`.
    stream: Stream,
    frame_bytes: ByteSink,
    header_len: usize,
}

impl FlacStreamWriter {
    /// Creates a new file exclusively. An existing output is never truncated.
    pub fn new(path: &Path, sample_rate: u32, total_frames: usize) -> Result<Self, AppError> {
        let config = encoder_config()?;
        let block_size = config.block_size;
        let mut stream = Stream::new(sample_rate as usize, CHANNELS, BITS_PER_SAMPLE)
            .map_err(|e| AppError::Dsp(format!("flac stream init: {e}")))?;
        set_nominal_block_sizes(&mut stream, block_size)?;
        let header = serialize(&stream)?;
        let header_len = header.len();
        let mut out = BufWriter::new(create_file(path)?);
        write_bytes(&mut out, path, header.as_slice())?;
        Ok(Self {
            path: path.to_path_buf(),
            out,
            config,
            block_size,
            total_frames,
            written_frames: 0,
            clipped: 0,
            pending: Vec::with_capacity(block_size * CHANNELS),
            framebuf: FrameBuf::with_size(CHANNELS, block_size)
                .map_err(|e| AppError::Dsp(format!("flac frame buffer: {e}")))?,
            ctx: Context::new(BITS_PER_SAMPLE, CHANNELS),
            stream,
            frame_bytes: ByteSink::new(),
            header_len,
        })
    }

    /// Appends one segment; both channels must have the same length.
    pub fn push(&mut self, left: &[f32], right: &[f32]) -> Result<(), AppError> {
        if left.len() != right.len() {
            return Err(AppError::Dsp(format!(
                "flac push: channel length mismatch ({} != {})",
                left.len(),
                right.len()
            )));
        }
        let take = left.len().min(self.total_frames - self.written_frames);
        self.feed(
            left[..take]
                .iter()
                .zip(&right[..take])
                .map(|(l, r)| (*l, *r)),
        )
    }

    /// Production must not hide an incomplete stream by padding it with silence.
    pub(super) fn finish_stem(self) -> Result<u64, AppError> {
        if self.written_frames != self.total_frames {
            return Err(AppError::Dsp(format!(
                "`{}`: FLAC: {} / {} кадров",
                self.path.display(),
                self.written_frames,
                self.total_frames
            )));
        }
        let clipped = self.clipped;
        self.finish()?;
        Ok(clipped)
    }

    /// Pads the remaining tail with silence, flushes the last partial block
    /// and rewrites the header (nominal block sizes, total samples, MD5).
    pub fn finish(mut self) -> Result<(), AppError> {
        let missing = self.total_frames - self.written_frames;
        self.feed(std::iter::repeat_n((0.0, 0.0), missing))?;
        if !self.pending.is_empty() {
            self.encode_pending_block()?;
        }
        self.stream
            .stream_info_mut()
            .set_md5_digest(&self.ctx.md5_digest());
        self.stream
            .stream_info_mut()
            .set_total_samples(self.total_frames);
        // A short final block is a frame, not a block size: STREAMINFO keeps
        // the nominal sizes (`update_frame_info` would leak the tail into
        // `min_block_size`, which claxon rejects below 16 samples).
        set_nominal_block_sizes(&mut self.stream, self.block_size)?;
        let header = serialize(&self.stream)?;
        if header.len() != self.header_len {
            return Err(AppError::Dsp(
                "flac finish: header length changed, file left as is".to_string(),
            ));
        }
        self.out
            .seek(SeekFrom::Start(0))
            .map_err(|e| self.io_error(e))?;
        write_bytes(&mut self.out, &self.path, header.as_slice())?;
        self.out.flush().map_err(|e| self.io_error(e))?;
        self.out.get_ref().sync_all().map_err(|e| self.io_error(e))
    }

    fn feed<I: Iterator<Item = (f32, f32)>>(&mut self, samples: I) -> Result<(), AppError> {
        for (l, r) in samples {
            if !l.is_finite() || !r.is_finite() {
                return Err(AppError::Dsp(format!(
                    "`{}`: NaN/Inf в кадре {}",
                    self.path.display(),
                    self.written_frames
                )));
            }
            self.clipped += u64::from(l.abs() > 1.0) + u64::from(r.abs() > 1.0);
            self.pending.extend([quantize(l), quantize(r)]);
            self.written_frames += 1;
            if self.pending.len() == self.block_size * CHANNELS {
                self.encode_pending_block()?;
            }
        }
        Ok(())
    }

    /// flacenc 0.5.1 can underestimate fixed-predictor Rice codes. Check the
    /// exact bit count before `write` reserves memory or STREAMINFO sees it.
    fn bounded_frame(&self, frame_number: usize) -> Result<Frame, AppError> {
        let encode = |config| {
            encode_fixed_size_frame(
                config,
                &self.framebuf,
                frame_number,
                self.stream.stream_info(),
            )
            .map_err(|e| AppError::Dsp(format!("flac encode `{}`: {e}", self.path.display())))
        };
        let frame = encode(&self.config)?;
        // Independent verbatim channels: one byte per subframe header, CRC-16.
        let limit =
            frame.header().count_bits() + CHANNELS * 8 + self.pending.len() * BITS_PER_SAMPLE + 16;
        if frame.count_bits() <= limit {
            return Ok(frame);
        }

        // Preserve the usual bitstream for all other blocks. Without fixed
        // prediction the encoder compares LPC with verbatim by actual size.
        let mut fallback = (*self.config).clone();
        fallback.subframe_coding.use_fixed = false;
        let fallback = fallback
            .into_verified()
            .map_err(|(_, e)| AppError::Dsp(format!("flac fallback config: {e}")))?;
        let frame = encode(&fallback)?;
        if frame.count_bits() > limit {
            return Err(AppError::Dsp(format!(
                "flac frame {frame_number} exceeds verbatim size: `{}`",
                self.path.display()
            )));
        }
        Ok(frame)
    }

    /// Encodes the accumulated block (full or final partial one) and appends it.
    fn encode_pending_block(&mut self) -> Result<(), AppError> {
        let frames = self.pending.len() / CHANNELS;
        let frame_number = (self.written_frames - frames) / self.block_size;
        (&mut self.framebuf, &mut self.ctx)
            .fill_interleaved(&self.pending)
            .map_err(|e| AppError::Dsp(format!("flac fill: {e}")))?;
        let frame = self.bounded_frame(frame_number)?;
        self.stream.stream_info_mut().update_frame_info(&frame);
        self.frame_bytes.clear();
        frame
            .write(&mut self.frame_bytes)
            .map_err(|e| AppError::Dsp(format!("flac frame write: {e}")))?;
        write_bytes(&mut self.out, &self.path, self.frame_bytes.as_slice())?;
        self.pending.clear();
        Ok(())
    }

    fn io_error(&self, source: std::io::Error) -> AppError {
        AppError::Io {
            path: self.path.clone(),
            source,
        }
    }
}

/// Read back one block at a time. CRC checks each frame; STREAMINFO MD5 also
/// catches reordered or replaced frames with valid individual checksums.
pub(crate) fn verify_flac(
    path: &Path,
    check: &dyn Fn() -> Result<(), AppError>,
) -> Result<(u32, u64), AppError> {
    let invalid = |reason: &str| AppError::Dsp(format!("FLAC `{}`: {reason}", path.display()));
    let meta = path.symlink_metadata().map_err(|source| AppError::Io {
        path: path.into(),
        source,
    })?;
    if !meta.is_file() {
        return Err(invalid("не обычный файл"));
    }
    let mut reader = claxon::FlacReader::open(path).map_err(|e| invalid(&e.to_string()))?;
    let info = reader.streaminfo();
    if info.channels != 2
        || info.bits_per_sample != 24
        || !matches!(info.sample_rate, 44_100 | 48_000)
    {
        return Err(invalid("ожидается стерео 24 бит, 44100/48000 Гц"));
    }
    let mut blocks = reader.blocks();
    let mut buf = Vec::new();
    let mut pcm = Vec::new();
    let mut ctx = Context::new(BITS_PER_SAMPLE, CHANNELS);
    let mut frames = 0u64;
    while let Some(block) = blocks
        .read_next_or_eof(buf)
        .map_err(|e| invalid(&e.to_string()))?
    {
        check()?;
        if block.channels() != 2 {
            return Err(invalid("изменилось число каналов"));
        }
        frames += u64::from(block.duration());
        pcm.clear();
        for (&l, &r) in block.channel(0).iter().zip(block.channel(1)) {
            pcm.extend([l, r]);
        }
        ctx.fill_interleaved(&pcm)
            .map_err(|e| invalid(&e.to_string()))?;
        buf = block.into_buffer();
    }
    if frames == 0 || info.samples != Some(frames) {
        return Err(invalid("неверное число кадров"));
    }
    if info.md5sum != ctx.md5_digest() {
        return Err(invalid("не совпадает MD5 звука"));
    }
    Ok((info.sample_rate, frames))
}

#[cfg(test)]
mod tests {
    use super::*;
    use flacenc::encode_with_fixed_block_size;
    use flacenc::source::MemSource;

    const RATE: u32 = 44_100;

    struct Decoded {
        samples: Vec<i32>,
        rate: u32,
        channels: u32,
        bits: u32,
        total: Option<u64>,
        min_block: u16,
        max_block: u16,
    }

    fn block_size() -> usize {
        encoder_config().expect("config").block_size
    }

    /// Deterministic pseudo-random stereo signal with samples in [-1.0, 1.0).
    fn lcg_signal(n: usize) -> (Vec<f32>, Vec<f32>) {
        let mut state: u32 = 0x2545_F491;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / 8_388_608.0 - 1.0
        };
        let left = (0..n).map(|_| next()).collect();
        let right = (0..n).map(|_| next()).collect();
        (left, right)
    }

    /// Creates a unique temp directory and returns it together with the output path.
    fn tmp_path(tag: &str) -> (PathBuf, PathBuf) {
        let dir =
            std::env::temp_dir().join(format!("hexastem_flac_stream_{tag}_{}", std::process::id()));
        let path = dir.join("out.flac");
        std::fs::create_dir_all(&dir).expect("temp dir");
        (dir, path)
    }

    /// Writes `(left, right)` through the streaming writer in the given segment sizes.
    fn write_segmented(path: &Path, total: usize, left: &[f32], right: &[f32], segments: &[usize]) {
        let mut writer = FlacStreamWriter::new(path, RATE, total).expect("writer created");
        let mut offset = 0;
        for &len in segments.iter().cycle() {
            if offset >= left.len() {
                break;
            }
            let end = (offset + len).min(left.len());
            writer
                .push(&left[offset..end], &right[offset..end])
                .expect("push ok");
            offset = end;
        }
        writer.finish().expect("finish ok");
    }

    /// Decodes a file with claxon; `Err` carries the decoder's message.
    fn read_all(path: &Path) -> Result<Decoded, String> {
        let mut reader = claxon::FlacReader::open(path).map_err(|e| e.to_string())?;
        let info = reader.streaminfo();
        let samples = reader
            .samples()
            .map(|s| s.map_err(|e| e.to_string()))
            .collect::<Result<Vec<i32>, String>>()?;
        Ok(Decoded {
            samples,
            rate: info.sample_rate,
            channels: info.channels,
            bits: info.bits_per_sample,
            total: info.samples,
            min_block: info.min_block_size,
            max_block: info.max_block_size,
        })
    }

    /// Reference bytes: what `encode_with_fixed_block_size` yields for the same PCM.
    fn reference_bytes(left: &[f32], right: &[f32]) -> Vec<u8> {
        let interleaved: Vec<i32> = left
            .iter()
            .zip(right)
            .flat_map(|(l, r)| [quantize(*l), quantize(*r)])
            .collect();
        let source =
            MemSource::from_samples(&interleaved, CHANNELS, BITS_PER_SAMPLE, RATE as usize);
        let config = encoder_config().expect("config");
        let stream =
            encode_with_fixed_block_size(&config, source, config.block_size).expect("reference");
        serialize(&stream)
            .expect("reference serialize")
            .as_slice()
            .to_vec()
    }

    #[test]
    fn roundtrip_preserves_every_sample_across_segments_of_varying_lengths() {
        let bs = block_size();
        let total = 2 * bs + 100;
        let (left, right) = lcg_signal(total);
        let (dir, path) = tmp_path("roundtrip");
        write_segmented(
            &path,
            total,
            &left,
            &right,
            &[1, 17, 1000, bs - 1, bs, 1, 3, 50],
        );
        let decoded = read_all(&path).expect("claxon read");
        let _ = std::fs::remove_dir_all(&dir);
        let expected: Vec<i32> = left
            .iter()
            .zip(&right)
            .flat_map(|(l, r)| [quantize(*l), quantize(*r)])
            .collect();
        assert_eq!(decoded.samples, expected);
    }

    #[test]
    fn loud_sawtooth_stays_bounded_and_lossless_between_quiet_blocks() {
        let bs = block_size();
        let total = 2 * bs + 13;
        let mut left = vec![0.0; total];
        // Large jumps with opposite polarity make fixed prediction expensive.
        for (i, sample) in left[bs..2 * bs].iter_mut().enumerate() {
            *sample = ((i % 64) as f32 / 32.0 - 1.0) * 0.8;
        }
        let right: Vec<_> = left.iter().map(|sample| -sample).collect();
        let (dir, path) = tmp_path("frame_bound");
        write_segmented(&path, total, &left, &right, &[17, bs, 51]);
        let info = claxon::FlacReader::open(&path).unwrap().streaminfo();
        let decoded = read_all(&path).expect("lossless FLAC");
        let file_bytes = std::fs::metadata(&path).unwrap().len();
        let _ = std::fs::remove_dir_all(dir);
        assert_eq!(decoded.samples, reference_samples(&left, &right, total));
        // One 24-bit stereo block plus framing; silence takes only a few bytes.
        assert!(file_bytes <= (bs * 6 + 128) as u64, "{file_bytes} bytes");
        assert!(info.max_frame_size.unwrap() as usize <= bs * 6 + 16);
    }

    #[test]
    fn streaminfo_reports_exact_total_and_nominal_block_sizes_despite_short_tail() {
        let bs = block_size();
        let total = bs + 20;
        let (left, right) = lcg_signal(total);
        let (dir, path) = tmp_path("streaminfo");
        write_segmented(&path, total, &left, &right, &[bs]);
        let decoded = read_all(&path).expect("claxon read");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            (
                decoded.rate,
                decoded.channels,
                decoded.bits,
                decoded.total,
                decoded.min_block,
                decoded.max_block
            ),
            (RATE, 2, 24, Some(total as u64), bs as u16, bs as u16)
        );
    }

    #[test]
    fn verification_rejects_damaged_audio_and_false_header() {
        let dir = crate::local_fs::StagedDir::new(&std::env::temp_dir()).unwrap();
        let path = dir.path().join("check.flac");
        let n = block_size() + 7;
        let (left, right) = lcg_signal(n);
        write_segmented(&path, n, &left, &right, &[100]);
        let verify = || verify_flac(&path, &|| Ok(()));
        assert_eq!(verify().unwrap(), (RATE, n as u64));
        let bytes = std::fs::read(&path).unwrap();
        for index in [25, 26, bytes.len() - 1] {
            // total frames, MD5, final CRC
            let mut bad = bytes.clone();
            bad[index] ^= 1;
            std::fs::write(&path, bad).unwrap();
            assert!(verify().is_err(), "byte {index}");
        }
        std::fs::write(&path, &bytes[..bytes.len() - 3]).unwrap();
        assert!(verify().is_err());
    }

    #[test]
    fn production_detects_clipping_nonfinite_and_short_output() {
        let dir = crate::local_fs::StagedDir::new(&std::env::temp_dir()).unwrap();
        let mut writer = FlacStreamWriter::new(&dir.path().join("peak.flac"), RATE, 2).unwrap();
        writer.push(&[1., -1.1], &[1.2, -1.]).unwrap();
        assert_eq!(writer.finish_stem().unwrap(), 2);
        let mut writer = FlacStreamWriter::new(&dir.path().join("short.flac"), RATE, 2).unwrap();
        assert!(writer.push(&[f32::NAN], &[0.]).is_err());
        assert!(writer.finish_stem().is_err());
    }

    #[test]
    fn finish_pads_missing_tail_with_silence() {
        let bs = block_size();
        let total = bs + 40;
        let pushed = bs - 5;
        let (left, right) = lcg_signal(pushed);
        let (dir, path) = tmp_path("padding");
        let mut writer = FlacStreamWriter::new(&path, RATE, total).expect("writer created");
        writer.push(&left, &right).expect("push ok");
        writer.finish().expect("finish ok");
        let decoded = read_all(&path).expect("claxon read");
        let _ = std::fs::remove_dir_all(&dir);
        let tail = &decoded.samples[pushed * CHANNELS..];
        assert_eq!(tail, vec![0; (total - pushed) * CHANNELS]);
    }

    #[test]
    fn push_beyond_declared_length_is_truncated() {
        let bs = block_size();
        let total = bs + 40;
        let (left, right) = lcg_signal(bs + 200);
        let (dir, path) = tmp_path("truncate");
        let mut writer = FlacStreamWriter::new(&path, RATE, total).expect("writer created");
        writer
            .push(&left[..bs + 160], &right[..bs + 160])
            .expect("push ok");
        writer
            .push(&left[bs + 160..], &right[bs + 160..])
            .expect("push ok");
        writer.finish().expect("finish ok");
        let decoded = read_all(&path).expect("claxon read");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(decoded.samples, reference_samples(&left, &right, total));
    }

    fn reference_samples(left: &[f32], right: &[f32], total: usize) -> Vec<i32> {
        left[..total]
            .iter()
            .zip(&right[..total])
            .flat_map(|(l, r)| [quantize(*l), quantize(*r)])
            .collect()
    }

    #[test]
    fn out_of_range_samples_are_clipped_to_full_scale() {
        let left = [
            1.5, -1.5, 1.0, -1.0, 0.5, -0.5, 0.0, 0.0, 0.25, -0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let right = [0.0; 16];
        let (dir, path) = tmp_path("clipping");
        let mut writer = FlacStreamWriter::new(&path, RATE, 16).expect("writer created");
        writer.push(&left, &right).expect("push ok");
        writer.finish().expect("finish ok");
        let decoded = read_all(&path).expect("claxon read");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            decoded.samples,
            [
                8388607, 0, -8388607, 0, 8388607, 0, -8388607, 0, 4194304, 0, -4194304, 0, 0, 0, 0,
                0, 2097152, 0, -2097152, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            ]
        );
    }

    /// Zeroes STREAMINFO `min_block_size`/`max_block_size`: bytes 8..12 of a
    /// FLAC file ("fLaC", metadata block header, then two 16-bit fields).
    fn zero_block_sizes(bytes: &mut [u8]) {
        assert!(bytes.starts_with(b"fLaC"), "not a FLAC stream");
        bytes[8..12].fill(0);
    }

    #[test]
    fn output_is_byte_identical_to_reference_except_its_block_sizes() {
        let bs = block_size();
        let totals = [0, 1, 15, 16, 32, bs - 1, bs, bs + 1, 2 * bs, 2 * bs + 11];
        let (dir, _) = tmp_path("parity");
        let mut mismatched = Vec::new();
        for &total in &totals {
            let path = dir.join(format!("{total}.flac"));
            let (left, right) = lcg_signal(total);
            write_segmented(&path, total, &left, &right, &[7]);
            let mut actual = std::fs::read(&path).expect("read output");
            let mut expected = reference_bytes(&left, &right);
            // The reference lets a short last block leak into STREAMINFO
            // min/max block size; we report the nominal block size instead.
            // Every other byte (MD5, frame sizes, frames) must be identical,
            // and so must the block sizes when the last block is full.
            if total % bs != 0 {
                zero_block_sizes(&mut actual);
                zero_block_sizes(&mut expected);
            }
            if actual != expected {
                mismatched.push(total);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            mismatched.is_empty(),
            "byte parity broken for totals {mismatched:?}"
        );
    }

    #[test]
    fn claxon_reads_streams_whose_last_block_is_1_to_15_samples() {
        let bs = block_size();
        let (dir, _) = tmp_path("short_tail");
        let mut failures = Vec::new();
        // Whole streams shorter than one block, and a full block plus a 1..15
        // sample tail (bs + 1 included).
        for total in (1..=15).chain(bs + 1..=bs + 15) {
            let path = dir.join(format!("{total}.flac"));
            let (left, right) = lcg_signal(total);
            write_segmented(&path, total, &left, &right, &[7]);
            let expected = reference_samples(&left, &right, total);
            let nominal = (Some(total as u64), bs as u16, bs as u16);
            match read_all(&path) {
                Ok(d)
                    if d.samples == expected && (d.total, d.min_block, d.max_block) == nominal => {}
                Ok(_) => failures.push((total, "unexpected content".to_string())),
                Err(msg) => failures.push((total, msg)),
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert!(failures.is_empty(), "claxon failed for {failures:?}");
    }

    #[test]
    fn push_rejects_mismatched_channel_lengths() {
        let (dir, path) = tmp_path("mismatch");
        let mut writer = FlacStreamWriter::new(&path, RATE, 32).expect("writer created");
        let result = writer.push(&[0.0; 10], &[0.0; 9]);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(matches!(result, Err(AppError::Dsp(_))));
    }

    #[test]
    fn new_never_truncates_an_existing_file() {
        let (dir, path) = tmp_path("existing");
        std::fs::write(&path, b"original").unwrap();
        assert!(matches!(
            FlacStreamWriter::new(&path, RATE, 32),
            Err(AppError::Io { .. })
        ));
        assert_eq!(std::fs::read(path).unwrap(), b"original");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn final_flush_failure_discards_the_staged_set() {
        let (dir, _) = tmp_path("flush_failure");
        let stage = crate::local_fs::StagedDir::new(&dir).unwrap();
        let path = stage.path().join("piano.flac");
        let mut writer = FlacStreamWriter::new(&path, RATE, 32).unwrap();
        // A read-only descriptor makes the buffered write fail at finish.
        writer.out = BufWriter::new(File::open(&path).unwrap());
        let result = writer
            .finish()
            .and_then(|()| stage.publish(&dir.join("song")));
        assert!(matches!(result, Err(AppError::Io { .. })));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn new_fails_when_output_directory_does_not_exist() {
        let dir = std::env::temp_dir().join(format!(
            "hexastem_flac_stream_missing_{}",
            std::process::id()
        ));
        let result = FlacStreamWriter::new(&dir.join("out.flac"), RATE, 32);
        assert!(matches!(result, Err(AppError::Io { .. })));
    }
}
