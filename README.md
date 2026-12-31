# HexaStem

[![CI](https://github.com/apilot/hexastem/actions/workflows/ci.yml/badge.svg)](https://github.com/apilot/hexastem/actions/workflows/ci.yml)

[Русский](README.ru.md)

SMB batch stem-separation pipeline: it picks up `.wav` recordings from a NAS
directory (over SMB, no mounting), splits them with a neural network into
6 stems (vocals/drums/bass/guitar/piano/other), and uploads the stems back
to the share.

HexaStem is job management end to end: batch planning with resume, duplicate
detection, per-file progress, reports, and exit codes — plus a terminal UI on
top of the same engine.

The native Rust engine runs inference through ONNX Runtime and writes six
24-bit FLAC files. **Since 0.2, Auto selects an NVIDIA GPU and never falls
back to CPU.** On a CPU-only machine, pass `--device cpu` or select `cpu`
in the TUI. See [Model & hardware](#model--hardware) before your first run.

| Configure & run (TUI) | Live progress | Batch summary |
|---|---|---|
| ![Config popup](https://raw.githubusercontent.com/apilot/hexastem/main/screenshots/03-config-en.png) | ![Running progress](https://raw.githubusercontent.com/apilot/hexastem/main/screenshots/10-running-progress-en.png) | ![Summary](https://raw.githubusercontent.com/apilot/hexastem/main/screenshots/12-summary-en.png) |

## How it works

1. **Plan**: scan `remote-dir` → only `*.wav`; skips `CONVERTED_*`,
   `DUPLICATE_*` and files whose `<basename>/` with all 6 stems already
   exists on the share (resume).
2. **Download** sources into `local-dir` (a single-file failure goes to the
   report, the batch continues).
3. **Deduplication**: files with identical `(data_size, frames)` are compared
   pairwise (see «Deduplication» below); duplicates are pulled from
   processing and renamed on the NAS strictly after the keeper's `Ok`.
4. **Separate**: one engine call per batch of keepers and uniques (the ONNX
   session stays hot — loaded once per batch); on each `file_done` event the
   stems are uploaded to `<basename>/<stem>.flac`.
5. **Rename** to `CONVERTED_<name>` — strictly after all 6 stems uploaded
   successfully (a failure before that step leaves the source untouched),
   then local cleanup.
6. **Report**: markdown (`split_report_YYYYMMDD-HHMMSS.md`) on the share +
   console summary + exit code (0 — no failures, 1 — some).

## FAT shares: working around 8.3 mangling

On a FAT share, `mkdir` with a long name stores it in 8.3 form, after which
`cd`/`ls` by the long name fail with `NT_STATUS_OBJECT_NAME_NOT_FOUND` —
breaking resume. The workaround in `SmbClient::create_dir`: the stem
directory is first created under a short 8.3-safe name `as_xxxxxxxx`
(deterministic path hash) and renamed to the final long name, which is then
remembered and resolved. Retries and tails of crashed runs are absorbed
(existing final dir / `COLLISION` → `Ok`); local folders (`--local`) don't
need any of this.

## Deduplication

Recorders produce duplicate files: the same take, but one track is louder
(digital gain + limiting). A real case: `unknown 2` (clean, peak −6.6 dBFS,
crest factor ~28 dB) and `unknown 3` (+11.1 dB, limited, peak −0.32 dBFS,
crest factor ~23 dB). Deduplication is on by default, disable with
`--no-dedup`.

### Method

- Candidates are grouped by `(data_size, frames)`; groups ≥ 2 are compared
  pairwise. Equal frame counts are a hard requirement (even a 1-frame
  difference → not a duplicate).
- Each PCM WAV is streamed (files ~600 MB don't fit in memory): RIFF header,
  three 30 s windows (start+60 s, middle, end−90 s, 50 ms envelope frames)
  and a full-file clip scan (true peak, sample share at the ceiling, longest
  run).
- A file is a duplicate if the correlation of normalized peak envelopes is
  ≥ **0.97** in all three windows at direct alignment (0 shift). The
  threshold has headroom: real duplicates score 0.985–0.999, different
  content — below 0.5.
- An unparsable header (not PCM WAV 16/24/32 bit, 1/2 channels) → the file
  counts as unique, with a note in the report.

### Keeper rule

One file per duplicate cluster is processed — the keeper:

1. **Clipping** files (peak at the ceiling, `true_peak ≥ 0.999`) are
   excluded;
2. a **global** crest-factor difference (whole-file peak dbfs − median of
   the median RMS of the three windows) > **2 dB** → the more dynamic one
   wins (NOT the limited one), even if quieter;
3. otherwise — the louder one (higher RMS).

The crest factor is specifically the global one, not the window average:
windows cover only 90 s of audio, and in the real unknown 2/3 case the
windowed average gave 21.6 vs 20.8 (Δ 0.8 ≤ 2 — the limited copy would
wrongly win), while the global one gave 28.7 vs 23.9 (Δ 4.8 > 2 — the clean
take wins).

### Duplicate fate

- Keeper reached `Ok` (6 stems uploaded, source → `CONVERTED_*`) → the
  duplicate is renamed on the NAS to `DUPLICATE_<name>`.
- Keeper didn't reach `Ok` → the duplicate is left untouched and reported
  as "waiting for the keeper's Ok". Duplicates are never deleted; files with
  the `DUPLICATE_*` prefix are skipped by later scans.
- Duplicate status doesn't affect the exit code; the report has a
  «Deduplication» section with a table of pairs (per-window corr, gain,
  crest factors, clip, decision).

## Build

```bash
cd hexastem
cargo build --release   # binaries: target/release/hexastem, hexastem_tui
cargo test              # unit + e2e tests (mocked: no network, no GPU)
```

Building requires Rust stable ≥ 1.99. Install `smbclient` for SMB shares;
local runs do not need it.

## Usage

```bash
hexastem --host <host> --share <share> --remote-dir <dir-on-share> \
         --local-dir <work-dir> [--device auto|cpu|GPU-<UUID>] [--onnx-model <file>] \
         [--output-format flac] [--smb-creds-file <file>] [--local]
```

| Option | Default | Description |
|---|---|---|
| `--host` | — | SMB server host |
| `--share` | — | Share name |
| `--remote-dir` | — | Directory with recordings on the share |
| `--local-dir` | — | Local working directory (download/upload) |
| `--device` | `auto` | GPU with the most free VRAM, `GPU-<UUID>` for a specific card, or `cpu` |
| `--onnx-model` | `.models/onnx/bs_roformer_sw_6stem_fp32.onnx` | Model path (see below) |
| `--output-format` | `flac` | Stem format (the engine writes FLAC only) |
| `--smb-creds-file` | — | smbclient auth file (`username=`, `password=`); otherwise `SMB_USER`/`SMB_PASS` from the environment |
| `--local` | off | Local folder instead of SMB (`remote-dir` is read from disk) — debugging and smoke runs without network |
| `--no-dedup` | off | Disable duplicate-record deduplication (every file is processed as-is) |

Credentials never live in code or argv: an auth file or `SMB_USER`/`SMB_PASS`
environment variables.

### Example: test share

```bash
SMB_USER=user SMB_PASS=pass \
./target/release/hexastem \
  --host nas.local --share music \
  --remote-dir kirtan/2026-10 \
  --local-dir /var/tmp/hexastem_work
```

Expected result on the share: `kirtan/2026-10/<track>/<stem>.flac` × 6, the
source renamed to `CONVERTED_<track>.wav`, `split_report_*.md` in the root
of `remote-dir`; stdout prints a summary like
`hexastem: total=2 ok=2 failed=0 skip(resume)=0 skip(converted)=1 time=…`.

### Example: local debugging without network

```bash
./target/release/hexastem --local \
  --host local --share local \
  --remote-dir /tmp/music_in --local-dir /tmp/music_work
```

### TUI

`hexastem_tui` drives the same engine interactively: edit the job preset in
a popup, watch per-file progress with a live waveform, browse the engine log
and dedup pairs, switch interface language (`l` — Russian/English), and run
in `--local` mode for offline testing. Presets persist in
`~/.config/hexastem/tui.toml`.

Color themes: `t`/`T` cycles through the 10 built-in themes (the active
theme name is shown in the footer, selection persists in `tui.toml` as
`theme = "<name>"`). On first run without a saved theme, if
`~/.config/kitty/current-theme.conf` exists, the palette is picked up
automatically; otherwise `terminal-default` (adapts to any terminal) is used.

## Model & hardware

Neither the [BS-Roformer SW six-stem fp32 model](https://huggingface.co/elicwhite/bs-roformer-sw-6stem-onnx)
nor ONNX Runtime (ORT ≥ 1.31) is bundled. Both are required even on CPU.
For CUDA, use the GPU build of ORT and keep its provider libraries together.
Place these files next to the executable in the following layout:

```text
.models/onnx/bs_roformer_sw_6stem_fp32.onnx
.models/ort/libonnxruntime.so
```

The CLI and TUI also check the installation root for `bin/` layouts or the
crate root for `target/release` and `target/debug`. The working directory
does not determine these paths. Explicit `--onnx-model` and `ORT_DYLIB_PATH`
values take precedence; incorrect paths cause an error.

### Choosing a device

- `--device auto` takes one snapshot at startup and selects the CUDA-visible
  card with the most known free VRAM. Ties go to the lower CUDA ordinal.
  This respects `CUDA_VISIBLE_DEVICES` but does not guarantee that the model
  fits. A 4 GB card may run out of memory.
- To pin a card, run `nvidia-smi --query-gpu=name,uuid,memory.free --format=csv`
  and pass the full `GPU-…` value to `--device`, not the row number.
- If GPU selection or CUDA initialization fails, check CLI stderr or the TUI
  log for the reason. Use `--device cpu` to run without CUDA.

In the TUI, use ←/→ or Space on the device field in the run dialog.
On the Devices tab, `r` rescans, `i` offers to install CUDA 12 libraries
under `$XDG_DATA_HOME/hexastem/cuda12` (default `~/.local/share/hexastem/cuda12`),
and `o` shows system installation commands. The installer checks the SHA-256
of the cudart 12.8.90 archive before extraction. It does not install the
NVIDIA driver, ORT or the model.

## Long WAV files and local output

The engine reads overlapping four-second windows at a three-second stride
and streams the six outputs to disk. A 1 h 55 min stereo WAV at 44.1 kHz
on an RTX 3060 Laptop took 33 min 22 s with a peak RSS of 1.88 GiB and
3,524 MiB of GPU memory. These are measurements from one run, not limits.

With `--local`, use separate input and work directories. Successful runs
rename the input WAV to `CONVERTED_…`. When completing a partial output
directory, existing stems must match byte for byte. Only missing files are
added; this requires hard link support. On a conflict, inspect the error
report for the retained working files before retrying. SMB uploads are
per file and do not provide the same no-overwrite guarantee.

## Layout

```
src/config.rs    — immutable clap config for a run
src/smb.rs       — smbclient wrapper: list/get/put/rename (+ listing parsing)
src/local_fs.rs  — local folder as SmbOps (--local: tests/debugging)
src/dedup.rs     — dedup: PCM WAV parser, windows/envelopes, compare_pair,
                   keeper rule (pure functions, std only)
src/pipeline.rs  — batch plan (resume/CONVERTED_*/DUPLICATE_*), DI traits
                   SmbOps/EngineOps, download→dedup→separate→upload→rename loop
src/engine/      — native engine: DSP chain (wav → resample → chunker →
                   stft → ONNX inference → iSTFT → crossfade → FLAC 24-bit),
                   device selection, progress event protocol
src/report.rs    — markdown report (+ «Deduplication» section) + console
                   summary + exit code
src/tui/         — hexastem_tui binary (ratatui): run popup, progress, log,
                   dedup tab, GPU panel
src/main.rs      — step assembly + e2e smoke (InMemorySmb + StubEngine)
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at
your option.
