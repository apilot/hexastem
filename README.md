# HexaStem

[![CI](https://github.com/apilot/hexastem/actions/workflows/ci.yml/badge.svg)](https://github.com/apilot/hexastem/actions/workflows/ci.yml)

[Русский](README.ru.md)

Split a recording into **vocals, drums, bass, guitar, piano and other**.
HexaStem reads WAV, M4A, MP3 and FLAC and writes six 24-bit FLAC files per
track. Process a local folder or an SMB share from the CLI or terminal UI.
The TUI also accepts a single file from disk or a mounted GVFS share.

![Single-track separation with a stereo waveform and stage progress](https://raw.githubusercontent.com/apilot/hexastem/v0.3.0/screenshots/10-running-progress-en.png)

| Run setup | Multi-file queue |
|---|---|
| ![Source, work folder and GPU selection](https://raw.githubusercontent.com/apilot/hexastem/v0.3.0/screenshots/03-config-en.png) | ![Progress under the active recording](https://raw.githubusercontent.com/apilot/hexastem/v0.3.0/screenshots/07-files-en.png) |

[All screens with demo data](https://github.com/apilot/hexastem/tree/v0.3.0/screenshots) · [Keyboard controls](#tui) · [Model & hardware](#model--hardware)

## What's new in 0.3.0

- **Choose a file or queue a folder.** Mix WAV, M4A, MP3 and FLAC in one job. Use a local disk, an existing GVFS connection or direct SMB access.
- **Match loudness without changing the mix balance.** The TUI measures the entire track and applies the same gain to both channels. [Auto normalization](#loudness-normalization-in-the-tui) is on by default, including for older presets. The CLI leaves it off.
- **Watch the active track.** Press `v` to switch between a stereo waveform, a bar and Braille. Select a failed track and press `e` to inspect the error or `r` to retry it.
- **Check the output before renaming the original.** HexaStem verifies all six FLACs and reads back direct SMB uploads. It will not overwrite conflicting stems.

## Quick start

1. Download the [Linux x86-64 archive](https://github.com/apilot/hexastem/releases/tag/v0.3.0)
   and unpack it, or install both commands with Rust 1.99 or later:

   ```bash
   cargo install hexastem --version 0.3.0 --locked
   ```

2. Install the [model and ONNX Runtime](#model--hardware) separately.
   Install `ffmpeg` for normalization, M4A, MP3 or FLAC and `smbclient` for direct SMB access.
3. Run `./hexastem_tui` from the unpacked folder, or `hexastem_tui` after
   a Cargo install. Use a terminal at least 80 columns by 24 rows. Press `l`
   to switch from Russian to English.
4. Drop a file or folder, check the device, then press `Enter` to validate
   and `Enter` again to start. **Auto requires an NVIDIA GPU.** Select CPU
   explicitly to run without CUDA.

**On success the original is renamed.** For example, `Studio/take.m4a` becomes
`Studio/CONVERTED_take.m4a`. Its audio is not rewritten. Try a copy first.
The output folder is next to the recording, not in the work folder:

```text
Studio/
├── CONVERTED_take.m4a
└── take/
    ├── vocals.flac
    ├── drums.flac
    ├── bass.flac
    ├── guitar.flac
    ├── piano.flac
    └── other.flac
```

## How an SMB batch works

1. **Plan**: scan `remote-dir` for WAV, M4A, MP3 and FLAC; skip `CONVERTED_*`,
   `DUPLICATE_*` and files whose `<basename>/` with all 6 stems already
   exists on the share (resume). For unmarked sources, all six FLACs must
   decode correctly and agree on sample rate and frame count. Files already
   marked `CONVERTED_` are not audited.
2. **Download** sources into `local-dir` (a single-file failure goes to the
   report, the batch continues).
3. **Deduplication**: PCM WAV files with identical `(data_size, frames)` are compared
   pairwise (see «Deduplication» below); duplicates are pulled from
   processing and renamed on the NAS strictly after the keeper's `Ok`.
4. **Separate**: one engine call per batch of keepers and uniques (the ONNX
   session stays hot — loaded once per batch); on each `file_done` event the
   stems are uploaded to `<basename>/<stem>.flac`.
5. **Rename** to `CONVERTED_<name>` — strictly after all 6 stems uploaded
   successfully (a failure before that step leaves the source untouched),
   then local cleanup.
6. **Report**: markdown (`split_report_YYYYMMDD-HHMMSS.md`) on the share +
   console summary. The CLI returns 0 on success, 1 on failure and 2 for invalid arguments or device selection errors.

## Stem folders on SMB

For `mix.WAV`, HexaStem creates `mix/` next to the source and checks that
it can open that folder before uploading the six FLAC files. If the upload
fails, the stems stay in the work folder and the source keeps its name.

Some FAT shares mangle long names on `mkdir`. Only if creation succeeds but
the folder cannot be found by name does HexaStem try an eight-character
temporary name, rename the folder and check the final path again.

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
cargo build --release --locked   # target/release/hexastem and hexastem_tui
cargo test --locked              # no network or GPU required
```

Building requires Rust stable ≥ 1.99. Install `smbclient` for direct SMB access;
local runs do not need it.

## Input and output quality

HexaStem prepares **WAV, M4A, MP3 and FLAC** inputs from 8 to 192 kHz for
the model as **44.1 kHz stereo**. Matching rates bypass resampling. Other
rates use a streaming double-precision filter directly, with no intermediate
48 kHz conversion.

All six stems use **losslessly compressed 24-bit FLAC**. The `PCM estimate`
in the log is the space needed before compression, not the FLAC file size.
Inputs at 48, 96 and 192 kHz produce **48 kHz**
stems. Other inputs produce **44.1 kHz** stems. The `preflight` log entry
shows the input, model and output rates.

M4A (AAC or ALAC), MP3 and FLAC require `ffmpeg` on `PATH`. Without normalization,
WAV input is native. Other formats use a temporary WAV for the first audio
stream at its original sample rate (float32 in Auto, otherwise PCM24). Allow space for one decoded track
in the work folder. The 4 GiB limit is checked **after** decoding, so a
long track can use more disk space before the engine rejects it.
FFmpeg preserves mono and stereo and downmixes surround audio to stereo.
Only PCM WAV inputs are checked for duplicates. Use distinct basenames: `mix.mp3`
and `mix.flac` would share `mix/`, so the batch stops before processing
if names collide. If you add or rename files during a batch, start a new
scan rather than retrying a row from the old queue.

## Usage

```bash
hexastem --host <host> --share <share> --remote-dir <dir-on-share> \
         --local-dir <work-dir> [--device auto|cpu|GPU-<UUID>] [--onnx-model <file>] \
         [--output-format flac] [--smb-creds-file <file>] [--local] [--no-dedup]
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
| `--local` | off | Read `--remote-dir` from disk. Pass `--host local --share local` as placeholders. |
| `--no-dedup` | off | Disable duplicate-record deduplication (every file is processed as-is) |

Credentials never live in code or argv: an auth file or `SMB_USER`/`SMB_PASS`
environment variables.

### Example: test share

```bash
SMB_USER=user SMB_PASS=pass \
hexastem \
  --host nas.local --share music \
  --remote-dir kirtan/2026-10 \
  --local-dir /var/tmp/hexastem_work
```

Expected result on the share: `kirtan/2026-10/<track>/<stem>.flac` × 6, the
source renamed to `CONVERTED_<track>.wav`, `split_report_*.md` in the root
of `remote-dir`; stdout prints a summary like
`hexastem: total=2 ok=2 failed=0 skip(resume)=0 skip(converted)=1 time=…`.

### Example: local folder without a network

```bash
hexastem --local \
  --host local --share local \
  --remote-dir /tmp/music_in --local-dir /tmp/music_work
```

### TUI

Drop a folder or one local audio file (WAV, M4A, MP3 or FLAC) on the main
screen, or enter its path in **Source**. Press `Enter` to check the selection,
then `Enter` again to start. For one file, only that recording is processed.
The six stems go into a folder next to it. On success, the original gets the
`CONVERTED_` prefix. If another recording shares the same output folder,
rename one of them before starting.

**If a drop does nothing:** the terminal must forward the path as a bracketed
paste. Dragging from Luciole works in a standalone Kitty window. In Herdr
Desktop with `hc server`, drops may not reach the TUI. Try pasting the full
path with `Ctrl+Shift+V`, or run `hexastem_tui` directly in Kitty. Check
**Source** before pressing `Enter`.

The suggested work folder is `.hexastem-work` inside the input folder (next
to a selected file). A separate custom work folder is kept.

For a network folder, open it with write access in your file manager, then
drag it into the TUI. **GVFS** in the Mode row means the TUI uses that session
without a separate login. Moving files requires `gio`. The work folder stays
local (default when blank: `~/.cache/hexastem/work`). If disconnected, reopen
the folder in your file manager.

For `smb://host/share/folder`, the TUI selects GVFS only when exactly one
mount matches. Otherwise it uses `smbclient` with separate credentials. Paste
the full GVFS path to select a specific mount.

`hexastem_tui` drives the same engine interactively: edit the job preset in
a popup, watch per-file progress with a live waveform, browse the engine log
and dedup pairs, switch interface language (`l` — Russian/English), and run
in `--local` mode for offline testing. Presets persist in
`~/.config/hexastem/tui.toml`.

During processing, press `v` on the Files tab (`1`) to cycle through
**wave → bar → Braille**. Each TUI session starts in wave mode. In a queue,
the graph stays under the active file regardless of selection. The RMS waveform
shows the left channel above the center and the right channel below. The vertical
line marks separation progress, not playback. A bar appears when waveform data
is unavailable. The percentage is for the current stage of that file; `~` marks an
estimate. The queue summary appears above the command bar.

The bottom row shows actions for the current tab on the left and exit or cancel
on the right. Use `1`–`5` or `Tab` to switch tabs.

| Tab | Controls |
|---|---|
| `1` Files | `↑`/`↓` select a row. `p` toggles a 30-second pause **between** files. `v` changes the progress view. `e` shows the selected error. `r` retries a failed file. |
| `2` Dedup | `↑`/`↓` browse pairs. `Home`/`End` jump to the first or last pair. |
| `3` Log | `f` opens the filter. `Enter` applies it, `Esc` cancels. `c` clears the **log**, not just the filter. |
| `4` Help | `?` opens help. `Esc` returns to the previous tab. |
| `5` Devices | `r` rescans devices. `i` offers CUDA libraries. `o` shows system install commands. |

During processing, `q` asks for confirmation. `Enter` finishes the current file
before quitting. Press `Enter` or `q` again to stop immediately; the unfinished
file will need to be processed again.

You can also browse duplicates with `j`/`k` or the mouse wheel without changing
the selection on the Files tab.

Press `t`/`T` to cycle through 10 built-in themes and `system`. Your choice
is saved in `tui.toml`. When space permits, the command bar shows the active
theme and the language shortcut. The default
`system` theme uses `~/.config/noctalia/colors.json`, falling back to
`~/.config/kitty/current-theme.conf` and then the terminal palette.
Restart the TUI or reselect `system` to refresh the colors.

Use a Nerd Font in your terminal for icons. If you see missing glyphs, run
`HEXASTEM_ICONS=plain hexastem_tui`. All controls retain their text labels.

### Loudness normalization in the TUI

In the run dialog, press `Tab` after Device to reach **Normalization**.
Use `←` / `→` or Space to toggle **Auto** (default) or **off**. The TUI saves
this choice. CLI behavior is unchanged.

Auto uses the `ebur128` filter in `ffmpeg` to measure the whole recording before
separation. Both channels receive the same constant gain before resampling and
inference. The target is −18 LUFS, with at most +18 dB boost and a −1 dBTP
ceiling taking priority. Signals at or below −60 LUFS or without a full measurement
window are not boosted. This does not compress dynamics, remove noise or restore
clipped peaks. See the log for levels and gain in dB.

If a separated stem would exceed the ceiling, all six are attenuated equally
before FLAC encoding. Temporary float32 stems for peak analysis take 7.1–7.7 GiB
per hour of the current recording, in addition to working copies and FLACs.
Off streams directly to FLAC without these files or measurements. Existing
complete sets are not recalculated on resume.

## Model & hardware

Neither the [BS-Roformer SW six-stem fp32 model](https://huggingface.co/elicwhite/bs-roformer-sw-6stem-onnx)
nor ONNX Runtime (ORT ≥ 1.31) is bundled. Both are required even on CPU.
For CUDA, use the GPU build of ORT and keep its provider libraries together.
Place these files next to the executable in the following layout:

```text
.models/onnx/bs_roformer_sw_6stem_fp32.onnx
.models/ort/libonnxruntime.so
```

For a default Cargo install, the paths above start at `~/.cargo/bin/`.
Open **Devices** (`5`) to check the model, CUDA libraries and GPU before the first run.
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

Tab `5` shows `nvidia-smi` indices, card names and free VRAM. In the run
dialog, press `Tab` to reach Device. Use ←/→ or Space to cycle through Auto,
the visible cards and CPU. Auto is a preview: free memory is checked again
at launch. The header shows the actual device after the model loads. CPU
is used only when explicitly selected.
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
rename the input to `CONVERTED_…` without changing the extension. When completing a partial output
directory, existing stems must match byte for byte. Only missing files are
added. This requires hard links on local disks or `gio` on GVFS.
On a conflict, inspect the error
report for the retained working files before retrying.

HexaStem checks work space with GNU `df` before copying the queue. The
`preflight` log shows duration, channels, PCM bit depth and sample rates.
Less space than six uncompressed tracks would take triggers a warning,
not a rejection: FLAC size depends on the signal. Before publishing,
HexaStem checks the actual size of missing files against available space
(on SMB, when reported by the server).

Before publishing, the engine reads back all six FLACs, checking frame CRC,
audio MD5, format and frame count against the input. The `clipped samples`
log counts out-of-range samples before quantization. This is a warning with
normalization off. Auto refuses to publish clipped results.

Direct `smbclient` uploads use temporary names and are read back for byte comparison. Allow
for the extra network traffic and space for one stem copy. Interruptions may
leave `.tmp` files. Retrying an incomplete recording restarts separation,
but matching stems on the share are not uploaded again. Inspect conflicts
manually. Do not process the same directory concurrently.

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
