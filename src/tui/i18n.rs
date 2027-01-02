//! I18N интерфейса TUI: переключатель `ru`/`en` без внешних крейтов (KISS).
//!
//! Каталог — [`StrTable`]: структуры полей-констант (строки и чистые
//! функции-форматтеры). Обе таблицы (`RU`/`EN`) — значения одного типа,
//! поэтому компилятор заставляет заполнить каждую строку в ОБОИХ языках:
//! забытое поле — ошибка сборки, а не дыра в локализации.
//!
//! Не переводится (решение владельца): логи движка (`[engine] …`), имена
//! файлов/путей, метки модели (`sw`/`6s`), числовые форматы (ETA, GiB).
//!
//! Переключение — клавиша `l` (см. `app.rs::on_key_global`), выбор
//! сохраняется в `~/.config/hexastem/tui.toml` (`persist.rs`).

/// Язык интерфейса. Дефолт — русский (решение владельца).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lang {
    #[default]
    Ru,
    En,
}

impl Lang {
    /// Переключиться на другой язык (клавиша `l`).
    pub fn toggle(self) -> Self {
        match self {
            Self::Ru => Self::En,
            Self::En => Self::Ru,
        }
    }

    /// Метка для persistence (`tui.toml`).
    pub fn label(self) -> &'static str {
        match self {
            Self::Ru => "ru",
            Self::En => "en",
        }
    }

    /// Язык из метки persistence; неизвестное значение → дефолт `Ru`.
    pub fn from_label(label: &str) -> Self {
        if label.eq_ignore_ascii_case(Self::En.label()) {
            Self::En
        } else {
            Self::Ru
        }
    }
}

/// Каталог всех пользовательских строк UI. Поля — константы или чистые
/// функции-форматтеры (для строк с подстановками).
#[derive(Debug, Clone, Copy)]
pub struct StrTable {
    // --- статусы файлов: символ для узкой сводки и полная подпись ---
    pub badge_run: &'static str,
    pub badge_ok: &'static str,
    pub badge_fail: &'static str,
    pub badge_skip: &'static str,
    pub badge_dup: &'static str,

    // --- стадии (колонка STAGE / статус-строка) ---
    pub stage_queued: &'static str,
    pub stage_download: &'static str,
    pub stage_separate: &'static str,
    pub stage_upload: &'static str,
    pub stage_rename: &'static str,
    /// Терминальные подписи строк (строка не «зависает» на стадии).
    pub stage_done: &'static str,
    pub stage_failed: &'static str,
    pub stage_duplicate: &'static str,
    pub stage_skipped: &'static str,

    // --- табы ---
    pub tab_files: &'static str,
    pub tab_dedup: &'static str,
    pub tab_log: &'static str,
    pub tab_help: &'static str,
    pub tab_devices: &'static str,

    // --- шапка ---
    pub model_loading: fn(f64) -> String,
    pub gpu_na: &'static str,
    pub drop_folder: &'static str,
    /// Имя вычислительного устройства движка (событие `device`).
    pub computing_on: fn(&str) -> String,

    // --- футер ---
    pub key_tabs: &'static str,
    pub key_theme: &'static str,
    pub key_language: &'static str,
    pub key_quit: &'static str,
    pub progress_wave: &'static str,
    pub progress_bar: &'static str,
    pub progress_braille: &'static str,
    pub help_progress: &'static str,
    pub key_pause: fn(u64) -> String,
    pub key_no_pause: &'static str,
    pub key_retry: &'static str,
    pub key_error: &'static str,
    pub file_error_title: &'static str,
    pub file_error_missing: &'static str,
    pub key_new_run: &'static str,
    pub key_clear: &'static str,
    pub key_select: &'static str,
    pub key_pairs: &'static str,
    pub key_ends: &'static str,
    pub key_force: &'static str,
    pub files_word: &'static str,
    pub footer_error: fn(&str) -> String,

    // --- таблица файлов ---
    pub files_title: &'static str,
    pub no_files_hint: &'static str,
    pub th_st: &'static str,
    pub th_stage: &'static str,
    pub th_file: &'static str,
    pub th_progress: &'static str,
    pub th_stems: &'static str,
    pub stems_unknown: &'static str,

    // --- панель Details ---
    pub details_title: &'static str,
    pub details_stage: &'static str,
    pub details_source: &'static str,
    pub details_format: &'static str,
    pub details_events: &'static str,
    pub details_empty: &'static str,
    pub wf_processed: &'static str,
    pub wf_left: &'static str,

    // --- статус-зона (текущий файл) ---
    pub preparing: &'static str,
    pub processing: &'static str,
    pub stage_time: &'static str,

    // --- таб «Устройства» (скан железа + рекомендация бэкенда) ---
    pub devices_title: &'static str,
    pub devices_scanning: &'static str,
    pub devices_cpu: &'static str,
    pub devices_cpu_cores: fn(usize) -> String,
    pub devices_unknown: &'static str,
    pub devices_gpu: &'static str,
    pub devices_gpu_none: &'static str,
    pub devices_vram: fn(f64) -> String,
    pub devices_vram_unknown: &'static str,
    pub devices_cuda_note: &'static str,
    pub devices_model: &'static str,
    pub devices_model_missing: &'static str,
    pub devices_model_size: fn(f64) -> String,
    pub devices_rescan_hint: &'static str,
    pub devices_reco: &'static str,
    pub reco_cuda_fp32: &'static str,
    pub reco_fp16_note: &'static str,
    pub reco_cpu_fp32: &'static str,
    pub reco_cuda_fp32_why: &'static str,
    pub reco_cuda_fp16_why: &'static str,
    pub reco_cpu_fp32_why: &'static str,
    pub reco_after_install: &'static str,

    // --- установка CUDA-библиотек (клавиша i, таб «Устройства») ---
    pub devices_cuda_driver: &'static str,
    pub devices_driver_present: &'static str,
    pub devices_driver_missing: &'static str,
    pub devices_cuda_libs: &'static str,
    pub devices_libs_installed: fn(&str) -> String,
    pub devices_libs_system: &'static str,
    pub devices_libs_mismatch: &'static str,
    pub devices_libs_absent: &'static str,
    pub devices_libs_none: &'static str,
    pub devices_install_hint: &'static str,
    /// Подсказка таба Devices: системная установка пакетным менеджером.
    pub devices_sysinstall_hint: &'static str,
    pub install_planning: &'static str,
    pub install_already: &'static str,
    pub install_done_notice: &'static str,
    pub install_cancelled: &'static str,
    pub install_failed: fn(&str) -> String,
    pub install_popup_title: &'static str,
    /// Шапка таблицы состава: компонент | версия | размер (правый край).
    pub th_component: &'static str,
    pub th_version: &'static str,
    pub th_size: &'static str,
    /// Метка итоговой строки таблицы состава.
    pub install_total_label: &'static str,
    pub install_dest: fn(&str) -> String,
    /// Содержимое каталога установки — вторая строка «Куда:» (с отступом
    /// под путь).
    pub install_dest_contents: &'static str,
    pub install_disclaimer: fn(&str) -> String,
    pub install_confirm_hints: &'static str,

    // --- попап «Системная инсталляция» (`o`, таб Devices; read-only) ---
    pub sysinstall_title: &'static str,
    /// Строка «Семейство: …» (метка определённого семейства из sysinstall).
    pub sysinstall_family: fn(&str) -> String,
    /// Семейство не определено (нет/неразборчив os-release).
    pub sysinstall_family_unknown: &'static str,
    /// Подпись над списком команд.
    pub sysinstall_commands_label: &'static str,
    /// Unknown-семейство: совет вместо выдуманных команд.
    pub sysinstall_unknown_hint: &'static str,
    /// Напоминание про встроенную установку без sudo.
    pub sysinstall_inner_hint: &'static str,
    /// Действие Esc справа под разделителем.
    pub sysinstall_close_hint: &'static str,
    pub install_progressing: &'static str,
    pub install_overall: &'static str,
    pub fmt_size: fn(u64) -> String,

    // --- таб Dedup ---
    pub dedup_title: &'static str,
    pub dedup_empty: &'static str,
    pub th_dup: &'static str,
    pub th_kept: &'static str,
    pub th_corr: &'static str,
    pub th_gain: &'static str,
    pub th_crest: &'static str,
    pub th_clip: &'static str,
    pub th_ren: &'static str,
    pub th_reason: &'static str,
    pub unparseable_note: fn(&str) -> String,
    pub reason_sole: &'static str,
    pub reason_no_clip: &'static str,
    pub reason_dynamic: fn(f64) -> String,
    pub reason_louder: fn(f64) -> String,
    pub reason_all_clipped: fn(f64) -> String,

    // --- таб Log ---
    pub log_title: &'static str,
    pub log_empty: &'static str,
    pub log_no_match: &'static str,
    pub log_filter_label: &'static str,
    pub log_filter_active: fn(&str, usize, usize) -> String,
    pub key_filter: &'static str,
    pub key_apply: &'static str,
    pub key_scroll: &'static str,
    pub log_scroll_back: fn(usize) -> String,

    // --- справка (клавиши — языконезависимы, описания переводятся) ---
    pub help_title: &'static str,
    pub help_navigation: &'static str,
    pub help_actions: &'static str,
    pub help_install: &'static str,
    pub help_back: &'static str,
    pub help_tabs: &'static str,
    pub help_self: &'static str,
    pub help_start: &'static str,
    pub help_new_cycle: &'static str,
    pub help_pause: &'static str,
    pub help_retry: &'static str,
    pub help_file_error: &'static str,
    pub help_clear_files: &'static str,
    pub help_select: &'static str,
    pub help_filter: &'static str,
    pub help_clear_log: &'static str,
    pub help_scroll: &'static str,
    pub help_confirm: &'static str,
    pub help_close: &'static str,
    pub help_quit: &'static str,
    pub help_lang: &'static str,
    pub help_theme: &'static str,
    pub help_rescan: &'static str,
    pub help_sysinstall: &'static str,
    pub help_clip_legend: &'static str,

    // --- confirm выхода ---
    pub confirm_title: &'static str,
    pub confirm_question: &'static str,
    pub confirm_soft_head: &'static str,
    pub confirm_soft_body: &'static str,
    pub confirm_soft_action: &'static str,
    pub confirm_stay: &'static str,
    pub confirm_force_head: &'static str,
    pub confirm_force_body: &'static str,

    // --- попап запуска ---
    pub popup_title: &'static str,
    pub label_host: &'static str,
    pub label_share: &'static str,
    pub label_remote_dir: &'static str,
    pub label_local_dir: &'static str,
    pub label_dedup: &'static str,
    pub label_normalize: &'static str,
    /// Подпись поля выбора устройства в попапе запуска.
    pub label_device: &'static str,
    pub device_auto: &'static str,
    pub device_scanning: &'static str,
    pub device_missing: &'static str,
    pub auto_unavailable: &'static str,
    pub free_vram: &'static str,
    pub mib: &'static str,
    pub err_same_dirs: &'static str,
    pub err_missing_ort: &'static str,
    pub err_missing_model: &'static str,
    pub label_local_mode: &'static str,
    pub toggle_on: &'static str,
    pub toggle_off: &'static str,
    pub local_mode_desc: &'static str,
    pub smb_mode_desc: &'static str,
    pub popup_next: &'static str,
    pub popup_previous: &'static str,
    pub popup_cursor: &'static str,
    pub popup_device: &'static str,
    pub popup_toggle: &'static str,
    pub popup_check: &'static str,
    pub popup_start: &'static str,
    pub popup_cancel: &'static str,
    pub checking_dirs: &'static str,
    pub validation_ok: fn(usize) -> String,
    pub validation_ok_zero: &'static str,
    pub validation_single: &'static str,
    pub err_input_type: &'static str,
    pub smb_hint: &'static str,
    /// Легенда рядом с подписью источника.
    pub popup_required_hint: &'static str,

    // --- ошибки полей попапа (быстрые проверки до тяжёлой валидации) ---
    pub err_empty_remote: &'static str,
    pub err_empty_local: &'static str,
    pub err_empty_host: &'static str,
    pub err_empty_share: &'static str,
    pub err_local_dir_io: fn(&str) -> String,

    // --- журнал событий (event loop / App) ---
    pub run_started: fn(usize) -> String,
    pub run_failed: fn(&str) -> String,
    pub error_log_prefix: &'static str,
    pub file_done_log: fn(&str) -> String,
    pub file_duplicate_log: fn(&str) -> String,
    pub dups_known_log: fn(&str) -> String,
    pub batch_summary_log: fn(usize, usize, usize, &str) -> String,
    pub dup_pair_log: fn(&str, &str, &str) -> String,
    pub empty_plan_hint: &'static str,
    pub cancel_banner: &'static str,
    pub start_guard_log: &'static str,
    pub force_kill_log: &'static str,
    pub paste_rejected_log: &'static str,

    // --- заглушка малого терминала ---
    pub too_small_title: &'static str,
    pub too_small_size: fn(u16, u16, u16, u16) -> String,
}

/// Русская таблица (дефолт). `static` — стабильный адрес (таблица одна,
/// переключение языка = выбор указателя; `const` инлайнится на местах).
static RU: StrTable = StrTable {
    badge_run: "▶ В работе",
    badge_ok: "✓ Готово",
    badge_fail: "✗ Ошибка",
    badge_skip: "─ Пропущен",
    badge_dup: "≈ Дубль",

    stage_queued: "в очереди",
    stage_download: "загрузка",
    stage_separate: "разделение",
    stage_upload: "заливка",
    stage_rename: "переименование",
    stage_done: "готово",
    stage_failed: "ошибка",
    stage_duplicate: "дубль",
    stage_skipped: "пропущено",

    tab_files: "1 Файлы",
    tab_dedup: "2 Дубли",
    tab_log: "3 Журнал",
    tab_help: "4 Справка",
    tab_devices: "5 Устройства",

    model_loading: |pct| format!("модель: {pct:.0}%"),
    gpu_na: "GPU: n/a",
    drop_folder: "Перетащите файл или папку · WAV, M4A, MP3, FLAC",
    computing_on: |name| format!("Считает: {name}"),

    key_tabs: "Вкладки",
    key_theme: "Тема",
    key_language: "Язык",
    key_quit: "Выход",
    progress_wave: "Волна",
    progress_bar: "Полоска",
    progress_braille: "Брайль",
    help_progress: "волна / полоска / Брайль",
    key_pause: |secs| format!("Пауза {secs} с"),
    key_no_pause: "Без пауз",
    key_retry: "Повторить",
    key_error: "Ошибка",
    file_error_title: " Ошибка файла ",
    file_error_missing: "Нет описания ошибки. Проверьте журнал на вкладке 3.",
    key_new_run: "Новый цикл",
    key_clear: "Очистить",
    key_select: "Выбор",
    key_pairs: "Выбор пары",
    key_ends: "Первая / последняя",
    key_force: "Остановить сразу",
    files_word: "файлы",
    footer_error: |error| format!("ошибка: {error}"),

    files_title: " Файлы ",
    no_files_hint: "Настроить запуск",
    th_st: "СТАТУС",
    th_stage: "СТАДИЯ",
    th_file: "ФАЙЛ",
    th_progress: "ПРОГРЕСС",
    th_stems: "СТЕМЫ",
    stems_unknown: "—",

    details_title: " DETAILS ",
    details_stage: "стадия:",
    details_source: "источник:",
    details_format: "формат:",
    details_events: "события:",
    details_empty: "нет выбранного файла",
    wf_processed: "обработано",
    wf_left: "осталось",

    preparing: "Подготовка файлов…",
    processing: "Сейчас в работе",
    stage_time: "На этапе",

    devices_title: " Устройства ",
    devices_scanning: "Сканирование устройств…",
    devices_cpu: "CPU",
    devices_cpu_cores: |cores| format!("ядер: {cores}"),
    devices_unknown: "неизвестно",
    devices_gpu: "GPU",
    devices_gpu_none: "GPU NVIDIA не обнаружена",
    devices_vram: |gb| format!("VRAM: {gb:.1} ГБ"),
    devices_vram_unknown: "VRAM: неизвестно",
    devices_cuda_note: "финальный вердикт — при старте движка (см. журнал)",
    devices_model: "Модель",
    devices_model_missing: "файл не найден",
    devices_model_size: |gb| format!("{gb:.1} ГБ"),
    devices_rescan_hint: "Обновить",
    devices_reco: "Рекомендация:",
    reco_cuda_fp32: "CUDA + fp32 (текущая модель)",
    reco_fp16_note: "fp16-модель — в планах",
    reco_cpu_fp32: "CPU + текущая модель fp32",
    reco_cuda_fp32_why: "VRAM ≥ 8 ГБ — fp32 помещается в видеопамять",
    reco_cuda_fp16_why: "VRAM 4–8 ГБ · текущая модель fp32 может не поместиться",
    reco_cpu_fp32_why: "нет CUDA или мало VRAM · CPU выбирается вручную",
    reco_after_install: "после установки библиотек",

    devices_cuda_driver: "Драйвер CUDA",
    devices_driver_present: "есть",
    devices_driver_missing: "нет",
    devices_cuda_libs: "CUDA-библиотеки",
    devices_libs_installed: |list| format!("установлены ({list})"),
    devices_libs_system: "есть (системные)",
    devices_libs_mismatch: "есть, но нужна версия CUDA 12",
    devices_libs_absent: "отсутствуют · загрузка ~1.9 ГиБ",
    devices_libs_none: "нет",
    devices_install_hint: "Установить CUDA",
    devices_sysinstall_hint: "Системные пакеты",
    install_planning: "сборка плана установки (сеть)…",
    install_already: "CUDA-библиотеки уже установлены",
    install_done_notice: "готово — CUDA будет использована при следующем прогоне",
    install_cancelled: "установка отменена",
    install_failed: |err| format!("ошибка установки: {err}"),
    install_popup_title: " Установка CUDA-библиотек ",
    th_component: "Компонент",
    th_version: "Версия",
    th_size: "Размер",
    install_total_label: "Всего",
    install_dest: |dir| format!("Куда: {dir}"),
    install_dest_contents: "lib/ + manifest.toml",
    install_disclaimer: |size| {
        format!(
            "hexastem скачает {size} с серверов NVIDIA, распакует и будет \
             загружать эти библиотеки при каждом прогоне; управление \
             установкой — манифест. Потребуется сеть."
        )
    },
    install_confirm_hints: "Установить",

    sysinstall_title: " Системная инсталляция ",
    sysinstall_family: |family| format!("Семейство: {family}"),
    sysinstall_family_unknown: "Семейство: неизвестный дистрибутив",
    sysinstall_commands_label: "Команды установки cuDNN 9 + cuBLAS 12:",
    sysinstall_unknown_hint: "Определите дистрибутив вручную и выберите его на странице:",
    sysinstall_inner_hint: "Без sudo: на вкладке «Устройства» нажмите i (~/.local/share).",
    sysinstall_close_hint: "Закрыть",
    install_progressing: "Установка:",
    install_overall: "всего",
    fmt_size: |bytes| {
        let gib = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let mib = bytes as f64 / (1024.0 * 1024.0);
        if gib >= 1.0 {
            format!("{gib:.1} ГиБ")
        } else if mib >= 10.0 {
            format!("{mib:.0} МиБ")
        } else {
            format!("{mib:.1} МиБ")
        }
    },

    dedup_title: " Дубли ",
    dedup_empty: "дублей не найдено",
    th_dup: "ДУБЛЬ",
    th_kept: "ХРАНИТЕЛЬ",
    th_corr: "CORR",
    th_gain: "GAIN дБ",
    th_crest: "CREST дБ",
    th_clip: "CLIP",
    th_ren: "REN",
    th_reason: "ПРИЧИНА",
    unparseable_note: |names| format!("! не разобраны как WAV: {names}"),
    reason_sole: "единственный кандидат",
    reason_no_clip: "без клипа",
    reason_dynamic: |db| format!("динамичнее на {db:.1} дБ"),
    reason_louder: |db| format!("громче на {db:.1} дБ"),
    reason_all_clipped: |db| format!("макс. crest при клипе (+{db:.1} дБ)"),

    log_title: " Журнал ",
    log_empty: "журнал пуст — события прогона появятся здесь",
    log_no_match: "нет записей по фильтру",
    log_filter_label: "фильтр: ",
    log_filter_active: |filter, shown, total| format!("фильтр: \"{filter}\" — {shown} из {total}"),
    key_filter: "Фильтр",
    key_apply: "Применить",
    key_scroll: "Прокрутка",
    log_scroll_back: |lines| format!("  ↑{lines} от хвоста"),

    help_title: " Справка ",
    help_navigation: "Навигация и вид",
    help_actions: "Диалоги и выход",
    help_install: "установить CUDA",
    help_back: "Назад",
    help_tabs: "сменить вкладку",
    help_self: "эта справка / назад",
    help_start: "настройки прогона",
    help_new_cycle: "новый цикл после прогона",
    help_pause: "пауза между файлами",
    help_retry: "повтор после ошибки",
    help_file_error: "показать ошибку файла",
    help_clear_files: "очистить список",
    help_select: "выбрать файл",
    help_filter: "фильтр журнала",
    help_clear_log: "очистить журнал",
    help_scroll: "прокрутка журнала",
    help_confirm: "подтвердить действие",
    help_close: "закрыть окно",
    help_quit: "выход / отмена прогона",
    help_lang: "язык интерфейса",
    help_theme: "тема оформления",
    help_rescan: "обновить список",
    help_sysinstall: "системная установка",
    help_clip_legend: " CLIP: K/D — клипует хранитель/дубль · REN: ✓ — переименован",

    confirm_title: " Подтверждение ",
    confirm_question: "Прервать прогон и выйти?",
    confirm_soft_head: "Мягкая отмена — на границе файлов:",
    confirm_soft_body: "HexaStem завершит текущий файл и сохранит результат.",
    confirm_soft_action: "Завершить файл и выйти",
    confirm_stay: "Остаться",
    confirm_force_head: "Чтобы остановить сразу, нажмите Enter или q ещё раз после подтверждения.",
    confirm_force_body: "При следующем запуске незавершённый файл будет обработан заново.",

    popup_title: " Запуск прогона ",
    label_host: "Хост:",
    label_share: "Шара:",
    label_remote_dir: "Источник:",
    label_local_dir: "Рабочая папка:",
    label_dedup: "Поиск дублей WAV:",
    label_normalize: "Нормализация:",
    label_device: "Устройство:",
    device_auto: "Авто",
    device_scanning: "поиск GPU…",
    device_missing: "GPU недоступна · выберите устройство",
    auto_unavailable: "нет подходящей GPU · выберите вручную",
    free_vram: "Свободно VRAM",
    mib: "МиБ",
    err_same_dirs: "Выберите разные папки для исходников и работы",
    err_missing_ort: "Нет libonnxruntime.so · проверьте .models/ort или ORT_DYLIB_PATH",
    err_missing_model: "Нет модели .models/onnx/bs_roformer_sw_6stem_fp32.onnx",
    label_local_mode: "Режим:",
    toggle_on: "вкл",
    toggle_off: "выкл",
    local_mode_desc: "локальный файл или папка",
    smb_mode_desc: "smb-шара",
    popup_next: "Следующее поле",
    popup_previous: "Предыдущее поле",
    popup_cursor: "Курсор",
    popup_device: "Выбрать",
    popup_toggle: "Переключить",
    popup_check: "Проверить",
    popup_start: "Запустить",
    popup_cancel: "Отмена",
    checking_dirs: "проверка источника…",
    validation_ok: |count| format!("✓ директория доступна · аудиофайлов: {count}"),
    validation_ok_zero: "Аудиофайлов: 0 · проверьте папку",
    smb_hint: "Прямой SMB · smbclient использует отдельный вход",
    popup_required_hint: "* — обязательные поля",

    validation_single: "✓ Только выбранный файл · после успеха — префикс CONVERTED_",
    err_input_type: "Выберите папку или аудиофайл WAV, M4A, MP3 или FLAC",
    err_empty_remote: "укажите источник",
    err_empty_local: "укажите рабочую папку",
    err_empty_host: "укажите хост",
    err_empty_share: "укажите шару",
    err_local_dir_io: |error| format!("локальная директория: {error}"),

    run_started: |count| format!("прогон начат: {count} файлов к обработке"),
    run_failed: |error| format!("ОШИБКА: прогон не состоялся: {error}"),
    error_log_prefix: "ОШИБКА:",
    file_done_log: |name| format!("{name}: готово"),
    file_duplicate_log: |name| format!("{name}: дубль (снят с обработки)"),
    dups_known_log: |names| format!("дубли распознаны до разделения: {names}"),
    batch_summary_log: |ok, failed, dups, elapsed| {
        format!("прогон завершён: {ok} ок, {failed} ошибок, {dups} дублей за {elapsed}")
    },
    dup_pair_log: |duplicate, kept, reason| {
        format!("дубль {duplicate} → хранитель {kept}: {reason}")
    },
    empty_plan_hint: crate::tui::event::EMPTY_PLAN_HINT,
    cancel_banner: "Прерывание… завершение текущего файла",
    start_guard_log: "прогон уже идёт — дождитесь завершения или прервите (q)",
    force_kill_log: "форс: движок остановлен, текущий файл останется без rename (resume)",
    paste_rejected_log: "paste отклонён: идёт прогон",

    too_small_title: "Слишком маленький терминал",
    too_small_size: |need_w, need_h, width, height| {
        format!("нужно {need_w}×{need_h}, сейчас {width}×{height}")
    },
};

/// Английская таблица (нынешние английские строки UI).
static EN: StrTable = StrTable {
    badge_run: "▶ Running",
    badge_ok: "✓ Done",
    badge_fail: "✗ Failed",
    badge_skip: "─ Skipped",
    badge_dup: "≈ Duplicate",

    stage_queued: "queued",
    stage_download: "download",
    stage_separate: "separate",
    stage_upload: "upload",
    stage_rename: "rename",
    stage_done: "done",
    stage_failed: "failed",
    stage_duplicate: "duplicate",
    stage_skipped: "skipped",

    tab_files: "1 Files",
    tab_dedup: "2 Dedup",
    tab_log: "3 Log",
    tab_help: "4 Help",
    tab_devices: "5 Devices",

    model_loading: |pct| format!("model: {pct:.0}%"),
    gpu_na: "GPU: n/a",
    drop_folder: "Drop a file or folder · WAV, M4A, MP3, FLAC",
    computing_on: |name| format!("Compute: {name}"),

    key_tabs: "Tabs",
    key_theme: "Theme",
    key_language: "Language",
    key_quit: "Quit",
    progress_wave: "Wave",
    progress_bar: "Bar",
    progress_braille: "Braille",
    help_progress: "wave / bar / Braille",
    key_pause: |secs| format!("Pause {secs} s"),
    key_no_pause: "No pauses",
    key_retry: "Retry",
    key_error: "Error",
    file_error_title: " File error ",
    file_error_missing: "No error details available. Check the log on tab 3.",
    key_new_run: "New run",
    key_clear: "Clear",
    key_select: "Select",
    key_pairs: "Select pair",
    key_ends: "First / last",
    key_force: "Stop immediately",
    files_word: "files",
    footer_error: |error| format!("error: {error}"),

    files_title: " Files ",
    no_files_hint: "Set up a run",
    th_st: "STATUS",
    th_stage: "STAGE",
    th_file: "FILE",
    th_progress: "PROGRESS",
    th_stems: "STEMS",
    stems_unknown: "—",

    details_title: " DETAILS ",
    details_stage: "stage:",
    details_source: "source:",
    details_format: "format:",
    details_events: "events:",
    details_empty: "no file selected",
    wf_processed: "processed",
    wf_left: "left",

    preparing: "Preparing files…",
    processing: "Now processing",
    stage_time: "Stage time",

    devices_title: " Devices ",
    devices_scanning: "Scanning devices…",
    devices_cpu: "CPU",
    devices_cpu_cores: |cores| format!("cores: {cores}"),
    devices_unknown: "unknown",
    devices_gpu: "GPU",
    devices_gpu_none: "NVIDIA GPU not detected",
    devices_vram: |gb| format!("VRAM: {gb:.1} GB"),
    devices_vram_unknown: "VRAM: unknown",
    devices_cuda_note: "final verdict — at engine start (see log)",
    devices_model: "Model",
    devices_model_missing: "file not found",
    devices_model_size: |gb| format!("{gb:.1} GB"),
    devices_rescan_hint: "Rescan",
    devices_reco: "Recommendation:",
    reco_cuda_fp32: "CUDA + fp32 (current model)",
    reco_fp16_note: "fp16 model — planned",
    reco_cpu_fp32: "CPU + current fp32 model",
    reco_cuda_fp32_why: "VRAM ≥ 8 GB — fp32 fits in video memory",
    reco_cuda_fp16_why: "VRAM 4–8 GB · the current fp32 model may not fit",
    reco_cpu_fp32_why: "no CUDA or low VRAM · select CPU manually",
    reco_after_install: "after installing libraries",

    devices_cuda_driver: "CUDA driver",
    devices_driver_present: "present",
    devices_driver_missing: "missing",
    devices_cuda_libs: "CUDA libraries",
    devices_libs_installed: |list| format!("installed ({list})"),
    devices_libs_system: "present (system)",
    devices_libs_mismatch: "present, but CUDA 12 is required",
    devices_libs_absent: "missing · download ~1.9 GiB",
    devices_libs_none: "none",
    devices_install_hint: "Install CUDA",
    devices_sysinstall_hint: "System packages",
    install_planning: "building install plan (network)…",
    install_already: "CUDA libraries are already installed",
    install_done_notice: "done — CUDA will be used on the next run",
    install_cancelled: "installation cancelled",
    install_failed: |err| format!("installation failed: {err}"),
    install_popup_title: " Install CUDA libraries ",
    th_component: "Component",
    th_version: "Version",
    th_size: "Size",
    install_total_label: "Total",
    install_dest: |dir| format!("Destination: {dir}"),
    install_dest_contents: "lib/ + manifest.toml",
    install_disclaimer: |size| {
        format!(
            "hexastem will download {size} from NVIDIA servers, unpack it and \
             load these libraries on every run; the install manifest controls \
             them. Network connection required."
        )
    },
    install_confirm_hints: "Install",

    sysinstall_title: " System installation ",
    sysinstall_family: |family| format!("Family: {family}"),
    sysinstall_family_unknown: "Family: unknown distribution",
    sysinstall_commands_label: "cuDNN 9 + cuBLAS 12 install commands:",
    sysinstall_unknown_hint: "Identify your distribution manually and pick it on the page:",
    sysinstall_inner_hint: "Without sudo: press i on the Devices tab (~/.local/share).",
    sysinstall_close_hint: "Close",
    install_progressing: "Installing:",
    install_overall: "overall",
    fmt_size: |bytes| {
        let gib = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let mib = bytes as f64 / (1024.0 * 1024.0);
        if gib >= 1.0 {
            format!("{gib:.1} GiB")
        } else if mib >= 10.0 {
            format!("{mib:.0} MiB")
        } else {
            format!("{mib:.1} MiB")
        }
    },

    dedup_title: " Dedup ",
    dedup_empty: "no duplicates found",
    th_dup: "DUP",
    th_kept: "KEPT",
    th_corr: "CORR",
    th_gain: "GAIN dB",
    th_crest: "CREST dB",
    th_clip: "CLIP",
    th_ren: "REN",
    th_reason: "REASON",
    unparseable_note: |names| format!("! unparseable as WAV: {names}"),
    reason_sole: "sole candidate",
    reason_no_clip: "no clipping",
    reason_dynamic: |db| format!("more dynamic by {db:.1} dB"),
    reason_louder: |db| format!("louder by {db:.1} dB"),
    reason_all_clipped: |db| format!("max crest while clipping (+{db:.1} dB)"),

    log_title: " Log ",
    log_empty: "log is empty — run events will appear here",
    log_no_match: "no entries match the filter",
    log_filter_label: "filter: ",
    log_filter_active: |filter, shown, total| format!("filter: \"{filter}\" — {shown} of {total}"),
    key_filter: "Filter",
    key_apply: "Apply",
    key_scroll: "Scroll",
    log_scroll_back: |lines| format!("  ↑{lines} from tail"),

    help_title: " Help ",
    help_navigation: "Navigation and display",
    help_actions: "Dialogs and exit",
    help_install: "install CUDA libraries",
    help_back: "Back",
    help_tabs: "switch tabs",
    help_self: "toggle help",
    help_start: "run settings",
    help_new_cycle: "new run when finished",
    help_pause: "pause between files",
    help_retry: "retry failed file",
    help_file_error: "show file error",
    help_clear_files: "clear file list",
    help_select: "select file",
    help_filter: "filter log",
    help_clear_log: "clear log",
    help_scroll: "scroll log",
    help_confirm: "confirm action",
    help_close: "close dialog",
    help_quit: "quit / confirm cancel",
    help_lang: "interface language",
    help_theme: "cycle themes",
    help_rescan: "rescan devices",
    help_sysinstall: "system installation",
    help_clip_legend: " CLIP: K/D — keeper/duplicate clips · REN: ✓ — renamed",

    confirm_title: " Confirm ",
    confirm_question: "Interrupt the run and quit?",
    confirm_soft_head: "Soft cancel — at file boundaries:",
    confirm_soft_body: "HexaStem will finish the current file and save the result.",
    confirm_soft_action: "Finish the file and quit",
    confirm_stay: "Stay",
    confirm_force_head: "To stop immediately, press Enter or q again after confirming.",
    confirm_force_body: "The next run will process the unfinished file again.",

    popup_title: " Run setup ",
    label_host: "Host:",
    label_share: "Share:",
    label_remote_dir: "Source:",
    label_local_dir: "Local dir:",
    label_dedup: "WAV duplicates:",
    label_normalize: "Normalization:",
    label_device: "Device:",
    device_auto: "Auto",
    device_scanning: "scanning GPUs…",
    device_missing: "GPU unavailable · choose a device",
    auto_unavailable: "no eligible GPU · select manually",
    free_vram: "Free VRAM",
    mib: "MiB",
    err_same_dirs: "Choose different directories for input and work",
    err_missing_ort: "Missing libonnxruntime.so · check .models/ort or ORT_DYLIB_PATH",
    err_missing_model: "Missing model .models/onnx/bs_roformer_sw_6stem_fp32.onnx",
    label_local_mode: "Mode:",
    toggle_on: "on",
    toggle_off: "off",
    local_mode_desc: "local file or folder",
    smb_mode_desc: "smb share",
    popup_next: "Next field",
    popup_previous: "Previous field",
    popup_cursor: "Move cursor",
    popup_device: "Select device",
    popup_toggle: "Toggle",
    popup_check: "Validate",
    popup_start: "Start",
    popup_cancel: "Cancel",
    checking_dirs: "checking source…",
    validation_ok: |count| format!("✓ directory available · audio files: {count}"),
    validation_ok_zero: "Audio files: 0 · check the folder",
    smb_hint: "Direct SMB · smbclient uses a separate login",
    popup_required_hint: "* — required fields",

    validation_single: "✓ Selected file only · renamed with CONVERTED_ on success",
    err_input_type: "Choose a folder or a WAV, M4A, MP3 or FLAC file",
    err_empty_remote: "specify the source",
    err_empty_local: "specify the working directory",
    err_empty_host: "specify the host",
    err_empty_share: "specify the share",
    err_local_dir_io: |error| format!("local directory: {error}"),

    run_started: |count| format!("run started: {count} files to process"),
    run_failed: |error| format!("ERROR: run did not start: {error}"),
    error_log_prefix: "ERROR:",
    file_done_log: |name| format!("{name}: done"),
    file_duplicate_log: |name| format!("{name}: duplicate (skipped)"),
    dups_known_log: |names| format!("duplicates detected before separation: {names}"),
    batch_summary_log: |ok, failed, dups, elapsed| {
        format!("run finished: {ok} ok, {failed} failed, {dups} dups in {elapsed}")
    },
    dup_pair_log: |duplicate, kept, reason| {
        format!("duplicate {duplicate} → keeper {kept}: {reason}")
    },
    empty_plan_hint: "No audio files found — check the folder",
    cancel_banner: "Interrupting… finishing the current file",
    start_guard_log: "a run is already in progress — wait for it to finish or cancel (q)",
    force_kill_log: "force: engine stopped, the current file will stay without rename (resume)",
    paste_rejected_log: "paste rejected: a run is in progress",

    too_small_title: "Terminal too small",
    too_small_size: |need_w, need_h, width, height| {
        format!("need {need_w}×{need_h}, have {width}×{height}")
    },
};

/// Таблица строк по языку (возвращается `&'static` — рендер копирует
/// только нужные строки; переключение языка — просто другой указатель).
pub fn tr(lang: Lang) -> &'static StrTable {
    match lang {
        Lang::Ru => &RU,
        Lang::En => &EN,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toggle_switches_both_ways() {
        assert_eq!(Lang::Ru.toggle(), Lang::En);
        assert_eq!(Lang::En.toggle(), Lang::Ru);
        assert_eq!(Lang::Ru.toggle().toggle(), Lang::Ru);
    }

    #[test]
    fn labels_roundtrip_and_fall_back_to_ru() {
        for lang in [Lang::Ru, Lang::En] {
            assert_eq!(Lang::from_label(lang.label()), lang);
        }
        assert_eq!(Lang::from_label("RU"), Lang::Ru);
        assert_eq!(Lang::from_label("bogus"), Lang::Ru, "неизвестное — дефолт");
        assert_eq!(Lang::default(), Lang::Ru);
    }

    #[test]
    fn badge_symbols_match_in_both_locales() {
        for lang in [Lang::Ru, Lang::En] {
            let table = tr(lang);
            let labels = [
                table.badge_run,
                table.badge_ok,
                table.badge_fail,
                table.badge_skip,
                table.badge_dup,
            ];
            for (label, symbol) in labels.into_iter().zip(["▶", "✓", "✗", "─", "≈"]) {
                assert_eq!(label.split_once(' ').map(|(icon, _)| icon), Some(symbol));
            }
        }
    }

    #[test]
    fn tables_are_distinct_and_complete_by_type() {
        // Полнота гарантируется типом (оба значения — StrTable); здесь
        // проверяем, что таблицы реально разные и тр отдает обе.
        assert!(std::ptr::eq(tr(Lang::Ru), &RU));
        assert!(std::ptr::eq(tr(Lang::En), &EN));
        assert!(!std::ptr::eq(tr(Lang::Ru), tr(Lang::En)));
    }

    #[test]
    fn computing_on_label_in_both_locales() {
        assert_eq!((tr(Lang::Ru).computing_on)("RTX 4090"), "Считает: RTX 4090");
        assert_eq!((tr(Lang::En).computing_on)("RTX 4090"), "Compute: RTX 4090");
    }
}
