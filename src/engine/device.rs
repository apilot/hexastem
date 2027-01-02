//! Выбор устройства для CLI и TUI. CUDA задаёт видимость и номера устройств,
//! nvidia-smi — свободную память. Связываем снимки по UUID, не по индексам.

/// Выбор устройства пользователем (CLI `--device`, TUI-попап, пресет).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceChoice {
    /// Максимум свободной VRAM на старте, без перехода на CPU.
    Auto,
    /// Конкретная NVIDIA-карта по UUID (без префикса `GPU-`).
    Cuda { uuid: String },
    /// Явный CPU: единственный способ остаться на процессоре.
    Cpu,
}

impl DeviceChoice {
    /// Каноничная строка для пресета TUI и логов (`auto`/`cpu`/`GPU-<uuid>`).
    pub fn as_setting(&self) -> String {
        match self {
            Self::Auto => "auto".to_string(),
            Self::Cpu => "cpu".to_string(),
            Self::Cuda { uuid } => format!("GPU-{uuid}"),
        }
    }
}

/// Одна карта из `nvidia-smi`. Индекс нужен только для диагностики.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuEntry {
    pub index: u32,
    pub name: String,
    pub uuid: String,
    pub free_mib: Option<u64>,
}

/// Единый снимок для ORT, журнала и поллера на весь прогон.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DevicePlan {
    Cpu,
    Cuda { device_id: i32, gpu: GpuEntry },
}

/// Разбор значения `--device`/пресета: `auto`, `cpu`, `gpu:<uuid>`,
/// `GPU-<uuid>` или голый UUID. Ошибка — понятный текст, не паника.
pub fn parse_device_choice(raw: &str) -> Result<DeviceChoice, String> {
    let value = raw.trim();
    if value.is_empty() {
        return Err("пустое значение --device; допустимо: auto | cpu | gpu:<UUID>".to_string());
    }
    if value.eq_ignore_ascii_case("auto") {
        return Ok(DeviceChoice::Auto);
    }
    if value.eq_ignore_ascii_case("cpu") {
        return Ok(DeviceChoice::Cpu);
    }
    // После `gpu:` можно вставить UUID из nvidia-smi вместе с `GPU-`.
    let value = value.strip_prefix("gpu:").unwrap_or(value).trim();
    let uuid = value
        .strip_prefix("GPU-")
        .or_else(|| value.strip_prefix("gpu-"))
        .unwrap_or(value)
        .trim()
        .to_string();
    if uuid.is_empty() {
        return Err(format!(
            "не удалось разобрать --device {raw:?}; допустимо: auto | cpu | gpu:<UUID>"
        ));
    }
    Ok(DeviceChoice::Cuda { uuid })
}

/// `[N/A]` не мешает ручному выбору, но не участвует в сравнении памяти.
pub fn parse_gpu_list(output: &str) -> Vec<GpuEntry> {
    gpu_rows(output).map(|(gpu, _)| gpu).collect()
}

/// Общий объём нужен только для подписи в TUI, не для выбора карты.
pub(crate) fn gpu_rows(output: &str) -> impl Iterator<Item = (GpuEntry, Option<u64>)> + '_ {
    output.lines().filter_map(|line| {
        let mut fields = line.split(',').map(str::trim);
        let index = fields.next()?.parse().ok()?;
        let name = fields.next()?;
        let uuid = fields.next()?.strip_prefix("GPU-")?;
        let free_mib = fields.next()?.parse().ok();
        let total = fields.next().and_then(|n| n.parse().ok());
        if name.is_empty() || uuid.is_empty() || fields.next().is_some() {
            return None;
        }
        Some((
            GpuEntry {
                index,
                name: name.into(),
                uuid: uuid.into(),
                free_mib,
            },
            total,
        ))
    })
}

/// Снимок всех карт без изменения окружения процесса.
pub fn enumerate_gpus() -> Vec<GpuEntry> {
    enumerate_gpus_with(|args| {
        let output = std::process::Command::new("nvidia-smi")
            .args(args)
            .output()
            .ok()?;
        output
            .status
            .success()
            .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
    })
}

pub(crate) const GPU_LIST_ARGS: [&str; 2] = [
    "--query-gpu=index,name,uuid,memory.free,memory.total",
    "--format=csv,noheader,nounits",
];

/// То же с инъекцией запуска программы — изолированные тесты без `nvidia-smi`.
pub fn enumerate_gpus_with(run: impl Fn(&[&str]) -> Option<String>) -> Vec<GpuEntry> {
    run(&GPU_LIST_ARGS)
        .map(|output| parse_gpu_list(&output))
        .unwrap_or_default()
}

/// UUID в порядке CUDA с учётом внешней CUDA_VISIBLE_DEVICES. Драйвер
/// загружается динамически, чтобы CPU не требовал установленной CUDA.
pub(crate) fn cuda_uuids() -> Result<Vec<String>, String> {
    fn check(call: &str, status: i32) -> Result<(), String> {
        match status {
            0 => Ok(()),
            _ => Err(format!("{call}: ошибка CUDA {status}")),
        }
    }
    let load_error = |err| format!("libcuda.so.1: {err}");
    // SAFETY: ABI CUDA Driver API из cuda.h: CUdevice = int, CUuuid =
    // char[16]. Выходные буферы живут до возврата, символы — не дольше lib.
    unsafe {
        let lib = libloading::Library::new("libcuda.so.1").map_err(load_error)?;
        let init = lib
            .get::<unsafe extern "C" fn(u32) -> i32>(c"cuInit")
            .map_err(load_error)?;
        let count = lib
            .get::<unsafe extern "C" fn(*mut i32) -> i32>(c"cuDeviceGetCount")
            .map_err(load_error)?;
        let get = lib
            .get::<unsafe extern "C" fn(*mut i32, i32) -> i32>(c"cuDeviceGet")
            .map_err(load_error)?;
        let uuid = lib
            .get::<unsafe extern "C" fn(*mut [u8; 16], i32) -> i32>(c"cuDeviceGetUuid_v2")
            .map_err(load_error)?;
        check("cuInit", init(0))?;
        let mut n = 0;
        check("cuDeviceGetCount", count(&mut n))?;
        let mut visible = Vec::new();
        for ordinal in 0..n {
            let mut device = 0;
            let mut bytes = [0; 16];
            check("cuDeviceGet", get(&mut device, ordinal))?;
            check("cuDeviceGetUuid_v2", uuid(&mut bytes, device))?;
            let hex = format!("{:032x}", u128::from_be_bytes(bytes));
            visible.push(format!(
                "{}-{}-{}-{}-{}",
                &hex[..8],
                &hex[8..12],
                &hex[12..16],
                &hex[16..20],
                &hex[20..]
            ));
        }
        Ok(visible)
    }
}

/// При равной свободной памяти выбираем меньший номер CUDA. Номер берём
/// до фильтрации: пропущенная строка nvidia-smi не сдвигает остальные.
pub fn resolve(
    choice: &DeviceChoice,
    gpus: &[GpuEntry],
    visible: &[String],
) -> Result<DevicePlan, String> {
    let mut candidates = visible.iter().enumerate().filter_map(|(id, uuid)| {
        gpus.iter()
            .find(|gpu| gpu.uuid.eq_ignore_ascii_case(uuid))
            .map(|gpu| (id, gpu))
    });
    let (id, gpu) = match choice {
        DeviceChoice::Cpu => return Ok(DevicePlan::Cpu),
        DeviceChoice::Cuda { uuid } => candidates
            .find(|(_, gpu)| gpu.uuid.eq_ignore_ascii_case(uuid))
            .ok_or_else(|| {
                let available = gpus.iter()
                    .filter(|gpu| visible.iter().any(|id| id.eq_ignore_ascii_case(&gpu.uuid)))
                    .map(|gpu| format!("GPU-{} ({})", gpu.uuid, gpu.name))
                    .collect::<Vec<_>>().join(", ");
                let available = if available.is_empty() { "нет" } else { &available };
                format!("выбранная карта GPU-{uuid} недоступна; доступно: {available}; проверь CUDA_VISIBLE_DEVICES и nvidia-smi")
            })?,
        DeviceChoice::Auto => candidates
            .filter(|(_, gpu)| gpu.free_mib.is_some())
            .min_by_key(|(_, gpu)| std::cmp::Reverse(gpu.free_mib))
            .ok_or("нет видимых CUDA-карт с данными о свободной VRAM; проверь CUDA_VISIBLE_DEVICES и nvidia-smi")?,
    };
    Ok(DevicePlan::Cuda {
        device_id: i32::try_from(id).map_err(|_| "некорректный номер CUDA")?,
        gpu: gpu.clone(),
    })
}

/// Выбираем карту один раз перед запуском. CPU не обращается к драйверу.
pub fn plan_for(choice: &DeviceChoice, log: impl Fn(&str)) -> Result<DevicePlan, String> {
    if *choice == DeviceChoice::Cpu {
        log("[device] план: явно выбран CPU");
        return Ok(DevicePlan::Cpu);
    }
    let visible =
        cuda_uuids().map_err(|err| format!("{}: CUDA недоступна: {err}", choice.as_setting()))?;
    plan_from_snapshot(choice, &enumerate_gpus(), &visible, log)
}

/// Одинаковые выбор и диагностика для синхронного CLI и асинхронного TUI.
pub(crate) fn plan_from_snapshot(
    choice: &DeviceChoice,
    gpus: &[GpuEntry],
    visible: &[String],
    log: impl Fn(&str),
) -> Result<DevicePlan, String> {
    for gpu in gpus {
        log(&format!(
            "[device] карта {}: {} (GPU-{})",
            gpu.index, gpu.name, gpu.uuid
        ));
    }
    let plan = resolve(choice, gpus, visible)?;
    if let DevicePlan::Cuda { gpu, device_id } = &plan {
        let reason = match choice {
            DeviceChoice::Auto => format!(
                "авто: максимум свободной VRAM — {} МиБ",
                gpu.free_mib.expect("Auto выбирает только известную VRAM")
            ),
            _ => "явный выбор".to_string(),
        };
        log(&format!(
            "[device] план: {reason}, CUDA:{device_id} {} (GPU-{})",
            gpu.name, gpu.uuid
        ));
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO_GPUS: &str = "0, NVIDIA GeForce RTX 4090, GPU-aaaa-1111, 900\n\
                            1, NVIDIA GeForce RTX 3080, GPU-bbbb-2222, 8100\n";

    #[test]
    fn parse_choice_accepts_auto_cpu_and_uuid_forms() {
        assert_eq!(parse_device_choice("auto"), Ok(DeviceChoice::Auto));
        assert_eq!(parse_device_choice(" CPU "), Ok(DeviceChoice::Cpu));
        for raw in ["gpu:abcd-1234", "GPU-abcd-1234", "abcd-1234"] {
            assert_eq!(
                parse_device_choice(raw),
                Ok(DeviceChoice::Cuda {
                    uuid: "abcd-1234".to_string()
                })
            );
        }
    }

    #[test]
    fn parse_choice_rejects_empty_and_prefix_only() {
        assert!(parse_device_choice("").is_err());
        assert!(parse_device_choice("   ").is_err());
        assert!(parse_device_choice("gpu:").is_err());
        assert!(parse_device_choice("gpu:GPU-").is_err());
    }

    #[test]
    fn parse_gpu_list_reads_all_lines_not_only_first() {
        let gpus = parse_gpu_list(TWO_GPUS);
        assert_eq!(gpus.len(), 2, "обе карты, не первая строка");
        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(gpus[0].uuid, "aaaa-1111", "префикс GPU- снят");
        assert_eq!(gpus[1].index, 1);
        assert_eq!(gpus[1].uuid, "bbbb-2222");
        assert_eq!(gpus[1].free_mib, Some(8100));
    }

    #[test]
    fn parse_gpu_list_skips_garbage_lines() {
        let gpus = parse_gpu_list(
            "мусор\n0, Card A, GPU-x, 0\n\nне,три,поля,ок\n1, Card B, GPU-y, [N/A]\n",
        );
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[1].name, "Card B");
        assert_eq!(gpus[1].free_mib, None);
    }

    #[test]
    fn enumerate_uses_injected_program_and_handles_absence() {
        let gpus = enumerate_gpus_with(|args| {
            assert!(args[0].ends_with(",memory.free,memory.total"));
            assert!(args[1].contains("nounits"));
            Some(TWO_GPUS.to_string())
        });
        assert_eq!(gpus.len(), 2);
        let none = enumerate_gpus_with(|_| None);
        assert!(none.is_empty(), "нет nvidia-smi — пустой список");
    }

    #[test]
    fn auto_selects_second_card_with_more_free_memory() {
        let gpus = parse_gpu_list(TWO_GPUS);
        for (visible, device_id) in [
            (["aaaa-1111".into(), "bbbb-2222".into()], 1),
            (["bbbb-2222".into(), "aaaa-1111".into()], 0),
        ] {
            assert_eq!(
                resolve(&DeviceChoice::Auto, &gpus, &visible),
                Ok(DevicePlan::Cuda {
                    device_id,
                    gpu: gpus[1].clone()
                })
            );
        }
    }

    #[test]
    fn auto_compares_numbers_and_breaks_ties_in_cuda_order() {
        let gpus = parse_gpu_list("0, A, GPU-a, 999\n1, B, GPU-b, 1000\n2, C, GPU-c, 1000");
        let visible = ["missing".into(), "a".into(), "c".into(), "b".into()];
        assert_eq!(
            resolve(&DeviceChoice::Auto, &gpus, &visible),
            Ok(DevicePlan::Cuda {
                device_id: 2,
                gpu: gpus[2].clone()
            })
        );
    }

    #[test]
    fn auto_and_manual_respect_visibility() {
        let gpus = parse_gpu_list(TWO_GPUS);
        let visible = ["aaaa-1111".into()];
        assert_eq!(
            resolve(&DeviceChoice::Auto, &gpus, &visible),
            Ok(DevicePlan::Cuda {
                device_id: 0,
                gpu: gpus[0].clone()
            })
        );
        let choice = DeviceChoice::Cuda {
            uuid: "bbbb-2222".into(),
        };
        let err = resolve(&choice, &gpus, &visible).expect_err("скрытый UUID");
        assert!(err.contains("GPU-bbbb-2222") && err.contains("CUDA_VISIBLE_DEVICES"));
        assert!(err.contains("RTX 4090") && !err.contains("RTX 3080"));
        assert!(resolve(&DeviceChoice::Auto, &gpus, &[]).is_err());
    }

    #[test]
    fn explicit_uuid_overrides_auto_in_same_session() {
        let gpus = parse_gpu_list(TWO_GPUS);
        let visible = ["bbbb-2222".into(), "aaaa-1111".into()];
        for (setting, device_id, index) in [
            ("auto", 0, 1usize),
            ("GPU-aaaa-1111", 1, 0),
            ("gpu:GPU-aaaa-1111", 1, 0),
            ("GPU-bbbb-2222", 0, 1),
        ] {
            let choice = parse_device_choice(setting).unwrap();
            assert_eq!(
                resolve(&choice, &gpus, &visible),
                Ok(DevicePlan::Cuda {
                    device_id,
                    gpu: gpus[index].clone()
                })
            );
        }
    }

    #[test]
    fn unknown_memory_is_not_a_candidate_for_auto_but_allows_manual_choice() {
        let gpus = parse_gpu_list("0, A, GPU-a, [N/A]\n1, B, GPU-b, 0");
        let visible = ["a".into(), "b".into()];
        assert!(resolve(&DeviceChoice::Auto, &gpus, &visible[..1]).is_err());
        assert_eq!(
            resolve(&DeviceChoice::Auto, &gpus, &visible),
            Ok(DevicePlan::Cuda {
                device_id: 1,
                gpu: gpus[1].clone()
            })
        );
        assert!(resolve(&DeviceChoice::Cuda { uuid: "a".into() }, &gpus, &visible).is_ok());
    }

    #[test]
    fn resolve_cpu_is_explicit_and_never_cuda() {
        assert_eq!(plan_for(&DeviceChoice::Cpu, |_| {}), Ok(DevicePlan::Cpu));
    }

    #[test]
    fn setting_string_roundtrip_through_parse() {
        for raw in ["auto", "cpu", "GPU-abcd-1234"] {
            let choice = parse_device_choice(raw).expect("каноничное значение");
            assert_eq!(choice.as_setting(), raw, "круг через пресет");
        }
    }
}
