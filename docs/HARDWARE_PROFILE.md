# Lab computer hardware profile

Read-only snapshot taken 2026-12-23 at 16:48–16:49 IST on the Windows production host. Capacity values are contemporaneous observations; free memory and utilization vary with workload.

| Component | Measured value |
| --- | --- |
| CPU | Intel Xeon w7-2595X, 26 physical cores, 52 logical processors |
| Installed RAM | 137,060,737,024 B (127.65 GiB) |
| OS-visible / free physical RAM | 133,848,376 KiB / 91,501,856 KiB (87.26 GiB free) |
| GPU | NVIDIA RTX 4000 Ada Generation, compute capability 8.9, WDDM |
| VRAM | 20,475 MiB reported by NVIDIA; PyTorch total 21,469,069,312 B |
| NVIDIA snapshot | 19,029 MiB free, 1,144 MiB used, 11% GPU utilization, 32 °C |
| PyTorch snapshot | 20,180,893,696 B free of 21,469,069,312 B |
| Driver / driver-supported CUDA | 580.97 / 13.0 |
| Installed PyTorch / compiled CUDA runtime | 2.10.0+cu128 / 12.8 |
| Native BF16 | `torch.cuda.is_bf16_supported(including_emulation=False)` returned true |
| FP16 | Compute capability 8.9 supports native FP16; training numerical stability remains untested |

The CUDA probe used the interpreter already running the production builder, without changing its environment or running a tensor workload. NVIDIA and PyTorch report memory at separate times and from different interfaces. Under WDDM the process list supplies no per-process VRAM figures.

## Storage

| Volume | Physical device / type | Logical capacity (B) | Free (B) |
| --- | --- | ---: | ---: |
| C: | FLEIN001TA87MC0 / NVMe SSD | 1,022,878,543,872 | 769,633,415,168 |
| D: | ATA HGST HUS722T1TAL / HDD, RAID interface | 1,000,186,310,656 | 742,119,919,616 |

Active dataset root: `D:/OSR-Datasets-v1.3-c0`. Acquisition root: `D:/OSR-Datasets`. Planned training root: `C:/OSR-Training/v1.3-c0` (absent at inspection). See [verified relocation procedure](storage/SSD_MIGRATION_AUDIT.md).

## Workload and readiness snapshot

- Supervisor PIDs 5144 and 60712; builder PIDs 62392 and 51112 (Windows Python launcher and interpreter pairs). `build_progress.json` reports `INGESTING`, both supervisor and build alive, build writer lock held, post-build verification and geometry analysis `not_started`, and no `construction_complete.json`. Its poll counters showed zero during this observation; known transient read-lock observability limitation [BUG-005](BUG_TRACKER.md) means these counters cannot establish lost progress.
- NVIDIA listed desktop/browser/Codex graphics processes; no Python compute process appeared at that instant. The active production writer has priority and can resume GPU extraction without notice. GPU calibration is deferred.
- Download manifest reports all four resources complete; no `.part` payload found. Train JPEG archive 147,897,477,120 B (70,524/70,524 pieces); validation JPEG archive 6,744,924,160 B (3,217/3,217 pieces). Download `writer.lock` exists (0 B); no download writer process observed, exclusive lock acquisition was not attempted. Production lock reported held by supervisor.

## Measurement commands

`Get-CimInstance Win32_Processor`, `Win32_ComputerSystem`, `Win32_OperatingSystem`, `Win32_Process`; `Get-PhysicalDisk`; `Get-Partition`; `Get-PSDrive -PSProvider FileSystem`; `nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free,memory.used,utilization.gpu,driver_version --format=csv`; `nvidia-smi`; PyTorch `torch.__version__`, `torch.version.cuda`, `torch.cuda.is_available()`, `get_device_name`, `get_device_capability`, `get_device_properties`, `mem_get_info`, `is_bf16_supported(including_emulation=False)`. Read-only manifest, supervisor telemetry, directory listing and completion-receipt existence checks.
