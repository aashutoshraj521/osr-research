# ImageNet-1K ILSVRC2012 CLS-LOC acquisition

## Approval boundary

The verified inputs are in C:/OSR-Training/acquisition/. The completed transfer is historical. The two legacy scheduled tasks were unregistered. Inspect the current manifest with the status command. For a separately authorized acquisition, use a fresh C: workspace and specify its download root, audit directory and inventory configuration. Preserve the verified study and its bound manifest. The examples below document the original transfer sequence.

All required CLS-LOC inputs are authorized across phases. Exclude unrelated variants and the full ImageNet database. Never purchase access. The [phase one plan](../configs/annotations.plan.json) covers only the following files from the [official ImageNet release](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php). Use authorized access and satisfy applicable terms personally. Never commit links containing secrets. Do not accept agreements or enroll automatically.

| Archive | Use | Approximate transfer | Hard cap |
| --- | --- | ---: | ---: |
| ILSVRC2012_bbox_train_v2.tar.gz | Identify candidate training image IDs and target boxes | 21 MB | 25 MB |
| ILSVRC2012_devkit_t12.tar.gz | Official synsets and ordered validation labels | 2.6 MB | 4 MB |

Allow 29 MB for these two archives plus manifest and filesystem space. Caps apply to file sizes, retries can use more bandwidth. Reuse the complete validation XML archive, model weights and pinned HQ-SAM 2 source. Keep partial local caches and both historical smoke runs. See [capacity and integrity](storage/README.md). Checksum references include [torchvision](https://github.com/pytorch/vision/blob/main/torchvision/datasets/imagenet.py) and a [secondary archive list](https://gist.github.com/bebeal/4a8b4130e292cff72354c52c65ea11d9). Reconcile any provider discrepancy before use.

Official host metadata probes timed out on 8 December 2026. Live Range and validator support remain unconfirmed. The signed-in [Kaggle data page](https://www.kaggle.com/competitions/imagenet-object-localization-challenge/data) showed 167.62 GB across 2,025,721 files, including CLS-LOC annotations, images, ImageSets, solution CSVs and synset mapping. The listing alone cannot prove full XML coverage, canonical devkit ordering or reliable resume. Competition downloads by filename would require many requests. No verified provider tool or selective JPEG endpoint is assumed. No Kaggle transfer is in this plan.

## Local registration and BEP-19 HTTPS torrent fallback

Verified local archives can be validated and registered into `C:/OSR-Training/acquisition/downloads/completed/` without remote `HEAD` requests:

~~~powershell
$py = '.\.venv/Scripts/python.exe'
& $py scripts/download_imagenet.py register --plan configs/annotations.plan.json --file <local_archive> --move
& $py scripts/download_imagenet.py status
& $py scripts/download_imagenet.py verify
~~~

Checkpoint 1 verified and registered `ILSVRC2012_devkit_t12.tar.gz` (`2,568,145` bytes, MD5 `fa75699e90414af021442c21a62c3abf`, SHA-256 `b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953`, 18 safe tar members) under `C:/OSR-Training/acquisition/downloads/completed/ILSVRC2012_devkit_t12.tar.gz` and relocated `ILSVRC2012_bbox_train_v2.tar.gz-28202f4f8dde5c9b26d406f5522f8763713e605b.torrent` (`13,329` bytes) to `C:/OSR-Training/acquisition/downloads/torrents/`.

When official `image-net.org` HTTPS probes time out, `scripts/download_torrent.py` provides stdlib-only torrent validation, read-only tracker probing (`numwant=0`, zero upload/seeding), and strict-TLS BEP-19 HTTPS web-seed transfer (`archive.org` / `*.archive.org` / `image-net.org` allowlist) with per-32 KiB piece SHA-1 checkpointing and plan-compatible manifest registration (`start`, `status`, `stop`, `recheck`, `verify`).

### Milestone D observed probes & torrent recovery commands (`ILSVRC2012_bbox_train_v2.tar.gz`)

- Bounded `image-net.org` HTTPS probe (`2026-12-08`): DNS resolved (`171.64.68.16`, `64:ff9b::ab40:4410`, 11.11s), `HEAD` timed out (`URLError`, 24.03s).
- Read-only torrent probe: `info_hash` `28202f4f8dde5c9b26d406f5522f8763713e605b` (`13,329` bytes, `637` pieces at `32,768` bytes); `academictorrents.com` HTTPS tracker reachable; `tracker.opentrackr.org` UDP tracker reachable (`2` seeders); plaintext `http://www.image-net.org/...` web-seed rejected; `archive.org` HTTPS web-seed returned `206` (`bytes 0-0/20861852`).
- Exercised live recovery sequence (`5/637` pieces paused at `163,840` bytes -> `recheck` verified `5/637` -> resumed to `637/637` pieces):

~~~powershell
$py = '.\.venv/Scripts/python.exe'
$torrent = 'C:/OSR-Training/acquisition/downloads/torrents/ILSVRC2012_bbox_train_v2.tar.gz-28202f4f8dde5c9b26d406f5522f8763713e605b.torrent'
$ih = '28202f4f8dde5c9b26d406f5522f8763713e605b'

# Start, pause cooperatively, inspect status, recheck piece SHA-1s, resume to completion, verify
& $py scripts/download_torrent.py start --plan configs/annotations.plan.json --torrent $torrent --expected-info-hash $ih
& $py scripts/download_torrent.py stop
& $py scripts/download_torrent.py status
& $py scripts/download_torrent.py recheck --plan configs/annotations.plan.json --torrent $torrent --expected-info-hash $ih
& $py scripts/download_torrent.py start --plan configs/annotations.plan.json --torrent $torrent --expected-info-hash $ih
& $py scripts/download_torrent.py verify --plan configs/annotations.plan.json --torrent $torrent --expected-info-hash $ih

# Cross-verify via standalone download manager (reuses both local archives with zero redownload)
& $py scripts/download_imagenet.py verify
& $py scripts/download_imagenet.py status
& $py scripts/download_imagenet.py run --plan configs/annotations.plan.json --approved
~~~

- Verified `ILSVRC2012_bbox_train_v2.tar.gz`: `20,861,852` bytes, MD5 `9271167e2176350e65cfe4e546f14b17`, SHA-256 `395504df384abb02bc48b0ae53fbed9cffe7a0920fd900cdbb73aa8fbcc34fd7`, `545,546` tar members (`544,546` regular XML files, `1,000` WNID directories, `0` unsafe members). Neither `ILSVRC2012_img_val.tar` nor `ILSVRC2012_img_train.tar` has been started.

## Phase 2C JPEG image acquisition (`configs/images.plan.json`)

The image acquisition plan `configs/images.plan.json` covers the two authorized ILSVRC2012 CLS-LOC JPEG archives with exact hard caps (`expected_bytes == maximum_bytes`), `require_tls: true`, `require_range_resume: true`, `allow_small_whole: false`, resource-specific hostname/redirect allowlists, and zero embedded credentials or query tokens:

| Archive | Expected / max bytes | Reference MD5 | Academic Torrents info hash | Transport / fallback |
| --- | ---: | --- | --- | --- |
| `ILSVRC2012_img_val.tar` | `6,744,924,160` | `29b22e2961454d5413ddabcf34fc5622` | `5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5` | `allow_peer_wire: true` (`torrent_peer_wire`, zero upload, per-piece SHA-1 + pre-promotion `verify_jpegs`) |
| `ILSVRC2012_img_train.tar` | `147,897,477,120` | `1d675b47d978889d74fa0da5fadfb00e` | `a306397ccf9c2ead27155983c254227c0fd938e2` | `allow_peer_wire: false` (strict-TLS BEP-19 `archive.org` / `*.archive.org` HTTPS web-seed) |

### Phase 2C R3 observed probes & live recovery (`2026-12-08`)

- **Official `image-net.org` probe**: DNS resolved (`64:ff9b::ab40:4410:443`, `171.64.68.16:443`); strict-TLS HTTPS `HEAD` (12s timeout, no retries) timed out on both `ILSVRC2012_img_val.tar` and `ILSVRC2012_img_train.tar` (`URLError(TimeoutError('timed out'))`, `24.031s`).
- **`ILSVRC2012_img_val.tar` `.torrent` (`5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5`, `64,933` B)**: `3,217` pieces @ `2,097,152` B, single-file layout. `url-list` contained two plaintext `http://www.image-net.org/...` entries and `https://s3.amazonaws.com/yaroslavvb/ILSVRC2012_img_val.tar` (`0` approved HTTPS web-seeds, `3` rejected, `archive.org` absent, `s3.amazonaws.com` `403`/unapproved). Trackers `https://academictorrents.com/announce.php` and `udp://tracker.opentrackr.org:1337/announce` (`11` complete / `17` incomplete at probe) were reachable. Live download-only BEP-3 peer-wire recovery (`start` -> `stop` -> `status` -> `recheck`) verified `1/3217` pieces (`2,097,152` B) preserved on disk (`status: "paused"`).
- **`ILSVRC2012_img_train.tar` `.torrent` (`a306397ccf9c2ead27155983c254227c0fd938e2`, `1,410,941` B)**: `70,524` pieces @ `2,097,152` B, single-file layout. Approved HTTPS web-seed `https://archive.org/download/ILSVRC2012_img_train.tar/ILSVRC2012_img_train.tar` (`0` rejected) redirected to `dn720002.ca.archive.org` and returned HTTP `206` (`Content-Range: bytes 0-0/147897477120`, `Content-Length: 1`). Trackers `https://academictorrents.com/announce.php` and `udp://tracker.opentrackr.org:1337/announce` (`8` complete / `16` incomplete) were reachable.
- **Duplicate-writer protection**: Concurrent `download_torrent.py start` while `C:/OSR-Training/acquisition/downloads/writer.lock` was held exited `1` with `"Another writer holds this directory"` leaving `download_manifest.json` and `partial/` untouched.

### Validation archive (`ILSVRC2012_img_val.tar`) PowerShell commands

- **R4 Verified Acquisition Result (`2026-12-09`)**: Acquired and promoted to `C:/OSR-Training/acquisition/downloads/completed/ILSVRC2012_img_val.tar` via `scripts/download_torrent.py` (`acquisition_method: torrent_peer_wire`, `3,217/3,217` pieces @ `2,097,152` B, `retry_count: 1`), `6,744,924,160` bytes, MD5 `29b22e2961454d5413ddabcf34fc5622`, SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`, `50,000` unique IDs (`ILSVRC2012_val_00000001..00050000.JPEG`), `50,000/50,000` Pillow `Image.verify()` + RGB decode pass, `decoder_warning_count: 0`, `decode_failures: []`. Verified via `inventory_inputs.py --verify-validation-archive`, `download_torrent.py verify`, `download_imagenet.py verify`, and `status`. Historical damaged `historical-inputs/ILSVRC2012_img_val.tar` remains untouched.

~~~powershell
$py = '.\.venv/Scripts/python.exe'
$plan = 'configs/images.plan.json'
$valTorrent = 'C:/OSR-Training/acquisition/downloads/torrents/ILSVRC2012_img_val.tar-5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5.torrent'
$valIh = '5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5'

# Initialize manifest/state (lock-protected, no transfer), start/resume, monitor, stop, recheck, verify
& $py scripts/download_torrent.py init --plan $plan --torrent $valTorrent --expected-info-hash $valIh
& $py -u scripts/download_torrent.py start --plan $plan --torrent $valTorrent --expected-info-hash $valIh
& $py scripts/download_torrent.py status
& $py scripts/download_torrent.py stop
& $py scripts/download_torrent.py recheck --plan $plan --torrent $valTorrent --expected-info-hash $valIh
& $py scripts/download_torrent.py verify --plan $plan --torrent $valTorrent --expected-info-hash $valIh

# Standalone full validation archive audit (6,744,924,160 B, MD5, SHA-256, 50,000 unique IDs & RGB JPEG decode)
& $py scripts/inventory_inputs.py --verify-validation-archive C:/OSR-Training/acquisition/downloads/completed/ILSVRC2012_img_val.tar
& $py scripts/download_imagenet.py verify
& $py scripts/download_imagenet.py status
~~~

### Training archive (`ILSVRC2012_img_train.tar`) PowerShell commands

- **Verified Completion & Automated Audit (`2026-12-17`)**: `OSR-ImageNet-Download-Supervisor` (`download_torrent.py`, `configs/images.plan.json`, strict-TLS `archive.org` BEP-19 web-seed, `allow_peer_wire: false`) completed all `70,524/70,524` pieces (`147,897,477,120` bytes, `100.00%`, `85` manifest retries, `5` supervisor retries, `0` stalls) at `2026-12-16T18:56:45Z` (`2026-12-17 00:26:45 IST`), verified MD5 `1d675b47d978889d74fa0da5fadfb00e` and SHA-256 `b08200a27a8e34218a0e58fde36b0fe8f73bc377f4acea2d91602057c3ca45bb`, promoted to `C:/OSR-Training/acquisition/downloads/completed/ILSVRC2012_img_train.tar`, and passed automated `download_torrent.py verify`, full `audit_imagenet.py` (`3,365.6s`, `1,000` classes / `1,281,167` decoded train images / `50,000` decoded val images), `osr.yaml` creation (preserving `osr_phase1.yaml` and `smoke*`), `inventory_inputs.py --config osr.yaml --finalize`, and `readiness.preflight` (`C:/OSR-Training/acquisition/inventory/verified.json` and `C:/OSR-Training/acquisition/inventory/post_download_completion.json`, `production_approval_generated: false`).
- **Persistent Automated Supervisor (`2026-12-15`)**: Acquisition of `ILSVRC2012_img_train.tar` ran under the persistent Windows Task Scheduler supervisor (`OSR-ImageNet-Download-Supervisor`), wrapping `scripts/download_torrent.py` (`configs/images.plan.json`, strict-TLS `archive.org` BEP-19 web-seed, `allow_peer_wire: false`) with automatic backoff/stall/network/storage recovery, safe cleanup of internal shutdown `STOP` sentinels so unexpected shutdowns never create false `USER_PAUSED` lockouts, automatic scheduled-task disablement on permanent blockers, persistent `SUPERVISOR_STOP` user pause controls (including adopted external writers), Windows 8.3 short-path-safe `--root` process adoption, post-promotion crash recovery, active `writer.lock` mid-checkpoint `verify` support, and interruptible post-download `verify` -> full `audit_imagenet.py` -> `osr.yaml` -> `inventory_inputs.py --finalize`. See [`docs/DOWNLOAD_SUPERVISOR.md`](DOWNLOAD_SUPERVISOR.md) for the full operational runbook and state machine.

~~~powershell
# Install/register Task Scheduler supervisor and start immediately
powershell -ExecutionPolicy Bypass -File scripts/install_download_supervisor.ps1 -Action install -StartNow

# Lock-free live status, cooperative persistent stop, resume, verify, and log inspection
powershell -ExecutionPolicy Bypass -File scripts/install_download_supervisor.ps1 -Action status
powershell -ExecutionPolicy Bypass -File scripts/install_download_supervisor.ps1 -Action stop
powershell -ExecutionPolicy Bypass -File scripts/install_download_supervisor.ps1 -Action resume
powershell -ExecutionPolicy Bypass -File scripts/install_download_supervisor.ps1 -Action verify
powershell -ExecutionPolicy Bypass -File scripts/install_download_supervisor.ps1 -Action logs -Tail 60
~~~

- **2026-12-13 Interruption Root Cause**: Windows System Event Log confirmed `MoUsoCoreWorker.exe` (`User32/1074` at `2026-12-13 01:12:11 IST` and `Winlogon/7002` user logoff at `01:12:14 IST`) terminated the earlier interactive downloader 23s after the `01:11:48.636 IST` checkpoint (`48,250/70,524` pieces, `101,187,584,000` bytes), leaving `writer.lock` released and `download_manifest.json` stale at `"downloading"` (`28` prior retries unconfirmed without post-`2026-12-09` logs). Both `download_torrent.py status` (`writer_lock_held`, `effective_statuses`) and `download_supervisor.py status` now detect stale non-running states cleanly.
- **R5 Initialization & Standalone Verification State (`2026-12-09`)**: Detached `Start-Process` (`PID 8580`, logs `C:/OSR-Training/acquisition/downloads/logs/train_20261209-132859.{out,err}`) started inside the runner subshell, confirmed tracker reachability (`academictorrents.com` HTTPS; `tracker.opentrackr.org` UDP `7` complete / `1` incomplete), and created `0`-byte `ILSVRC2012_img_train.tar.torrent.part` before job-object containment terminated the child on runner shell exit. Lock-protected `scripts/download_torrent.py init` then cleanly registered `ILSVRC2012_img_train.tar` in `C:/OSR-Training/acquisition/downloads/download_manifest.json` (`status: "initialized"`, `verified_pieces: 0/70524`, `current_bytes: 0`, `expected_bytes: 147,897,477,120`, `piece_length: 2,097,152`, `acquisition_method: "torrent_webseed"`, `torrent_info_hash: "a306397ccf9c2ead27155983c254227c0fd938e2"`, `webseed_hosts: ["archive.org"]`, `last_error: null`, `writer.lock` free, zero active downloaders). Remaining `HDD` free capacity: `979,774,304,256` bytes (`979.77 GB` / `912.49 GiB`).

Run in an independent researcher-controlled PowerShell terminal (redirecting stdout/stderr to `C:/OSR-Training/acquisition/downloads/logs/`). Do **not** run `verify` while `ILSVRC2012_img_train.tar` is still incomplete; monitor via lock-free `status`.

~~~powershell
$py = '.\.venv/Scripts/python.exe'
$plan = 'configs/images.plan.json'
$trainTorrent = 'C:/OSR-Training/acquisition/downloads/torrents/ILSVRC2012_img_train.tar-a306397ccf9c2ead27155983c254227c0fd938e2.torrent'
$trainIh = 'a306397ccf9c2ead27155983c254227c0fd938e2'
$logs = 'C:/OSR-Training/acquisition/downloads/logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$tag = Get-Date -Format yyyyMMdd-HHmmss

# Start or resume standalone transfer (16 MiB checkpoint batching, strict-TLS archive.org BEP-19)
& $py -u scripts/download_torrent.py start --plan $plan --torrent $trainTorrent --expected-info-hash $trainIh 1> "$logs/train_$tag.out" 2> "$logs/train_$tag.err"
$LASTEXITCODE
Get-Content "$logs/train_$tag.err"
~~~

In a second PowerShell terminal from the repository root, monitor progress, stop cooperatively, recheck verified pieces, resume (by re-running the `start` command above), or verify after completion:

~~~powershell
$py = '.\.venv/Scripts/python.exe'
$plan = 'configs/images.plan.json'
$trainTorrent = 'C:/OSR-Training/acquisition/downloads/torrents/ILSVRC2012_img_train.tar-a306397ccf9c2ead27155983c254227c0fd938e2.torrent'
$trainIh = 'a306397ccf9c2ead27155983c254227c0fd938e2'

# Monitor (lock-free), cooperative stop, recheck verified pieces, and final verify (after completion only)
& $py scripts/download_torrent.py status
& $py scripts/download_torrent.py stop
& $py scripts/download_torrent.py recheck --plan $plan --torrent $trainTorrent --expected-info-hash $trainIh
& $py scripts/download_torrent.py verify --plan $plan --torrent $trainTorrent --expected-info-hash $trainIh
& $py scripts/download_imagenet.py verify
~~~

When official `image-net.org` HTTPS becomes reachable and direct URLs are provided at runtime via `$env:OSR_VAL_IMG_URL` / `$env:OSR_TRAIN_IMG_URL`, `scripts/download_imagenet.py run --plan configs/images.plan.json --approved` also enforces the same resource allowlists, 16 MiB checkpoints, HTTP `206` Range resume, and pre-promotion validation checks (refusing to overwrite incomplete torrent partials).

### Milestone E observed offline inventory & capacity reconciliation (`2026-12-08`)

- Safe devkit extraction & official label verification (`C:/OSR-Training/acquisition/devkit/data`): `meta.mat` (`1,000` WNIDs, IDs `1..1000`, SHA-256 `e159ee2fe4bcc4d03e7429e7ff35e6ec553b2a901018b559f400a2b0ae117a30`) and `ILSVRC2012_validation_ground_truth.txt` (`50,000` ordered IDs, SHA-256 `88d44095bd81cb785618db8e72eeb025fa1f646adf359d9b0efbf625244e0df3`).
- Complete XML inventory (`scripts/inventory_inputs.py --config osr_phase1.yaml --aggregate-out C:/OSR-Training/acquisition/inventory/aggregate`):
  - Train: `544,546` XMLs -> `523,966` candidate eligible images (`1,000/1,000` WNIDs), `593,173` valid boxes, `20,580` excluded images (`19,956` `NO_VALID_TARGET`, `624` `XML_ID_MISMATCH`), `21,439` mismatched-label objects, `0` invalid-box objects.
  - Validation: `50,000` XMLs -> `50,000` candidate eligible images (`1,000/1,000` WNIDs), `80,477` valid boxes, `0` excluded, `0` rejected objects.
- Reconciled capacity (`src/build.py --config osr_phase1.yaml --estimate-storage --inventory C:/OSR-Training/acquisition/inventory/candidates.json --estimate-out C:/OSR-Training/acquisition/inventory/STORAGE_ESTIMATE.json`): `135.97 GB` (`135,968,354,513` B) final steady-state permanent storage and `325.46 GB` (`325,464,324,211` B) streaming peak on `HDD` (including `154.64 GB` for `ILSVRC2012_img_train.tar` + replacement `ILSVRC2012_img_val.tar`), fitting comfortably within `986.52 GB` (`986,521,346,048` B) free on `HDD`. Phase 1 stopped cleanly ahead of large JPEG acquisition.

## PowerShell acquisition

Run or resume from the checkout in a separate PowerShell 7 terminal. Keep it open until exit. This uses the project Python 3.12.10 environment. Restore the variables after reboot. For private replacement URLs use Read-Host -MaskInput instead of literal values. The plan requires image-net.org as the starting host. Redirects outside the allowlist stop the command. Never relaunch after a researcher stop until explicitly requested.

~~~powershell
$env:OSR_TRAIN_XML_URL = 'https://image-net.org/data/ILSVRC/2012/ILSVRC2012_bbox_train_v2.tar.gz'
$env:OSR_DEVKIT_URL = 'https://image-net.org/data/ILSVRC/2012/ILSVRC2012_devkit_t12.tar.gz'
$logs = 'C:/OSR-Training/acquisition/downloads/logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$tag = Get-Date -Format yyyyMMdd-HHmmss
& '.\.venv/Scripts/python.exe' -u scripts/download_imagenet.py run --plan configs/annotations.plan.json --approved 1> "$logs/$tag.out" 2> "$logs/$tag.err"
$LASTEXITCODE
Get-Content "$logs/$tag.err"
~~~

In a second terminal from the same checkout, define $py and run the desired command individually. To resume use the complete block above. Confirm the original process has exited first. A zero exit on cooperative stop does not imply completion.

~~~powershell
$py = '.\.venv/Scripts/python.exe'
& $py scripts/download_imagenet.py status
& $py scripts/download_imagenet.py stop
& $py scripts/download_imagenet.py verify
~~~

Default root is C:/OSR-Training/acquisition/downloads. A single writer owns the lock. The atomic download_manifest.json tracks partial/ and completed/ paths, size, identity, progress, hashes, retries, error and UTC update. Timestamped logs are under logs/. Initial HEAD failures precede manifest creation. Empty status can mean the writer is still probing. Check both plan filenames are present and complete because verify only checks recorded entries. An initial HEAD obtains a bounded length. A stop is cooperative and can wait for network timeout, checkpoint or verification. Wait for exit before shutdown if possible. No startup service is installed. A chat session is unnecessary. After reboot reopen the terminal, set the URLs and repeat run. Verified complete files are checked locally and skipped.

The manager flushes up to 4 MiB per checkpoint. On restart it rehashes recorded chunks, isolates any uncommitted tail and sends Range with If-Range. It requires HTTP 206, exact Content-Range, length and stable strong ETag or Last-Modified. Transient errors get four retries by default with exponential delays. A changed identity, HTTP 200 on continuation, HTTP 416 or digest failure preserves the partial and blocks append. For authentication errors refresh the authorized URL for the same artifact and rerun. Investigate mismatches before recovery. A valid length and trusted digest plus archive checks are required before promotion.

For these two small files only, an initial HTTP 200 can be accepted. If interrupted without Range support, preserve that partial and use a separate external --root with a plan restricted to the affected file for a whole-file retry. Use the same root for status and verification. Completed resources need no repeat. Before any large transfer prove byte recovery on the approved provider or identify smaller independently verified resources and document the revised plan.

## Offline inventory and subsequent gates

Verify the downloaded devkit, then copy only its regular data/meta.mat and data/ILSVRC2012_validation_ground_truth.txt members to the configured devkit directory. The inventory checks both against the trusted archive. Copy configs/production.yaml outside Git to .cache/acquisition.yaml. Set train_xml and validation_xml to the original compressed XML archives, devkit to the extracted data directory, and inventory_dir to the acquisition inventory directory. Leave destination null until a fresh build is explicitly designated. Preserve smoke_xml, smoke_images and smoke_labels for regression. Run from the repository.

~~~powershell
& .\.venv\Scripts\python.exe -B scripts/inventory_inputs.py --config .cache/acquisition.yaml
~~~

Review inventory/train.json, validation.json and candidates.json under the acquisition root. Reconcile missing labels, exclusions, counts and IDs. Recalculate space before acquiring images. For validation, require the trusted whole-tar checksum even after repair. Check exactly 50,000 unique expected IDs against XML and devkit, safe regular JPEG members, Pillow verification and full RGB decoding of every image. Preserve and report any failures. Never substitute the damaged archive. Image acquisition may require ILSVRC2012_img_train.tar (about 147.90 GB) and a trustworthy ILSVRC2012_img_val.tar (about 6.75 GB) if local repair cannot be verified. Preserve existing archives. Direct nested tar reads avoid a second full image extraction. Copy only eligible source JPEGs and matching XML. Allow for XML staging under .staging_xml and retain it while resuming.

After successful acquisition, set train_archive and validation_archive to verified files. Set train_expected_xml and validation_expected_xml from reconciled counts and verified_inventory to the absolute path to the acquisition inventory/verified.json. Run inventory_inputs.py with --config .cache/acquisition.yaml --finalize to check both reference image digests. Keep the configuration fixed. Use the preserved smoke baselines in the acquisition directory. Run smoke, regression, capacity checks and production as documented in the [README](../README.md). Inspect full audit results before use. Never delete originals or archives without an approved retention policy.
