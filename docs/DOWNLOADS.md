# ImageNet-1K ILSVRC2012 CLS-LOC acquisition

## Approval boundary

All required CLS-LOC inputs are authorized across phases. Exclude unrelated variants and the full ImageNet database. Never purchase access. The [phase one plan](../configs/annotations.plan.json) covers only the following files from the [official ImageNet release](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php). Use authorized access and satisfy applicable terms personally. Never commit links containing secrets. Do not accept agreements or enroll automatically.

| Archive | Use | Approximate transfer | Hard cap |
| --- | --- | ---: | ---: |
| ILSVRC2012_bbox_train_v2.tar.gz | Identify candidate training image IDs and target boxes | 21 MB | 25 MB |
| ILSVRC2012_devkit_t12.tar.gz | Official synsets and ordered validation labels | 2.6 MB | 4 MB |

Allow 29 MB for these two archives plus manifest and filesystem space. Caps apply to file sizes, retries can use more bandwidth. Reuse the complete validation XML archive, model weights and pinned HQ-SAM 2 source. Keep partial local caches and both historical smoke runs. See [capacity and integrity](storage/README.md). Checksum references include [torchvision](https://github.com/pytorch/vision/blob/main/torchvision/datasets/imagenet.py) and a [secondary archive list](https://gist.github.com/bebeal/4a8b4130e292cff72354c52c65ea11d9). Reconcile any provider discrepancy before use.

Official host metadata probes timed out on 8 December 2026. Live Range and validator support remain unconfirmed. The signed-in [Kaggle data page](https://www.kaggle.com/competitions/imagenet-object-localization-challenge/data) showed 167.62 GB across 2,025,721 files, including CLS-LOC annotations, images, ImageSets, solution CSVs and synset mapping. The listing alone cannot prove full XML coverage, canonical devkit ordering or reliable resume. Competition downloads by filename would require many requests. No verified provider tool or selective JPEG endpoint is assumed. No Kaggle transfer is in this plan.

## Local registration and BEP-19 HTTPS torrent fallback

Verified local archives can be validated and registered into `D:/OSR-Datasets/downloads/completed/` without remote `HEAD` requests:

~~~powershell
$py = '../test research/.venv/Scripts/python.exe'
& $py scripts/download_imagenet.py register --plan configs/annotations.plan.json --file <local_archive> --move
& $py scripts/download_imagenet.py status
& $py scripts/download_imagenet.py verify
~~~

Checkpoint 1 verified and registered `ILSVRC2012_devkit_t12.tar.gz` (`2,568,145` bytes, MD5 `fa75699e90414af021442c21a62c3abf`, SHA-256 `b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953`, 18 safe tar members) under `D:/OSR-Datasets/downloads/completed/ILSVRC2012_devkit_t12.tar.gz` and relocated `ILSVRC2012_bbox_train_v2.tar.gz-28202f4f8dde5c9b26d406f5522f8763713e605b.torrent` (`13,329` bytes) to `D:/OSR-Datasets/downloads/torrents/`.

When official `image-net.org` HTTPS probes time out, `scripts/download_torrent.py` provides stdlib-only torrent validation, read-only tracker probing (`numwant=0`, zero upload/seeding), and strict-TLS BEP-19 HTTPS web-seed transfer (`archive.org` / `*.archive.org` / `image-net.org` allowlist) with per-32 KiB piece SHA-1 checkpointing and plan-compatible manifest registration (`start`, `status`, `stop`, `recheck`, `verify`).

## PowerShell acquisition

Run or resume from the checkout in a separate PowerShell 7 terminal. Keep it open until exit. This uses the existing sibling Python 3.12.10 environment. Restore the variables after reboot. For private replacement URLs use Read-Host -MaskInput instead of literal values. The plan requires image-net.org as the starting host. Redirects outside the allowlist stop the command. Never relaunch after a researcher stop until explicitly requested.

~~~powershell
$env:OSR_TRAIN_XML_URL = 'https://image-net.org/data/ILSVRC/2012/ILSVRC2012_bbox_train_v2.tar.gz'
$env:OSR_DEVKIT_URL = 'https://image-net.org/data/ILSVRC/2012/ILSVRC2012_devkit_t12.tar.gz'
$logs = 'D:/OSR-Datasets/downloads/logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$tag = Get-Date -Format yyyyMMdd-HHmmss
& '../test research/.venv/Scripts/python.exe' -u scripts/download_imagenet.py run --plan configs/annotations.plan.json --approved 1> "$logs/$tag.out" 2> "$logs/$tag.err"
$LASTEXITCODE
Get-Content "$logs/$tag.err"
~~~

In a second terminal from the same checkout, define $py and run the desired command individually. To resume use the complete block above. Confirm the original process has exited first. A zero exit on cooperative stop does not imply completion.

~~~powershell
$py = '../test research/.venv/Scripts/python.exe'
& $py scripts/download_imagenet.py status
& $py scripts/download_imagenet.py stop
& $py scripts/download_imagenet.py verify
~~~

Default root is D:/OSR-Datasets/downloads. A single writer owns the lock. The atomic download_manifest.json tracks partial/ and completed/ paths, size, identity, progress, hashes, retries, error and UTC update. Timestamped logs are under logs/. Initial HEAD failures precede manifest creation. Empty status can mean the writer is still probing. Check both plan filenames are present and complete because verify only checks recorded entries. An initial HEAD obtains a bounded length. A stop is cooperative and can wait for network timeout, checkpoint or verification. Wait for exit before shutdown if possible. No startup service is installed. A chat session is unnecessary. After reboot reopen the terminal, set the URLs and repeat run. Verified complete files are checked locally and skipped.

The manager flushes up to 4 MiB per checkpoint. On restart it rehashes recorded chunks, isolates any uncommitted tail and sends Range with If-Range. It requires HTTP 206, exact Content-Range, length and stable strong ETag or Last-Modified. Transient errors get four retries by default with exponential delays. A changed identity, HTTP 200 on continuation, HTTP 416 or digest failure preserves the partial and blocks append. For authentication errors refresh the authorized URL for the same artifact and rerun. Investigate mismatches before recovery. A valid length and trusted digest plus archive checks are required before promotion.

For these two small files only, an initial HTTP 200 can be accepted. If interrupted without Range support, preserve that partial and use a separate external --root with a plan restricted to the affected file for a whole-file retry. Use the same root for status and verification. Completed resources need no repeat. Before any large transfer prove byte recovery on the approved provider or identify smaller independently verified resources and document the revised plan.

## Offline inventory and subsequent gates

Verify the downloaded devkit, then copy only its regular data/meta.mat and data/ILSVRC2012_validation_ground_truth.txt members to the configured devkit directory. The inventory checks both against the trusted archive. Copy configs/production.yaml outside Git to D:/osr.yaml. Set train_xml and validation_xml to the original compressed XML archives, devkit to the extracted data directory, and destination to a fresh root. Preserve smoke_xml, smoke_images and smoke_labels for regression. Run from the repository.

~~~powershell
python scripts/inventory_inputs.py --config D:/osr.yaml
~~~

Review inventory/train.json, validation.json and candidates.json under destination. Reconcile missing labels, exclusions, counts and IDs. Recalculate space before acquiring images. For validation, require the trusted whole-tar checksum even after repair. Check exactly 50,000 unique expected IDs against XML and devkit, safe regular JPEG members, Pillow verification and full RGB decoding of every image. Preserve and report any failures. Never substitute the damaged archive. Image acquisition may require ILSVRC2012_img_train.tar (about 147.90 GB) and a trustworthy ILSVRC2012_img_val.tar (about 6.75 GB) if local repair cannot be verified. Preserve existing archives. Direct nested tar reads avoid a second full image extraction. Copy only eligible source JPEGs and matching XML. Allow for XML staging under .staging_xml and retain it while resuming.

After successful acquisition, set train_archive and validation_archive to verified files. Set train_expected_xml and validation_expected_xml from reconciled counts and verified_inventory to the absolute destination/inventory/verified.json path. Run inventory_inputs.py with --config D:/osr.yaml --finalize to check both reference image digests. Keep the configuration fixed. Place a copy of the preserved smoke-v1.1 baseline under the fresh destination. Run smoke, regression, capacity checks and production as documented in the [README](../README.md). Inspect full audit results before use. Never delete originals or archives without an approved retention policy.
