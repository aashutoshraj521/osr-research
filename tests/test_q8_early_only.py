"""CPU-only acceptance tests for Q8 production stopping and checkpoint lineage."""
import copy
import io
import json
import math
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from convnextv2 import trainer as conv
from dinov3 import trainer as dino
from dinov3.linear import fit_linear
from experiments.checkpointing import stage_monitor
from experiments.q8 import STAGES, completed, revised_recipe, validation_view
from hiera_mae import engine as hiera
from resnet50 import trainer as resnet
from siglip2 import trainer as siglip
from standard_vit.repro import digest
from vit_supcon import engine as vit
from vit_supcon.model import ViTLinearProbe, ViTSupConEncoder, ViTSupConProjectionHead

from test_hiera_mae import _sample_recipe as hiera_recipe
from test_vit_supcon import TinyBackbone, _sample_recipe as vit_recipe
from test_resnet50_adaptive import _Inputs, _load_latest, _tiny_adaptive_config, _tiny_init
from test_q8_readiness import _small_dinov3_cfg, _small_backbone, _tiny_dino_fixture, _FakeEvalDataset
from scripts import run_bounded_pilots as pilots, run_study, train_queue

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


class TinyData:
    def __init__(self, partition):
        self.rows = [SimpleNamespace(partition=partition, label=i // 2, source_id=str(i), instance_id=str(i)) for i in range(4)]
        self.epoch = 0
        self.seed_run = "q8-tiny"
        self.shapes = [(32, 32)] * 4
        self.operation = "E1"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = torch.full((3, 32, 32), float(index + 1) / 10)
        return {"image": image, "view1": image, "view2": image + 0.01,
                "label": row.label, "partition": row.partition,
                "keep_mask": torch.zeros(1, dtype=torch.bool),
                "valid_mask": torch.ones(32, 32, dtype=torch.bool)}


class TinyMAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(3, 4)
        self.encoder_norm = nn.LayerNorm(4)
        self.decoder = nn.Linear(4, 3 * 32 * 32)

    def forward(self, images, keep_mask):
        enc = self.encoder_norm(self.encoder(images.mean((2, 3))))
        return {"pred": self.decoder(enc).unsqueeze(1), "pred_keep_mask": keep_mask}

    def encoder_state_dict(self):
        return self.encoder.state_dict()

    def decoder_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}


def classifier():
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))


def accuracy(*args, **kwargs):
    return {"validation_balanced_accuracy": .8, "validation_top1": .8, "validation_loss": .5}


class EarlyOnlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train = TinyData("known_train")
        self.val = TinyData("known_validation")
        self.output = redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def test_all_stages_runtime_policy_and_resume_guard(self):
        for key, (section, unit) in STAGES.items():
            with self.subTest(key=key):
                arch = key.split(":")[0]
                cfg = revised_recipe({name: {u: 2} for k, (name, u) in STAGES.items()
                                      if k.startswith(arch + ":")}, arch)
                opts = cfg[section]
                monitor = stage_monitor(key, opts, warmup=1)
                metric = monitor.primary_metric
                direction = 1 if monitor.mode == "max" else -1
                for epoch in range(1, 5):
                    monitor.observe(epoch, {metric: direction * epoch / 10}, limit=epoch == 2)
                    self.assertFalse(monitor.stopped)
                for epoch in range(5, 8):
                    monitor.observe(epoch, {metric: direction * .4})
                saved = copy.deepcopy(monitor.state)
                resumed = stage_monitor(key, opts, warmup=1)
                resumed.load_state(saved)
                self.assertEqual(resumed.state["patience_counter"], 3)
                for epoch in range(8, 5 + monitor.patience):
                    for obj in (monitor, resumed):
                        obj.observe(epoch, {metric: direction * .4})
                self.assertEqual(monitor.state, resumed.state)
                self.assertTrue(completed(opts, {"selection": saved}, epoch, unit))
                self.assertEqual(saved["best_epoch"], 4)
                for reason in ("paused", "failed", "maximum_budget", None):
                    self.assertFalse(completed(opts, {"selection": {**saved, "stopping_reason": reason}}, 2, unit))
                with self.assertRaisesRegex(ValueError, "policy changed"):
                    stage_monitor(key, opts, warmup=2).load_state(saved)
                with self.assertRaises(ValueError):
                    validation_view({**cfg, section: {**opts, unit: 2}}, arch)
                self.assertNotIn(unit, opts)
                self.assertEqual(monitor.min_delta, {"vit:supcon_stage1": .00743, "hiera:mae_pretrain": .00152,
                                                     "convnextv2:fcmae_pretrain": .00158}.get(key, .001))

    def test_vit_and_hiera_two_stage_resume_and_parent(self):
        for arch, engine, recipe in (("vit", vit, vit_recipe()), ("hiera", hiera, hiera_recipe())):
            with self.subTest(architecture=arch):
                recipe["selection_condition"] = "foreground"
                cfg = revised_recipe(recipe, arch)
                directory = self.root / arch
                run = {"paired_run": "q8-tiny", "recipe": cfg}
                model = (ViTSupConEncoder(TinyBackbone(), ViTSupConProjectionHead(8, 8, 4))
                         if arch == "vit" else TinyMAE())
                stage1 = directory / "stage1"
                values = [1., .9, .8] + [.81] * 20
                with patch.object(engine, "validate_stage1", side_effect=values):
                    guard = unittest.mock.Mock(side_effect=[None] * 5 + [InterruptedError("pause")])
                    with self.assertRaises(InterruptedError):
                        engine.fit_stage1(model, self.train, cfg, CPU, run, stage1,
                                          validation_dataset=self.val, check_resources=guard)
                    with self.assertRaisesRegex(ValueError, "incomplete"):
                        engine.verify_stage1_artifact(stage1, run)
                    (stage1 / "best.pt").unlink()
                    history = engine.fit_stage1(model, self.train, cfg, CPU, run, stage1,
                                                validation_dataset=self.val, resume=True)
                self.assertEqual(len(history), 3 + cfg["stage1"]["checkpoint_policy"]["patience"])
                self.assertEqual(history[-1]["selection"]["patience_counter"], len(history) - 3)
                self.assertAlmostEqual(history[-1]["last_lr"], cfg["stage1"]["min_lr"])
                _, sha, state = engine.verify_stage1_artifact(stage1, run)
                self.assertEqual(state["epoch"], 3)
                self.assertEqual(sha, digest(stage1 / "best.pt"))
                parent = {"checkpoint_sha256": sha, "encoder_tensor_sha256": state["encoder_tensor_sha256"]}
                if arch == "vit":
                    head = ViTLinearProbe(TinyBackbone(), 2)
                    head.encoder.load_state_dict(state["encoder"])
                else:
                    head = classifier()
                with patch.object(engine, "classification_validation", side_effect=accuracy):
                    hist = engine.fit_stage2(head, self.train, self.val, cfg, CPU, run, parent, directory / "stage2")
                self.assertEqual(len(hist), 16)
                self.assertEqual(hist[-1]["selection"]["stopping_reason"], "early_stopping")
                self.assertAlmostEqual(hist[-1]["last_lr"], cfg["stage2"]["min_lr"])
                self.assertEqual(json.loads((directory / "stage2/progress.json").read_text())["parent_stage1"], parent)

    def test_adaptive_resnet_extension_and_resume(self):
        cfg = revised_recipe(_tiny_adaptive_config(), "resnet50")
        cfg["runtime"]["workers"] = 0
        base = {"recipe": cfg, "seed_run": "q8", "class_to_index": {"a": 0, "b": 1}}
        train = _Inputs("known_train", [(2, 2)] * 9)
        val = _Inputs("known_validation", [(2, 2)] * 2)
        root = self.root / "resnet" / "run"
        def pause(row):
            if row.get("epoch") == 6:
                raise InterruptedError
        with patch.object(resnet, "initialize_model", side_effect=_tiny_init), patch.object(resnet, "validate", side_effect=accuracy):
            with self.assertRaises(InterruptedError):
                resnet.fit(train, val, root, base, CPU, report=pause)
            saved = _load_latest(root)
            self.assertEqual(saved["scheduler"]["next_epoch"], 7)
            self.assertEqual(saved["selection"]["patience_counter"], 2)
            resnet.fit(train, val, root, base, CPU, resume=True, report=lambda _: None)
            last = _load_latest(root)
            self.assertEqual(last["epoch"], 19)
            self.assertEqual(last["target_effective_batch_size"], 8)
            self.assertAlmostEqual(last["current_lr"], .004)
            self.assertEqual(last["selection"]["stopping_reason"], "early_stopping")
            control = self.root / "control/run"
            resnet.fit(train, val, control, base, CPU, report=lambda _: None)
            expected = _load_latest(control)
            self.assertEqual(last["scheduler"], expected["scheduler"])
            self.assertEqual(last["selection"]["patience_counter"], expected["selection"]["patience_counter"])
            self.assertEqual(last["selection"]["best_epoch"], expected["selection"]["best_epoch"])
            for key, tensor in last["model"].items():
                torch.testing.assert_close(tensor, expected["model"][key], rtol=0, atol=0)

    def test_siglip_and_convnext_continuation(self):
        cfg = revised_recipe(json.loads((ROOT / "configs/siglip2.json").read_text()), "siglip2")
        cfg["training"].update(schedule_epochs=2, warmup_epochs=1)
        cfg["runtime"].update(workers=0, precision="fp32", micro_batch_size=2, accumulation=1)
        base = {"recipe": cfg, "seed_run": "q8", "text": {"metadata": {"weights_sha256": "a" * 64}}}
        with patch.object(siglip, "validate", side_effect=accuracy):
            model = classifier()
            model.logit_scale = torch.ones(())
            model.logit_bias = torch.zeros(())
            siglip.fit(model, self.train, self.val, self.root / "sig/run", base, CPU, report=lambda _: None)
        state = _load_latest(self.root / "sig/run")
        self.assertEqual(state["epoch"], 16)
        self.assertAlmostEqual(state["scheduler"]["_last_lr"][0], cfg["training"]["min_lr"])

        cfg = revised_recipe(json.loads((ROOT / "configs/convnextv2.smoke.json").read_text()), "convnextv2")
        cfg["runtime"].update(workers=0, precision="fp32", micro_batch_size=2, accumulation=1, checkpoint_every=1)
        base = {"recipe": cfg, "class_to_index": {"a": 0, "b": 1}}
        for stage in ("pretrain", "finetune"):
            cfg[stage].update(schedule_steps=4, warmup_steps=1, min_lr=1e-6)
        for stage in ("pretrain", "finetune"):
            def setup(root, base, stage, resume=False):
                return classifier(), conv.stage_identity(base, stage), None, "init"
            def update(model, batches, opt, *args, stats_out, coverage, **kwargs):
                opt.zero_grad()
                model(batches[0]["image"]).sum().backward()
                opt.step()
                coverage.update(input_pixels=2, artificial_padding_pixels=0)
                stats_out["correct"] = 1
                return .5, 2
            metrics = {"validation_loss": .8} if stage == "pretrain" else accuracy()
            with patch.object(conv, "setup_model", side_effect=setup), patch.object(conv, "optimizer_update", side_effect=update), \
                    patch.object(conv, "validate", return_value=metrics):
                root = self.root / "conv/run"
                conv.fit(self.train, self.val, root, base, stage, CPU, report=lambda _: None)
            saved = _load_latest(root / stage)
            self.assertEqual(saved["selection"]["stopping_reason"], "early_stopping")
            self.assertEqual(saved["progress"]["epoch"], 1 + cfg[stage]["checkpoint_policy"]["patience"])
            self.assertAlmostEqual(saved["scheduler"]["_last_lr"][0], 1e-6)

    def test_dino_all_stages_beyond_horizons_and_publication_recovery(self):
        from dinov3.data import MultiCrop, SSLDataset
        from dinov3.knn import DINOv3KNNEvaluator
        from dinov3.ssl import DinoSSL

        cfg = revised_recipe(_small_dinov3_cfg(), "dinov3")
        rows, _ = _tiny_dino_fixture(self.root)
        train = [r for r in rows if r.partition == "known_train"]
        val = [r for r in rows if r.partition == "known_validation"]
        base = dino.base_identity(cfg, {"selection_condition": "foreground"}, "DINOV3-E1", "original")
        evaluator = DINOv3KNNEvaluator(
            _FakeEvalDataset(train), _FakeEvalDataset(val), num_classes=2,
            runtime=cfg["runtime"], knn_config=cfg["validation"], selection_condition="foreground",
            device=CPU, seed_run="42")
        def make_model(c, gram=False):
            return DinoSSL(_small_backbone(), c["dino_head"], c["ibot_head"], c["loss"],
                           c["gram"] if gram else None)
        def report(row):
            if row.get("step") == 6:
                raise InterruptedError
        ssl = SSLDataset(train, "original", MultiCrop(cfg["crops"]), run_seed=42)
        gram = SSLDataset(train, "original", MultiCrop(cfg["crops"], anchor_size=48), run_seed=42)
        # An odd count of shape-homogeneous microbatches must advance the epoch
        # after the last complete group, including on resume.
        ssl.operation = "E2"
        ssl.shapes = [(32, 32)] * len(train)
        ssl.batch_sampler = lambda micro: [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
        ssl.rows.extend(train[:2])
        ssl.shapes = [(32, 32)] * len(ssl.rows)
        root = self.root / "run"
        scores = [.1, .2, .3, .4, .5] + [.4] * 15
        with patch.object(dino, "make_model", side_effect=make_model), \
                patch.object(evaluator, "evaluate", side_effect=(
                    {"validation_knn_balanced_accuracy": s} for s in scores + [.4] + [.5] * 18)):
            with self.assertRaises(InterruptedError):
                dino.fit_ssl(ssl, root, base, CPU, report=report, knn_evaluator=evaluator)
            with self.assertRaisesRegex(ValueError, "Complete ssl"):
                dino.completed_ssl(root, base, "ssl")
            paused = torch.load(root / "ssl/latest.pt", weights_only=True)
            self.assertEqual(paused["progress"]["step"], 5)
            self.assertEqual(paused["progress"]["epoch"], 2)
            self.assertEqual(paused["progress"]["batch"], 2)
            self.assertEqual(paused["best_interval"], 5)
            (root / "ssl/best.pt").unlink()
            dino.fit_ssl(ssl, root, base, CPU, resume=True, report=lambda _: None, knn_evaluator=evaluator)
            dino.fit_ssl(gram, root, base, CPU, gram=True, report=lambda _: None, knn_evaluator=evaluator)
        self.assertEqual(digest(root / "ssl/best.pt"), paused["best_sha256"])
        with patch("dinov3.linear.build_dinov3", side_effect=lambda **kw: _small_backbone()), \
                patch("dinov3.linear.make_dataset", side_effect=lambda rows, parts, *a, **kw:
                      _FakeEvalDataset([r for r in rows if r.partition in parts])), \
                patch("dinov3.linear.classification_validation", side_effect=accuracy):
            fit_linear(rows, 2, root, base, "gram", CPU, report=lambda _: None)
        parent = None
        for name, subdir, count in (("ssl", "ssl", 20), ("gram", "gram", 18), ("linear_probe", "linear/gram", 16)):
            stage = root / subdir
            latest = torch.load(stage / "latest.pt", weights_only=True)
            self.assertEqual(latest["selection"]["stopping_reason"], "early_stopping")
            self.assertEqual(len(latest["selection"]["history"]), count)
            self.assertEqual(latest["identity"]["parent_sha256"], parent)
            inspected = run_study._inspect_dinov3_stage(stage, name, cfg, expected_parent_sha256=parent)
            self.assertEqual(inspected["action"], "skip", inspected)
            parent = digest(stage / "best.pt")
            self.assertEqual(inspected["best_sha256"], parent)
            if name == "linear_probe":
                self.assertAlmostEqual(latest["scheduler"]["_last_lr"][0], cfg["linear"]["lr"] * .01)
            else:
                self.assertEqual(latest["progress"]["anchor_refreshes"], int(name == "gram"))

    def test_odd_bucket_and_koleo_tail(self):
        dataset = SimpleNamespace(shapes=[(32, 32)] * 9,
                                  batch_sampler=lambda micro: [[0, 1, 2, 3], [4, 5, 6, 7], [8]])
        batches = dino.bucket_batch_order(dataset, 4, 1, 0, koleo=True)
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(9)))
        self.assertTrue(all(2 <= len(batch) <= 4 for batch in batches))
        self.assertEqual(dino.bucket_batch_order(dataset, 4, 2, 0, koleo=True), batches[:2])
        with self.assertRaisesRegex(ValueError, "offset"):
            dino.bucket_batch_order(dataset, 4, 2, 2, koleo=True)

    def test_dino_schedule_pilot_scaling_and_comparison(self):
        cfg = _small_dinov3_cfg()
        cfg["optimizer"].update(warmup_steps=1, freeze_last_steps=1)
        for physical, accum in ((16, 2), (4, 8)):
            pilot = pilots.dino_pilot_config(cfg, .001, physical, accum)
            info = dino.reference_lr_scaling_info(pilot)
            self.assertAlmostEqual(info["actual_scaled_lr"], .001 * math.sqrt(32 / 1024))
            opt = torch.optim.AdamW([{"params": [nn.Parameter(torch.ones(1))], "lr_multiplier": 1.,
                                      "wd_multiplier": 1., "last_layer": False},
                                     {"params": [nn.Parameter(torch.ones(1))], "lr_multiplier": .2,
                                      "wd_multiplier": 0., "last_layer": True}])
            for step in range(4):
                schedule = dino.schedules(pilot, step, 4)
                measured = pilots.dino_pilot_rates(opt, schedule, step, 1)
                self.assertEqual(measured["scheduled_lr"], schedule["lr"])
                self.assertEqual(measured["optimizer_group_lrs"], [pg["lr"] for pg in opt.param_groups])
                self.assertEqual(opt.param_groups[0]["lr"], schedule["lr"])
                self.assertEqual(opt.param_groups[1]["lr"], schedule["lr"] * .2 if step else 0.)
                if step == 1:
                    self.assertAlmostEqual(schedule["lr"], info["actual_scaled_lr"])
        cfg = revised_recipe(cfg, "dinov3")
        for total in (4, 3):
            endpoint = dino.schedules(cfg, total, total)
            self.assertEqual(endpoint, dino.schedules(cfg, total * 4, total))
            self.assertEqual(endpoint["momentum"], .9999)
            self.assertGreater(endpoint["lr"], 0)
            self.assertEqual(endpoint["weight_decay"], cfg["optimizer"]["final_weight_decay"])
        plan = pilots.dino_comparison_plan({"dinov3:ssl": 2800, "dinov3:gram": 1400}, validation_count=2800)
        self.assertFalse(plan["pilot_authorized"])
        for key, count in (("dinov3:ssl", 87), ("dinov3:gram", 43)):
            arms = plan["stages"][key]["arms"]
            self.assertEqual([arm["optimizer_updates"] for arm in arms], [count, count])
            self.assertEqual(arms[0]["effective_peak_lr"], arms[1]["effective_peak_lr"])

    def test_bounded_dino_arm_records_actual_schedule_and_discards_partial_updates(self):
        class Fixture(nn.Module):
            def __init__(self):
                super().__init__()
                self.student = nn.ModuleDict({"backbone": nn.Linear(1, 1)})
                self.student["backbone"].blocks = nn.ModuleList()
                self.teacher = {"backbone": None}

            def forward(self, *args, **kwargs):
                return {"total": self.student["backbone"](torch.ones(1, 1)).sum()}

            def update_teacher(self, momentum):
                pass

        class Rows:
            shared_epoch = SimpleNamespace(set=lambda n: None)

            def __len__(self):
                return 80

            def __getitem__(self, i):
                return {k: torch.ones(1, 3, 32, 32) for k in ("global", "local")}

        cfg = _small_dinov3_cfg()
        cfg["optimizer"].update(warmup_steps=0)
        spec = {**pilots.DEFAULT_PILOT_SPECS["dinov3:ssl"], "epochs": 1, "lr_mults": [1.]}
        evaluator = unittest.mock.Mock()
        evaluator.evaluate.return_value = {
            "validation_knn_balanced_accuracy": .5, "collapse_diagnostics": {"reference": {}, "validation": {}}}
        with (patch.object(pilots, "load_dinov3_config", return_value=cfg),
              patch.object(pilots, "make_dinov3_model", side_effect=lambda *a, **kw: Fixture()),
              patch.object(pilots, "PilotDinoSSLDataset", return_value=Rows()),
              patch.object(pilots, "DINOv3KNNEvaluator", return_value=evaluator),
              patch.object(pilots, "_dl_kwargs", return_value={"num_workers": 0}),
              patch.object(pilots, "_gpu_peak_and_rss", return_value=(0, 0)),
              patch.object(pilots, "_reset_gpu"), patch.object(torch.cuda, "reset_peak_memory_stats")):
            result = pilots._run_dinov3_stage("dinov3:ssl", spec, [], [], 2, self.root, unittest.mock.Mock(), CPU)
        for arm in result["koleo_ab"].values():
            self.assertEqual(arm["history"][0]["optimizer_updates"], 2)
            self.assertAlmostEqual(arm["effective_peak_lr"], .001 * math.sqrt(32 / 1024))
            for update in arm["history"][0]["lr_history"]:
                self.assertEqual(update["optimizer_group_lrs"][0], update["scheduled_lr"])
            self.assertEqual(arm["history"][0]["lr_history"][0]["scheduled_lr"], arm["effective_peak_lr"])

    def test_queue_order_digest_and_pause(self):
        q = train_queue.build_queue()
        hours = {arch: 1.0 for arch in q["approved_architecture_order"]}
        self.assertEqual(train_queue.order_by_duration(hours), sorted(hours))
        state = self.root / "queue.json"
        def pause(cmd):
            raise KeyboardInterrupt
        args = dict(state_path=state, run_dir=self.root / "runs", command_builder=lambda item: [], runner=pause)
        with self.assertRaises(KeyboardInterrupt):
            train_queue.execute_queue(q, **args)
        saved = json.loads(state.read_text())
        self.assertEqual(saved["runs"][q["ordered_experiment_ids"][0]]["status"], "PAUSED")
        changed = train_queue.build_queue(architecture_order=sorted(hours))
        with self.assertRaisesRegex(ValueError, "order"):
            train_queue.execute_queue(changed, **args)
        q["runs"][0], q["runs"][1] = q["runs"][1], q["runs"][0]
        with self.assertRaisesRegex(ValueError, "order"):
            train_queue.execute_queue(q, **args)
