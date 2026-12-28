"""Run with .venv/bin/python -m unittest discover -s web -p 'test_*.py' -v."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from scripts.prepare_reference_logos import prepare
from web import intake_translator as intake
from web import run_manager as manager
from web import server


SVG = b'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 2400">
<rect width="1200" height="1800" fill="blue"/></svg>'''
ADAPTER_META = dict(method="orpo_v2_balanced", rank=8, alpha=16, layer_start=24)


def make_draft(draft_id, album, references):
    return dict(draft_id=draft_id, event="Demo", album_dir=str(album),
                sponsors=[dict(name="AMD", aliases=["Advanced Micro Devices"], products=["Ryzen"], opt_out=False),
                          dict(name="SFU Club", aliases=[], products=[], opt_out=True)],
                host_names=["SFU"], event_facts=["  One stage. "], generic_ocr_stop=["HELLO", "hello", ""],
                project_mappings={"Team": "AMD"}, partner_display_mappings={}, event_stations=["Stage"],
                references=references)


def make_snapshot(root, weights=("model.safetensors",)):
    revision = root / "local-revision"
    revision.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json"):
        (revision / name).write_text("{}")
    if len(weights) > 1:
        (revision / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {str(i): name for i, name in enumerate(weights)},
        }))
    for name in weights:
        (revision / name).touch()
    return revision


class TranslationTests(unittest.TestCase):
    def test_parse_sponsor_text(self):
        text = """Our Sponsors:
        Platinum
        - Major League Hacking (MLH) — Gold
        • AMD (Silver Sponsor)
        * amd
        1. IBM
        ## Partners
        | Sponsor | Tier |
        | :--- | ---: |
        | **AWS** | In-Kind |
        | IBM | Gold |
        Tier,Name,Website
        Silver,"Widgets, Inc.",https://example.test
        Community
        RBC\tBronze
        n8n,EA,TD
        """
        parsed = TestClient(server.app).post("/api/intake/parse-text", json={"raw_text": text}).json()
        self.assertEqual(parsed["sponsors"],
                         ["Major League Hacking", "AMD", "IBM", "AWS", "Widgets, Inc.", "RBC", "n8n", "EA", "TD"])
        self.assertEqual(parsed["name_equivalents"], {"MLH": "Major League Hacking"})
        self.assertIn("Platinum", parsed["skipped_lines"])
        self.assertIn("* amd", parsed["skipped_lines"])

    def test_infer_sponsor_from_filename(self):
        for name in "AMD MLH EA SFU SFSS CDM T1 AWS IBM RBC TD HUION n8n".split():
            with self.subTest(name=name):
                self.assertEqual(intake.infer_sponsor_from_filename(name.lower() + "-logo_RGB.wht.svg"), name)
        self.assertEqual(intake.infer_sponsor_from_filename("XYZ_Red-Bull_full_stacked_highres.png"), "XYZ Red Bull")
        self.assertEqual(intake.infer_sponsor_from_filename("OpenAI-logo_blk.jpeg"), "OpenAI")

    def test_build_context_matches_pipeline(self):
        context = intake.build_context_json(make_draft("unused", "", []))
        compact = manager.stage2.compact_context(context)
        self.assertEqual(compact, dict(context, sponsors=["AMD", "SFU Club"]))
        self.assertEqual(context["generic_ocr_stop"], ["hello"])
        self.assertEqual(context["opt_out_sponsors"], ["SFU Club"])
        self.assertEqual(context["product_mappings"], {"Ryzen": "AMD"})
        self.assertEqual(context["name_equivalents"], {"Advanced Micro Devices": "AMD"})
        self.assertEqual(context["event_facts"], ["One stage."])
        self.assertNotIn("references", context)
        self.assertNotIn("generic_ocr_stop", intake.build_context_json({}))

    @patch.object(intake, "detect_low_power_mode", return_value=True)
    def test_lint_intake(self, _):
        album = Path(self.enterContext(TemporaryDirectory()))
        bad = intake.lint_intake(album / "missing", {}, [])
        self.assertFalse(bad["ready"])
        self.assertEqual({i["code"] for i in bad["issues"] if i["severity"] == "error"},
                         {"album_missing", "sponsors_missing", "references_missing"})
        ctx = intake.build_context_json(make_draft("", album, []))
        ctx["sponsors"].append({"name": "Demo Pizza"})
        refs = [dict(kind="booth", name="AMD")]
        self.assertFalse(intake.lint_intake(album, ctx, refs)["ready"])
        (album / "sub").mkdir()
        for name in ["1.JPG", "2.jpeg", "sub/3.HeIc", "sub/4.png", "5.webp", "ignored.txt"]:
            (album / name).touch()
        check = intake.lint_intake(album, ctx, refs)
        self.assertTrue(check["ready"])
        self.assertTrue(check["low_power_mode"])
        self.assertEqual(check["photo_count"], 5)
        self.assertEqual(check["estimated_minutes"], 1)  # 5 photos at 2.5 hours per 1,000 in Low Power Mode
        issues = {i["code"]: i for i in check["issues"]}
        self.assertEqual(issues["missing_logos"]["severity"], "info")
        self.assertIn("SFU Club", issues["host_collision"]["message"])
        self.assertIn("Demo Pizza", issues["product_mappings"]["message"])
        self.assertNotIn("AMD", issues["product_mappings"]["message"])
        self.assertIn("low_power_mode", issues)
        with TemporaryDirectory() as directory:
            for name in ("a.heif", "b.TIFF", "c.bmp"):
                (Path(directory) / name).touch()
            check = intake.lint_intake(directory, ctx, [*refs, dict(kind="headshot", name="Demo Pizza")])
            self.assertTrue(check["ready"])
            self.assertEqual(check["photo_count"], 3)
            messages = {i["code"]: i["message"] for i in check["issues"]}
            self.assertIn("Demo Pizza", messages["headshot_only"])
            self.assertNotIn("Demo Pizza", messages["missing_logos"])

    def test_lint_intake_vendor_term_guardrails(self):
        album = Path(self.enterContext(TemporaryDirectory()))
        (album / "photo.jpg").touch()
        long_note = "This sponsor gave away green cubes at the front desk"
        ctx = {
            "event": "Demo",
            "host_names": ["SFU Surge"],
            "sponsors": [
                {"name": "Acme", "aliases": ["AC", "SFU Surge"], "products": ["VIP", "kraft poke bowl", "shared merch"]},
                {"name": "Beta", "aliases": ["Acme", long_note], "products": ["Ryzen", "shared merch"]},
            ],
        }
        check = intake.lint_intake(album, ctx, [dict(kind="logo", name="Acme")])
        self.assertFalse(check["ready"])
        self.assertIn("reference_owner", {i["code"] for i in check["issues"] if i["severity"] == "error"})
        issues = {i["code"]: i["message"] for i in check["issues"] if i["severity"] == "warning"}
        self.assertIn("VIP", issues["generic_product_terms"])
        self.assertNotIn("kraft poke bowl", issues["generic_product_terms"])
        self.assertNotIn("Ryzen", issues["generic_product_terms"])
        for expected in ("shared merch", "Acme", "SFU Surge"):
            self.assertIn(expected, issues["term_collision"])
        self.assertIn(long_note, issues["long_vendor_terms"])
        self.assertTrue(intake.lint_intake(album, ctx, [dict(kind="logo", name="Beta")])["ready"])

    def test_legacy_path_relocation(self):
        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        repo = base / "repo"
        repo.mkdir()
        (repo / "photo.jpg").touch()
        outside = base / "outside.jpg"
        outside.touch()
        (repo / "escape.jpg").symlink_to(outside)
        legacy = Path("/legacy/kestrel-repo")
        with patch.object(manager, "REPO_ROOT", repo), patch.object(manager, "LEGACY_ROOT", legacy):
            self.assertEqual(manager.relocate_path(legacy / "photo.jpg"), repo / "photo.jpg")
            for path in [legacy, legacy / "missing.jpg", legacy / "escape.jpg", legacy / "../outside.jpg",
                         legacy.parent / "kestrel-repo2/photo.jpg", outside]:
                self.assertEqual(manager.relocate_path(path), path)


class StudioTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(TemporaryDirectory()))
        self.album = self.temp / "album"
        self.album.mkdir()
        self.photo = self.album / "example.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (80, 40), color="red").save(self.photo, exif=exif)
        self.enterContext(patch.multiple(manager, RUNS=self.temp / "runs", RESULTS=self.temp / "Results",
                                         THUMB_CACHE=self.temp / "thumbs", DIST=self.temp / "dist",
                                         SIGLIP_SNAPSHOTS=self.temp / "siglip", QWEN9B_SNAPSHOTS=self.temp / "9b",
                                         _catalog={}, _jobs={}))
        self.ps = self.enterContext(patch.object(manager.subprocess, "check_output", return_value=""))
        self.enterContext(patch.object(intake, "detect_low_power_mode", return_value=False))
        self.client = self.enterContext(TestClient(server.app))

    def upload(self, kind="logo", draft_id=None, image=SVG):
        draft_id = draft_id or self.client.post("/api/intake/draft").json()["draft_id"]
        result = self.client.post("/api/intake/upload-logos", data={"draft_id": draft_id, "kind": kind},
                                  files=[("files", ("amd-logo.svg", image, "image/svg+xml")),
                                         ("files", ("bad.png", b"bad", "image/png"))]).json()
        self.assertEqual(result["draft_id"], draft_id)
        self.assertEqual(len(result["errors"]), 1)
        self.assertEqual(len(result["assets"]), 1)
        asset, = result["assets"]
        self.assertEqual(asset["name"], "")
        self.assertEqual(asset["source_sha256"], hashlib.sha256(image).hexdigest())
        return make_draft(draft_id, self.album, [dict(asset, name="AMD")])

    def test_preflight_blocks_unresolvable_reference_owners_before_launch(self):
        draft = self.upload()
        for alias in ("AMD", "A.M.D."):
            draft["sponsors"][1]["aliases"] = [alias]
            check = self.client.post("/api/intake/lint", json={"draft": draft}).json()
            self.assertFalse(check["ready"])
            self.assertIn("reference_owner", {issue["code"] for issue in check["issues"]})
            self.assertEqual(self.client.post("/api/runs", json={"draft": draft}).status_code, 400)
        draft["sponsors"][1].update(name="A.M.D.", aliases=[])
        check = self.client.post("/api/intake/lint", json={"draft": draft}).json()
        self.assertIn("ambiguous_sponsors", {issue["code"] for issue in check["issues"]})

    def test_pick_folder_uses_prompt_argument_and_preserves_root(self):
        endpoint = "/api/system/pick-folder"
        prompt = '  Select\n"Album"\0' + "x" * 150
        with patch.object(manager.sys, "platform", "darwin"), patch.object(manager.subprocess, "run") as picker:
            picker.return_value = subprocess.CompletedProcess([], 0, stdout="/Users/me/My Photos/\n", stderr="")
            response = self.client.post(endpoint, json={"prompt": prompt})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"path": "/Users/me/My Photos", "cancelled": False})
            argv = picker.call_args.args[0]
            self.assertEqual(argv[:3], ["osascript", "-e",
                "on run argv\nPOSIX path of (choose folder with prompt (item 1 of argv))\nend run"])
            self.assertEqual(argv[3], "--")
            self.assertTrue(argv[4].startswith('Select "Album"'))
            self.assertTrue(argv[4].isprintable())
            self.assertEqual(len(argv[4]), 120)
            self.assertEqual(picker.call_args.kwargs, dict(shell=False, capture_output=True, text=True, timeout=120))
            picker.return_value = subprocess.CompletedProcess([], 0, stdout="/\n", stderr="")
            self.assertEqual(self.client.post(endpoint).json(), {"path": "/", "cancelled": False})
            self.assertEqual(picker.call_args.args[0][-1], "Select folder")
            self.client.post(endpoint, json={"prompt": "-e test"})
            self.assertEqual(picker.call_args.args[0][-2:], ["--", "-e test"])

    def test_pick_folder_cancel_and_unsupported_platform(self):
        endpoint = "/api/system/pick-folder"
        with patch.object(manager.sys, "platform", "darwin"), patch.object(manager.subprocess, "run") as picker:
            for error in ("User canceled.", "execution error (-128)"):
                picker.return_value = subprocess.CompletedProcess([], 1, stdout="", stderr=error)
                response = self.client.post(endpoint, json={})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), {"path": None, "cancelled": True})
        with patch.object(manager.sys, "platform", "linux"), patch.object(manager.subprocess, "run") as picker:
            self.assertEqual(self.client.post(endpoint).status_code, 501)
            picker.assert_not_called()

    def test_model_readiness_and_no_auto_9b_escalation(self):
        health = self.client.get("/api/health").json()
        self.assertFalse(health["siglip_available"])
        self.assertFalse(health["qwen9b_available"])
        old = make_snapshot(manager.SIGLIP_SNAPSHOTS)
        self.assertFalse(self.client.get("/api/health").json()["siglip_available"])
        old.rename(manager.SIGLIP_SNAPSHOTS / manager.presets.SIGLIP_REVISION)
        qwen = make_snapshot(manager.QWEN9B_SNAPSHOTS, ("part1.safetensors", "part2.safetensors"))
        health = self.client.get("/api/health").json()
        self.assertTrue(health["siglip_available"])
        self.assertTrue(health["qwen9b_available"])
        (qwen / "part2.safetensors").unlink()
        self.assertFalse(self.client.get("/api/health").json()["qwen9b_available"])

    def test_vendor_folder_has_no_request_or_file_count_limit(self):
        draft = self.client.post("/api/intake/draft").json()["draft_id"]
        files = [("files", (f"{i}.png", b"image")) for i in range(1001)]
        with (patch.object(manager, "MAX_REQUEST_BYTES", 1), patch.object(manager, "MAX_UPLOAD_BYTES", 1),
              patch.object(intake, "process_logo_upload", return_value={}) as save):
            result = self.client.post(manager.VENDOR_UPLOAD_PATH, files=files, data={"draft_id": draft, "kind": "logo"})
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(save.call_count, len(files))

    def test_vendor_upload_limits_apply_to_each_request_independently(self):
        data = {"draft_id": self.client.post("/api/intake/draft").json()["draft_id"], "kind": "logo"}
        files = [("files", ("amd.svg", SVG))]
        with patch.object(manager, "MAX_VENDOR_REQUEST_BYTES", 100):
            self.assertEqual(self.client.post(manager.VENDOR_UPLOAD_PATH, data=data, files=files).status_code, 413)
        with patch.object(manager, "MAX_VENDOR_FILES", 1):
            self.assertEqual(self.client.post(manager.VENDOR_UPLOAD_PATH, data=data, files=files * 2).status_code, 400)
            for _ in range(2):
                self.assertEqual(self.client.post(manager.VENDOR_UPLOAD_PATH, data=data, files=files).status_code, 200)

    def test_bulk_logo_text_is_optional_and_only_returns_one_to_three_clear_lines(self):
        draft = self.client.post("/api/intake/draft").json()["draft_id"]

        def upload(kind="logo", read_text="true"):
            response = self.client.post(manager.VENDOR_UPLOAD_PATH, files=[("files", ("unknown.svg", SVG))],
                                        data={"draft_id": draft, "kind": kind, "read_logo_text": read_text})
            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json()["errors"])
            return response.json()["assets"][0]

        with patch.object(manager, "_ocr_available", return_value=True), patch.object(server, "run_ocr") as ocr:
            self.assertNotIn("logo_text", upload("product"))
            self.assertNotIn("logo_text", upload(read_text="false"))
            ocr.assert_not_called()
            line = dict(text="Indomie", confidence=0.98)
            red = dict(text="Red", confidence=0.95)
            bull = dict(text="Bull", confidence=0.95)
            three = [dict(text="Major", confidence=0.92), dict(text="League", confidence=0.92),
                     dict(text="Hacking", confidence=0.92)]
            for lines, expected in (
                ([line], "Indomie"),
                ([red, bull], "Red Bull"),
                (three, "Major League Hacking"),
                ([], None),
                ([red, bull, red, bull], None),
                ([line, dict(line, confidence=0.35)], None),
                ([dict(text="   ", confidence=0.99)], None),
            ):
                ocr.return_value = {"images": [{"rotations": [{"rotation_clockwise": 0, "text": lines}]}]}
                self.assertEqual(upload().get("logo_text"), expected)
            ocr.side_effect = OSError("unavailable")
            with self.assertLogs(server.logger, level="WARNING"):
                self.assertNotIn("logo_text", upload())

    def test_vendor_upload_requires_a_valid_draft_kind_and_file(self):
        endpoint = manager.VENDOR_UPLOAD_PATH
        draft = self.client.post("/api/intake/draft").json()["draft_id"]
        valid = {"draft_id": draft, "kind": "logo"}
        files = [("files", ("logo.svg", SVG))]
        for body in (dict(valid, kind="invalid"), {"kind": "logo"}):
            self.assertEqual(self.client.post(endpoint, data=body, files=files).status_code, 422)
        self.assertEqual(self.client.post(endpoint, data=dict(valid, files="not an upload")).status_code, 422)
        self.assertEqual(self.client.post(endpoint, data=dict(valid, draft_id="../"), files=files).status_code, 404)

    def test_reference_dimensions_and_private_publication(self):
        draft = self.upload("headshot")
        path = Path(draft["references"][0]["file"])
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        endpoint = "/api/intake/upload-logos"
        def send():
            return self.client.post(endpoint, data={"draft_id": draft["draft_id"], "kind": "headshot"},
                                    files=[("files", ("amd-logo.svg", SVG))])
        with patch.object(intake, "MAX_PIXELS", 10):
            self.assertFalse(send().json()["assets"])
        path.write_bytes(b"keep me")
        self.assertFalse(send().json()["assets"])
        self.assertEqual(path.read_bytes(), b"keep me")
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_launch_requires_pinned_siglip_and_orpo(self):
        draft = self.upload()
        with (patch.object(manager, "_snapshot", return_value=self.temp), patch.object(manager, "OCR", Path(sys.executable)),
              patch.object(manager, "_adapter_available", return_value=False), patch.object(manager.subprocess, "Popen") as spawn):
            old = make_snapshot(manager.SIGLIP_SNAPSHOTS)
            self.assertEqual(self.client.post("/api/runs", json={"draft": draft}).status_code, 503)
            old.rename(manager.SIGLIP_SNAPSHOTS / manager.presets.SIGLIP_REVISION)
            self.assertEqual(self.client.post("/api/runs", json={"draft": draft}).status_code, 503)
            spawn.assert_not_called()

    def test_preset_estimates_and_low_power_mode(self):
        draft = self.upload()
        for n in range(99):
            (self.album / f"{n}.jpg").touch()
        endpoint = "/api/intake/lint"
        balanced = self.client.post(endpoint, json={"draft": draft}).json()
        self.assertEqual(balanced["photo_count"], 100)
        self.assertEqual(balanced["estimated_minutes"], 5)
        self.assertEqual(balanced["preset_rates_hours_per_1k"],
                         dict(balanced=0.9, high_recall=1.5))
        result = self.client.post(endpoint, json=dict(draft=draft, preset="high_recall")).json()
        self.assertEqual(result["estimated_minutes"], 9)
        request = dict(draft=draft, preset="high_recall")
        with patch.object(intake, "detect_low_power_mode", return_value=True):
            slow = self.client.post(endpoint, json=request).json()
        self.assertEqual(slow["estimated_minutes"], 22)
        self.assertEqual(slow["preset_rates_hours_per_1k"],
                         dict(balanced=2.25, high_recall=3.75))
        for invalid in ("fast_named", "other"):
            self.assertEqual(self.client.post(endpoint, json=dict(draft=draft, preset=invalid)).status_code, 422)

    def ready_models(self):
        make_snapshot(manager.SIGLIP_SNAPSHOTS).rename(manager.SIGLIP_SNAPSHOTS / manager.presets.SIGLIP_REVISION)
        self.enterContext(patch.object(manager, "_adapter_available", return_value=True))

    def launch_run(self, draft, **options):
        if not manager.SIGLIP_SNAPSHOTS.exists():
            self.ready_models()
        with (patch.object(manager, "_snapshot", return_value=self.temp / "model"),
              patch.object(manager, "OCR", Path(sys.executable)),
              patch.object(manager.subprocess, "Popen") as spawn):
            spawn.return_value.wait.return_value = 1
            spawn.return_value.pid = 123456
            spawn.return_value.poll.return_value = None
            result = self.client.post("/api/runs", json={"draft": draft, **options})
            self.assertEqual(result.status_code, 200, result.text)
            deadline = time.monotonic() + 3
            while manager._jobs and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertFalse(manager._jobs)
            root = manager.RUNS / result.json()["run_id"]
            self.assertEqual(json.loads((root / "run.json").read_text())["status"], "failed")
            return root, spawn.call_args.args[0]

    def test_launch_to_album_parser(self):
        with patch.object(sys, "path", [str(manager.REPO_ROOT / "scripts"), *sys.path]):
            from scripts import sponsor_album_pipeline as cli
            descriptors = self.client.get("/api/presets").json()
            self.assertEqual(descriptors, self.client.get("/api/health").json()["presets"])
            for preset in descriptors:
                for named in (False, True):
                    with self.subTest(preset=preset["id"], named=named):
                        draft = self.upload("booth" if named else "logo")
                        options = dict(preset=preset["id"], named_only=named)
                        if named:
                            options["enable_rep_face_rescue"] = False
                        _, argv = self.launch_run(draft, **options)
                        with patch.object(sys, "argv", argv[1:]), patch.object(cli, "pipeline") as launch:
                            cli.main()
                        args = launch.call_args.args[0]
                        self.assertEqual(args.named_only, named)
                        self.assertEqual(args.enable_rep_face_rescue, not named)
                        self.assertEqual(args.sponsor_yield, preset["sponsor_yield"])
                        self.assertEqual(args.shortlist_fraction, preset["shortlist_fraction"])
                        self.assertEqual(args.ready_head_percent or 0, round(100 * preset["ready_head_fraction"]))
                        self.assertEqual(args.no_adaptive_stop, not preset["adaptive_stop"])
                        self.assertEqual(args.recheck_deferred, preset["recheck_deferred"])
                        self.assertEqual(args.auto_rescue_fraction, preset["auto_rescue_fraction"])
                        self.assertEqual(args.max_unresolved_fraction, preset["max_unresolved_fraction"])
                        self.assertTrue(args.enum_escape)
                        self.assertTrue(args.lora_adapter)
                        self.assertFalse(args.product_check)
                        self.assertFalse(args.escalation_model)

    def test_multiple_logo_variants_for_one_vendor_reach_the_same_run_gallery(self):
        draft = self.upload()
        for color in (b"red", b"black", b"white", b"green"):
            variant = self.upload("logo", draft["draft_id"], image=SVG.replace(b"blue", color))
            draft["references"].extend(variant["references"])
        root, _ = self.launch_run(draft, preset="balanced")
        logos = json.loads((root / "gallery.json").read_text())["references"]
        self.assertEqual([(r["name"], r["kind"]) for r in logos], [("AMD", "logo")] * 5)
        self.assertEqual(len({r["sha256"] for r in logos}), 5)
        self.assertEqual([r["sha256"] for r in logos], [r["sha256"] for r in draft["references"]])

    def test_product_upload_requires_main_gallery_and_splits_at_launch(self):
        product_svg = SVG.replace(b"blue", b"purple")
        draft = self.upload("product", image=product_svg)
        product = draft["references"][0]
        self.assertEqual(product["kind"], "product")
        check = self.client.post("/api/intake/lint", json={"draft": draft}).json()
        self.assertFalse(check["ready"])
        self.assertIn("references_missing", {issue["code"] for issue in check["issues"]})
        self.assertEqual(self.client.post("/api/runs", json={"draft": draft}).status_code, 400)
        for kind in ("logo", "booth"):
            draft["references"].extend(self.upload(kind, draft["draft_id"])["references"])
        check = self.client.post("/api/intake/lint", json={"draft": draft}).json()
        self.assertTrue(check["ready"], check)
        info = next(i for i in check["issues"] if i["code"] == "product_references")
        self.assertEqual(info["severity"], "info")
        self.assertIn("1", info["message"])
        root, args = self.launch_run(draft, preset="balanced")
        gallery = json.loads((root / "gallery.json").read_text())
        self.assertEqual([r["kind"] for r in gallery["references"]], ["logo", "booth"])
        product_file = root / "product-gallery.json"
        self.assertEqual(args[args.index("--product-gallery") + 1], str(product_file))
        entry, = json.loads(product_file.read_text())["references"]
        self.assertEqual(entry["kind"], "product")
        self.assertTrue(entry["visually_verified"])
        self.assertFalse(Path(entry["file"]).is_absolute())
        self.assertEqual((root / entry["file"]).resolve(strict=True), Path(product["file"]))
        self.assertEqual(entry["sha256"], product["sha256"])
        self.assertEqual(entry["source_sha256"], hashlib.sha256(product_svg).hexdigest())
        self.assertTrue(all("visually_verified" not in r for r in gallery["references"]))

    def test_headshot_upload_stays_out_of_stage1_gallery_and_wires_rep_headshots(self):
        draft = self.upload(kind="logo")
        draft["references"].extend(self.upload("headshot", draft["draft_id"])["references"])
        check = self.client.post("/api/intake/lint", json={"draft": draft}).json()
        self.assertTrue(check["ready"], check)
        info = next(i for i in check["issues"] if i["code"] == "headshot_references")
        self.assertEqual(info["severity"], "info")
        root, argv = self.launch_run(draft, preset="balanced", enable_rep_face_rescue=False)
        gallery = json.loads((root / "gallery.json").read_text())
        self.assertEqual([r["kind"] for r in gallery["references"]], ["logo"])
        hs_json = json.loads((root / "rep-headshots.json").read_text())
        self.assertEqual(len(hs_json["headshots"]), 1)
        asset = Path(hs_json["headshots"][0]["file"])
        self.assertTrue(asset.is_relative_to(root.resolve()))
        bindings = json.loads((root / "run.json").read_text())["bindings"]
        for path in (asset, root.resolve() / "rep-headshots.json"):
            self.assertEqual(bindings[str(path)], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertIn("--rep-headshots", argv)
        self.assertIn("--enable-rep-face-rescue", argv)

    def fixture(self):
        root = manager.RUNS / "demo" / "output" / "stage2-attribution"
        root.mkdir(parents=True)
        (root.parent.parent / "run.json").write_text('{"status":"complete"}')
        data = dict(schema="surge-stage2-attribution/v1", event="Demo", album_size=4, shortlist_count=3,
                    fusion_mode="meta", meta_model_name="test", meta_thresholds=dict(t_auto=.73, t_review=.22),
                    auto_attributed=[], needs_review=[], rejected=[], invalid=[])
        for pid, tier in (("a", "auto_attributed"), ("b", "needs_review"), ("c", "needs_review"), ("d", "rejected")):
            row = dict(id=pid, tier=tier, route="sponsor", file=str(self.photo), folder="First",
                       primary_sponsors=["First", "Second"])
            if tier == "needs_review":
                row.update(review_stack_id="stack_01", review_stack_representative=pid == "b")
            data[tier].append(row)
        path = root / manager.MANIFEST
        path.write_text(json.dumps(data))
        return path

    def test_result_ids_are_stable_across_discovery_order(self):
        def add_result(parent):
            directory = manager.RESULTS / parent / "Same Name"
            directory.mkdir(parents=True)
            path = directory / manager.MANIFEST
            path.write_text(json.dumps(dict(event=parent, auto_attributed=[], needs_review=[], rejected=[])))
            return str(path)

        first = add_result("z/experiment")
        original = self.client.get("/api/runs").json()[0]["run_id"]
        self.assertRegex(original, r"^[a-z0-9_-]+-[a-f0-9]{8,16}$")
        second = add_result("a/experiment")
        runs = self.client.get("/api/runs").json()
        by_path = {r["manifest_path"]: r["run_id"] for r in runs}
        self.assertEqual(by_path[first], original)
        self.assertNotEqual(by_path[second], original)
        self.assertEqual(self.client.get(f"/api/runs/{original}/manifest").json()["event"], "z/experiment")

    def test_display_label_keeps_event_and_folder_without_internal_id(self):
        results = manager.RESULTS / "experiments"
        for event, folder in (("StormHacks 2024", "full-2024-orpo-v2-a05-jf-s3"),
                              ("Event", "full-2026-orpo-v2-a05-jf"), ("", "no-event")):
            root = results / folder
            root.mkdir(parents=True)
            (root / manager.MANIFEST).write_text(json.dumps({"event": event, "auto_attributed": []}))
        managed = manager.RUNS / "demo-club-a0b1c2d3e4f5"
        managed.mkdir(parents=True)
        (managed / "run.json").write_text('{"event":"Demo","status":"idle"}')
        summaries = self.client.get("/api/runs").json()
        self.assertEqual(len(summaries), 4)
        for summary in summaries:
            name = Path(summary["manifest_path"]).parent.name
            if summary["source"] == "managed":
                expected = "Demo · demo-club"
            else:
                expected = "StormHacks 2024 · " + name if "2024" in name else name
            self.assertEqual(summary["display_label"], expected)
            detail = self.client.get("/api/runs/" + summary["run_id"]).json()
            self.assertEqual(detail["display_label"], expected)

    def test_corrupt_manifest_is_isolated_in_list_detail_and_terminal_stream(self):
        self.fixture()
        broken = manager.RUNS / "broken"
        broken.mkdir()
        url = "/api/runs/broken"
        for content in ('{"event":', 'null', '{"needs_review":[{}]}'):
            with self.subTest(content=content):
                (broken / manager.MANIFEST).write_text(content)
                runs = {r["run_id"]: r for r in self.client.get("/api/runs").json()}
                self.assertTrue(runs["demo"]["has_manifest"])
                self.assertFalse(runs["broken"]["has_manifest"])
                self.assertFalse(self.client.get(url).json()["has_manifest"])
                event = self.client.get(url + "/stream")
                self.assertEqual(event.status_code, 200)
                self.assertFalse(json.loads(event.text.removeprefix("data: "))["has_manifest"])
                self.assertEqual(self.client.get(url + "/manifest").status_code, 409)

    def test_whitespace_only_event_or_sponsor_blocks_lint_and_launch(self):
        draft = self.upload()
        for change in (dict(event=" \t "), dict(sponsors=[*draft["sponsors"], dict(draft["sponsors"][0], name="  ")])):
            with self.subTest(change=change):
                invalid = dict(draft, **change)
                check = self.client.post("/api/intake/lint", json={"draft": invalid}).json()
                self.assertFalse(check["ready"])
                with patch.object(manager.subprocess, "Popen") as spawn:
                    launch = self.client.post("/api/runs", json={"draft": invalid, "preset": "balanced"})
                    self.assertEqual(launch.status_code, 400)
                    spawn.assert_not_called()

    def test_svg_upload_preview_sha_and_lint(self):
        draft = self.upload()
        asset = draft["references"][0]
        self.assertEqual(asset["name"], "AMD")
        self.assertEqual(asset["kind"], "logo")
        png = self.client.get(asset["preview_url"])
        self.assertEqual(png.headers["content-type"], "image/png")
        self.assertEqual(asset["sha256"], hashlib.sha256(png.content).hexdigest())
        self.assertEqual(Path(asset["file"]).read_bytes(), png.content)
        with Image.open(BytesIO(png.content)) as image:
            self.assertEqual(image.size, (512, 1024))
        check = self.client.post("/api/intake/lint", json={"draft": draft}).json()
        self.assertTrue(check["ready"], check)
        self.assertEqual(check["context_preview"], intake.build_context_json(draft))
        draft["references"][0]["file"] = str(self.photo)
        self.assertFalse(self.client.post("/api/intake/lint", json={"draft": draft}).json()["ready"])
        self.assertEqual(self.client.get(asset["preview_url"].rsplit("/", 1)[0] + "/unknown.png").status_code, 404)
        self.assertEqual(self.client.get("/api/runs").json(), [])

    def test_heif_references_are_downscaled_before_storage(self):
        data = BytesIO()
        with Image.new("RGB", (4608, 144), "blue") as image:
            image.save(data, format="HEIF")
        draft = self.client.post("/api/intake/draft").json()["draft_id"]
        response = self.client.post("/api/intake/upload-logos", data={"draft_id": draft, "kind": "logo"},
                                    files=[("files", (name, data.getvalue())) for name in ("a.heic", "b.heif")])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["errors"], [])
        self.assertEqual(len(response.json()["assets"]), 2)
        for asset in response.json()["assets"]:
            with Image.open(asset["file"]) as preview:
                self.assertEqual(preview.size, (4096, 128))

    def test_media_allowlist_and_orientation(self):
        self.fixture()
        for endpoint in ("/api/media/thumb", "/api/media/full"):
            for run, pid in [("missing", "a"), ("demo", "unknown"), ("demo", "../a"),
                             ("../demo", "a"), ("demo", str(self.photo))]:
                resp = self.client.get(endpoint, params=dict(run_id=run, photo_id=pid))
                self.assertEqual(resp.status_code, 404)
        url = "/api/media/thumb?run_id=demo&photo_id=a&size=16"
        first = self.client.get(url)
        self.assertEqual(first.headers["content-type"], "image/jpeg")
        with Image.open(BytesIO(first.content)) as image:
            self.assertEqual(image.size, (8, 16))
        with patch.object(server.Image, "open", side_effect=AssertionError("Thumbnail cache missed")):
            self.assertEqual(self.client.get(url).content, first.content)
        self.assertEqual(self.client.get("/api/media/full?run_id=demo&photo_id=a").content, self.photo.read_bytes())

    def test_replaced_photo_symlink_is_rejected_even_with_cached_thumb(self):
        self.fixture()
        params = dict(run_id="demo", photo_id="a")
        thumb = "/api/media/thumb"
        self.assertEqual(self.client.get(thumb, params=params).status_code, 200)
        replacement = self.temp / "other.jpg"
        Image.new("RGB", (8, 8), "blue").save(replacement)
        self.photo.unlink()
        self.photo.symlink_to(replacement)
        for endpoint in (thumb, "/api/media/full"):
            self.assertEqual(self.client.get(endpoint, params=params).status_code, 404)
        self.assertFalse(self.client.get("/api/runs/demo/manifest").json()["items"][0]["file_exists"])
        target = self.temp / "out"
        request = dict(export_dir=str(target), link_mode="symlink", include_needs_review=False)
        self.assertEqual(self.client.post("/api/runs/demo/export", json=request).status_code, 404)
        self.assertFalse(target.exists())

    def test_opt_out_blocks_options_overrides_and_export(self):
        manifest = self.fixture()
        root = manager.RUNS / "demo"
        (root / "context.json").write_text(json.dumps({
            "sponsors": [{"name": "First"}, {"name": "Second"}, {"name": "Private"}],
            "opt_out_sponsors": ["Second", "Private"], "name_equivalents": {"PVT": "Private"},
        }))
        manifest.with_name("config.json").write_text(json.dumps({
            "compact_context": {"sponsors": ["First", "Second", "Private", "Old"], "opt_out_sponsors": ["Old"]},
        }))
        url = "/api/runs/demo"
        self.assertEqual(self.client.get(url + "/manifest").json()["sponsors"], ["First"])
        for folder in ("  pRivate ", "Second", "Old", "PVT"):
            with self.subTest(folder=folder):
                edit = dict(decision="approved", folder=folder)
                self.assertEqual(self.client.put(url + "/overrides/d", json=edit).status_code, 400)
                batch = dict(edit, photo_ids=["a", "b"])
                self.assertEqual(self.client.post(url + "/overrides/batch", json=batch).status_code, 400)
        # A plain approval inherits both primary sponsors, including the opted-out second one.
        self.assertEqual(self.client.put(url + "/overrides/a", json={"decision": "approved"}).status_code, 400)
        self.assertFalse(manifest.with_name(manager.OVERRIDES).exists())
        target = self.temp / "out"
        request = dict(export_dir=str(target), link_mode="symlink", include_needs_review=False)
        self.assertEqual(self.client.post(url + "/export", json=request).status_code, 400)
        self.assertFalse(target.exists())
        edit = dict(decision="approved", folder="First")
        self.assertEqual(self.client.put(url + "/overrides/a", json=edit).status_code, 200)
        # The event context can change after triage.
        (root / "context.json").write_text('{"opt_out_sponsors":["First"]}')
        self.assertEqual(self.client.post(url + "/export", json=request).status_code, 400)
        self.assertFalse(target.exists())

    def test_approval_and_batch_are_atomic(self):
        path = self.fixture()
        before = path.read_bytes()
        override = path.with_name(manager.OVERRIDES)
        url = "/api/runs/demo"
        self.assertEqual(self.client.get(url + "/manifest").json()["stack_sizes"], {"stack_01": 2})
        with patch.object(manager.os, "replace", wraps=manager.os.replace) as replace:
            saved = self.client.put(url + "/overrides/d", json={"decision": "approved", "folder": "New",
                                                               "note": "Checked"}).json()
            self.assertEqual(replace.call_args.args[1], override)
        self.assertEqual(saved["photo_id"], "d")
        self.assertEqual(saved["override"]["note"], "Checked")
        batch = url + "/overrides/batch"
        self.assertEqual(self.client.post(batch, json=dict(photo_ids=["b", "bad"], decision="rejected")).status_code, 404)
        self.assertNotIn("b", json.loads(override.read_text())["overrides"])
        response = self.client.post(batch, json=dict(photo_ids=["b", "c"], decision="rejected"))
        self.assertEqual(response.json(), {"updated": 2})
        disk = json.loads(override.read_text())
        self.assertEqual(disk["schema"], "surge-triage-overrides/v1")
        self.assertEqual(disk["overrides"]["d"], saved["override"])
        manifest = self.client.get(url + "/manifest").json()
        self.assertEqual(manifest["counts"], dict(auto_attributed=2, needs_review=0, approved=1, rejected=2, total=4))
        self.assertEqual(manifest["needs_review_unique_stacks"], 0)
        self.assertEqual(manifest["items"][-1]["effective_sponsors"], ["New"])
        self.assertEqual(manifest["items"][-1]["tier"], "rejected")
        self.assertEqual(self.client.get(url).json()["review_count"], 0)
        self.assertEqual(path.read_bytes(), before)

    def takedown_session(self, decisions, *, status="complete", source_kind="run", run_id="demo"):
        root, session = server.takedown.new_session(manager.RUNS, "Pat")
        photos = {pid: dict(file=str(self.photo.resolve()), sha256=hashlib.sha256(self.photo.read_bytes()).hexdigest())
                  for pid in decisions}
        session.update(source_kind=source_kind, run_id=run_id, status=status, _photos=photos,
                       references=[dict(ref_id=str(i), filename=f"{i}.jpg", faces=[]) for i in range(2)],
                       matches=[dict(photo_id=pid, decision=decision) for pid, decision in decisions.items()])
        manager._write_json(root / "session.json", session)
        return root / "session.json"

    def test_export_readiness_uses_effective_folders_and_tiers(self):
        path = self.fixture()
        path.with_name("config.json").write_text(json.dumps({"compact_context": {"sponsors": ["First", "Zulu"]}}))
        path.with_name("context.json").write_text(json.dumps({"sponsors": [{"name": "acme"}]}))
        url = "/api/runs/demo"
        self.client.put(url + "/overrides/a", json=dict(decision="needs_review", folder="Every sponsor"))
        self.client.put(url + "/overrides/b", json=dict(decision="approved", folder="Beta"))
        response = self.client.get(url + "/export-readiness")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), dict(
            run_id="demo", missing_count=4, ready_count=1, review_count=2, held_ready=0, held_review=0,
            coverage=[
                dict(sponsor="acme", approved=0, pending=0, rejected=0, total=0, missing=True),
                dict(sponsor="First", approved=0, pending=1, rejected=1, total=2, missing=True),
                dict(sponsor="Second", approved=0, pending=1, rejected=1, total=2, missing=True),
                dict(sponsor="Zulu", approved=0, pending=0, rejected=0, total=0, missing=True),
                dict(sponsor="Beta", approved=1, pending=0, rejected=0, total=1, missing=False),
                dict(sponsor="Every sponsor", approved=0, pending=1, rejected=0, total=1, missing=False),
            ],
            privacy=dict(sessions=0, confirmed_excluded=0, unresolved_candidates=0,
                         applied_excluded_photo_ids=[], flagged_unapplied_photo_ids=[], unreadable_sessions=0,
                         unresolved_photo_ids=[], unprocessed_people=0),
        ))

    def test_brand_warnings_are_individually_visible_without_rerouting(self):
        path = self.fixture()
        data = json.loads(path.read_text())
        warning = dict(reason="mark_and_code", disputed_owner="Second", possible_brand="ABC", code="MODEL123")
        data["needs_review"][0]["product_warning"] = warning
        data["needs_review"][1]["product_warning"] = dict(warning, reason="same_code_only")
        path.write_text(json.dumps(data))
        manifest = self.client.get("/api/runs/demo/manifest").json()
        self.assertEqual(manifest["needs_review_unique_stacks"], 2)
        self.assertEqual(manifest["stack_sizes"], {})
        self.assertIsNone(manifest["items"][0]["product_warning"])
        self.assertEqual(manifest["items"][1]["product_warning"], warning)
        self.assertEqual(manifest["items"][2]["product_warning"]["reason"], "same_code_only")
        self.assertEqual(self.export().status_code, 200)
        exported = json.loads((self.temp / "export/manifest.json").read_text())
        self.assertEqual(exported["needs_review_unique_stacks"], 2)
        self.assertTrue(all(row["review_stack_id"] is None for row in exported["needs_review"]))
        for item in manifest["items"][1:3]:
            self.assertIsNone(item["review_stack_id"])
            self.assertEqual(item["effective_tier"], "needs_review")
            self.assertEqual(item["effective_sponsors"], ["First", "Second"])

    def test_equal_named_sponsors_survive_approval_and_single_vendor_override(self):
        path = self.fixture()
        data = json.loads(path.read_text())
        data["needs_review"][0].update(primary_scores={"First": .48, "Second": .48})
        data["needs_review"][1].update(folder="Every sponsor", route="every_sponsor", primary_sponsors=[])
        path.write_text(json.dumps(data))
        api = "/api/runs/demo"
        manifest = self.client.get(api + "/manifest").json()
        self.assertEqual(manifest["counts"]["total"], 4)
        self.assertEqual(manifest["items"][1]["primary_scores"], {"First": .48, "Second": .48})
        for name, expected in ((None, {"First": 2, "Second": 2}), ("First", {"First": 2, "Second": 1})):
            res = self.client.put(api + "/overrides/b", json={"decision": "approved", "folder": name})
            self.assertEqual(res.status_code, 200, res.text)
            dest = self.temp / ("export-" + str(name))
            out = self.client.post(api + "/export", json=dict(export_dir=str(dest), link_mode="symlink",
                                                              include_needs_review=True))
            self.assertEqual(out.status_code, 200, out.text)
            exported = json.loads((dest / "manifest.json").read_text())
            self.assertEqual(exported["folder_counts"]["auto_attributed"], expected)
            self.assertEqual(exported["folder_counts"]["needs_review"], {"Every sponsor": 1})
            self.assertEqual(out.json()["auto_count"], 2)
            self.assertEqual(out.json()["links_created"], sum(expected.values()) + 1)
            coverage = self.client.get(api + "/export-readiness").json()["coverage"]
            self.assertEqual({r["sponsor"]: r["approved"] for r in coverage if r["approved"]}, expected)

    def test_export_readiness_deduplicates_run_takedowns_without_changing_sessions(self):
        self.fixture()
        url = "/api/runs/demo"
        for pid, note in (("a", "Photo release takedown"), ("d", "Photo release takedown (Pat)"),
                          ("b", "Out of focus")):
            self.client.put(url + "/overrides/" + pid, json=dict(decision="rejected", note=note))
        # Older runs recorded takedowns only as override notes.
        path = manager.RUNS / "demo/output/stage2-attribution" / manager.OVERRIDES
        legacy = json.loads(path.read_text())
        legacy.pop("applied_excluded_photo_ids")
        path.write_text(json.dumps(legacy))
        privacy = self.client.get(url + "/export-readiness").json()["privacy"]
        self.assertEqual(privacy["confirmed_excluded"], 2)
        self.takedown_session({"a": "flagged", "c": "pending", "b": "pending"})
        self.takedown_session({"a": "flagged", "b": "pending", "c": "flagged", "d": "dismissed"})
        self.takedown_session({}, status="failed")
        scanning = self.takedown_session({}, status="scanning")
        before = scanning.read_bytes()
        self.takedown_session({"d": "pending"}, run_id="other")
        self.takedown_session({"b": "flagged"}, source_kind="album")
        response = self.client.get(url + "/export-readiness")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["privacy"], dict(
            sessions=4, confirmed_excluded=2, unresolved_candidates=1, unreadable_sessions=0,
            applied_excluded_photo_ids=["a", "d"], flagged_unapplied_photo_ids=["c"],
            unresolved_photo_ids=["b"], unprocessed_people=2,
        ))
        self.assertEqual(scanning.read_bytes(), before)

    def test_coverage_csv_download(self):
        path = self.fixture()
        path.with_name("context.json").write_text(json.dumps({"sponsors": ['Café, "Inc."', "Every sponsor"]}))
        response = self.client.get("/api/runs/demo/coverage.csv")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["content-type"], "text/csv; charset=utf-8")
        self.assertEqual(response.headers["content-disposition"], 'attachment; filename="kestrel-coverage-demo.csv"')
        self.assertEqual(response.text, 'Sponsor,Approved,Pending,Rejected,Total,Status\r\n'
                                        '"Café, ""Inc.""",0,0,0,0,missing\r\n'
                                        'Every sponsor,0,0,0,0,shared\r\n'
                                        'First,1,2,1,4,ok\r\n'
                                        'Second,1,2,1,4,ok\r\n')

    def test_export_holds_only_unresolved_photos_otherwise_included(self):
        self.fixture()
        self.takedown_session({"a": "pending", "b": "pending", "c": "dismissed", "d": "pending"})
        self.takedown_session({"a": "pending"})
        self.takedown_session({"c": "pending"}, run_id="other")
        for hold, include, held, expected in ((False, True, 0, ["a", "b", "c"]),
                                               (True, True, 2, ["c"]), (True, False, 1, [])):
            with self.subTest(hold=hold, include=include):
                dest = self.temp / f"export-{hold}-{include}"
                request = dict(export_dir=str(dest), link_mode="symlink", include_needs_review=include)
                request["hold_unresolved_takedowns"] = hold
                response = self.client.post("/api/runs/demo/export", json=request)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["held_unresolved"], held)
                exported = json.loads((dest / "manifest.json").read_text())
                photos = exported["auto_attributed"] + exported["needs_review"]
                self.assertEqual([row["id"] for row in photos], expected)
                self.assertEqual(response.json()["links_created"], 2 * len(expected))

    def export(self, name="export", **options):
        request = dict(export_dir=str(self.temp / name), link_mode="symlink", include_needs_review=True)
        return self.client.post("/api/runs/demo/export", json={**request, **options})

    def test_flagged_ready_never_exports_even_without_pending_holds(self):
        self.fixture()
        self.takedown_session({"a": "flagged", "b": "pending"})
        readiness = self.client.get("/api/runs/demo/export-readiness").json()
        self.assertEqual(readiness["privacy"]["flagged_unapplied_photo_ids"], ["a"])
        self.assertEqual(readiness["ready_count"], 0)
        self.assertTrue(all(item["missing"] for item in readiness["coverage"]))
        for hold in (True, False):
            result = self.export(str(hold), hold_unresolved_takedowns=hold)
            self.assertEqual(result.status_code, 200, result.text)
            data = json.loads((self.temp / str(hold) / "manifest.json").read_text())
            self.assertEqual(data["auto_attributed"], [])
            self.assertEqual(len(data["needs_review"]), 1 if hold else 2)

    def test_applied_takedown_survives_edited_note_and_deleted_session(self):
        self.fixture()
        path = self.takedown_session({"a": "flagged"})
        url = f"/api/takedown/sessions/{path.parent.name}"
        applied = self.client.post(url + "/actions/apply", json={"mode": "exclude_from_run"})
        self.assertEqual(applied.status_code, 200, applied.text)
        self.assertEqual(self.client.delete(url).status_code, 200)
        self.client.put("/api/runs/demo/overrides/a", json=dict(decision="approved", note="Updated"))
        privacy = self.client.get("/api/runs/demo/export-readiness").json()["privacy"]
        self.assertEqual(privacy["applied_excluded_photo_ids"], ["a"])
        self.assertEqual(privacy["flagged_unapplied_photo_ids"], [])
        self.assertEqual(self.export(hold_unresolved_takedowns=False).json()["auto_count"], 0)

    def test_unresolved_buckets_are_not_missing_sponsors(self):
        path = self.fixture()
        data = json.loads(path.read_text())
        data["needs_review"][0].update(folder="Company unresolved", primary_sponsors=[], route="uncertain")
        path.write_text(json.dumps(data))
        readiness = self.client.get("/api/runs/demo/export-readiness").json()
        self.assertEqual(readiness["missing_count"], 0)

    def test_unreadable_session_blocks_publication(self):
        self.fixture()
        path = self.takedown_session({"a": "flagged"})
        for content in ("{", '{"session_id": "bad"}'):
            path.write_text(content)
            privacy = self.client.get("/api/runs/demo/export-readiness").json()["privacy"]
            self.assertEqual(privacy["unreadable_sessions"], 1)
            self.assertEqual(self.export().status_code, 409)
            self.assertFalse((self.temp / "export").exists())
        self.assertEqual(self.export(ignore_unreadable_sessions=True).status_code, 200)

    def test_takedown_or_override_during_staging_discards_export(self):
        self.fixture()
        path = self.takedown_session({"a": "pending"})
        sid = path.parent.name
        original = manager.stage2.export_symlink_folders
        for endpoint, decision in ((f"/api/takedown/sessions/{sid}/matches/a", "flagged"),
                                   ("/api/runs/demo/overrides/b", "rejected")):
            def stage(*args, **kwargs):
                result = original(*args, **kwargs)
                response = self.client.put(endpoint, json={"decision": decision})
                self.assertEqual(response.status_code, 200, response.text)
                return result

            with patch.object(manager.stage2, "export_symlink_folders", side_effect=stage):
                result = self.export(hold_unresolved_takedowns=False)
            self.assertEqual(result.status_code, 409, result.text)
            self.assertFalse((self.temp / "export").exists())
            self.assertFalse(list(self.temp.glob(".surge-export-*")))

    def test_export_requires_managed_completion_and_available_original(self):
        path = self.fixture()
        for status in ("idle", "failed", "cancelled"):
            (manager.RUNS / "demo/run.json").write_text(json.dumps(dict(status=status)))
            self.assertEqual(self.export().status_code, 409)
        (manager.RUNS / "demo/run.json").write_text('{"status":"complete"}')
        self.photo.unlink()
        self.assertEqual(self.export().status_code, 400)
        self.assertFalse((self.temp / "export").exists())
        self.photo.write_bytes(b"restored")
        historical = manager.RESULTS / "old"
        historical.mkdir(parents=True)
        (historical / manager.MANIFEST).write_bytes(path.read_bytes())
        rid = next(r["run_id"] for r in self.client.get("/api/runs").json() if r["source"] == "results")
        result = self.client.post(f"/api/runs/{rid}/export", json=dict(
            export_dir=str(self.temp / "historic"), link_mode="symlink", include_needs_review=False))
        self.assertEqual(result.status_code, 200, result.text)

    def test_sanitized_collision_fails_before_staging(self):
        path = self.fixture()
        data = json.loads(path.read_text())
        data["auto_attributed"][0].update(folder="A:B", primary_sponsors=["A:B", "A?B"])
        path.write_text(json.dumps(data))
        with patch.object(manager.stage2, "export_symlink_folders") as stage:
            self.assertEqual(self.export().status_code, 409)
            stage.assert_not_called()

    def test_transaction_keeps_distinct_frame_notes_and_rejects_partial_patch(self):
        path = self.fixture().with_name(manager.OVERRIDES)
        url = "/api/runs/demo/overrides/"
        patches = []
        for pid, note in (("b", "Organizer"), ("c", "Photo release takedown (Pat)")):
            self.client.put(url + pid, json=dict(decision="needs_review", note=note))
            patches.append(dict(photo_id=pid, decision="approved", note=note, folder="New"))
        before = path.read_bytes()
        for invalid in (dict(patches[0], photo_id="unknown"), patches[0], dict(patches[1], folder="../")):
            response = self.client.post(url + "transaction", json=dict(patches=[patches[0], invalid]))
            self.assertGreaterEqual(response.status_code, 400)
            self.assertEqual(path.read_bytes(), before)
        with patch.object(manager, "_write_json", wraps=manager._write_json) as write:
            response = self.client.post(url + "transaction", json=dict(patches=patches))
            write.assert_called_once()
        edits = response.json()["overrides"]
        self.assertEqual(edits, json.loads(path.read_text())["overrides"])
        for patch_item in patches:
            edit = edits[patch_item["photo_id"]]
            self.assertEqual((edit["folder"], edit["note"]), ("New", patch_item["note"]))

    def test_evidence_is_validated_before_rendering(self):
        path = self.fixture()
        data = json.loads(path.read_text())
        for key, value in (("also_check", [dict(sponsor="X", z="bad")]), ("primary_scores", {"X": True}),
                           ("product_warning", {"reason": "invalid"}), ("meta_prob", float("nan"))):
            data["auto_attributed"][0][key] = value
            path.write_text(json.dumps(data))
            self.assertEqual(self.client.get("/api/runs/demo/manifest").status_code, 409)
            del data["auto_attributed"][0][key]
        data["auto_attributed"][0].update(meta_source="recheck_review", route="future",
            review_evidence=dict(product=dict(z_score=5.5, sponsor="First", matching_crops=3)))
        path.write_text(json.dumps(data))
        item = self.client.get("/api/runs/demo/manifest").json()["items"][0]
        self.assertEqual(item["product_match_z"], 5.5)
        self.assertEqual(item["route"], "unknown")

    def test_export_merges_relocated_paths_and_filters_tiers(self):
        path = self.fixture()
        data = json.loads(path.read_text())
        legacy = Path("/legacy/kestrel-repo")
        data["auto_attributed"][0]["file"] = str(legacy / "album/example.jpg")
        path.write_text(json.dumps(data))
        before = path.read_bytes()
        photo_before = self.photo.read_bytes()
        url = "/api/runs/demo"
        self.client.put(url + "/overrides/a", json={"decision": "approved", "folder": "New"})
        self.client.put(url + "/overrides/b", json={"decision": "rejected"})
        with patch.object(manager, "REPO_ROOT", self.temp), patch.object(manager, "LEGACY_ROOT", legacy):
            for include in (False, True):
                dest = self.temp / f"export-{include}"
                request = dict(export_dir=str(dest), link_mode="symlink", include_needs_review=include)
                out = self.client.post(url + "/export", json=request)
                self.assertEqual(out.status_code, 200, out.text)
                self.assertEqual(out.json(), dict(export_dir=str(dest.resolve()), link_mode="symlink",
                                                  auto_count=1, review_count=int(include), held_unresolved=0,
                                                  links_created=3 if include else 1))
                self.assertEqual(self.client.post(url + "/export", json=request).status_code, 400)
                self.assertEqual([p.name for p in (dest / "auto_attributed").iterdir()], ["New"])
                links = list(dest.rglob("*.jpg"))
                self.assertEqual(len(links), out.json()["links_created"])
                self.assertTrue(all(p.is_symlink() and p.resolve() == self.photo.resolve() for p in links))
                exported = json.loads((dest / "manifest.json").read_text())
                self.assertEqual(exported["auto_attributed"][0]["file"], str(self.photo.resolve()))
                self.assertEqual(exported["rejected"], [])
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.photo.read_bytes(), photo_before)

    def test_staged_export_cleans_partial_output_and_reports_clone_fallback(self):
        self.fixture()
        target = self.temp / "out"
        url = "/api/runs/demo/export"
        request = dict(export_dir=str(target), link_mode="clone", include_needs_review=False)
        before = set(self.temp.iterdir())

        def fail_after_one_file(_manifest, export_dir, link_mode):
            self.assertEqual(link_mode, "clone")
            self.assertFalse(target.exists())
            export_dir.mkdir()
            (export_dir / "partial").touch()
            raise OSError("Disk full")

        with patch.object(manager.stage2, "export_symlink_folders", side_effect=fail_after_one_file):
            self.assertEqual(self.client.post(url, json=request).status_code, 400)
        self.assertEqual(set(self.temp.iterdir()), before)

        def fallback(src, dest, mode):
            self.assertEqual(mode, "clone")
            self.assertFalse(target.exists())
            dest.symlink_to(src)
            return "symlink"

        with patch.object(manager.stage2, "_zero_copy_link", side_effect=fallback):
            exported = self.client.post(url, json=request)
        self.assertEqual(exported.status_code, 200, exported.text)
        self.assertEqual(exported.json()["link_mode"], "symlink")
        self.assertTrue((target / "manifest.json").is_file())
        self.assertEqual(set(self.temp.iterdir()), before | {target})

    def test_export_does_not_replace_a_destination_created_during_staging(self):
        self.fixture()
        target = self.temp / "out"
        request = dict(export_dir=str(target), link_mode="symlink", include_needs_review=False)

        def concurrent_export(_manifest, export_dir, link_mode):
            self.assertEqual(link_mode, "symlink")
            export_dir.mkdir()
            (export_dir / "manifest.json").touch()
            target.mkdir()
            return 0

        with patch.object(manager.stage2, "export_symlink_folders", side_effect=concurrent_export):
            self.assertEqual(self.client.post("/api/runs/demo/export", json=request).status_code, 400)
        self.assertEqual(list(target.iterdir()), [])

    def test_process_inspection_failure_preserves_running_state_and_blocks_gpu(self):
        root = manager.RUNS / "demo"
        root.mkdir(parents=True)
        metadata = root / "run.json"
        metadata.write_text('{"status":"running","pid":123456}')
        before = metadata.read_bytes()
        self.ps.side_effect = subprocess.TimeoutExpired("ps", 3)
        with (patch.object(manager, "_snapshot", return_value=self.temp),
              patch.object(manager.subprocess, "run") as worker,
              patch.object(manager.os, "killpg") as kill):
            response = self.client.post("/api/intake/extract-qwen", json={"raw_notes": "Notes"})
            self.assertEqual(response.status_code, 503)
            worker.assert_not_called()
            self.assertEqual(self.client.get("/api/runs/demo").json()["status"], "running")
            self.assertEqual(self.client.post("/api/runs/demo/cancel").status_code, 503)
            kill.assert_not_called()
        self.assertEqual(metadata.read_bytes(), before)

    def test_metadata_failure_after_spawn_stops_and_reaps_child(self):
        draft = self.upload()
        self.ready_models()
        write = manager._write_json

        def fail_pid(path, data):
            if path.name == "run.json" and data.get("pid") and data["status"] == "running":
                raise OSError("metadata failed")
            write(path, data)

        with (patch.object(manager, "_snapshot", return_value=self.temp / "model"),
              patch.object(manager, "OCR", Path(sys.executable)),
              patch.object(manager, "_write_json", side_effect=fail_pid),
              patch.object(manager.os, "killpg") as kill,
              patch.object(manager.subprocess, "Popen") as spawn,
              self.assertLogs(manager.logger, level="ERROR")):
            spawn.return_value.pid = 123456
            response = self.client.post("/api/runs", json={"draft": draft})
            self.assertEqual(response.status_code, 500)
            self.assertNotIn("metadata failed", response.text)
            kill.assert_called_once_with(123456, manager.signal.SIGKILL)
            spawn.return_value.wait.assert_called_once()
        self.assertFalse(manager._jobs)

    def test_launch_and_stream_and_cancel(self):
        draft = self.upload(kind="booth")
        self.ready_models()
        req = dict(draft=draft, preset="high_recall", run_name="../Demo Club")
        with (patch.object(manager, "_snapshot", return_value=self.temp / "model"),
              patch.object(manager, "OCR", Path(sys.executable)),
              patch.object(manager.subprocess, "Popen") as spawn):
            child = spawn.return_value
            release = threading.Event()
            self.addCleanup(release.set)
            child.wait.side_effect = lambda timeout=None: release.wait(4) if timeout is None else release.set()
            child.pid = 123456
            child.poll.return_value = None
            resp = self.client.post("/api/runs", json=req)
            self.assertEqual(resp.status_code, 200, resp.text)
            result = resp.json()
            self.assertEqual(result["status"], "running")
            argv = spawn.call_args.args[0]
            self.assertEqual(argv[0], sys.executable)
            self.assertIs(spawn.call_args.kwargs["shell"], False)
            self.assertTrue(spawn.call_args.kwargs["start_new_session"])
            self.assertIn("--enable-rep-face-rescue", argv)
            self.assertIn("--enum-escape", argv)
            self.assertNotIn("--product-gallery", argv)
            output = Path(argv[argv.index("--output") + 1])
            self.assertFalse(output.exists())
            self.assertFalse((output.parent / "product-gallery.json").exists())
            gallery = output.parent / "gallery.json"
            self.assertEqual(json.loads(gallery.read_text())["references"][0]["source_sha256"],
                             hashlib.sha256(SVG).hexdigest())
            prepare(gallery, self.temp.resolve() / "prepared")
            self.assertEqual(self.client.post("/api/runs", json=req).status_code, 409)
            self.assertEqual(self.client.post("/api/intake/extract-qwen", json={"raw_notes": "x"}).status_code, 409)
            url = "/api/runs/" + result["run_id"]
            output.mkdir()
            (output / "stages.json").write_text('[{"stage":"evidence","status":"running"}]')
            (output / "evidence.log").write_text("Loading")
            with patch.object(manager.os, "killpg", side_effect=[None, ProcessLookupError]) as kill:
                cancelled = self.client.post(url + "/cancel")
                self.assertEqual(cancelled.json()["status"], "cancelled")
                self.assertEqual(kill.call_args_list[0].args, (child.pid, manager.signal.SIGTERM))
            event = self.client.get(url + "/stream")
            self.assertTrue(event.headers["content-type"].startswith("text/event-stream"))
            payload = json.loads(event.text.removeprefix("data: "))
            self.assertEqual(payload["status"], "cancelled")
            self.assertIn("evidence", payload["log_tail"])
            self.assertEqual(payload["stages"][0]["stage"], "evidence")

    def test_failed_worker_message_survives_restart(self):
        output = manager.RUNS / "demo" / "output"
        output.mkdir(parents=True)
        (output.parent / "run.json").write_text('{"status":"running","pid":123456}')
        (output / "stages.json").write_text('[{"stage":"evidence","status":"failed_or_interrupted"}]')
        (output / "failure.json").write_text('{"error":"CalledProcessError(1, ...)"}')
        (output / "evidence.log").write_text("Traceback\nRuntimeError: interop threads already set\n")
        (output.parent / "pipeline.log").write_text("Stage 1 started\nRuntimeError: interop threads already set\n")
        response = self.client.get("/api/runs/demo/stream")
        payload = json.loads(response.text.removeprefix("data: "))
        self.assertEqual(payload["status"], "failed")
        self.assertTrue(payload["error"])
        self.assertIn("interop threads already set", payload["log_tail"])
        self.assertFalse(payload["has_manifest"])

    def test_missing_references(self):
        draft = make_draft("", self.album, [])
        self.assertEqual(self.client.post("/api/runs", json={"draft": draft, "preset": "balanced"}).status_code, 400)

    def test_qwen_offline_and_isolated(self):
        endpoint = "/api/intake/extract-qwen"
        request = {"event_name": "Demo", "raw_notes": "Some notes"}
        with patch.object(manager, "SNAPSHOTS", self.temp / "absent"):
            self.assertEqual(self.client.post(endpoint, json=request).status_code, 503)
        fields = dict(sponsors=["Example (EX)"], name_equivalents={"Example (EX)": "Example (EX)"},
                      product_mappings={}, host_names=[], event_facts=[], generic_ocr_stop=[], raw_warnings=[])
        self.assertEqual(intake.QwenExtraction(**fields).normalized().name_equivalents, {"EX": "Example"})
        with (patch.object(manager, "_snapshot", return_value=self.temp),
              patch.object(manager.subprocess, "run", return_value=subprocess.CompletedProcess(
                  [], 0, stdout=json.dumps(fields))) as worker):
            self.assertEqual(self.client.post(endpoint, json=request).json(), fields)
            self.assertEqual(worker.call_args.args[0][0], sys.executable)
            self.assertIs(worker.call_args.kwargs["shell"], False)
            self.assertEqual(json.loads(worker.call_args.kwargs["input"]), request)
            self.assertEqual(worker.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")

    def test_adapter_download_retries_only_invalid_metadata_after_interruption(self):
        weights = self.temp / "adapter" / "model.safetensors"
        weights.parent.mkdir()
        weights.write_bytes(b"weights")
        metadata = weights.with_suffix(".json")
        metadata.write_text("{}")
        self.enterContext(patch.object(manager, "ADAPTER", weights))
        partial = BytesIO()
        with (patch.object(partial, "read", side_effect=[b"{", OSError("Interrupted")]),
              patch.object(manager.urllib.request, "urlopen", return_value=partial),
              self.assertRaises(OSError)):
            manager._download_adapter()
        self.assertEqual(metadata.read_text(), "{}")
        self.assertEqual(set(weights.parent.iterdir()), {weights, metadata})
        valid = BytesIO(json.dumps(ADAPTER_META).encode())
        with patch.object(manager.urllib.request, "urlopen", return_value=valid) as fetch:
            manager._download_adapter()
            manager._download_adapter()
            fetch.assert_called_once_with(f"{manager.ADAPTER_RELEASE_BASE}/{metadata.name}", timeout=120)
        self.assertEqual(weights.read_bytes(), b"weights")
        self.assertTrue(manager._adapter_available())

    def test_spa_assets_and_fallback_exclude_api(self):
        manager.DIST.mkdir()
        (manager.DIST / "index.html").write_text("studio")
        (manager.DIST / "app.js").write_text("bundle")
        self.assertEqual(self.client.get("/").text, "studio")
        self.assertEqual(self.client.get("/review/demo").text, "studio")
        self.assertEqual(self.client.get("/app.js").text, "bundle")
        self.assertEqual(self.client.get("/api/missing").status_code, 404)


class ModelSetupTests(unittest.TestCase):
    endpoint = "/api/system/setup-models"

    def setUp(self):
        tmp = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.multiple(
            manager, HUB=tmp, SIGLIP_SNAPSHOTS=tmp / "siglip", SNAPSHOTS=tmp / "4b",
            QWEN9B_SNAPSHOTS=tmp / "9b", OCR=tmp / "ocr",
            ADAPTER=tmp / "adapter/lora-orpo-v2-r8-top8.safetensors",
            _jobs={}, _extracting=False,
            _model_setup_state=manager._model_setup_state.copy(),
        ))
        self.client = self.enterContext(TestClient(server.app))
        self.ps = self.enterContext(patch.object(manager, "_pipeline_processes", return_value={}))
        self.download = self.enterContext(patch("huggingface_hub.snapshot_download"))
        self.adapter_download = self.enterContext(patch.object(manager, "_download_adapter"))
        self.compiler = self.enterContext(patch.object(manager.subprocess, "run", side_effect=self.install_ocr))
        self.download.side_effect = self.install_snapshot
        self.adapter_download.side_effect = self.install_adapter
        # Do not release the mocks until the background worker has finished.
        self.addCleanup(self.wait_for_setup)

    def install_snapshot(self, repo_id, revision=None, **_kwargs):
        root = {manager.presets.SIGLIP_MODEL: manager.SIGLIP_SNAPSHOTS,
                manager.stage2.DEFAULT_MODEL_ID: manager.SNAPSHOTS,
                manager.QWEN9B_ID: manager.QWEN9B_SNAPSHOTS}[repo_id]
        if revision and (root / "local-revision").exists():
            (root / "local-revision").rename(root / revision)
            return
        path = make_snapshot(root)
        if revision:
            path.rename(root / revision)

    def install_adapter(self):
        manager.ADAPTER.parent.mkdir(parents=True, exist_ok=True)
        manager.ADAPTER.write_bytes(b"weights")
        manager.ADAPTER.with_suffix(".json").write_text(json.dumps(ADAPTER_META))

    def install_ocr(self, *_args, **_kwargs):
        manager.OCR.touch()
        manager.OCR.chmod(0o755)
        return subprocess.CompletedProcess([], 0, stderr="")

    def wait_for_setup(self):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = self.client.get(self.endpoint).json()
            if state["status"] != "running":
                return state
            time.sleep(0.01)
        self.fail("Model setup did not finish in time.")

    def test_initial_status_is_idle(self):
        response = self.client.get(self.endpoint)
        self.assertEqual(response.status_code, 200)
        state = response.json()
        self.assertEqual(set(state), {"status", "message", "current_step", "error"})
        self.assertEqual(state["status"], "idle")
        self.assertIsInstance(state["message"], str)
        self.assertIsNone(state["current_step"])
        self.assertIsNone(state["error"])

    def test_setup_conflicts_with_pipeline_or_extraction(self):
        self.ps.return_value = {1234: "python scripts/sponsor_album_pipeline.py album"}
        self.assertEqual(self.client.post(self.endpoint).status_code, 409)
        self.ps.return_value = {}
        with patch.object(manager, "_extracting", True):
            self.assertEqual(self.client.post(self.endpoint).status_code, 409)
        self.assertEqual(self.client.get(self.endpoint).json()["status"], "idle")
        self.download.assert_not_called()
        self.compiler.assert_not_called()

    def test_setup_runs_once_in_background_with_optional_9b(self):
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def download(**kwargs):
            started.set()
            if not release.wait(timeout=5):
                raise TimeoutError("Test did not release the download")
            self.install_snapshot(**kwargs)

        self.download.side_effect = download
        manager.OCR.touch()  # A non-executable binary also needs rebuilding.
        initial = self.client.post(self.endpoint, json={"include_9b": True})
        self.assertEqual(initial.status_code, 200)
        self.assertEqual(initial.json()["status"], "running")
        self.assertTrue(started.wait(timeout=3))
        progress = self.client.get(self.endpoint).json()
        self.assertTrue(progress["current_step"])
        self.assertEqual(self.client.post(self.endpoint).json(), progress)
        self.assertEqual(self.download.call_count, 1)
        self.assertEqual(self.client.post("/api/intake/extract-qwen", json={"raw_notes": "test"}).status_code, 409)
        release.set()
        state = self.wait_for_setup()
        self.assertEqual(state["status"], "complete", state)
        self.assertIsNone(state["error"])
        self.assertIsNone(state["current_step"])
        calls = {c.kwargs["repo_id"]: c.kwargs for c in self.download.call_args_list}
        self.assertEqual(set(calls), {manager.presets.SIGLIP_MODEL, manager.stage2.DEFAULT_MODEL_ID, manager.QWEN9B_ID})
        self.assertEqual(calls[manager.presets.SIGLIP_MODEL]["revision"], manager.presets.SIGLIP_REVISION)
        self.assertGreater(self.compiler.call_args.kwargs["timeout"], 0)
        self.adapter_download.assert_called_once()

    def test_cached_setup_requires_pinned_siglip_and_defaults_to_skipping_9b(self):
        make_snapshot(manager.SIGLIP_SNAPSHOTS)
        make_snapshot(manager.SNAPSHOTS)
        self.install_adapter()
        manager.OCR.touch(mode=0o755)
        self.client.post(self.endpoint)
        self.assertEqual(self.wait_for_setup()["status"], "complete")
        self.download.assert_called_once()
        self.assertEqual(self.download.call_args.kwargs["revision"], manager.presets.SIGLIP_REVISION)
        self.download.reset_mock()
        self.assertEqual(self.client.post(self.endpoint).json()["status"], "complete")
        self.download.assert_not_called()
        self.client.post(self.endpoint, json={"include_9b": True})
        self.assertEqual(self.wait_for_setup()["status"], "complete")
        self.download.assert_called_once()
        self.assertEqual(self.download.call_args.kwargs["repo_id"], manager.QWEN9B_ID)
        self.compiler.assert_not_called()

    def test_setup_cannot_claim_success_without_the_pinned_files(self):
        self.download.side_effect = None
        self.client.post(self.endpoint)
        state = self.wait_for_setup()
        self.assertEqual(state["status"], "failed")
        self.assertIn("SigLIP2", state["error"])

    def test_failed_download_can_be_retried_without_optional_9b(self):
        self.download.side_effect = OSError("Model cache is full")
        with self.assertLogs(manager.logger, level="ERROR"):
            self.assertEqual(self.client.post(self.endpoint, json={}).json()["status"], "running")
            failed = self.wait_for_setup()
        self.assertEqual(failed["status"], "failed")
        self.assertNotIn("Model cache is full", failed["error"])
        self.assertTrue(failed["message"])
        self.download.reset_mock()
        self.download.side_effect = self.install_snapshot
        self.assertIsNone(self.client.post(self.endpoint).json()["error"])
        self.assertEqual(self.wait_for_setup()["status"], "complete")
        self.assertEqual(self.download.call_count, 2)

    def test_ocr_failure_keeps_compiler_error_local(self):
        self.compiler.side_effect = None
        self.compiler.return_value = subprocess.CompletedProcess([], 1, stderr="Swift SDK is missing\n")
        with self.assertLogs(manager.logger, level="ERROR"):
            self.client.post(self.endpoint)
            failed = self.wait_for_setup()
        self.assertEqual(failed["status"], "failed")
        self.assertIn("OCR", failed["message"])
        self.assertNotIn("Swift SDK is missing", failed["error"])


class ExistingResultsTests(unittest.TestCase):
    def test_real_results_and_heic(self):
        results = manager.RESULTS / "distill-astra-v1"
        directory = "full-2024-orpo-v2-a05-jf-s3"
        manifest = results / directory / manager.MANIFEST
        if not manifest.is_file():
            self.skipTest("Saved local 2024 results are unavailable")
        cache = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.multiple(manager, THUMB_CACHE=cache, RUNS=cache / "runs", _catalog={}))
        client = self.enterContext(TestClient(server.app))
        runs = client.get("/api/runs").json()
        by_path = {Path(r["manifest_path"]): r["run_id"] for r in runs if r["source"] == "results"}
        for name in (directory, "full-2025-orpo-v2-a05-jf", "full-2026-orpo-v2-a05-jf"):
            path = results / name / manager.MANIFEST
            if path.is_file():
                self.assertIn(path, by_path)
                self.assertIn(name, by_path[path])
        run_id = by_path[manifest]
        before = manifest.read_bytes()
        data = client.get("/api/runs/" + run_id + "/manifest").json()
        self.assertEqual(data["album_size"], 361)
        self.assertEqual(data["counts"]["total"], len(data["items"]))
        self.assertEqual(data["event"], "StormHacks 2024")
        self.assertIn("Defang", data["sponsors"])
        photo = next(i for i in data["items"] if i["filename"].lower().endswith(".heic"))
        self.assertTrue(photo["file_exists"])
        self.assertTrue(Path(photo["file"]).resolve().is_relative_to(manager.REPO_ROOT.resolve()))
        for url in (photo["thumb_url"], photo["full_url"]):
            response = client.get(url)
            self.assertEqual(response.headers["content-type"], "image/jpeg")
            with Image.open(BytesIO(response.content)) as im:
                self.assertEqual(im.format, "JPEG")
                im.verify()
        self.assertEqual(manifest.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
