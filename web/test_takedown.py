"""End-to-end local takedown tests. No real face model, album or network needed."""

import csv
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from web import run_manager as manager
from web import server, takedown


def unit(*coords):
    vector = np.zeros(512, dtype=np.float32)
    vector[:len(coords)] = coords
    return vector / np.linalg.norm(vector)


# The bridge matches the reference. The next face only matches the bridge.
REFERENCE = unit(1)
BRIDGE = unit(0.6, 0.8)
NEXT = unit(0, 0.6, 0.8)
DISTANT = unit(0, 0, 1)
OTHER = unit(0, 0, 0, 1)


class FakeEmbedder:
    backend = "test"
    settings = []
    images = []

    def __init__(self, **options):
        self.settings.append(options)

    def _ensure_loaded(self):
        pass

    def _embed_pil(self, image):
        # Different solid gray levels select fixtures, including for lossy JPEG and HEIC.
        level = round(image.getpixel((0, 0))[0] / 20)
        self.images.append((level, image.size))
        vectors = {
            1: [REFERENCE], 2: [OTHER, REFERENCE], 3: [BRIDGE, OTHER],
            4: [NEXT], 5: [DISTANT], 6: [], 7: [OTHER], 8: [unit(.22, np.sqrt(1 - .22 ** 2))],
        }[level]
        small = [0.1, 0.2, 0.3, 0.4]
        large = [0.4, 0.1, 0.9, 0.9]
        boxes = np.array([small, large][:len(vectors)], dtype=np.float32).reshape(-1, 4)
        return np.asarray(vectors, np.float32).reshape(-1, 512), boxes * np.array(image.size * 2)


def picture(level, fmt="PNG", orientation=1, size=(120, 80)):
    data = BytesIO()
    exif = Image.Exif()
    exif[274] = orientation
    with Image.new("RGB", size, (level * 20,) * 3) as image:
        # The HEIF encoder reads orientation from serialized EXIF when building the container.
        image.save(data, format=fmt, exif=exif.tobytes())
    return data.getvalue()


class TakedownTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.album = self.temp / "album"
        self.album.mkdir()
        self.runs = self.temp / "runs"
        self.store = self.runs / ".takedown"
        self.enterContext(patch.multiple(manager, RUNS=self.runs, RESULTS=self.temp / "Results",
                                         REPO_ROOT=self.temp, _catalog={}, _jobs={}, _scanning=None))
        self.enterContext(patch.object(manager, "_pipeline_processes", return_value={}))
        self.enterContext(patch.object(takedown, "FaceEmbedder", FakeEmbedder))
        FakeEmbedder.images.clear()
        FakeEmbedder.settings.clear()
        self.client = self.enterContext(TestClient(server.app))
        self.create()

    def create(self):
        response = self.client.post("/api/takedown/sessions")
        self.assertEqual(response.status_code, 200, response.text)
        session = response.json()
        self.assertEqual(session["status"], "idle")
        self.assertEqual(session["counts"], dict(total=0, pending=0, flagged=0, dismissed=0))
        self.sid = session["session_id"]
        self.root = self.store / self.sid
        self.url = "/api/takedown/sessions/" + self.sid
        self.assertTrue((self.root / "session.json").is_file())

    def photo(self, name, level, *args, **kwargs):
        path = self.album / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(picture(level, *args, **kwargs))
        return path

    def upload(self, *images):
        response = self.client.post(self.url + "/references", files=[
            ("files", (f"person-{i}.jpg", data)) for i, data in enumerate(images or [picture(1)])])
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["references"][-1]

    def get(self):
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200, response.text)
        session = response.json()
        self.assertFalse(any(k.startswith("_") for k in session))
        return session

    def wait(self):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            session = self.get()
            if session["status"] != "scanning":
                return session
            time.sleep(.01)
        self.fail("Scan timed out")

    def start(self, **options):
        source = dict(source_kind="run") if "run_id" in options else dict(source_kind="album", album_dir=str(self.album))
        return self.client.post(self.url + "/scan", json={**source, **options})

    def scan(self, **options):
        response = self.start(**options)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "scanning")
        session = self.wait()
        self.assertEqual(session["status"], "complete", session["error"])
        self.assertEqual(session["scanned"], session["total"])
        return session

    def decide(self, match, decision="flagged"):
        response = self.client.put(self.url + "/matches/" + match["photo_id"], json={"decision": decision})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def apply(self, mode, target=None, status=200, **kwargs):
        return self._apply(self.url + "/actions/apply", mode, target, status, **kwargs)

    def batch(self, ids, mode, target=None, status=200, **kwargs):
        return self._apply("/api/takedown/batch/apply", mode, target, status, session_ids=ids, **kwargs)

    def _apply(self, endpoint, mode, target, status, **kwargs):
        if target is not None:
            kwargs["export_dir"] = str(target)
        response = self.client.post(endpoint, json=dict(mode=mode, **kwargs))
        self.assertEqual(response.status_code, status, response.text)
        result = response.json()
        if status == 200:
            self.assertEqual(set(result), {"mode", "affected_count", "output_path", "run_id", "message"})
            self.assertEqual(result["mode"], mode)
            self.assertEqual(result["output_path"], str(target) if target else None)
        return result

    def restore(self, target, status=200):
        response = self.client.post("/api/takedown/quarantine/restore", json={"quarantine_dir": str(target)})
        self.assertEqual(response.status_code, status, response.text)
        if status == 200:
            self.assertEqual(set(response.json()), {"quarantine_dir", "restored_count", "message"})
            self.assertEqual(response.json()["quarantine_dir"], str(target))
        return response.json()

    def flag_person(self, level, label, **source):
        self.upload(picture(level))
        session = self.scan(person_label=label, **source)
        ids = [m["photo_id"] for m in session["matches"]]
        response = self.client.post(self.url + "/matches/batch", json=dict(photo_ids=ids, decision="flagged"))
        self.assertEqual(response.status_code, 200, response.text)
        return self.sid

    def two_people(self, labels=("Ada", "Ben"), run=False):
        paths = {name: self.photo(name + ".png", level)
                 for name, level in [("first", 1), ("both", 2), ("second", 7), ("keep", 6)]}
        options = {}
        if run:
            manifest = self.runs / "demo" / manager.MANIFEST
            manifest.parent.mkdir()
            rows = [dict(id=name, file=str(path)) for name, path in paths.items()]
            manifest.write_text(json.dumps(dict(auto_attributed=rows)))
            options["run_id"] = "demo"
        first = self.flag_person(1, labels[0], **options)
        self.create()
        second = self.flag_person(7, labels[1], **options)
        return [first, second], paths

    def test_queue_order_isolation_and_delete_session_only(self):
        photo = self.photo("test.png", 1)
        self.flag_person(1, "Older")
        old, old_url = self.root, self.url
        prior = self.get()
        self.create()
        # Deliberately invert creation order. The queue reads directory mtimes.
        os.utime(old, (200, 200))
        os.utime(self.root, (100, 100))
        corrupt = self.store / ("b" * 32)
        corrupt.mkdir()
        (corrupt / "session.json").write_text("{")
        incomplete = self.store / ("d" * 32)
        incomplete.mkdir()
        (incomplete / "session.json").write_text(json.dumps(dict(session_id=incomplete.name, status="idle", matches=[])))
        alias = self.store / ("a" * 32)
        alias.symlink_to(old, target_is_directory=True)
        linked = self.store / ("c" * 32)
        linked.mkdir()
        (linked / "session.json").symlink_to(old / "session.json")
        sessions = self.client.get("/api/takedown/sessions").json()
        self.assertEqual(sessions, [self.get(), prior])
        for invalid in (alias.name, linked.name, "index", "%2E%2E"):
            self.assertEqual(self.client.delete("/api/takedown/sessions/" + invalid).status_code, 404)
        # Decoded slashes do not match the single-segment session route.
        self.assertIn(self.client.delete("/api/takedown/sessions/..%2Findex").status_code, (404, 405))
        self.assertEqual(self.client.get(prior["matches"][0]["full_url"]).status_code, 200)
        self.assertEqual(self.client.delete(old_url).json(), {"deleted": True})
        self.assertFalse(old.exists())
        self.assertTrue(photo.is_file())
        self.assertEqual(len(list((self.store / "index").glob("*.npz"))), 1)
        self.assertEqual(self.client.get(prior["matches"][0]["full_url"]).status_code, 404)
        self.assertEqual(self.client.delete(old_url).status_code, 404)
        self.assertEqual(self.client.get("/api/takedown/sessions").json(), [self.get()])

    def test_batch_exclude_merges_notes_and_preserves_manifest(self):
        ids, paths = self.two_people(run=True)
        manifest = self.runs / "demo" / manager.MANIFEST
        before = manifest.read_bytes()
        self.client.put("/api/runs/demo/overrides/keep", json={"decision": "approved"})
        with patch.object(manager, "_write_json", wraps=manager._write_json) as write:
            result = self.batch([ids[1], ids[0], ids[1]], "exclude_from_run")
            write.assert_called_once()
        self.assertEqual((result["run_id"], result["affected_count"]), ("demo", 3))
        edits = json.loads(manifest.with_name(manager.OVERRIDES).read_text())["overrides"]
        self.assertEqual(edits["keep"]["decision"], "approved")
        for name, labels in (("both", "Ben, Ada"), ("first", "Ada"), ("second", "Ben")):
            self.assertEqual(edits[name]["decision"], "rejected")
            self.assertEqual(edits[name]["note"], f"Photo release takedown ({labels})")
        self.assertEqual(manifest.read_bytes(), before)
        self.assertTrue(all(p.exists() for p in paths.values()))
        result = self.batch(ids, "export_clean_album", self.temp / "run-clean")
        self.assertEqual(result["affected_count"], 1)

    def test_batch_clean_and_per_person_exports(self):
        ids, paths = self.two_people()
        self.create()
        clean = self.temp / "clean"
        self.batch([*ids, self.sid], "export_clean_album", clean, status=400)
        result = self.batch(ids, "export_clean_album", clean, link_mode="symlink")
        self.assertEqual(result["affected_count"], 1)
        self.assertEqual([p.resolve() for p in clean.glob("*.png")], [paths["keep"]])
        lines = (clean / "takedown-removed.txt").read_text().splitlines()
        self.assertCountEqual(lines, ["first.png\tAda", "both.png\tAda, Ben", "second.png\tBen"])
        out = self.temp / "flagged"
        result = self.batch(ids, "export_flagged_list", out, link_mode="symlink")
        self.assertEqual(result["affected_count"], 3)
        for folder, solo in [("Ada", "first"), ("Ben", "second")]:
            self.assertEqual({p.resolve() for p in (out / folder).glob("*.png")}, {paths[solo], paths["both"]})
        self.assertCountEqual((out / "takedown-filenames.txt").read_text().splitlines(),
                              ["first.png", "second.png", "both.png"])
        with (out / "takedown-report.csv").open() as report:
            rows = list(csv.DictReader(report))
        self.assertEqual(len(rows), 3)
        self.assertEqual({r["filename"]: r["person_label"] for r in rows},
                         {"first.png": "Ada", "second.png": "Ben", "both.png": "Ada, Ben"})
        for mode in ("export_clean_album", "export_flagged_list", "quarantine_move"):
            self.batch(ids, mode, out, status=400)
        with patch.object(takedown, "_zero_copy_link", side_effect=OSError("disk full")):
            self.batch(ids, "export_flagged_list", self.temp / "retry", status=400)
        self.assertFalse((self.temp / "retry").exists())
        self.assertFalse(list(self.temp.glob(".surge-takedown-*")))

    def test_batch_folder_names_are_safe_and_unique(self):
        ids, _ = self.two_people(labels=("Team/A", "Team/A"))
        self.create()
        ids.append(self.flag_person(1, ".."))
        self.create()
        ids.append(self.flag_person(7, ""))
        out = self.temp / "out"
        self.batch(ids, "export_flagged_list", out)
        self.assertEqual({p.name for p in out.iterdir() if p.is_dir()},
                         {"Team_A", "Team_A-2", "Person-3", "Person-4"})
        self.assertEqual(len(list(out.glob("*/both.png"))), 4)

    def test_batch_validation_and_cross_source_overlap(self):
        self.batch([], "exclude_from_run", status=400)
        self.batch([self.sid], "export_clean_album", self.temp / "none", status=400)
        self.batch([self.sid, "unknown"], "quarantine_move", self.temp / "none", status=404)
        first = self.photo("same.png", 1)
        ids = [self.flag_person(1, "A")]
        self.create()
        manifest = self.runs / "demo" / manager.MANIFEST
        manifest.parent.mkdir()
        manifest.write_text(json.dumps(dict(auto_attributed=[dict(id="different-id", file=str(first))])))
        ids.append(self.flag_person(1, "B", run_id="demo"))
        self.batch(ids, "exclude_from_run", status=400)
        self.batch(ids, "export_clean_album", self.temp / "mismatch", status=400)
        self.assertFalse(manifest.with_name(manager.OVERRIDES).exists())
        self.assertFalse((self.temp / "mismatch").exists())
        self.assertEqual(self.batch(ids, "export_flagged_list", self.temp / "ok")["affected_count"], 1)
        first.write_bytes(picture(3))
        self.batch(ids, "quarantine_move", self.temp / "unsafe", status=404)
        self.assertTrue(first.is_file())
        self.assertFalse((self.temp / "unsafe").exists())

    def test_batch_separates_distinct_albums_and_same_bytes_at_different_paths(self):
        first = self.photo("same.png", 1)
        ids = [self.flag_person(1, "A")]
        self.create()
        other = self.temp / "other"
        other.mkdir()
        second = other / first.name
        second.write_bytes(first.read_bytes())
        ids.append(self.flag_person(1, "B", album_dir=str(other)))
        self.batch(ids, "export_clean_album", self.temp / "mixed", status=400)
        self.assertFalse((self.temp / "mixed").exists())
        target = self.temp / "quarantine"
        self.assertEqual(self.batch(ids, "quarantine_move", target)["affected_count"], 2)
        self.assertEqual(len(list(target.glob("*.png"))), 2)
        self.assertEqual(self.restore(target)["restored_count"], 2)
        self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_plan_deduplicates_originals_and_rejects_failed_scan_or_changed_selection(self):
        ids, paths = self.two_people()
        request = dict(session_ids=ids, mode="quarantine_move")
        endpoint = "/api/takedown/batch/plan"
        plan = self.client.post(endpoint, json=request).json()
        self.assertEqual(plan["affected_count"], 3)
        self.decide(self.get()["matches"][0], "dismissed")
        target = self.temp / "quarantine"
        self.batch(ids, "quarantine_move", target, revision=plan["revision"], status=409)
        session = self.root / "session.json"
        session.write_text(json.dumps(dict(json.loads(session.read_text()), status="failed")))
        self.assertEqual(self.client.post(endpoint, json=request).status_code, 400)
        self.batch(ids, "quarantine_move", target, status=400)
        self.assertFalse(target.exists())
        self.assertTrue(all(path.exists() for path in paths.values()))

    def test_restore_after_interrupted_quarantine(self):
        files = [self.photo("a.png", 1), self.photo("b.png", 1)]
        self.flag_person(1, "A")
        target = self.temp / "quarantine"
        original = takedown._move_exclusive

        class Interrupted(Exception):
            pass

        def interrupt(src, dest, sha):
            if src == files[1]:
                raise Interrupted()
            original(src, dest, sha)

        with patch.object(takedown, "_move_exclusive", side_effect=interrupt), self.assertRaises(Interrupted):
            self.apply("quarantine_move", target)
        self.assertFalse(files[0].exists())
        self.assertTrue(files[1].exists())
        self.assertEqual(self.restore(target)["restored_count"], 1)
        self.assertTrue(all(path.read_bytes() == picture(1) for path in files))

    def test_restore_checks_real_map_and_hash_against_private_journal(self):
        src = self.photo("first.png", 1)
        self.flag_person(1, "A")
        target = self.temp / "quarantine"
        self.apply("quarantine_move", target)
        mapping = target / "restore-map.json"
        original = mapping.read_bytes()
        edited = json.loads(original)
        edited[0]["original_path"] = str(self.album / "unrelated.png")
        mapping.write_text(json.dumps(edited))
        self.restore(target, 400)
        mapping.write_bytes(original)
        (target / src.name).write_bytes(picture(2))
        self.restore(target, 400)
        self.assertFalse(src.exists())
        self.assertFalse((self.album / "unrelated.png").exists())

    def test_cross_volume_move_and_exclusive_restore(self):
        import errno
        src = self.photo("first.png", 1)
        self.flag_person(1, "A")
        target = self.temp / "quarantine"
        with patch.object(takedown.os, "link", side_effect=OSError(errno.EXDEV, "cross volume")):
            self.apply("quarantine_move", target)
            self.assertFalse(src.exists())
            self.assertEqual(self.restore(target)["restored_count"], 1)
        self.assertEqual(src.read_bytes(), picture(1))
        self.apply("quarantine_move", target)
        link = takedown.os.link
        def race(source, destination, **kwargs):
            destination.write_bytes(b"concurrent")
            link(source, destination, **kwargs)
        with patch.object(takedown.os, "link", side_effect=race):
            self.restore(target, 400)
        self.assertEqual(src.read_bytes(), b"concurrent")
        self.assertEqual((target / src.name).read_bytes(), picture(1))

    def test_persisted_face_id_cannot_unlink_outside_refs(self):
        ref = self.upload()
        file = self.root / "session.json"
        data = json.loads(file.read_text())
        data["references"][0]["faces"][0]["face_id"] = "../outside"
        file.write_text(json.dumps(data))
        outside = self.root / "outside.jpg"
        outside.write_bytes(b"keep")
        self.assertEqual(self.client.delete(self.url + "/references/" + ref["ref_id"]).status_code, 409)
        self.assertEqual(outside.read_bytes(), b"keep")

    def test_batch_quarantine_once_and_undo(self):
        ids, paths = self.two_people()
        original = {p: p.read_bytes() for p in paths.values()}
        target = self.temp / "quarantine"
        with patch.object(takedown, "_move_exclusive", wraps=takedown._move_exclusive) as move:
            result = self.batch(ids, "quarantine_move", target)
            self.assertEqual(move.call_count, 3)
        self.assertEqual(result["affected_count"], 3)
        self.assertEqual(list(self.album.iterdir()), [paths["keep"]])
        pairs = json.loads((target / "restore-map.json").read_text())
        self.assertEqual(len(pairs), 3)
        with (target / "takedown-report.csv").open() as report:
            labels = {r["filename"]: r["person_label"] for r in csv.DictReader(report)}
        self.assertEqual(labels["both.png"], "Ada, Ben")
        queued = self.client.get("/api/takedown/sessions").json()
        self.assertFalse(any(m["file_exists"] for s in queued for m in s["matches"]))
        self.assertEqual(self.restore(target)["restored_count"], 3)
        self.assertEqual({p: p.read_bytes() for p in paths.values()}, original)
        self.assertFalse(target.exists())
        self.assertTrue(all(m["file_exists"] for m in self.get()["matches"]))

    def test_restore_conflict_before_move_and_rollback_on_failure(self):
        photos = [self.photo("first.png", 1), self.photo("nested/second.png", 1)]
        self.flag_person(1, "A")
        target = self.temp / "quarantine"
        self.apply("quarantine_move", target)
        mapping = target / "restore-map.json"
        pairs = json.loads(mapping.read_text())
        conflict = Path(pairs[-1]["original_path"])
        conflict.write_bytes(b"other data")
        with patch.object(takedown, "_move_exclusive") as move:
            self.assertIn(conflict.name, self.restore(target, 409)["detail"])
            move.assert_not_called()
        self.assertEqual(conflict.read_bytes(), b"other data")
        conflict.unlink()
        real_move = takedown._move_exclusive

        def fail_second(src, dest, sha):
            if dest == conflict:
                raise OSError("move failed")
            return real_move(src, dest, sha)

        with patch.object(takedown, "_move_exclusive", side_effect=fail_second):
            self.restore(target, 400)
        self.assertFalse(any(p.exists() for p in photos))
        self.assertTrue(all(Path(pair["quarantined_path"]).is_file() for pair in pairs))
        self.assertTrue(mapping.is_file())
        extra = target / "user.txt"
        extra.write_text("keep me")
        self.assertEqual(self.restore(target)["restored_count"], 2)
        self.assertTrue(all(p.is_file() for p in photos))
        self.assertEqual(list(target.iterdir()), [extra])

    def test_restore_rejects_bad_entries_symlinks_and_escapes_before_moving(self):
        target = self.temp / "quarantine"
        self.restore(target, 400)
        target.mkdir()
        self.restore(target, 400)
        mapping = target / "restore-map.json"
        source = target / "first.png"
        source.write_bytes(picture(1))
        outside = self.photo("outside.png", 1)
        link = target / "link.png"
        link.symlink_to(outside)
        valid = dict(original_path=str(self.album / "first.png"), quarantined_path=str(source))
        dest = str(self.album / "second.png")
        another = target / "second.png"
        another.write_bytes(picture(2))
        with patch.object(takedown, "_move_exclusive") as move:
            for invalid in ({}, dict(original_path=dest, quarantined_path=str(outside)),
                            dict(original_path=dest, quarantined_path=str(link)),
                            dict(original_path=dest, quarantined_path=str(target)),
                            dict(original_path=dest, quarantined_path=str(source)),
                            dict(original_path=valid["original_path"], quarantined_path=str(another)),
                            dict(original_path=str(self.temp / "missing" / "file.png"), quarantined_path=str(another))):
                mapping.write_text(json.dumps([valid, invalid]))
                self.restore(target, 400)
            mapping.write_text(json.dumps([valid]))
            alias = self.temp / "alias"
            alias.symlink_to(target, target_is_directory=True)
            self.restore(alias, 400)
            mapping.rename(self.temp / "map.json")
            mapping.symlink_to(self.temp / "map.json")
            self.restore(target, 400)
            move.assert_not_called()
        self.assertTrue(source.is_file() and outside.is_file())

    def test_reference_limits_precede_face_detection(self):
        from web import intake_translator
        files = [("files", ("image.png", picture(1)))]
        for module, limit, expected in ((manager, "MAX_FILES", 413), (manager, "MAX_UPLOAD_BYTES", 413),
                                        (intake_translator, "MAX_PIXELS", 400)):
            with patch.object(module, limit, 0), patch.object(takedown, "_detect") as detect:
                response = self.client.post(self.url + "/references", files=files)
                self.assertEqual(response.status_code, expected, response.text)
                detect.assert_not_called()
        self.assertEqual(list((self.root / "refs").iterdir()), [])

    def test_upload_select_largest_toggle_and_delete(self):
        response = self.client.post("/api/takedown/sessions", json={"person_label": "Volunteer"})
        self.assertEqual(response.json()["person_label"], "Volunteer")
        empty = self.client.post(self.url + "/references", files=[("files", ("blank.png", picture(6)))])
        self.assertEqual(empty.status_code, 400)
        self.assertIn("face", empty.json()["detail"].lower())
        ref = self.upload(picture(6), b"broken", picture(2, "JPEG", 6, (1600, 800)))
        self.assertEqual(len(self.get()["references"]), 1)
        self.assertEqual(FakeEmbedder.images[-1][1], (640, 1280))
        self.assertEqual(FakeEmbedder.settings[-1], dict(max_edge=1280, min_prob=.35, min_area_frac=.0004))
        first, second = ref["faces"]
        self.assertFalse(first["selected"])
        self.assertTrue(second["selected"])
        np.testing.assert_allclose(second["bbox_norm"], [.4, .1, .9, .9])
        crop = self.client.get(second["crop_url"])
        self.assertEqual(Image.open(BytesIO(crop.content)).size, (160, 160))
        stored = self.root / "refs" / (second["face_id"] + ".npy")
        np.testing.assert_allclose(np.load(stored), REFERENCE)
        result = self.client.put(self.url + "/references/" + second["face_id"], json={"selected": False})
        self.assertFalse(result.json()["references"][0]["faces"][1]["selected"])
        self.photo("test.png", 1)
        self.assertEqual(self.start().status_code, 400)
        response = self.client.delete(self.url + "/references/" + ref["ref_id"])
        self.assertEqual(response.json()["references"], [])
        self.assertFalse(stored.exists())
        self.assertEqual(self.client.get(second["crop_url"]).status_code, 404)
        self.assertFalse(list((self.root / "refs").iterdir()))

    def test_insightface_detector_threshold_and_multiple_reference_vectors(self):
        detector = SimpleNamespace(det_thresh=.5)

        def get_faces(image):
            self.assertEqual(image.shape, (80, 120, 3))
            self.assertEqual(detector.det_thresh, .35)
            return [SimpleNamespace(det_score=.39, bbox=[12, 10, 40, 60], normed_embedding=vector)
                    for vector in (REFERENCE, OTHER)]

        class InsightFace(FakeEmbedder):
            backend = "insightface_buffalo_l"
            _app = SimpleNamespace(det_model=detector, get=get_faces)

            def __init__(self, **options):
                self.min_prob = options["min_prob"]
                self.min_area_frac = options["min_area_frac"]

        with patch.object(takedown, "FaceEmbedder", InsightFace):
            one, two = self.upload()["faces"]
            self.assertEqual(one["det_score"], .39)
            self.assertFalse(two["selected"])
            self.client.put(self.url + "/references/" + two["face_id"], json={"selected": True})
            self.photo("first.png", 1)
            self.photo("second.png", 7)
            self.assertEqual(self.scan()["counts"]["pending"], 2)
            self.assertEqual(detector.det_thresh, .45)

    def test_scan_validation_job_conflicts_and_concurrent_edits(self):
        self.assertEqual(self.start().status_code, 400)
        self.assertTrue(self.upload()["faces"][0]["selected"])
        self.assertEqual(self.start().status_code, 400)
        self.assertEqual(self.start(album_dir=" ").status_code, 400)
        self.assertEqual(self.start(run_id="../missing").status_code, 400)
        self.photo("test.png", 1)
        with patch.object(manager, "_active_run_id", return_value="running") as active:
            self.assertEqual(self.start().status_code, 409)
            active.assert_called_with(require_inspection=True)
        with patch.object(manager, "_extracting", True):
            self.assertEqual(self.start().status_code, 409)
        with patch.object(manager, "_pipeline_processes", return_value=None):
            self.assertEqual(self.start().status_code, 503)
        gate = threading.Event()
        detect = FakeEmbedder._embed_pil

        def block(model, image):
            self.assertTrue(threading.current_thread().daemon)
            gate.wait(3)
            return detect(model, image)

        with patch.object(FakeEmbedder, "_embed_pil", block):
            try:
                self.assertEqual(self.start().status_code, 200)
                self.assertEqual(self.start().status_code, 409)
                self.assertEqual(self.client.delete(self.url).status_code, 409)
                self.batch([self.sid], "export_flagged_list", self.temp / "busy", status=409)
                self.assertEqual(self.client.delete("/api/takedown/cache").status_code, 409)
                self.assertEqual(self.client.post("/api/intake/extract-qwen", json={"raw_notes": "x"}).status_code, 409)
                self.apply("export_clean_album", self.temp / "clean", status=409)
            finally:
                gate.set()
                self.assertEqual(self.wait()["status"], "complete")

    def test_album_orientation_threshold_cache_reuse_and_clear(self):
        self.upload()
        original = self.photo("nested/oriented.jpg", 3, "JPEG", 6)
        self.photo("exact.png", 1)
        self.photo("boundary.png", 8)
        self.photo("nothing.png", 6)
        self.photo("unrelated.png", 5)
        (self.album / "ignored.txt").write_text("other")
        (self.album / "alias.png").symlink_to(original)
        session = self.scan(person_label="Opt-out")
        self.assertEqual(session["person_label"], "Opt-out")
        self.assertEqual((session["total"], session["cached_hits"]), (5, 0))
        self.assertEqual(FakeEmbedder.settings[-1], dict(max_edge=1280, min_prob=.45, min_area_frac=.0006))
        self.assertIn((3, (80, 120)), FakeEmbedder.images)
        self.assertEqual([m["filename"] for m in session["matches"]], ["exact.png", "oriented.jpg", "boundary.png"])
        item = session["matches"][1]
        self.assertAlmostEqual(item["similarity"], .6)
        self.assertEqual(item["face_count"], 2)
        np.testing.assert_allclose(item["face_bbox"], [.1, .2, .3, .4])
        crop = self.client.get(item["face_crop_url"])
        self.assertEqual(Image.open(BytesIO(crop.content)).size, (128, 128))
        thumb = self.client.get(item["thumb_url"].replace("size=360", "size=60"))
        self.assertEqual(Image.open(BytesIO(thumb.content)).size, (40, 60))
        self.assertEqual(self.client.get(item["full_url"]).content, original.read_bytes())
        index = self.store / "index"
        digest = hashlib.sha256(original.read_bytes()).hexdigest()
        with np.load(index / (digest + ".npz")) as cache:
            self.assertEqual(cache["embeddings"].shape, (2, 512))
            np.testing.assert_allclose(np.linalg.norm(cache["embeddings"], axis=1), 1)
            np.testing.assert_allclose(cache["bboxes_norm"][0], item["face_bbox"])
        self.create()
        self.upload(picture(7))
        with patch.object(FakeEmbedder, "_embed_pil", side_effect=AssertionError("cache miss")):
            other = self.scan()
        self.assertEqual(other["cached_hits"], 5)
        self.assertEqual([m["filename"] for m in other["matches"]], ["oriented.jpg"])
        (index / "keep.txt").touch()
        self.assertEqual(self.client.delete("/api/takedown/cache").json(), {"cleared": 5})
        self.assertEqual(self.client.delete("/api/takedown/cache").json(), {"cleared": 0})
        self.assertTrue((index / "keep.txt").exists())
        self.assertEqual(self.scan()["cached_hits"], 0)

    def test_confirmed_expansion_one_hop_and_decision_persistence(self):
        self.upload()
        for name, code in (("a", 1), ("b", 3), ("c", 4), ("d", 5), ("e", 7)):
            self.photo(name + ".png", code)
        first, bridge = self.scan()["matches"]
        self.decide(bridge)
        url = self.url + "/matches/batch"
        invalid = self.client.post(url, json=dict(photo_ids=[first["photo_id"], "nope"], decision="dismissed"))
        self.assertEqual(invalid.status_code, 404)
        self.assertEqual(self.get()["counts"]["pending"], 1)
        result = self.client.post(url, json=dict(photo_ids=[first["photo_id"]], decision="dismissed"))
        self.assertEqual(result.json()["counts"], dict(flagged=1, pending=0, dismissed=1, total=2))
        self.assertEqual(self.scan()["counts"], result.json()["counts"])
        expanded = self.scan(expand_confirmed=True)
        self.assertEqual(expanded["counts"], dict(flagged=1, pending=1, dismissed=1, total=3))
        self.assertEqual({m["filename"]: m["decision"] for m in expanded["matches"]},
                         {"a.png": "dismissed", "b.png": "flagged", "c.png": "pending"})
        self.assertEqual(expanded["cached_hits"], 5)
        self.client.delete("/api/takedown/cache")
        cold = self.scan(expand_confirmed=True)
        self.assertEqual(cold["cached_hits"], 0)
        self.assertEqual(cold["counts"], expanded["counts"])
        self.decide(bridge, "pending")
        self.assertEqual(self.scan(expand_confirmed=True)["counts"]["flagged"], 0)

    def test_run_scan_relocates_and_excludes_only_flagged(self):
        self.upload()
        original = self.photo("original.jpg", 1, "JPEG")
        second = self.photo("other.png", 3)
        manifest = self.runs / "demo" / manager.MANIFEST
        manifest.parent.mkdir()
        legacy_root = Path("/legacy/kestrel-repo")
        self.enterContext(patch.object(manager, "LEGACY_ROOT", legacy_root))
        legacy = legacy_root / original.relative_to(self.temp)
        manifest.write_text(json.dumps(dict(auto_attributed=[dict(id="one", file=str(legacy))],
                                            needs_review=[dict(id="two", file=str(second))])))
        before = manifest.read_bytes(), original.read_bytes()
        self.client.put("/api/runs/demo/overrides/two", json={"decision": "approved"})
        session = self.scan(run_id="demo")
        self.assertEqual(session["source_kind"], "run")
        self.assertEqual(session["total"], 2)
        item = session["matches"][0]
        self.assertEqual((item["photo_id"], item["file"]), ("one", str(original)))
        self.decide(item)
        result = self.apply("exclude_from_run")
        self.assertEqual((result["affected_count"], result["run_id"]), (1, "demo"))
        saved = json.loads(manifest.with_name(manager.OVERRIDES).read_text())["overrides"]
        self.assertEqual(saved["one"]["decision"], "rejected")
        self.assertEqual(saved["one"]["note"], "Photo release takedown")
        self.assertEqual(saved["two"]["decision"], "approved")
        self.assertEqual(before, (manifest.read_bytes(), original.read_bytes()))
        self.assertEqual(self.scan()["counts"]["flagged"], 0)

    def test_run_scan_rejects_substituted_legacy_and_current_symlinks(self):
        self.upload()
        original = self.photo("keep.png", 1)
        link = self.album / "alias.png"
        link.symlink_to(original)
        legacy_root = Path("/legacy/kestrel-repo")
        legacy = legacy_root / link.relative_to(self.temp)
        manifest = self.runs / "demo" / manager.MANIFEST
        manifest.parent.mkdir()
        manifest.write_text(json.dumps(dict(auto_attributed=[dict(id="one", file=str(legacy)),
                                                              dict(id="two", file=str(link))])))
        with patch.object(manager, "LEGACY_ROOT", legacy_root):
            self.assertEqual(self.start(run_id="demo").status_code, 400)

    def test_export_flagged_and_clean_preserves_unmatched_and_duplicates(self):
        self.upload()
        first = self.photo("nested/same.png", 1)
        second = self.photo("same.png", 1)
        remaining = [self.photo("empty.png", 6), self.photo("other.png", 5), self.photo("bridge.png", 3)]
        items = self.scan()["matches"]
        resp = self.client.post(self.url + "/matches/batch",
                                json=dict(photo_ids=[m["photo_id"] for m in items[:2]], decision="flagged"))
        self.assertEqual(resp.json()["counts"]["flagged"], 2)
        self.apply("exclude_from_run", status=400)
        flagged = self.temp / "flagged"
        clean = self.temp / "clean"
        self.assertEqual(self.apply("export_flagged_list", flagged, link_mode="symlink")["affected_count"], 2)
        self.assertEqual({p.resolve() for p in flagged.glob("*.png") if p.is_symlink()}, {first, second})
        self.assertEqual((flagged / "takedown-filenames.txt").read_text().splitlines(), ["same.png"] * 2)
        with (flagged / "takedown-report.csv").open() as report:
            self.assertEqual({r["original_path"] for r in csv.DictReader(report)}, {str(first), str(second)})
        self.assertEqual(self.apply("export_clean_album", clean, link_mode="clone")["affected_count"], 3)
        self.assertEqual({p.name for p in clean.glob("*.png")}, {p.name for p in remaining})
        self.assertEqual((clean / "takedown-removed.txt").read_text().splitlines(), ["same.png"] * 2)
        self.assertTrue(first.is_file() and second.is_file())
        for mode in ("export_clean_album", "export_flagged_list", "quarantine_move"):
            self.apply(mode, flagged, status=400)
        with patch.object(takedown, "_zero_copy_link", side_effect=OSError("disk full")):
            self.apply("export_flagged_list", self.temp / "retry", status=400)
        self.assertFalse((self.temp / "retry").exists())
        self.assertFalse(list(self.temp.glob(".surge-takedown-*")))
        self.apply("export_flagged_list", self.temp / "retry")

    def test_quarantine_rollback_then_restore_map(self):
        self.upload()
        photos = [self.photo("one.png", 1), self.photo("two.png", 3)]
        contents = [p.read_bytes() for p in photos]
        keep = self.photo("keep.png", 5)
        for item in self.scan()["matches"]:
            self.decide(item)
        target = self.temp / "quarantine"
        move = takedown._move_exclusive

        def fail_second(src, dest, sha):
            if src == photos[1]:
                raise OSError("move failed")
            return move(src, dest, sha)

        with patch.object(takedown, "_move_exclusive", side_effect=fail_second):
            self.apply("quarantine_move", target, status=400)
        self.assertEqual([p.read_bytes() for p in photos], contents)
        self.assertFalse(target.exists())
        self.assertEqual(self.apply("quarantine_move", target)["affected_count"], 2)
        self.apply("quarantine_move", target, status=404)
        self.assertTrue(keep.exists())
        self.assertFalse(any(p.exists() for p in photos))
        pairs = json.loads((target / "restore-map.json").read_text())
        self.assertEqual(pairs, [dict(original_path=str(p), quarantined_path=str(target / p.name)) for p in photos])
        self.assertEqual([(target / p.name).read_bytes() for p in photos], contents)
        for m in self.get()["matches"]:
            self.assertFalse(m["file_exists"])
            self.assertEqual(self.client.get(m["full_url"]).status_code, 404)

    def test_media_heic_allowlist_traversal_and_symlink_replacement(self):
        face = self.upload()["faces"][0]
        photo = self.photo("phone.HEIC", 1, "HEIF", 6)
        other = self.photo("other.png", 5)
        item, = self.scan()["matches"]
        for url in [item["thumb_url"], item["full_url"]]:
            response = self.client.get(url)
            self.assertEqual(response.headers["content-type"], "image/jpeg")
            self.assertEqual(Image.open(BytesIO(response.content)).size, (80, 120))
            for bad_id in ["unknown", "..%2Fother.png", hashlib.sha256(bytes(other)).hexdigest()]:
                self.assertEqual(self.client.get(url.replace(item["photo_id"], bad_id)).status_code, 404)
            self.assertEqual(self.client.get(url.replace(self.sid, "..%2Ftest")).status_code, 404)
        for bad_name in ["unknown.jpg", "session.json", "..%2Fsession.json", face["face_id"] + ".npy"]:
            self.assertEqual(self.client.get(self.url + "/face-crop/" + bad_name).status_code, 404)
        for url, folder in [(face["crop_url"], "refs"), (item["face_crop_url"], "crops")]:
            path = self.root / folder / url.split("/")[-1]
            path.unlink()
            path.symlink_to(other)
            self.assertEqual(self.client.get(url).status_code, 404)
        self.decide(item)
        photo.unlink()
        photo.symlink_to(other)
        self.assertEqual(self.client.get(item["thumb_url"]).status_code, 404)
        self.assertEqual(self.client.get(item["full_url"]).status_code, 404)
        self.apply("quarantine_move", self.temp / "bad", status=404)
        self.assertTrue(other.exists())

    def test_failed_scan_releases_slot_and_corrupt_cache_rebuilds(self):
        self.upload()
        file = self.photo("a.png", 1)
        with (patch.object(FakeEmbedder, "_embed_pil", side_effect=RuntimeError("model failed")),
              self.assertLogs(server.logger, level="ERROR")):
            self.assertEqual(self.start().status_code, 200)
            failed = self.wait()
            self.assertEqual(failed["status"], "failed")
            self.assertIn("model failed", failed["error"])
        self.apply("export_clean_album", self.temp / "out", status=400)
        self.assertEqual(self.scan()["counts"]["total"], 1)
        next((self.store / "index").glob("*.npz")).write_bytes(b"bad cache")
        self.assertEqual(self.scan()["cached_hits"], 0)
        self.decide(self.get()["matches"][0])
        file.write_bytes(picture(3))
        self.apply("quarantine_move", self.temp / "out", status=404)
        self.assertEqual(self.scan()["counts"]["flagged"], 0)

    def test_confidence_labels_at_similarity_boundaries(self):
        for similarity, expected in ((0.349, "Low"), (0.35, "Medium"), (0.499, "Medium"), (0.5, "High")):
            with self.subTest(similarity=similarity):
                self.assertEqual(takedown.confidence_level(similarity), expected)

    def test_annotated_flagged_export_draws_box_and_keeps_originals_intact(self):
        self.upload()
        photo = self.photo("target.png", 1)
        original_bytes = photo.read_bytes()
        item = self.scan()["matches"][0]
        self.decide(item)

        plain_dir = self.temp / "flagged-plain"
        self.apply("export_flagged_list", plain_dir, link_mode="symlink", annotate_flagged=False)
        self.assertFalse((plain_dir / "annotated").exists())

        ann_dir = self.temp / "flagged-annotated"
        self.apply("export_flagged_list", ann_dir, link_mode="symlink", annotate_flagged=True)
        self.assertEqual((ann_dir / "target.png").resolve(), photo)
        self.assertEqual(photo.read_bytes(), original_bytes)
        annotated = ann_dir / "annotated" / "target.jpg"
        self.assertTrue(annotated.is_file())
        with Image.open(photo) as orig_img, Image.open(annotated) as ann_img:
            self.assertEqual(orig_img.size, ann_img.size)
            # Sample the top edge, above the caption. Allow for JPEG compression.
            x0, y0, x1, _ = item["face_bbox"]
            edge = ann_img.getpixel((round((x0 + x1) * ann_img.width / 2), round(y0 * ann_img.height)))
            np.testing.assert_allclose(edge, (239, 68, 68), atol=30)

    def test_batch_annotated_export_handles_shared_photo_and_collisions(self):
        # The original names differ only by extension. Both previews use JPEG.
        collision = self.photo("first.jpg", 1, "JPEG")
        ids, paths = self.two_people()
        out = self.temp / "batch-annotated"
        result = self.batch(ids, "export_flagged_list", out, link_mode="symlink", annotate_flagged=True)
        self.assertEqual(result["affected_count"], 4)
        self.assertEqual({p.name for p in (out / "annotated").iterdir()},
                         {"both.jpg", "first.jpg", "first__2.jpg", "second.jpg"})
        self.assertTrue(paths["both"].is_file())
        self.assertTrue(collision.is_file())
