import tempfile
import unittest
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import zstandard

from isaacvision.controlled import io, release
from isaacvision.controlled.capture import runner
from isaacvision.controlled.release import ReleaseReview
from isaacvision.controlled.review import projection
from isaacvision.dataset import domains, views
from isaacvision.dataset.replay import ReplayError
from tests.controlled.planning.test_room_exposure import _row as _template

_LAYOUT = "a" * 64
_BACKEND = ("linux-egl-ivg", "1", 854, 480)
_RULES = "b" * 64
_FIELDS = {k: v["rule"] for k, v in domains.field_matrix().items()}


def _episode(number, episode_id, step_id, split="train", layout=_LAYOUT):
    return {
        "number": number, "episode_id": episode_id, "step_id": step_id, "split": split,
        "template": None if layout is None else {"layout_sha256": layout, "file": "a.stb", "index": number},
    }


def _row(uid, environment_sha256, *, pixels="2" * 64, token="tok", timestamp=100, sequence=7):
    return {
        "frame_uid": uid, "frame_id": sequence, "bind_token": token, "present_seq": sequence,
        "timestamp_ns": timestamp, "width": 854, "height": 480,
        "environment_sha256": environment_sha256, "pixels_sha256": pixels,
        "record_index": 0, "block_sha256": "6" * 64,
        "observation_ref": {"path": "evidence/observation.json", "sha256": "7" * 64},
        "snapshot_ref": {"path": "evidence/snapshot.json", "sha256": "8" * 64},
        "scene_ref": {"path": "evidence/scene.json", "sha256": "9" * 64},
    }


def _write_capture(root, name, plan, episodes, locked, *, session="sess", mutations=None):
    """Create real sealed metadata and compressed frames for one capture."""
    run = root / name
    run.mkdir(parents=True)
    environment_sha256 = io.digest(io.canonical(locked))
    selected, manifests, rows = [], [], []
    compressor = zstandard.ZstdCompressor()
    for number, episode in enumerate(episodes):
        uid = f"c:{plan}:{episode['episode_id']}:{episode['step_id']}"
        row = _row(uid, environment_sha256)
        if mutations and number in mutations:
            mutations[number](row)
        data = compressor.compress(io.canonical(row))
        manifest = {
            "session_id": session,
            "run_id": f"{number + 1:032x}",
            "segment_id": f"{number + 11:032x}",
            "files": [{"path": "frames.jsonl.zst", "sha256": io.digest(data)}],
        }
        segment = run / "segments" / episode["episode_id"]
        segment.mkdir(parents=True)
        (segment / "frames.jsonl.zst").write_bytes(data)
        source = io.canonical(manifest)
        (segment / "source.json").write_bytes(source)
        selected.append({
            "frame_uid": uid, "number": episode["number"],
            "episode_id": episode["episode_id"], "step_id": episode["step_id"],
            "split": episode["split"], "source_sha256": io.digest(source),
            "pixels_sha256": row["pixels_sha256"], "scene_sha256": "3" * 64,
            "session_id": session, "bind_token": row["bind_token"],
            "present_seq": row["present_seq"], "timestamp_ns": row["timestamp_ns"],
        })
        manifests.append(manifest)
        rows.append(row)
    return run, selected, manifests, rows


def _config(profile="pilot"):
    return {
        "schema_version": "2.0", "view_profile": views.VIEW_PROFILE,
        "fields": dict(_FIELDS), "profile": profile,
    }


def _case(root, plan, episodes, locked, *, name=None, profile="pilot", visual=None,
          mutations=None):
    run, selected, manifests, rows = _write_capture(
        root, name or plan, plan, episodes, locked, mutations=mutations)
    return {
        "plan": plan, "locked": locked, "config": _config(profile),
        "episodes": episodes, "selected": selected,
        "visual": {"visual": 1} if visual is None else visual,
        "run": run, "manifests": manifests, "rows": rows,
    }


def _verified_inputs(specs):
    def verified(folder, run, game, wine, report, *, tasks, include):
        spec = specs[Path(folder)]
        if report is not None or not tasks:
            raise AssertionError("release policy must request task verification")
        return (
            spec["plan"], spec["locked"], spec["config"], spec["episodes"],
            spec["selected"], spec["visual"],
        )
    return verified


def _frame(spec, number=0):
    episode, selected = spec["episodes"][number], spec["selected"][number]
    manifest = spec["manifests"][number]
    return {
        "origin": "controlled", "session_id": selected["session_id"],
        "run_id": manifest["run_id"], "segment_id": manifest["segment_id"],
        "environment_sha256": io.digest(io.canonical(spec["locked"])),
        "backend_id": _BACKEND[0], "backend_version": _BACKEND[1],
        "source_sha256": selected["source_sha256"],
        "row": deepcopy(spec["rows"][number]),
        "layout": episode["template"]["layout_sha256"],
        "split": episode["split"],
    }


def _scope(locked):
    return ["controlled", io.digest(io.canonical(locked)), *_BACKEND]


class _SealedRowsTests(unittest.TestCase):
    def test_reads_real_compressed_metadata(self):
        with tempfile.TemporaryDirectory(prefix="iv-release-sealed-") as tmp:
            root = Path(tmp)
            episode = _episode(0, "ep", "step")
            locked = {"resources": "r", "version": 1}
            spec = _case(root, "plan", [episode], locked)
            records = list(release._sealed_rows(spec["run"], spec["selected"]))
            self.assertEqual(len(records), 1)
            manifest, row = records[0]
            self.assertEqual(manifest, spec["manifests"][0])
            self.assertEqual(row, spec["rows"][0])

    def test_rejects_changed_source_before_reading_frame_index(self):
        with tempfile.TemporaryDirectory(prefix="iv-release-sealed-") as tmp:
            root = Path(tmp)
            spec = _case(root, "plan", [_episode(0, "ep", "step")],
                         {"resources": "r", "version": 1})
            source = spec["run"] / "segments" / "ep" / "source.json"
            source.write_bytes(source.read_bytes() + b" ")
            with self.assertRaisesRegex(ReplayError, "source changed after verification"):
                list(release._sealed_rows(spec["run"], spec["selected"]))

    def test_rejects_changed_frame_index_or_compressed_digest(self):
        with tempfile.TemporaryDirectory(prefix="iv-release-sealed-") as tmp:
            root = Path(tmp)
            spec = _case(root, "plan", [_episode(0, "ep", "step")],
                         {"resources": "r", "version": 1})
            index_path = spec["run"] / "segments" / "ep" / "frames.jsonl.zst"
            replacement = zstandard.ZstdCompressor().compress(io.canonical({
                **spec["rows"][0], "pixels_sha256": "f" * 64,
            }))
            index_path.write_bytes(replacement)
            with self.assertRaisesRegex(ReplayError, "frame index changed after verification"):
                list(release._sealed_rows(spec["run"], spec["selected"]))


class _ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="iv-release-review-")
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.dictionary = root / "dictionary.json"
        self.tests = root / "tests.json"
        self.dictionary.write_bytes(b'{"dictionary":true}')
        self.tests.write_bytes(b'{"tests":true}')
        self.scope = _scope({"resources": "r", "version": 1})
        self.report = {
            "selected_sha256": "s" * 64,
            "selections": {"plan": "t" * 64},
            "quotas": {"quotas_met": True, "gaps": []},
        }

    def _proofs(self, *, scope=None, rules="rules", resources="resources", report=None):
        scope = self.scope if scope is None else scope
        report = self.report if report is None else report
        return {
            "rules": rules, "resources": resources,
            "coverage": io.digest(io.canonical(report)),
            "dictionary": io.digest(self.dictionary.read_bytes()),
            "tests": io.digest(self.tests.read_bytes()),
        }

    def _approval(self, *, scope=None, rules="rules", resources="resources", report=None):
        proofs = self._proofs(scope=scope, rules=rules, resources=resources, report=report)
        pin = io.digest(io.canonical([self.scope if scope is None else scope, proofs]))
        return ReleaseReview(self.dictionary, self.tests, pin)

    def test_returns_proofs_for_exact_pin(self):
        approval = self._approval()
        proof = release._review(self.scope, "rules", "resources", self.report, approval)
        self.assertEqual(proof, self._proofs())

    def test_rejects_incomplete_coverage_before_approval(self):
        for report in (
            {**self.report, "quotas": {"quotas_met": False, "gaps": []}},
            {**self.report, "quotas": {"quotas_met": True, "gaps": ["B.bin0.train"]}},
        ):
            with (self.subTest(report=report), self.assertRaisesRegex(
                    ReplayError, "controlled coverage incomplete")):
                release._review(self.scope, "rules", "resources", report, None)

    def test_requires_independent_release_review_instance(self):
        for approval in (None, SimpleNamespace(
                dictionary=self.dictionary, tests=self.tests, pin="p" * 64)):
            with (self.subTest(approval=approval), self.assertRaisesRegex(
                    ReplayError, "independent dictionary and test approval required")):
                release._review(self.scope, "rules", "resources", self.report, approval)

    def test_rejects_wrong_scope_rules_resources_report_or_pin(self):
        approval = self._approval()
        wrong_scope = _scope({"resources": "other", "version": 1})
        wrong_pin = ReleaseReview(self.dictionary, self.tests, "p" * 64)
        cases = (
            ("scope", wrong_scope, "rules", "resources", self.report, approval),
            ("rules", self.scope, "other-rules", "resources", self.report, approval),
            ("resources", self.scope, "rules", "other-resources", self.report, approval),
            ("report digest", self.scope, "rules", "resources",
             {**self.report, "selected_sha256": "u" * 64}, approval),
            ("pin", self.scope, "rules", "resources", self.report, wrong_pin),
        )
        for name, scope, rules, resources, report, candidate in cases:
            with (self.subTest(name=name), self.assertRaisesRegex(
                    ReplayError, "controlled review pin mismatch")):
                release._review(scope, rules, resources, report, candidate)

    def test_rejects_changed_or_empty_dictionary_and_test_evidence(self):
        approval = self._approval()
        self.dictionary.write_bytes(b'{"dictionary":false}')
        with self.assertRaisesRegex(ReplayError, "controlled review pin mismatch"):
            release._review(self.scope, "rules", "resources", self.report, approval)
        self.dictionary.write_bytes(b'{"dictionary":true}')
        self.tests.write_bytes(b'{"tests":false}')
        with self.assertRaisesRegex(ReplayError, "controlled review pin mismatch"):
            release._review(self.scope, "rules", "resources", self.report, approval)

        self.dictionary.write_bytes(b"")
        with self.assertRaisesRegex(ReplayError, "empty dictionary evidence"):
            release._review(self.scope, "rules", "resources", self.report, approval)
        self.dictionary.write_bytes(b'{"dictionary":true}')
        self.tests.write_bytes(b"")
        with self.assertRaisesRegex(ReplayError, "empty tests evidence"):
            release._review(self.scope, "rules", "resources", self.report, approval)


class _ReleasePolicyFactoryTests(unittest.TestCase):
    def _stack(self, specs, *, rules=_RULES, environment=None, registry=None,
               inventory=None, verify=None, exposure=None, coverage_value=None,
               review_value="proof"):
        stack = ExitStack()
        self.addCleanup(stack.close)
        calls = SimpleNamespace(registry=[], verify=[], exposure=[], coverage=[], review=[],
                                environment=[])
        environment = environment or (lambda game, wine, *, include=None: specs[next(iter(specs))]["locked"])
        registry = registry or (lambda *args: "registry")
        if inventory is None:
            inventory = {"rooms": [_template(selected=True), _template(index=1, selected=True)]}

        def verify_plan(*args):
            calls.verify.append(args)
            if verify is not None:
                return verify(*args)
            return inventory

        def exposure_plan(*args):
            calls.exposure.append(args)
            if exposure is not None:
                return exposure(*args)
            episodes = args[1]
            return {episode["episode_id"]: "extra" for episode in episodes}

        def registry_call(*args):
            calls.registry.append(args)
            return registry(*args)

        def coverage_call(*args):
            calls.coverage.append(args)
            if coverage_value is not None:
                return coverage_value(*args) if callable(coverage_value) else coverage_value
            return {"selected_sha256": "s" * 64, "quotas": {"quotas_met": True, "gaps": {}}}

        def review_call(*args):
            calls.review.append(args)
            if callable(review_value):
                return review_value(*args)
            return review_value

        def environment_call(game, wine, *, include=None):
            calls.environment.append((game, wine, include))
            return environment(game, wine, include=include)

        stack.enter_context(patch.object(release.audit, "verified_inputs",
                                         _verified_inputs(specs)))
        stack.enter_context(patch.object(
            release, "_rules_digest", lambda: rules() if callable(rules) else rules))
        stack.enter_context(patch.object(release, "_registry", registry_call))
        stack.enter_context(patch.object(release.recipe, "verify_original_plan", verify_plan))
        stack.enter_context(patch.object(release, "loaded_room_roles", exposure_plan))
        stack.enter_context(patch.object(release.recipe, "environment", environment_call))
        stack.enter_context(patch.object(release, "_selection_coverage", coverage_call))
        stack.enter_context(patch.object(release, "_review", review_call))
        return calls

    def test_factory_binds_selection_validation_plan_and_certification(self):
        with tempfile.TemporaryDirectory(prefix="iv-release-factory-") as tmp:
            root = Path(tmp)
            locked = {"resources": "resources-1", "version": 1}
            episodes = [
                _episode(0, "ep1", "step1", "train", "a" * 64),
                _episode(1, "ep2", "step2", "validation", "d" * 64),
            ]
            spec = _case(root, "plan-1", episodes, locked)
            folder = root / "plan-dir"
            folder.mkdir()
            specs = {folder: spec}
            calls = self._stack(specs)
            policy = release.release_policy(
                [(folder, spec["run"])], Path("game"), Path("wine"),
                include=Path("includes"), review=ReleaseReview(
                    Path("dictionary"), Path("tests"), "p" * 64))

            self.assertEqual(policy.semantics_sha256, _RULES)
            self.assertEqual(policy.registry, "registry")
            self.assertEqual(policy.tasks, projection.PROJECTION_TASKS)
            self.assertEqual(policy.task_rejections, projection.TASK_REJECTIONS)
            self.assertIs(policy.validate_rejections, projection.validate_rejections)
            self.assertEqual(policy.trusted_exports, frozenset())
            self.assertEqual(
                policy.required_frames,
                frozenset(item["frame_uid"] for item in spec["selected"]))

            self.assertEqual(calls.registry, [(Path("game"), locked, spec["visual"])])
            self.assertEqual(calls.verify, [(
                "plan-1", locked, spec["config"], episodes, Path("game"), spec["visual"])])
            self.assertEqual(calls.exposure, [(
                {"rooms": [_template(selected=True), _template(index=1, selected=True)]},
                episodes, {"ep1", "ep2"})])

            for number in range(2):
                policy.validate_frame(_frame(spec, number))
            forged = _frame(spec)
            forged["row"]["timestamp_ns"] += 1
            with self.assertRaisesRegex(ReplayError, "frame outside the verified controlled selection"):
                policy.validate_frame(forged)

            scope = _scope(locked)
            proof = policy.certify(scope, [])
            self.assertEqual(proof, "proof")
            self.assertEqual(calls.coverage[0][0], [])
            self.assertEqual(set(calls.coverage[0][2]), {
                item["frame_uid"] for item in spec["selected"]})
            report = calls.review[0][3]
            self.assertEqual(report["selected_sha256"], "s" * 64)
            self.assertEqual(report["selections"], {
                "plan-1": io.digest(runner.selection_bytes(spec["selected"]))})
            expected_resources = io.digest(io.canonical([
                scope, locked["resources"], io.digest(io.canonical(spec["visual"]))]))
            self.assertEqual(calls.review[0][:3], (scope, _RULES, expected_resources))
            self.assertEqual(calls.review[0][4].pin, "p" * 64)
            self.assertEqual(calls.environment, [(Path("game"), Path("wine"), Path("includes"))])

    def test_group_gate_combines_baselines_across_plans_but_never_uses_an_extra(self):
        with tempfile.TemporaryDirectory(prefix="iv-release-groups-") as tmp:
            root = Path(tmp)
            locked = {"resources": "r"}
            a, b = root / "a", root / "b"
            first = _case(root, "a", [_episode(0, "a", "s"), _episode(1, "extra", "t")],
                          locked, profile="layouts", name="run-a")
            second = _case(root, "b", [_episode(0, "b", "s")], locked, profile="rooms", name="run-b")
            second["episodes"][0]["template"]["index"] = 1
            inventory = {"rooms": [_template(selected=True), _template(index=1, selected=True, subtype=1),
                                    _template("gap.stb", selected=True, load_gap="missing_matching_stage_path")]}

            def roles(catalog, episodes, captured):
                return {uid: "extra" if uid == "extra" else "baseline" for uid in captured}

            calls = self._stack({a: first, b: second}, inventory=inventory, exposure=roles)
            for plans, loaded in (([a], 1), ([b, a], 2), ([a, b], 2)):
                captures = [(p, (first if p == a else second)["run"]) for p in plans]
                policy = release.release_policy(captures, Path("game"), Path("wine"))
                policy.certify(_scope(locked), [])
                quotas = calls.review[-1][3]["quotas"]
                self.assertEqual(quotas["normal_group_progress"]["baseline_loaded"], loaded)
                self.assertEqual(quotas["normal_group_progress"]["missing_destination_by_file"],
                                 {"gap.stb": 1})
                if loaded < 2:
                    self.assertEqual(quotas["gaps"]["rooms.baseline_groups"], {"actual": 1, "minimum": 2})
                    self.assertFalse(quotas["quotas_met"])
                else:
                    self.assertNotIn("rooms.baseline_groups", quotas["gaps"])

    def test_factory_binds_regenerated_baseline_per_episode_and_rejects_mixed_roles(self):
        with tempfile.TemporaryDirectory(prefix="iv-release-roles-") as tmp:
            root = Path(tmp)
            folder = root / "plan"
            episodes = [_episode(0, "a", "step1"), _episode(1, "b", "step2")]
            spec = _case(root, "p", episodes, {"resources": "r"}, profile="layouts")
            roles = {"a": "baseline", "b": "extra"}
            calls = self._stack({folder: spec}, exposure=lambda *_: roles)

            def factory():
                return release.release_policy([(folder, spec["run"])], Path("game"), Path("wine"))

            factory().certify(_scope(spec["locked"]), [])
            frames = calls.coverage[0][2]
            self.assertEqual({uid: item.baseline for uid, item in frames.items()},
                             {"c:p:a:step1": True, "c:p:b:step2": False})
            for invalid in ({"a": "baseline", "x": "extra"}, {"a": "baseline", "b": "doors"}):
                roles = invalid
                with self.assertRaisesRegex(ReplayError, "missing original template"):
                    factory()
            roles = {"a": "baseline", "b": "extra"}
            spec["config"]["profile"] = "pilot"
            with self.assertRaisesRegex(ReplayError, "unexpected original baseline"):
                factory()

    def test_factory_rejects_incompatible_field_matrix(self):
        mutations = {
            "schema": lambda config: config.update(schema_version="1.0"),
            "view": lambda config: config.update(view_profile="other"),
            "missing field": lambda config: config["fields"].pop(next(iter(config["fields"]))),
            "extra field": lambda config: config["fields"].update({"extra": "rule"}),
        }
        for name, mutate in mutations.items():
            with tempfile.TemporaryDirectory(prefix="iv-release-factory-") as tmp:
                root = Path(tmp)
                locked = {"resources": "r", "version": 1}
                spec = _case(root, "plan", [_episode(0, "ep", "step")], locked)
                mutate(spec["config"])
                folder = root / "plan-dir"
                folder.mkdir()
                self._stack({folder: spec})
                with (self.subTest(name=name), self.assertRaisesRegex(
                        ReplayError, "incompatible controlled field matrix")):
                    release.release_policy([(folder, spec["run"])], Path("game"), Path("wine"))

    def test_factory_rejects_non_targeted_diagnostic_profile(self):
        with tempfile.TemporaryDirectory(prefix="iv-release-factory-") as tmp:
            root = Path(tmp)
            spec = _case(root, "plan", [_episode(0, "ep", "step")],
                         {"resources": "r", "version": 1}, profile="probe")
            folder = root / "plan-dir"
            folder.mkdir()
            calls = self._stack({folder: spec})
            with self.assertRaisesRegex(ReplayError, "diagnostic profile cannot supply training frames"):
                release.release_policy([(folder, spec["run"])], Path("game"), Path("wine"))
            self.assertEqual(calls.verify, [])
            self.assertEqual(calls.exposure, [])

    def test_factory_requires_complete_regenerated_original_plan(self):
        with tempfile.TemporaryDirectory(prefix="iv-release-factory-") as tmp:
            root = Path(tmp)
            locked = {"resources": "r", "version": 1}
            episodes = [_episode(0, "ep1", "step1"), _episode(1, "ep2", "step2", "validation")]

            def missing(*args):
                raise ValueError("incomplete original request set")

            def partial(*args):
                return {"ep1": "baseline"}

            cases = (
                ("verification failure", missing, None, "incomplete original request set"),
                ("partial template set", None, partial,
                 "missing original template or targeted episode"),
            )
            for name, verify, exposure, message in cases:
                spec = _case(root, f"plan-{name}", episodes, locked, name=f"run-{name}")
                folder = root / f"plan-{name}"
                folder.mkdir()
                self._stack({folder: spec}, verify=verify, exposure=exposure)
                with (self.subTest(name=name), self.assertRaisesRegex(ValueError, message)):
                    release.release_policy([(folder, spec["run"])], Path("game"), Path("wine"))

            odd = [_episode(0, "ep1", "step1", "diagnostic")]
            spec = _case(root, "plan-split", odd, locked, name="run-split")
            folder = root / "plan-split"
            folder.mkdir()
            self._stack({folder: spec})
            with self.assertRaisesRegex(ReplayError, "missing original template or targeted episode"):
                release.release_policy([(folder, spec["run"])], Path("game"), Path("wine"))

    def test_factory_rejects_repeated_recipe_plan(self):
        with tempfile.TemporaryDirectory(prefix="iv-release-factory-") as tmp:
            root = Path(tmp)
            locked = {"resources": "r", "version": 1}
            spec = _case(root, "same-plan", [_episode(0, "ep", "step")], locked)
            first, second = root / "plan-a", root / "plan-b"
            first.mkdir()
            second.mkdir()
            calls = self._stack({first: spec, second: spec})
            with self.assertRaisesRegex(ReplayError, "repeated plan or excessive controlled selection"):
                release.release_policy(
                    [(first, spec["run"]), (second, spec["run"])],
                    Path("game"), Path("wine"))
            self.assertEqual(len(calls.registry), 1)

    def test_factory_rejects_mixed_controlled_environments(self):
        with tempfile.TemporaryDirectory(prefix="iv-release-factory-") as tmp:
            root = Path(tmp)
            first_locked = {"resources": "r1", "version": 1}
            second_locked = {"resources": "r2", "version": 2}
            first = _case(root, "plan-a", [_episode(0, "ep-a", "step-a")],
                          first_locked, name="run-a")
            second = _case(root, "plan-b", [_episode(0, "ep-b", "step-b")],
                           second_locked, name="run-b")
            folder_a, folder_b = root / "plan-a", root / "plan-b"
            folder_a.mkdir()
            folder_b.mkdir()
            calls = self._stack({folder_a: first, folder_b: second})
            with self.assertRaisesRegex(ReplayError, "mixed controlled environments"):
                release.release_policy(
                    [(folder_a, first["run"]), (folder_b, second["run"])],
                    Path("game"), Path("wine"))
            self.assertEqual(len(calls.registry), 1)
            self.assertEqual(len(calls.verify), 1)

    def test_factory_rejects_rules_changed_during_verification_or_empty_selection(self):
        with tempfile.TemporaryDirectory(prefix="iv-release-factory-") as tmp:
            root = Path(tmp)
            spec = _case(root, "plan", [_episode(0, "ep", "step")],
                         {"resources": "r", "version": 1})
            folder = root / "plan-dir"
            folder.mkdir()
            self._stack({folder: spec}, rules=_RULES)
            with (patch.object(release, "_rules_digest", side_effect=[_RULES, "c" * 64]),
                  self.assertRaisesRegex(
                      ReplayError, "empty selection or rules changed during verification")):
                release.release_policy([(folder, spec["run"])], Path("game"), Path("wine"))

            with self.assertRaisesRegex(
                    ReplayError, "empty selection or rules changed during verification"):
                release.release_policy([], Path("game"), Path("wine"))

    def test_certify_rejects_wrong_domain_or_changed_environment_and_rules(self):
        with tempfile.TemporaryDirectory(prefix="iv-release-factory-") as tmp:
            root = Path(tmp)
            locked = {"resources": "r", "version": 1}
            spec = _case(root, "plan", [_episode(0, "ep", "step")], locked)
            folder = root / "plan-dir"
            folder.mkdir()
            state = {"locked": locked, "rules": _RULES}
            self._stack(
                {folder: spec},
                rules=lambda: state["rules"],
                environment=lambda game, wine, *, include=None: state["locked"])
            policy = release.release_policy([(folder, spec["run"])], Path("game"), Path("wine"))

            scope = _scope(locked)
            with self.assertRaisesRegex(ReplayError, "unregistered controlled domain"):
                policy.certify(["controlled", "f" * 64, *_BACKEND], [])

            state["locked"] = {"resources": "other", "version": 1}
            with self.assertRaisesRegex(ReplayError, "rules or environment changed during replay"):
                policy.certify(scope, [])
            state["locked"] = locked
            state["rules"] = "c" * 64
            with self.assertRaisesRegex(ReplayError, "rules or environment changed during replay"):
                policy.certify(scope, [])

    def test_targeted_selection_skips_original_plan_and_is_not_trainable(self):
        with tempfile.TemporaryDirectory(prefix="iv-release-factory-") as tmp:
            root = Path(tmp)
            locked = {"resources": "r", "version": 1}
            spec = _case(root, "plan-target", [_episode(0, "ep", "step", "targeted", layout=None)],
                         locked, profile="probe")
            folder = root / "plan-dir"
            folder.mkdir()
            calls = self._stack({folder: spec})
            policy = release.release_policy([(folder, spec["run"])], Path("game"), Path("wine"))
            self.assertEqual(calls.verify, [])
            self.assertEqual(calls.exposure, [])
            self.assertEqual(policy.required_frames, frozenset(item["frame_uid"] for item in spec["selected"]))
            with self.assertRaisesRegex(ReplayError, "frame outside the verified controlled selection"):
                policy.validate_frame({
                    "origin": "controlled", "session_id": "sess",
                    "run_id": spec["manifests"][0]["run_id"],
                    "segment_id": spec["manifests"][0]["segment_id"],
                    "environment_sha256": io.digest(io.canonical(locked)),
                    "backend_id": _BACKEND[0], "backend_version": _BACKEND[1],
                    "source_sha256": spec["selected"][0]["source_sha256"],
                    "row": deepcopy(spec["rows"][0]), "layout": None, "split": "targeted",
                })
