import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from machboost import models
from machboost.models import (
    DFLASH_ALIASES,
    MODEL_ALIASES,
    OLLAMA_MLX_ALIASES,
    _cached_snapshot_path,
    _capabilities_from_model_metadata,
    alias_rows,
    backend_available,
    cached_model_is_vision,
    cached_repo_path,
    catalog_rows,
    delete_cached_repositories,
    model_repositories,
    model_targets,
    ollama_executable,
    preflight_model,
    repository_download_state,
    resolve_model,
    search_huggingface_models,
    select_backend_for_repo,
)


class ModelCatalogTests(unittest.TestCase):
    def test_gemma_pipe_tool_protocol_is_reported_as_native_tools(self):
        capabilities = _capabilities_from_model_metadata(
            "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit",
            "mlx",
            {
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"],
                "vision_config": {},
            },
            "<|tool>declaration:list_files{}<tool|>"
            "<|tool_call>call:list_files{path:<|\"|>src<|\"|>}<tool_call|>",
        )

        self.assertIn("vision", capabilities)
        self.assertIn("tools", capabilities)

    def test_live_huggingface_search_returns_unverified_mlx_models(self):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return None

            def read(self):
                return json.dumps(
                    [
                        {
                            "id": "mlx-community/Gemma-3-4B-it-4bit",
                            "pipeline_tag": "image-text-to-text",
                            "tags": ["mlx", "vision", "tool-use"],
                            "downloads": 1234,
                        }
                    ]
                ).encode("utf-8")

        with (
            patch("machboost.models.urlopen", return_value=Response()) as fetch,
            patch("machboost.models.cached_repo_path", return_value=None),
        ):
            rows = search_huggingface_models("gemma", limit=8)

        request = fetch.call_args.args[0]
        self.assertIn("search=gemma", request.full_url)
        self.assertIn("filter=mlx", request.full_url)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["name"], "mlx-community/Gemma-3-4B-it-4bit")
        self.assertEqual(rows[0]["backend"], "mlx-vlm")
        self.assertIn("vision", rows[0]["capabilities"])
        self.assertIn("tools", rows[0]["capabilities"])
        self.assertEqual(rows[0]["support"], "unverified")
        self.assertFalse(rows[0]["tested"])

    def test_live_huggingface_search_ignores_short_queries(self):
        with patch("machboost.models.urlopen") as fetch:
            self.assertEqual(search_huggingface_models("g"), [])
        fetch.assert_not_called()

    def test_ollama_executable_honors_native_app_override(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory, "ollama")
            executable.write_text("#!/bin/sh\n", encoding="utf-8")
            executable.chmod(0o755)
            with (
                patch.dict("os.environ", {"OLLAMA_BINARY": str(executable)}),
                patch("machboost.models.shutil.which", return_value=None),
            ):
                located = ollama_executable()

        self.assertEqual(located, str(executable.resolve()))

    def test_ollama_mlx_backend_uses_runtime_locator(self):
        with (
            patch("machboost.models.platform.system", return_value="Darwin"),
            patch("machboost.models.platform.machine", return_value="arm64"),
            patch("machboost.models.ollama_executable", return_value="/Applications/Ollama.app/ollama"),
        ):
            self.assertTrue(backend_available("ollama-mlx"))

    def test_short_alias_prefers_mlx_when_available(self):
        with patch("machboost.models.native_mlx_available", return_value=True):
            resolution = resolve_model("qwen2.5:3b")

        self.assertEqual(resolution.backend, "mlx")
        self.assertEqual(resolution.model, "mlx-community/Qwen2.5-3B-Instruct-4bit")
        self.assertEqual(resolution.alias, "qwen2.5:3b")

    def test_short_alias_falls_back_to_hugging_face(self):
        with patch("machboost.models.native_mlx_available", return_value=False):
            resolution = resolve_model("qwen2.5:3b")

        self.assertEqual(resolution.backend, "hf")
        self.assertEqual(resolution.model, "Qwen/Qwen2.5-3B-Instruct")

    def test_explicit_backend_overrides_platform_selection(self):
        with patch("machboost.models.native_mlx_available", return_value=True):
            resolution = resolve_model("qwen2.5-coder:3b", backend="hf")

        self.assertEqual(resolution.backend, "hf")
        self.assertEqual(resolution.model, "Qwen/Qwen2.5-Coder-3B-Instruct")

    def test_full_repo_id_passes_through(self):
        resolution = resolve_model("mlx-community/custom-model", backend="auto")

        self.assertEqual(resolution.model, "mlx-community/custom-model")
        self.assertEqual(resolution.backend, "mlx")
        self.assertIsNone(resolution.alias)

    def test_cached_gemma4_config_selects_mlx_vlm_without_vision_in_repo_name(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory)
            snapshot.joinpath("config.json").write_text(
                json.dumps(
                    {
                        "model_type": "gemma4",
                        "architectures": ["Gemma4ForConditionalGeneration"],
                        "vision_config": {"model_type": "gemma4_vision"},
                    }
                ),
                encoding="utf-8",
            )
            with patch("machboost.models._cached_snapshot_path", return_value=snapshot):
                resolution = resolve_model(
                    "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"
                )

        self.assertEqual(resolution.backend, "mlx-vlm")

    def test_explicit_dflash_backend_resolves_mlx_target_for_hybrid_alias(self):
        resolution = resolve_model("qwen3.5:9b", backend="dflash")

        self.assertEqual(resolution.backend, "dflash")
        self.assertEqual(resolution.model, "mlx-community/Qwen3.5-9B-MLX-bf16")
        self.assertEqual(resolution.alias, "qwen3.5:9b")

    def test_explicit_dflash_backend_rejects_unsupported_alias(self):
        with self.assertRaisesRegex(ValueError, "supported aliases"):
            resolve_model("llama3.2:3b", backend="dflash")

    def test_dflash_alias_selects_accelerated_backend_without_custom_options(self):
        resolution = resolve_model("qwen3.5:4b-dflash")

        self.assertEqual(resolution.backend, "dflash")
        self.assertEqual(resolution.model, "mlx-community/Qwen3.5-4B-MLX-bf16")
        self.assertEqual(resolution.alias, "qwen3.5:4b-dflash")

    def test_dflash_alias_rejects_incompatible_backend_override(self):
        with self.assertRaisesRegex(ValueError, "requires the DFlash backend"):
            resolve_model("qwen3.5:4b-dflash", backend="mlx")

    def test_dflash_alias_lists_target_and_draft_repositories(self):
        self.assertEqual(
            model_repositories("qwen3.5:9b-dflash"),
            (
                "mlx-community/Qwen3.5-9B-MLX-bf16",
                "z-lab/Qwen3.5-9B-DFlash",
            ),
        )

    def test_muse_glimmer_alias_prefers_native_mlx_vlm(self):
        with patch("machboost.models.native_mlx_vlm_available", return_value=True):
            resolution = resolve_model("muse-glimmer:30b")

        self.assertEqual(resolution.backend, "mlx-vlm")
        self.assertEqual(
            resolution.model,
            "mlx-community/Muse-Glimmer-30B-4bit",
        )
        self.assertEqual(resolution.alias, "muse-glimmer:30b")

    def test_muse_glimmer_keeps_explicit_ollama_mlx_fallback(self):
        resolution = resolve_model("muse-glimmer:30b-mlx")
        self.assertEqual(resolution.backend, "ollama-mlx")
        self.assertEqual(resolution.model, "muse-glimmer:30b-mlx")

    def test_muse_glimmer_rejects_incompatible_backend_override(self):
        with self.assertRaisesRegex(ValueError, "requires Ollama's MLX backend"):
            resolve_model("muse-glimmer:30b-mlx", backend="mlx-vlm")

    def test_muse_glimmer_lists_native_repository_as_lifecycle_target(self):
        self.assertEqual(
            model_repositories("muse-glimmer:30b", backend="mlx-vlm"),
            ("mlx-community/Muse-Glimmer-30B-4bit",),
        )
        self.assertEqual(
            model_targets("muse-glimmer:30b"),
            {
                "mlx-community/Muse-Glimmer-30B-4bit",
                "meta-models/Muse-Glimmer-30B",
            },
        )

    def test_catalog_rows_are_stable_and_sorted(self):
        rows = alias_rows()

        expected_names = sorted(
            (
                *MODEL_ALIASES,
                *DFLASH_ALIASES,
                *{item.name for item in OLLAMA_MLX_ALIASES.values()},
            )
        )
        self.assertEqual([row["name"] for row in rows], expected_names)
        self.assertTrue(all(row["mlx"] or row["hf"] for row in rows))

    def test_desktop_catalog_includes_capabilities_and_resource_guidance(self):
        with (
            patch("machboost.models.cached_repo_path", return_value=None),
            patch("machboost.models.backend_available", return_value=True),
        ):
            rows = catalog_rows()

        llama = next(row for row in rows if row["name"] == "llama3.2:3b")
        vision = next(row for row in rows if row["name"] == "qwen3-vl:4b")
        self.assertEqual(llama["capabilities"], ["chat", "completion"])
        self.assertEqual(vision["capabilities"], ["chat", "vision"])
        self.assertGreater(llama["download_size_gb"], 0)
        self.assertTrue(vision["recommended"])
        self.assertFalse(vision["cached"])

    def test_muse_glimmer_catalog_reports_installed_capabilities(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(
                directory,
                "manifests",
                "registry.ollama.ai",
                "library",
                "muse-glimmer",
                "30b-mlx",
            )
            manifest.parent.mkdir(parents=True)
            manifest.write_text(
                json.dumps({"layers": [{"size": 20_000_000_000}, {"size": 1_000_000_000}]}),
                encoding="utf-8",
            )
            with (
                patch.dict("os.environ", {"OLLAMA_MODELS": directory}),
                patch("machboost.models.cached_repo_path", return_value=None),
                patch("machboost.models.backend_available", return_value=True),
            ):
                rows = catalog_rows(include_cached_repositories=False)
                preflight = preflight_model("muse-glimmer:30b-mlx")

        muse = next(row for row in rows if row["name"] == "muse-glimmer:30b")
        ollama_fallback = next(
            row for row in rows if row["name"] == "muse-glimmer:30b-mlx"
        )
        self.assertEqual(muse["backend"], "mlx-vlm")
        self.assertEqual(
            muse["capabilities"],
            ["chat", "completion", "vision", "reasoning", "tools"],
        )
        self.assertEqual(muse["context_length"], 131_072)
        self.assertTrue(muse["recommended"])
        self.assertEqual(ollama_fallback["disk_size_gb"], 21.0)
        self.assertTrue(ollama_fallback["cached"])
        self.assertTrue(preflight["supported"])
        self.assertEqual(preflight["model_type"], "muse_glimmer")

    def test_desktop_catalog_requires_both_dflash_repositories_in_cache(self):
        target = Path("/tmp/dflash-target")
        draft = Path("/tmp/dflash-draft")

        def cached(model):
            if model == "mlx-community/Qwen3.5-4B-MLX-bf16":
                return target
            if model == "z-lab/Qwen3.5-4B-DFlash":
                return draft
            return None

        with (
            patch("machboost.models.cached_repo_path", side_effect=cached),
            patch("machboost.models.backend_available", return_value=True),
            patch("machboost.models._directory_size_gb", return_value=1.0),
        ):
            rows = catalog_rows(include_cached_repositories=False)

        accelerated = next(row for row in rows if row["name"] == "qwen3.5:4b-dflash")
        experimental = next(row for row in rows if row["name"] == "qwen3.5:9b-dflash")
        self.assertEqual(accelerated["backend"], "dflash")
        self.assertEqual(accelerated["draft_repository"], "z-lab/Qwen3.5-4B-DFlash")
        self.assertTrue(accelerated["cached"])
        self.assertEqual(accelerated["disk_size_gb"], 2.0)
        self.assertFalse(accelerated["experimental"])
        self.assertEqual(accelerated["validation_status"], "passed_bounded_suite")
        self.assertTrue(experimental["experimental"])
        self.assertEqual(experimental["validation_status"], "divergence_observed")

    def test_desktop_catalog_discovers_compatible_custom_mlx_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(
                directory,
                "models--acme--Custom-3B-MLX-4bit",
                "snapshots",
                "revision",
            )
            snapshot.mkdir(parents=True)
            Path(snapshot, "config.json").write_text(
                json.dumps({"model_type": "qwen2"}),
                encoding="utf-8",
            )
            Path(snapshot, "weights.safetensors").write_bytes(b"weights")
            with (
                patch("machboost.models.cached_repo_path", return_value=None),
                patch("machboost.models.backend_available", return_value=True),
                patch("machboost.models._validate_cached_mlx_architecture") as validate,
            ):
                rows = catalog_rows(cache_dirs=[Path(directory)])

        custom = next(
            row for row in rows if row["name"] == "acme/Custom-3B-MLX-4bit"
        )
        self.assertTrue(custom["cached"])
        self.assertEqual(custom["backend"], "mlx")
        self.assertEqual(custom["support"], "ready")
        self.assertFalse(custom["tested"])
        self.assertGreater(custom["disk_size_gb"], 0)
        validate.assert_called_once()

    def test_desktop_catalog_reports_unsupported_custom_architecture(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(
                directory,
                "models--acme--Future-MLX-4bit",
                "snapshots",
                "revision",
            )
            snapshot.mkdir(parents=True)
            Path(snapshot, "config.json").write_text(
                json.dumps({"model_type": "future_model"}),
                encoding="utf-8",
            )
            Path(snapshot, "weights.safetensors").write_bytes(b"weights")
            with (
                patch("machboost.models.cached_repo_path", return_value=None),
                patch("machboost.models.backend_available", return_value=True),
                patch(
                    "machboost.models._validate_cached_mlx_architecture",
                    side_effect=ValueError("future_model is not supported"),
                ),
            ):
                rows = catalog_rows(cache_dirs=[Path(directory)])

        custom = next(
            row for row in rows if row["name"] == "acme/Future-MLX-4bit"
        )
        self.assertEqual(custom["support"], "unsupported")
        self.assertIn("not supported", custom["support_reason"])

    def test_preflight_reports_supported_local_mlx_architecture(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(
                json.dumps({"model_type": "qwen2"}),
                encoding="utf-8",
            )
            with (
                patch("machboost.models.backend_available", return_value=True),
                patch("machboost.models._validate_mlx_architecture") as validate,
            ):
                result = preflight_model(directory, "mlx")

        self.assertTrue(result["cached"])
        self.assertTrue(result["supported"])
        self.assertEqual(result["model_type"], "qwen2")
        validate.assert_called_once()

    def test_preflight_infers_muse_capabilities_from_local_response_template(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "muse_glimmer",
                        "architectures": ["MuseGlimmerForConditionalGeneration"],
                        "vision_config": {"model_type": "siglip_vision_model"},
                        "text_config": {"max_position_embeddings": 131_072},
                    }
                ),
                encoding="utf-8",
            )
            Path(directory, "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "response_template": {
                            "fields": {
                                "content": {"open_pattern": r"to=user<\|message\|>"},
                                "reasoning_content": {
                                    "open_pattern": r"to=self<\|message\|>",
                                    "close": "<|eom|>",
                                },
                                "tool_calls": {
                                    "open_pattern": r"<atem:invoke\b[^>]*>",
                                    "close": "</atem:invoke>",
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch("machboost.models.backend_available", return_value=True),
                patch("machboost.models._validate_mlx_architecture"),
            ):
                result = preflight_model(directory, "mlx-vlm")

        self.assertEqual(
            result["capabilities"],
            ["chat", "vision", "reasoning", "tools"],
        )
        self.assertEqual(result["context_length"], 131_072)

    def test_preflight_infers_reasoning_and_tools_for_unlisted_local_models(self):
        fixtures = (
            (
                "qwen3_8",
                "{% if enable_thinking %}<think>{{ reasoning_content }}</think>{% endif %}"
                "{% if tools is defined %}<tool_call>{{ tool_calls }}</tool_call>{% endif %}",
            ),
            (
                "deepseek_v3",
                "<think>{{ message.reasoning_content }}</think>"
                "<tool_call>{{ message.tool_calls }}</tool_call>",
            ),
        )
        for model_type, template in fixtures:
            with self.subTest(model_type=model_type), tempfile.TemporaryDirectory() as directory:
                Path(directory, "config.json").write_text(
                    json.dumps(
                        {
                            "model_type": model_type,
                            "max_position_embeddings": 65_536,
                        }
                    ),
                    encoding="utf-8",
                )
                Path(directory, "tokenizer_config.json").write_text(
                    json.dumps({"chat_template": template}),
                    encoding="utf-8",
                )
                with (
                    patch("machboost.models.backend_available", return_value=True),
                    patch("machboost.models._validate_mlx_architecture"),
                ):
                    result = preflight_model(directory, "mlx")

                self.assertIn("reasoning", result["capabilities"])
                self.assertIn("tools", result["capabilities"])
                self.assertEqual(result["context_length"], 65_536)

    def test_preflight_exposes_unsupported_architecture_reason(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(
                json.dumps({"model_type": "future_model"}),
                encoding="utf-8",
            )
            with (
                patch("machboost.models.backend_available", return_value=True),
                patch(
                    "machboost.models._validate_mlx_architecture",
                    side_effect=ValueError("Model type future_model not supported"),
                ),
            ):
                result = preflight_model(directory, "mlx")

        self.assertFalse(result["supported"])
        self.assertIn("not supported", result["reason"])

    def hub_cache(self, revisions, *, current):
        """Create a Hub cache for organization/model and point lookups at it."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        repository = Path(directory.name, "models--organization--model")
        Path(repository, "refs").mkdir(parents=True)
        Path(repository, "refs", "main").write_text(current, encoding="utf-8")
        for name, files in revisions.items():
            snapshot = Path(repository, "snapshots", name)
            snapshot.mkdir(parents=True)
            for file, content in files.items():
                Path(snapshot, file).write_text(content, encoding="utf-8")
        patcher = patch(
            "machboost.models.default_hf_cache_dirs", return_value=[Path(directory.name)]
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        return Path(repository, "snapshots").resolve()

    def test_a_model_is_cached_without_files_machboost_never_downloads(self):
        snapshots = self.hub_cache(
            {"one": {"config.json": "{}", "weights.safetensors": "x"}}, current="one"
        )
        self.assertEqual(cached_repo_path("organization/model"), snapshots / "one")

    def test_an_update_without_weights_falls_back_to_the_complete_copy(self):
        gemma = json.dumps({"model_type": "gemma4"})
        snapshots = self.hub_cache(
            {
                "old": {"config.json": gemma, "weights.safetensors": "x"},
                "new": {"config.json": gemma},
            },
            current="new",
        )
        self.assertEqual(cached_repo_path("organization/model"), snapshots / "old")
        self.assertEqual(_cached_snapshot_path("organization/model"), snapshots / "new")

    def test_vision_backend_survives_config_only_revision(self):
        self.hub_cache(
            {"new": {"config.json": json.dumps({"model_type": "gemma4"})}}, current="new"
        )
        self.assertIsNone(cached_repo_path("organization/model"))
        self.assertEqual(select_backend_for_repo("organization/model", "mlx"), "mlx-vlm")

    def test_missing_weight_shards_are_not_cached(self):
        index = json.dumps({"weight_map": {"layer": "model-00001-of-00002.safetensors"}})
        self.hub_cache(
            {"one": {"config.json": "{}", "model.safetensors.index.json": index}}, current="one"
        )
        self.assertIsNone(cached_repo_path("organization/model"))

    def test_unknown_or_malformed_names_are_not_cached(self):
        self.hub_cache({}, current="")
        for name in ("organization/other", "plain", "../../etc/passwd", ""):
            with self.subTest(name):
                self.assertIsNone(cached_repo_path(name))

    def test_repository_download_state_aggregates_complete_and_partial_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            repository = "organization/model"
            repository_dir = cache / "models--organization--model"
            snapshot = repository_dir / "snapshots" / "revision"
            blobs = repository_dir / "blobs"
            trees = repository_dir / "trees"
            snapshot.mkdir(parents=True)
            blobs.mkdir()
            trees.mkdir()
            (blobs / "first-sha").write_bytes(b"a" * 8)
            (blobs / "second-sha.download.incomplete").write_bytes(b"b" * 3)
            (snapshot / "first.safetensors").symlink_to(blobs / "first-sha")
            (trees / "revision.json").write_text(
                json.dumps(
                    {
                        "files": {
                            "first.safetensors": {"size": 8, "lfs_sha256": "first-sha"},
                            "second.safetensors": {"size": 12, "lfs_sha256": "second-sha"},
                        }
                    }
                ),
                encoding="utf-8",
            )
            rows = [
                types.SimpleNamespace(
                    commit_hash="revision",
                    filename="first.safetensors",
                    file_size=8,
                    local_path=str(snapshot / "first.safetensors"),
                ),
                types.SimpleNamespace(
                    commit_hash="revision",
                    filename="second.safetensors",
                    file_size=12,
                    local_path=str(snapshot / "second.safetensors"),
                ),
            ]

            state = repository_download_state(repository, rows, cache_dirs=[cache])

        self.assertEqual(state["completed"], 11)
        self.assertEqual(state["total"], 20)
        self.assertEqual(state["files_completed"], 1)
        self.assertEqual(state["files_total"], 2)
        self.assertEqual(state["active_files"], ["second.safetensors"])

    def test_delete_cached_repositories_only_removes_selected_hub_model(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            selected = cache / "models--organization--selected"
            neighbor = cache / "models--organization--neighbor"
            lock = cache / ".locks" / selected.name
            (selected / "blobs").mkdir(parents=True)
            (neighbor / "blobs").mkdir(parents=True)
            lock.mkdir(parents=True)
            (selected / "blobs" / "weights").write_bytes(b"weights")
            (neighbor / "blobs" / "weights").write_bytes(b"keep")

            result = delete_cached_repositories(
                "organization/selected",
                cache_dirs=[cache],
            )

            self.assertTrue(result["removed"])
            self.assertEqual(result["bytes_removed"], len(b"weights"))
            self.assertFalse(selected.exists())
            self.assertFalse(lock.exists())
            self.assertTrue(neighbor.exists())

    def test_alias_targets_include_both_native_backends(self):
        self.assertEqual(
            model_targets("qwen2.5:3b"),
            {
                "mlx-community/Qwen2.5-3B-Instruct-4bit",
                "Qwen/Qwen2.5-3B-Instruct",
            },
        )

    def test_vision_alias_prefers_mlx_vlm_when_available(self):
        with patch("machboost.models.native_mlx_vlm_available", return_value=True):
            resolution = resolve_model("qwen2.5-vl:3b")

        self.assertEqual(resolution.backend, "mlx-vlm")
        self.assertEqual(resolution.model, "mlx-community/Qwen2.5-VL-3B-Instruct-4bit")
        self.assertEqual(resolution.alias, "qwen2.5-vl:3b")

    def test_vision_alias_falls_back_to_hf_vlm(self):
        with patch("machboost.models.native_mlx_vlm_available", return_value=False):
            resolution = resolve_model("qwen2.5-vl:3b")

        self.assertEqual(resolution.backend, "hf-vlm")
        self.assertEqual(resolution.model, "Qwen/Qwen2.5-VL-3B-Instruct")

    def test_explicit_mlx_backend_is_normalized_for_vision_alias(self):
        resolution = resolve_model("qwen2-vl:2b", backend="mlx")

        self.assertEqual(resolution.backend, "mlx-vlm")
        self.assertEqual(resolution.model, "mlx-community/Qwen2-VL-2B-Instruct-4bit")

    def test_full_vision_repo_selects_vlm_backend(self):
        mlx_resolution = resolve_model("mlx-community/Qwen2.5-VL-3B-Instruct-4bit")
        hf_resolution = resolve_model("Qwen/Qwen2.5-VL-3B-Instruct")

        self.assertEqual(mlx_resolution.backend, "mlx-vlm")
        self.assertEqual(hf_resolution.backend, "hf-vlm")

    def test_explicit_mlx_backend_is_normalized_for_full_muse_repo(self):
        resolution = resolve_model(
            "mlx-community/Muse-Glimmer-30B-4bit",
            backend="mlx",
        )

        self.assertEqual(resolution.backend, "mlx-vlm")
        self.assertEqual(
            resolution.model,
            "mlx-community/Muse-Glimmer-30B-4bit",
        )

    def test_vision_alias_targets_include_mlx_and_hf_variants(self):
        self.assertEqual(
            model_targets("qwen2.5-vl:3b"),
            {
                "mlx-community/Qwen2.5-VL-3B-Instruct-4bit",
                "Qwen/Qwen2.5-VL-3B-Instruct",
            },
        )

    def test_sub_10b_qwen_vision_aliases_use_mlx_vlm(self):
        expected = {
            "qwen3-vl:2b": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
            "qwen3-vl:4b": "mlx-community/Qwen3-VL-4B-Instruct-4bit",
            "qwen3-vl:8b": "mlx-community/Qwen3-VL-8B-Instruct-4bit",
            "qwen3.5:0.8b": "mlx-community/Qwen3.5-0.8B-MLX-4bit",
            "qwen3.5:4b": "mlx-community/Qwen3.5-4B-MLX-4bit",
            "qwen3.5:9b": "mlx-community/Qwen3.5-9B-MLX-4bit",
        }

        with patch("machboost.models.native_mlx_vlm_available", return_value=True):
            for alias, model in expected.items():
                with self.subTest(alias=alias):
                    resolution = resolve_model(alias)
                    self.assertEqual(resolution.backend, "mlx-vlm")
                    self.assertEqual(resolution.model, model)


class VisionAnswerTests(unittest.TestCase):
    """Requests ask this every time, so the answer is kept until the config changes."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.model = Path(folder.name) / "model"
        self.model.mkdir()
        self.config = self.model / "config.json"

    def write(self, config, changed):
        self.config.write_text(json.dumps(config), encoding="utf-8")
        os.utime(self.config, ns=(changed, changed))

    def test_the_config_is_read_again_only_after_it_changed(self):
        self.write({"model_type": "llama"}, 1_000_000_000)
        self.assertFalse(cached_model_is_vision(str(self.model)))
        with patch("machboost.models._read_optional_json") as read:
            self.assertFalse(cached_model_is_vision(str(self.model)))
        read.assert_not_called()
        self.write({"model_type": "llama", "vision_config": {"depth": 2}}, 2_000_000_000)
        self.assertTrue(cached_model_is_vision(str(self.model)))

    def test_a_model_that_disappears_is_looked_for_again(self):
        self.write({"model_type": "llava"}, 1_000_000_000)
        self.assertTrue(cached_model_is_vision(str(self.model)))
        self.config.unlink()
        self.assertFalse(cached_model_is_vision(str(self.model)))
        self.write({"model_type": "llava"}, 3_000_000_000)
        self.assertTrue(cached_model_is_vision(str(self.model)))

    def test_endless_spellings_of_one_folder_are_not_all_kept(self):
        self.write({"model_type": "llava"}, 1_000_000_000)
        with patch("machboost.models.VISION_ANSWERS_KEPT", 4):
            for extra in range(12):
                self.assertTrue(cached_model_is_vision(str(self.model) + "/." * extra))
                self.assertLessEqual(len(models._VISION_ANSWERS), 4)

    def test_the_place_to_look_is_part_of_the_question(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            for hub, kind in ((first, "llava"), (second, "llama")):
                snapshot = Path(hub) / "models--someone--thing" / "snapshots" / "abc"
                snapshot.mkdir(parents=True)
                (snapshot / "config.json").write_text(json.dumps({"model_type": kind}))
            with patch.dict(os.environ, {"HF_HUB_CACHE": first}):
                self.assertTrue(cached_model_is_vision("someone/thing"))
            with patch.dict(os.environ, {"HF_HUB_CACHE": second}):
                self.assertFalse(cached_model_is_vision("someone/thing"))


if __name__ == "__main__":
    unittest.main()
