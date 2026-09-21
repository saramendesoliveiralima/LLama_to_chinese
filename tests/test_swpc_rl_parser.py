from pathlib import Path

from src.app_ia.app_model_training import resolve_round_source_model
from src.app_ia.app_rl_swpc_parser import (
    PolicyGradientAgent,
    parse_training_documents,
    score_candidate_sequence,
)
from src.app_ia.app_training_dataset import prepare_training_workspace, save_model_artifacts


def test_score_candidate_sequence_rewards_valid_swpc_mapping():
    feature = {
        "coverage": 1.0,
        "grammar_validity": 1.0,
        "cohesion": 0.8,
    }

    score = score_candidate_sequence(feature)

    assert 0.0 < score <= 1.0


def test_policy_agent_updates_weights():
    agent = PolicyGradientAgent()
    before = dict(agent.weights)

    agent.update({
        "coverage": 1.0,
        "grammar_validity": 1.0,
        "cohesion": 0.5,
    }, reward=0.9)

    after = agent.weights
    assert after["coverage"] != before["coverage"] or after["grammar_validity"] != before["grammar_validity"]


def test_parse_training_documents_reads_texts_and_returns_records(tmp_path):
    sample_dir = tmp_path / "training"
    sample_dir.mkdir()
    (sample_dir / "demo.txt").write_text("水和木", encoding="utf-8")

    records = parse_training_documents(sample_dir)

    assert len(records) == 1
    assert records[0]["source_file"] == "demo.txt"
    assert records[0]["tokens"]


def test_save_model_artifacts_creates_checkpoint_manifest(tmp_path):
    checkpoint_dir = tmp_path / "trained_model"

    result = save_model_artifacts(
        model=None,
        tokenizer=None,
        checkpoint_dir=checkpoint_dir,
        gguf_path=checkpoint_dir / "model.gguf",
        model_name="swpc-llama",
    )

    assert checkpoint_dir.exists()
    assert (checkpoint_dir / "Modelfile").exists()
    assert (checkpoint_dir / "ollama_export_manifest.json").exists()
    assert result["status"] in {"saved", "warning"}


def test_prepare_training_workspace_creates_and_cleans_directory(tmp_path):
    training_root = tmp_path / "training_model"
    stale_file = training_root / "old.txt"
    training_root.mkdir(parents=True, exist_ok=True)
    stale_file.write_text("stale", encoding="utf-8")

    prepared = prepare_training_workspace(training_root)

    assert prepared == training_root
    assert training_root.exists()
    assert list(training_root.iterdir()) == []


def test_resolve_round_source_model_uses_previous_snapshot_as_base(tmp_path):
    training_root = tmp_path / "training_model"
    previous_snapshot = training_root / "snapshots" / "dt1_snapshot"
    previous_snapshot.mkdir(parents=True, exist_ok=True)
    previous_modelfile = previous_snapshot / "Modelfile.dt1.snapshot"
    previous_modelfile.write_text("FROM llama3.1\n", encoding="utf-8")

    source_model = resolve_round_source_model(training_root, "dt2")

    assert source_model == str(previous_modelfile)
