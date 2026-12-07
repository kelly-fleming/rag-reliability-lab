"""Import the source package in a fresh process without installation."""

import subprocess
import sys
import tomllib
from pathlib import Path


def test_import_exposes_metadata_without_side_effects(tmp_path):
    source_dir = Path(__file__).resolve().parents[1] / "src"
    metadata = tomllib.loads(
        (source_dir.parent / "pyproject.toml").read_text(encoding="utf-8")
    )
    script = """
import os
import pathlib
import sys

sys.path.insert(0, sys.argv[1])
before = set(pathlib.Path.cwd().rglob('*'))

def reject_operation(event, args):
    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.bind'}:
        raise AssertionError('Network operation during import')
    if event == 'open':
        mode, flags = args[1], args[2]
        if (isinstance(mode, str) and any(c in mode for c in 'wax+')):
            raise AssertionError('File write during import')
        if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            raise AssertionError('File write during import')

sys.addaudithook(reject_operation)
import rag_reliability_lab

assert rag_reliability_lab.__version__ == sys.argv[2]
assert rag_reliability_lab.__all__ == ['__version__']
assert {name for name in vars(rag_reliability_lab) if not name.startswith('_')} == set()
assert not any(name.startswith('rag_reliability_lab.') for name in sys.modules)
assert set(pathlib.Path.cwd().rglob('*')) == before
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            script,
            str(source_dir),
            metadata["project"]["version"],
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


def test_embedding_contract_import_has_no_operational_side_effects(tmp_path):
    source_dir = Path(__file__).resolve().parents[1] / "src"
    script = """
import os
import sys
sys.path.insert(0, sys.argv[1])

def reject_operation(event, args):
    if event.startswith('socket.'):
        raise AssertionError('Network operation during contract import')
    if event == 'import' and args[0].split('.')[0] in {
        'torch', 'numpy', 'transformers', 'sentence_transformers', 'huggingface_hub',
        'tokenizers', 'safetensors'
    }:
        raise AssertionError('Optional model import')
    if event == 'open':
        mode, flags = args[1], args[2]
        if isinstance(mode, str) and any(c in mode for c in 'wax+'):
            raise AssertionError('File write during import')
        if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            raise AssertionError('File write during import')

sys.addaudithook(reject_operation)
import rag_reliability_lab.embeddings
import rag_reliability_lab.retrieval
import rag_reliability_lab.semantic
import rag_reliability_lab.sentence_transformer_adapter
import rag_reliability_lab.runtime
import rag_reliability_lab.evaluation
import rag_reliability_lab.reporting
import rag_reliability_lab.cli
from rag_reliability_lab.models import Document, EvaluationQuery
from rag_reliability_lab.retrieval import retrieve
from rag_reliability_lab.evaluation import evaluate
from rag_reliability_lab.reporting import serialize_report
assert retrieve([Document('id', 'Backup', 'retention', ())], 'backup')
assert '"algorithm": "bm25"' in serialize_report(evaluate(
    [Document('id', 'Backup', 'retention', ())],
    [EvaluationQuery('q-001', 'backup', ('id',))],
))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(source_dir)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""
