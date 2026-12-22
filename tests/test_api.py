"""Test dell'API FastAPI (interfaccia web) con TestClient."""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from lmc.web.app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _wait_job(client: TestClient, job_id: str, timeout: float = 120.0) -> dict:
    t = time.time()
    while time.time() - t < timeout:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] not in ("queued", "running"):
            return j
        time.sleep(0.2)
    return j


def _build_npz() -> bytes:
    rng = np.random.default_rng(0)
    buf = io.BytesIO()
    np.savez(buf, **{
        "token_embd.weight": rng.standard_normal((64, 64)).astype(np.float32),
        "blk.0.attn_q.weight": rng.standard_normal((64, 64)).astype(np.float32),
        "output_norm.weight": rng.standard_normal(64).astype(np.float32),
    })
    return buf.getvalue()


def test_index_and_static(client: TestClient):
    r = client.get("/")
    assert r.status_code == 200 and "LMC — LLM Model Creator" in r.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200


def test_config_and_status(client: TestClient):
    cfg = client.get("/api/config").json()
    assert cfg["config"]["app"].startswith("LMC")
    assert cfg["capabilities"]["convert"] is True
    assert "python" in cfg["system"] and cfg["system"]["disk_free"] > 0
    assert "torch" in cfg["deps"]
    hw = cfg["hardware"]
    assert set(("backend", "devices", "torch", "training", "llama_cpp", "hints")) <= set(hw)
    assert hw["training"]["device"] in ("cpu", "cuda", "mps")
    direct = client.get("/api/hardware", params={"refresh": 1}).json()
    assert direct["torch"]["installed"] == hw["torch"]["installed"]

    st = client.get("/api/status").json()
    assert set(st["backends"].keys()) == {"ollama", "lmstudio", "llama_cpp"}
    assert st["backends"]["lmstudio"]["server"] is False  # porta di test chiusa
    assert st["backends"]["ollama"]["server"] is False
    assert "models" in st and "jobs" in st


def test_models_and_404(client: TestClient):
    r = client.get("/api/models")
    assert r.status_code == 200 and "models" in r.json()
    assert client.get("/api/model/detail", params={"id": "non-esiste"}).status_code == 404
    assert client.get("/api/model/tensor", params={"id": "non-esiste", "index": 0}).status_code == 404
    assert client.request("DELETE", "/api/model", params={"id": "non-esiste"}).status_code == 404
    assert client.post("/api/chat", json={"model_id": "non-esiste", "messages": [{"role": "user", "content": "x"}]}).status_code == 404
    assert client.get("/api/jobs/non-esiste").status_code == 404


def test_gguf_builder_inspect_tensor_delete_and_modelfile(client: TestClient):
    meta = {"custom.author": "LMC Test", "custom.flag": True, "custom.tags": ["a", "b"], "custom.ratio": 0.5}
    r = client.post("/api/gguf/build", data={
        "name": "Builder Test", "architecture": "myarch", "context_length": "4096",
        "quantization": "Q8_0", "metadata": json.dumps(meta),
    }, files={"file": ("tensori.npz", _build_npz(), "application/octet-stream")})
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["name"].startswith("builder-test-custom") and res["name"].endswith(".gguf")
    assert res["warnings"] and "output_norm.weight" in res["warnings"][0]
    s = res["summary"]
    assert s["general"]["architecture"] == "myarch" and s["general"]["quantization"] == "Q8_0"
    types = {t["name"]: t["type"] for t in s["tensors"]}
    assert types == {"token_embd.weight": "Q8_0", "blk.0.attn_q.weight": "Q8_0", "output_norm.weight": "F32"}
    assert s["architecture"]["context_length"] == 4096
    kv = {m["key"]: m["value"] for m in s["metadata"]}
    assert kv["custom.author"] == "LMC Test" and kv["custom.flag"] is True and kv["custom.ratio"] == 0.5
    mid = res["model_id"]
    assert mid and mid.startswith("locale:")

    # il modello compare nell'elenco e nel dettaglio
    models = client.get("/api/models", params={"refresh": 1}).json()["models"]
    entry = next(m for m in models if m["id"] == mid)
    assert entry["source"] == "locale" and entry["managed"] is True and entry["chat"] is True
    detail = client.get("/api/model/detail", params={"id": mid}).json()
    assert detail["gguf"]["general"]["architecture"] == "myarch"
    assert len(detail["gguf"]["tensors"]) == 3

    # anteprima di un tensore dequantizzato
    t = client.get("/api/model/tensor", params={"id": mid, "index": 0}).json()
    assert t["type"] == "Q8_0" and t["shape"] == [64, 64]
    assert len(t["sample"]) == 16 and t["stats"]["std"] > 0.5
    assert client.get("/api/model/tensor", params={"id": mid, "index": 99}).status_code == 404

    # Modelfile: anteprima, salvataggio, export
    req = {"model_id": mid, "system_prompt": "Sei un assistente di test.", "template": "", "temperature": 0.3,
           "top_p": 0.8, "num_ctx": 2048, "repeat_penalty": 1.1, "stops": ["<|fine|>"]}
    mf = client.post("/api/modelfile", json=req).json()
    text = mf["modelfile"]
    assert f"FROM ./{res['name']}" in text
    assert 'SYSTEM """Sei un assistente di test."""' in text
    assert "PARAMETER temperature 0.3" in text and "PARAMETER num_ctx 2048" in text
    assert 'PARAMETER stop "<|fine|>"' in text
    saved = client.post("/api/modelfile/save", json=req)
    assert saved.status_code == 200
    assert Path(saved.json()["paths"]["modelfile"]).is_file()

    exports = client.get("/api/exports").json()["exports"]
    ex = next(e for e in exports if e["id"] == mid)
    assert ex["meta"]["system_prompt"] == "Sei un assistente di test."
    assert "Sei un assistente di test." in ex["modelfile"]

    # Ollama senza CLI: messaggio esplicativo, nessuna eccezione
    r = client.post("/api/actions/ollama/create", json={"model_id": mid, "name": "test-ollama", "system_prompt": "sys"})
    assert r.status_code == 200 and r.json()["ok"] is False and "ollama" in r.json()["output"].lower()
    assert (Path(client.get("/api/config").json()["config"]["data_dir"]) / "modelfiles").is_dir()

    # LM Studio senza CLI
    r = client.post("/api/actions/lmstudio/import", json={"model_id": mid})
    assert r.status_code == 200 and r.json()["ok"] is False

    # eliminazione consentita solo per gli export LMC
    d = client.request("DELETE", "/api/model", params={"id": mid})
    assert d.status_code == 200
    assert client.get("/api/model/detail", params={"id": mid}).status_code == 404
    assert all(e["id"] != mid for e in client.get("/api/exports").json()["exports"])


def test_gguf_builder_validation(client: TestClient):
    r = client.post("/api/gguf/build", data={"name": "x", "architecture": "custom", "context_length": "0", "quantization": "F16", "metadata": "{rotto"})
    assert r.status_code == 400
    r = client.post("/api/gguf/build", data={"name": "x", "architecture": "custom", "context_length": "0", "quantization": "Q4_K"})
    assert r.status_code == 400
    r = client.post("/api/gguf/build", data={"name": "x", "architecture": "custom", "context_length": "0", "quantization": "F16"}, files={"file": ("x.txt", b"ciao", "text/plain")})
    assert r.status_code == 400
    # senza file tensori: GGUF valido con soli metadati
    r = client.post("/api/gguf/build", data={"name": "Solo Meta", "architecture": "custom_arch", "context_length": "512", "quantization": "F16", "metadata": ""})
    assert r.status_code == 200
    res = r.json()
    assert res["summary"]["file"]["tensor_count"] == 0 and res["summary"]["general"]["architecture"] == "custom_arch"
    assert client.request("DELETE", "/api/model", params={"id": res["model_id"]}).status_code == 200


def test_datasets_crud(client: TestClient):
    valid = "\n".join([
        json.dumps({"messages": [{"role": "user", "content": "ciao"}, {"role": "assistant", "content": "ehi"}]}),
        json.dumps({"prompt": "p", "response": "r"}),
    ])
    v = client.post("/api/datasets/validate", json={"text": valid}).json()
    assert v["ok"] is True and v["examples"] == 2
    bad = client.post("/api/datasets/validate", json={"text": "non json"}).json()
    assert bad["errors"] == 1 and bad["examples"] == 0

    assert client.post("/api/datasets", json={"name": "x", "text": "non json"}).status_code == 400
    assert client.post("/api/datasets", json={"name": "../cattivo", "text": valid}).status_code == 400
    r = client.post("/api/datasets", json={"name": "mio-dataset", "text": valid})
    assert r.status_code == 200 and r.json()["saved"] is True
    names = [d["name"] for d in client.get("/api/datasets").json()["datasets"]]
    assert "mio-dataset" in names
    got = client.get("/api/datasets/mio-dataset").json()
    assert got["text"] == valid and got["stats"]["examples"] == 2
    assert client.delete("/api/datasets/mio-dataset").status_code == 200
    assert client.get("/api/datasets/mio-dataset").status_code == 404


def test_train_validation(client: TestClient):
    valid = json.dumps({"messages": [{"role": "user", "content": "ciao"}, {"role": "assistant", "content": "ehi"}]})
    assert client.post("/api/train", json={"mode": "sbagliato", "dataset_text": valid}).status_code == 400
    assert client.post("/api/train", json={"mode": "lora", "dataset_text": "rotto", "base_model": "x"}).status_code == 400
    assert client.post("/api/train", json={"mode": "lora", "dataset_text": valid, "base_model": ""}).status_code == 400
    assert client.post("/api/train", json={"mode": "tiny", "dataset_text": "", "corpus": ""}).status_code == 400
    # dataset salvato inesistente
    assert client.post("/api/train", json={"mode": "tiny", "dataset_name": "non-esiste", "corpus": "testo"}).status_code == 404


def test_convert_and_train_flow_with_hf(client: TestClient, tiny_hf_dir: Path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")

    # ispezione
    info = client.post("/api/hf/inspect", json={"path": str(tiny_hf_dir)}).json()
    assert info["valid"] and info["supported"] and info["gguf_architecture"] == "llama"

    # conversione come job
    r = client.post("/api/convert", json={"hf_dir": str(tiny_hf_dir), "name": "Tiny API", "outtype": "Q8_0"})
    assert r.status_code == 200
    job = _wait_job(client, r.json()["id"])
    assert job["status"] == "completed", job.get("error")
    res = job["result"]
    assert res["output_name"].startswith("tiny-api") and res["model_id"]
    mid = res["model_id"]
    detail = client.get("/api/model/detail", params={"id": mid}).json()
    assert detail["gguf"]["general"]["quantization"] == "Q8_0"
    assert detail["model"]["managed"] is True
    assert any(t["name"] == "token_embd.weight" for t in detail["gguf"]["tensors"])

    # sorgente Hugging Face del modello esportato (per continuare l'addestramento)
    src = client.get("/api/model/hf-source", params={"id": mid}).json()
    assert src["exists"] is True and src["hf_dir"]
    assert Path(src["hf_dir"]).resolve() == tiny_hf_dir.resolve()
    assert client.get("/api/model/hf-source", params={"id": "non-esiste"}).status_code == 404

    # download: repo non valido -> il job fallisce con un messaggio chiaro
    r = client.post("/api/hf/download", json={"repo_id": "lmc-test/repo-che-non-esiste-xyz"})
    assert r.status_code == 200
    dj = _wait_job(client, r.json()["id"], timeout=60)
    err = dj["error"] or ""
    assert dj["status"] == "failed" and ("Download non riuscito" in err or "huggingface_hub" in err)

    # addestramento tiny via API
    ds = "\n".join([
        json.dumps({"messages": [{"role": "user", "content": "Ciao"}, {"role": "assistant", "content": "Ciao! Come va?"}]}),
        json.dumps({"messages": [{"role": "user", "content": "Che formato usi?"}, {"role": "assistant", "content": "Uso il formato GGUF."}]}),
    ])
    r = client.post("/api/train", json={
        "mode": "tiny", "output_name": "tiny-api-test", "dataset_text": ds,
        "corpus": "Un corpus di prova per il modello. Il formato GGUF è usato da LM Studio.",
        "vocab_size": 350, "max_steps": 15, "batch_size": 4, "hidden_size": 64, "layers": 2,
        "heads": 4, "kv_heads": 2, "max_seq_len": 64, "lr": 0.005, "seed": 1,
    })
    assert r.status_code == 200, r.text
    tj = _wait_job(client, r.json()["id"])
    assert tj["status"] == "completed", tj.get("error")
    assert tj["result"]["mode"] == "tiny" and tj["result"]["final_loss"] < tj["result"]["first_loss"]
    assert Path(tj["result"]["hf_model_dir"]).is_dir()

    # i job sono elencati e recuperabili
    jobs_list = client.get("/api/jobs").json()["jobs"]
    assert {job["id"], tj["id"]} <= {j["id"] for j in jobs_list}

    # pulizia export
    assert client.request("DELETE", "/api/model", params={"id": mid}).status_code == 200


def test_wizard_ui_present(client: TestClient):
    html = client.get("/").text
    assert 'data-route="wizard"' in html
    assert 'id="page-wizard"' in html and 'id="wizard-body"' in html and 'id="wizard-stepper"' in html
    assert "Wizard modelli" in html
    js = client.get("/static/app.js").text
    assert "WIZARD MODELLI" in js and "wizard-pick-op" in js and "handleWizardAction" in js
    assert "renderWizardJob" in js and "handleWizardJobSettled" in js
    assert "wizardStartContinueTrain" in js and "wizard-pick-hf-item" in js and "wizard-continue-base" in js
    assert "/api/model/hf-source" in js
    css = client.get("/static/styles.css").text
    assert ".wizard-stepper" in css and ".wizard-op-card" in css and ".wizard-action-card" in css
    cfg = client.get("/api/config").json()
    archs = {a["arch"] for a in cfg["capabilities"]["supported_architectures"]}
    assert {"llama", "qwen3", "gemma3", "qwen3moe", "t5", "bert"} <= archs
