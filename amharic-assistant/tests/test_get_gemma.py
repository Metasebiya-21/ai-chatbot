"""The model file is put together from its own pieces and byte ranges of the public file, and can carry on when stopped."""

import hashlib
import json

import get_gemma


def test_pieces_are_joined_and_a_stopped_download_carries_on(tmp_path, monkeypatch):
    public, own = bytes(range(200)), b"HEADTABLE"
    wanted = own[:4] + public[50:120] + own[4:] + public[150:]
    (tmp_path / "app/brain").mkdir(parents=True)
    (tmp_path / "model-start.bin").write_bytes(own)
    (tmp_path / "model.json").write_text(json.dumps({
        "url": "x", "size": len(wanted), "sha256": hashlib.sha256(wanted).hexdigest(),
        "pieces": [["pack", 0, 4], ["url", 50, 70], ["pack", 4, 5], ["url", 150, 50]]}))

    def curl(url, into, first, last):
        with open(into, "ab") as f:
            f.write(public[first:last + 1])

    monkeypatch.setattr(get_gemma, "curl", curl)
    for arrived in (0, 2, 30, 76, 100):
        (tmp_path / "gemma.part").write_bytes(wanted[:arrived])
        get_gemma.get_model(tmp_path)
        model = tmp_path / "app/brain/gemma-amharic.gguf"
        assert model.read_bytes() == wanted
        model.unlink()
