import io
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from byollm_trainer.data import DataError
from byollm_trainer.vision_data import detect_task, open_dataset_root, prepare_images

EXAMPLES = Path(__file__).parents[1] / "examples"


def _png(color="red", size=(40, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _zip(tmp_path: Path, files: dict[str, bytes | str], name="d.zip") -> Path:
    p = tmp_path / name
    with zipfile.ZipFile(p, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return p


def test_class_folder_example(tmp_path):
    src = tmp_path / "shapes_cls.zip"
    src.write_bytes((EXAMPLES / "shapes_cls.zip").read_bytes())
    train, evals, rep = prepare_images(str(src), eval_split=0.15)
    assert rep.task == "image_cls" and rep.format == "class folders"
    assert rep.vision["classes"] == {"circle": 24, "square": 24, "triangle": 24}
    assert {e.label for e in evals} == {"circle", "square", "triangle"}  # stratified
    assert len(train) + len(evals) == 72 and rep.ok


def test_vlm_example(tmp_path):
    src = tmp_path / "shapes_vlm.zip"
    src.write_bytes((EXAMPLES / "shapes_vlm.zip").read_bytes())
    train, evals, rep = prepare_images(str(src), eval_split=0.15)
    assert rep.task == "vlm_sft" and rep.usable_rows == 36
    ex = train[0]
    assert ex.image.exists() and ex.messages[0]["role"] == "user" and ex.messages[-1]["role"] == "assistant"


def test_labels_csv_and_bad_rows(tmp_path):
    files = {f"img/{i}.png": _png("red" if i % 2 else "blue", (40 + i, 40)) for i in range(12)}
    files["img/broken.png"] = b"not an image"
    rows = ["path,label"] + [f"img/{i}.png,{'red' if i % 2 else 'blue'}" for i in range(12)]
    rows += ["img/broken.png,red", "../outside.png,red", "img/missing.png,blue"]
    files["labels.csv"] = "\n".join(rows)
    train, evals, rep = prepare_images(str(_zip(tmp_path, files)))
    assert rep.format == "labels.csv" and rep.usable_rows == 12
    reasons = " ".join(d["reason"] for d in rep.dropped)
    assert "unreadable image" in reasons and "outside the dataset" in reasons and "not found" in reasons


def test_too_few_per_class_is_an_error(tmp_path):
    files = {f"cat/{i}.png": _png("red", (40 + i, 40)) for i in range(10)}
    files.update({f"dog/{i}.png": _png("blue", (40 + i, 40)) for i in range(3)})
    with pytest.raises(DataError) as e:
        prepare_images(str(_zip(tmp_path, files)))
    assert "fewer than 5" in str(e.value)


def test_duplicates_and_leakage_warned(tmp_path):
    same = _png("red")
    files = {f"a/{i}.png": same for i in range(8)}
    files.update({f"b/{i}.png": _png("blue", (40 + i, 40)) for i in range(8)})
    _, _, rep = prepare_images(str(_zip(tmp_path, files)), eval_split=0.25)
    assert rep.duplicates == 7
    assert any("leakage" in w for w in rep.warnings)


def test_zip_slip_is_rejected(tmp_path):
    with pytest.raises(DataError, match="Unsafe path"):
        open_dataset_root(_zip(tmp_path, {"../evil.png": _png()}))
    assert not (tmp_path / "evil.png").exists()


def test_unrecognised_layout(tmp_path):
    with pytest.raises(DataError, match="Could not recognise"):
        prepare_images(str(_zip(tmp_path, {"notes.txt": "hello"})))


def test_vlm_messages_format_and_unused_images(tmp_path):
    files = {f"i/{n}.png": _png("red", (40 + n, 40)) for n in range(14)}
    rows = [{"image": f"i/{n}.png", "messages": [{"role": "user", "content": "colour?"},
                                                  {"role": "assistant", "content": "red"}]} for n in range(12)]
    files["data.jsonl"] = "\n".join(json.dumps(r) for r in rows)
    root = open_dataset_root(_zip(tmp_path, files))
    assert detect_task(root) == "vlm_sft"
    _, _, rep = prepare_images(str(tmp_path / "d.zip"))
    assert rep.vision["unused_images"] == 2
