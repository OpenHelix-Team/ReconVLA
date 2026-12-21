import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reconvla"))
try:
    import tensorflow as tf
except ImportError:
    tf = None


@unittest.skipIf(tf is None, "TensorFlow required only for raw TFRecords")
class DataConversion(unittest.TestCase):
    def test_targets(self):
        from scripts.helper.dataloaders import (
            Bridge_PretrainDataLoader,
            Libero_PretrainDataLoader,
        )

        buf = io.BytesIO()
        Image.new("RGB", (16, 16), "red").save(buf, format="PNG")
        for bridge in [True, False]:
            with self.subTest(bridge=bridge), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                ex = tf.train.Example()
                f = ex.features.feature
                f["episode_metadata/file_path"].bytes_list.value.append(b"data")
                f["episode_metadata/" + ("episode_id" if bridge else "demo_id")].int64_list.value.append(
                    1
                )
                key = "steps/observation/" + ("image_0" if bridge else "image")
                f[key].bytes_list.value.extend([buf.getvalue()] * 3)
                f["steps/action"].float_list.value.extend([0.0] * 21)
                with tf.io.TFRecordWriter(str(d / "sample.tfrecord")) as writer:
                    writer.write(ex.SerializeToString())
                if bridge:
                    ann = {
                        "features": {
                            "bboxes": [
                                [[1.0, "cup", [1, 1, 8, 8]]],
                                [[1.0, "cup", [3, 3, 3, 3]]],
                                [[1.0, "cup", [2, 2, 9, 9]]],
                            ]
                        },
                        "reasoning": {str(i): {"subtask": "move cup"} for i in range(3)},
                    }
                    cls = Bridge_PretrainDataLoader
                else:
                    ann = {
                        str(i): {
                            "subtask": "move cup",
                            "bboxes": {} if i == 1 else {"cup": [[i, i], [i + 7, i + 7]]},
                        }
                        for i in range(3)
                    }
                    cls = Libero_PretrainDataLoader
                (d / "ann.json").write_text(json.dumps({"data": {"1": ann}}))
                samples = list(cls(tmp, str(d / "ann.json"), tmp).get_pretrain_data())
                self.assertEqual([s["id"][-1] for s in samples], ["0", "2"])
                self.assertTrue(all(s["image_target"] and not s["embody"] for s in samples))
