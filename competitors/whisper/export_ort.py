"""Export Whisper with separate FP16 encoder and cached/uncached decoder graphs."""
import gc
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16
from optimum.exporters.onnx import main_export


def export(name):
    dest = Path(__file__).parent / "models" / f"ort-{name}"
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        # Direct FP16 export mixes LayerNormalization input types.
        main_export(f"openai/whisper-{name}", output=tmp,
                    task="automatic-speech-recognition-with-past", device="cuda",
                    dtype="fp32", do_validation=False, no_post_process=True)
        for path in Path(tmp).iterdir():
            if path.suffix in {".json", ".txt"}:
                shutil.copy(path, dest)
            elif path.suffix == ".onnx":
                graph = convert_float_to_float16(
                    onnx.load(path), disable_shape_infer=True,
                    op_block_list=["RandomNormalLike", "Range", "CumSum"],
                )
                onnx.save(graph, dest / path.name)
                del graph
                gc.collect()


if __name__ == "__main__":
    for model in sys.argv[1:] or ["medium", "large-v3"]:
        export(model)
