# YuNet and SFace model setup

`multiprocess_sface_recognition.py` uses two ONNX model files from the official
OpenCV model zoo. The Python program does not download models automatically, so
recognition can run offline after setup.

## Models to download

Download the full model files with these exact names:

1. `face_detection_yunet_2026may.onnx`
2. `face_recognition_sface_2021dec.onnx`

Use the full-precision SFace model—the filename without `_int8` or `_int8bq`.
The 2026 YuNet model has dynamic image dimensions and is intended for OpenCV
5.x with photos of varying sizes.

Official sources:

- [YuNet model directory](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- [SFace model directory](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)
- [OpenCV face detection and recognition guide](https://docs.opencv.org/master/d0/dd4/tutorial_dnn_face.html)

Open the relevant model file on GitHub and use its download button. If GitHub
redirects to OpenCV's Hugging Face organization, download the identically named
file from that official location.

## Save the models

The models may be stored in any directory you choose. For example:

```text
/Users/your_name/face_models/
├── face_detection_yunet_2026may.onnx
└── face_recognition_sface_2021dec.onnx
```

Then edit the configuration section near the beginning of
`multiprocess_sface_recognition.py`:

```python
YUNET_MODEL_PATH = Path(
    "/Users/your_name/face_models/face_detection_yunet_2026may.onnx"
)
SFACE_MODEL_PATH = Path(
    "/Users/your_name/face_models/face_recognition_sface_2021dec.onnx"
)
```

On Windows, forward slashes work with `pathlib.Path` and avoid accidental
Python backslash escapes:

```python
YUNET_MODEL_PATH = Path(
    "C:/Users/your_name/face_models/face_detection_yunet_2026may.onnx"
)
SFACE_MODEL_PATH = Path(
    "C:/Users/your_name/face_models/face_recognition_sface_2021dec.onnx"
)
```

You can instead create a `models` directory next to the Python file and use
relative paths:

```python
YUNET_MODEL_PATH = Path("models/face_detection_yunet_2026may.onnx")
SFACE_MODEL_PATH = Path("models/face_recognition_sface_2021dec.onnx")
```

Relative paths are resolved from the directory containing the Python file, not
from the terminal's current directory.

## Check the downloads

An ONNX model is a binary file. It must not be:

- A small text file beginning with
  `version https://git-lfs.github.com/spec/v1`
- An HTML page saved from a browser
- A GitHub or Hugging Face shortcut/link file

The recognition program checks for these common mistakes before starting.

You can also confirm OpenCV can load both files after editing the paths:

macOS or Linux:

```bash
"/path/to/venv/bin/python" multiprocess_sface_recognition.py
```

Windows Command Prompt:

```bat
venv\Scripts\python.exe multiprocess_sface_recognition.py
```

Windows PowerShell:

```powershell
.\venv\Scripts\python.exe .\multiprocess_sface_recognition.py
```

If the program reports `Failed to parse ONNX model`, download the model again
from the official source. Do not right-click the GitHub page itself and choose
"Save Page As."

## Licensing

The YuNet directory identifies its model files as MIT licensed. The SFace
directory identifies its model files as Apache 2.0 licensed. Review the license
files in the official model directories before redistributing either model.

## Common errors

### The configured model path is not a file

Confirm the path includes the complete filename and that spelling and
capitalization match the downloaded file.

### The file is a Git LFS pointer

The model page was saved instead of the model content. Use the model page's
download button or download from the official OpenCV Hugging Face organization.

### OpenCV cannot parse the model

Confirm that the YuNet filename is `face_detection_yunet_2026may.onnx` and that
the SFace filename is `face_recognition_sface_2021dec.onnx`. Re-download any
file that is unexpectedly small or opens as readable HTML/text.

### Recognition uses too much memory

Every worker must load its own OpenCV model pair. Reduce `MAX_WORKERS` in the
Python configuration section. Known-face embeddings are already shared between
workers and are not duplicated.

## Windows notes

- Use a 64-bit Python installation with a compatible `opencv-python` wheel.
- Keep the existing `if __name__ == "__main__":` block in the Python file.
  Windows multiprocessing requires it.
- The program uses Windows' standard `msvcrt` locking API. A small
  `matched_faces.txt.lock` file remains beside the results file; this prevents
  simultaneous runs from writing duplicate or interleaved entries.
- Shared memory and worker processes are cleaned up when the run finishes.
