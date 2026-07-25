# Supported image extensions

`multiprocess_sface_recognition.py` searches known and unknown directories
recursively. By default it considers files with these extensions:

| Format | Extensions |
| --- | --- |
| JPEG | `.jpg`, `.jpeg` |
| PNG | `.png` |
| Bitmap | `.bmp` |
| WebP | `.webp` |
| TIFF | `.tif`, `.tiff` |

Extension matching is case-insensitive, so `.JPG`, `.Png`, and `.TIFF` are also
included.

## Image validation

An accepted extension only makes a file eligible for scanning. OpenCV still
has to decode the file before face detection. Corrupt files, mislabeled files,
and formats unsupported by the installed OpenCV build are skipped and reported
in the terminal and final run summary.

The program opens image files with Python's Unicode-safe file API and passes
their bytes to OpenCV for decoding. This supports Windows filenames containing
non-ASCII characters, including the narrow no-break space that macOS may place
between a screenshot timestamp and `PM`.

## Adding another extension

Edit `SUPPORTED_IMAGE_EXTENSIONS` near the beginning of the Python file:

```python
SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
    ".new_extension",
}
```

The leading period is recommended. The program adds it automatically if it is
omitted and converts configured extensions to lowercase.

Adding an extension does not install a decoder or guarantee that OpenCV can
read the format. Test at least one representative image after changing the
set.

## HEIC, HEIF, and camera RAW files

HEIC/HEIF and camera RAW formats such as CR2, CR3, NEF, ARW, and DNG are not
reliably supported by standard `opencv-python` installations. Convert them to
high-quality JPEG, PNG, or TIFF files before recognition. Keep enough
resolution for faces to remain clearly visible after conversion.

## Files in nested folders

Both configured image directories are searched recursively. Entries written to
the matched-faces text file are paths relative to `UNKNOWN_IMAGES_DIR`, for
example:

```text
vacation/day_1/group_photo.jpg
vacation/day_2/dinner.png
```

Relative paths prevent collisions when two nested folders contain files with
the same basename.

## OneDrive files on Windows

Files stored in OneDrive must be available locally before OpenCV can decode
them. If a file has a cloud-only status:

1. Select the image or containing folder in File Explorer.
2. Right-click it and choose **Always keep on this device**.
3. Wait for OneDrive to show a solid green availability icon.
4. Run the recognition program again.

The program reports a specific read error when Windows or OneDrive cannot
provide the file contents.
