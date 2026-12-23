"""ComfyUI bridge for face-only texture projection on an existing static GLB."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import comfy.model_management
import folder_paths
import numpy as np
from PIL import Image
import torch
from comfy_api.latest import Types

from .worker_runtime import MODELS, installer_command, run_worker, worker_environment, worker_python


PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_TIMEOUT_SECONDS = 1800
INPUT_ERROR = 3  # worker.py: refused input, stderr holds "FaceTextureError: <message>"
# MediaPipe/absl log lines ("W0000 00:00:...") and Python warnings with their source line.
_LOG_NOISE = re.compile(r"^(?:[IWEF]\d{4} \d\d:\d\d:\d\d|WARNING: All log messages before absl|\S+:\d+: \w*Warning: )")


def worker_timeout() -> float:
    """Seconds before a stuck worker is killed; GLB_FACE_RETEXTURE_TIMEOUT overrides it."""
    value = os.environ.get("GLB_FACE_RETEXTURE_TIMEOUT", "").strip()
    if not value:
        return DEFAULT_TIMEOUT_SECONDS
    try:
        seconds = float(value)
    except ValueError:
        seconds = 0
    if not 0 < seconds < float("inf"):
        raise ValueError(f"GLB_FACE_RETEXTURE_TIMEOUT must be a positive number of seconds, not {value!r}.")
    return seconds


class GLBFaceRetexture:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_glb": ("FILE_3D", {"tooltip": "Original static textured Trellis GLB. Geometry is preserved, not regenerated."}),
                "reference_image": ("IMAGE", {"tooltip": "One matching RGB face photo. Face detection and registration run anew."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 1.0, "step": 0.01}),
                "feather": ("FLOAT", {"default": 0.18, "min": 0.0, "max": 0.5, "step": 0.01}),
                "render_resolution": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 64}),
                "yaw": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0, "tooltip": "Source viewing yaw in degrees for face registration."}),
            },
            "optional": {
                "light_balance": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Removes the photo's broad shading from the face (side light, darker face edges where the cheeks turn away) so the texture carries skin colour, not light. Features are kept and nothing is mirrored. 0 = off."}),
                "tone_match": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Pulls the photo face's overall skin colour and brightness toward the mesh's own face skin, so the projection blends into the surrounding texture without a seam. 0 = off."}),
                "brightness": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 1.5, "step": 0.05, "tooltip": "Final brightness scale of the photo face before projection. 1 = unchanged."}),
                "skin_recolor": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Recolours the mesh's own skin (face, neck, arms, hands — every skin-coloured texel of the original texture) toward the photo's skin tone, for meshes whose generator shifted the skin colour. Clothes and hair are left alone. 0 = off."}),
                "seam_blend": ("BOOLEAN", {"default": True, "tooltip": "Blends the colour of the projected face into the surrounding mesh skin along the projection edge (low frequencies only, fading out toward the middle of the face). Off = the colour transition of 1.4.x, byte-identical, for comparison."}),
                "cover_folds": ("BOOLEAN", {"default": True, "tooltip": "Also paints eye and brow texels the straight front view misses: mesh paint the segmenter takes for hair (a dark painted brow block, lash flaps) and fold undersides (also of the nose) up to a few millimetres behind the visible surface, seen from slightly below. Off = the face texture of 1.7.x."}),
                "feather_outward": ("BOOLEAN", {"default": True, "tooltip": "Covers the face fully up to the brow tails and eye corners. The feather fades out above the forehead; at the temples, ears and jaw the photo ends at the face oval, so its ears and neck never reach the mesh. Stops short of hair and background. Off = the inward feather of 1.8.x."}),
            }
        }

    RETURN_TYPES = ("FILE_3D", "IMAGE", "STRING", "IMAGE", "IMAGE")
    RETURN_NAMES = ("corrected_glb", "comparison", "proof_metrics", "projection_mask", "coverage_mask")
    OUTPUT_TOOLTIPS = ("GLB with the original geometry and a private face texture.",
                       "Reference photo, original mesh albedo and the result, side by side.",
                       "Preservation and measurement report (JSON).",
                       "Per-texel blend amount of the face atlas in texture space: white = projected photo, black = original texel, grey = blend.",
                       "Coverage of the face atlas in texture space: white (255) = written by the projection, black (0) = inside the face area but not written, grey (128) = outside the face area. The GLB carries the same mask in extras.glb_face_retexture.")
    FUNCTION = "retexture"
    CATEGORY = "3d/texture"
    DESCRIPTION = "Project a matching photo onto only the visible face texture; preserve the source GLB geometry and original assets. CPU worker runs in a separate process."

    def retexture(self, source_glb, reference_image, strength, feather, render_resolution, yaw, light_balance=0.0, tone_match=0.0, brightness=1.0, skin_recolor=0.0, seam_blend=True,
                  cover_folds=True, feather_outward=True):
        _source_path(source_glb, None)
        if reference_image.ndim != 4 or reference_image.shape[0] != 1 or reference_image.shape[-1] != 3:
            raise ValueError("GLBFaceRetexture requires exactly one RGB reference image, not an image batch.")
        python, repair, model_dir, work_dir = _prepare()
        with _workspace(work_dir) as keep:
            return self._retexture(python, repair, model_dir, work_dir, keep, source_glb, reference_image, strength,
                                   feather, render_resolution, yaw, light_balance, tone_match, brightness,
                                   skin_recolor, seam_blend, cover_folds, feather_outward)

    def _retexture(self, python, repair, model_dir, work_dir, keep, source_glb, reference_image, strength, feather,
                   render_resolution, yaw, light_balance, tone_match, brightness, skin_recolor, seam_blend, cover_folds,
                   feather_outward=True):
        source_path = _source_path(source_glb, work_dir)

        reference_path = work_dir / "reference.png"
        pixels = reference_image[0].detach().cpu().numpy()
        Image.fromarray(np.rint(np.clip(pixels, 0.0, 1.0) * 255.0).astype(np.uint8)).save(reference_path)
        output_path = work_dir / "GLBFaceRetexture.glb"
        comparison_path = work_dir / "comparison.png"
        proof_path = work_dir / "proof.json"
        mask_path = work_dir / "projection_mask.png"
        coverage_path = work_dir / "coverage_mask.png"
        command = [
            python, "-E", "-s", "-X", "utf8", str(PACKAGE_DIR / "worker.py"),
            "--source-glb", str(source_path), "--reference-image", str(reference_path),
            "--output-glb", str(output_path), "--comparison-png", str(comparison_path),
            "--proof-json", str(proof_path), "--model-dir", str(model_dir),
            f"--strength={strength}", f"--feather={feather}",
            f"--render-resolution={render_resolution}", f"--yaw={yaw}",
            f"--light-balance={light_balance}", f"--tone-match={tone_match}", f"--brightness={brightness}",
            f"--skin-recolor={skin_recolor}",
            "--seam-blend", "true" if seam_blend else "false", "--projection-mask-png", str(mask_path),
            "--cover-folds", "true" if cover_folds else "false", "--coverage-mask-png", str(coverage_path),
            "--feather-outward", "true" if feather_outward else "false",
        ]
        _run(command, python, repair, work_dir, (output_path, comparison_path, proof_path, mask_path, coverage_path))
        proof_text = json.dumps(json.loads(proof_path.read_text(encoding="utf-8")), ensure_ascii=False, indent=2)
        keep.append(output_path)
        return {"ui": {"text": [proof_text]},
                "result": (Types.File3D(str(output_path)), _image(comparison_path), proof_text, _image(mask_path),
                           _image(coverage_path))}


def _prepare():
    """Private worker, models and a fresh work directory under ComfyUI's temp folder."""
    repair = installer_command(PACKAGE_DIR)
    python = str(worker_python(PACKAGE_DIR))
    model_dir = PACKAGE_DIR / "models"
    for filename, _, _ in MODELS:
        if not (model_dir / filename).is_file():
            raise RuntimeError(f"GLBFaceRetexture is missing {model_dir / filename}. Run: {repair}")
    folder_paths_temp = Path(folder_paths.get_temp_directory())
    folder_paths_temp.mkdir(parents=True, exist_ok=True)
    return python, repair, model_dir, Path(tempfile.mkdtemp(prefix="glb_face_retexture_", dir=folder_paths_temp))


class _workspace:
    """Remove a node's work directory on failure or cancel; on success keep only
    the files appended to the yielded list (the returned GLB, which FILE_3D
    references by path). Images and proof are already loaded into memory."""

    def __init__(self, work_dir):
        self.work_dir, self.keep = work_dir, []

    def __enter__(self):
        return self.keep

    def __exit__(self, kind, value, traceback):
        if kind is not None:
            shutil.rmtree(self.work_dir, ignore_errors=True)
            return False
        kept = {path.resolve() for path in self.keep}
        for path in self.work_dir.iterdir():
            if path.resolve() not in kept:
                shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
        return False


def _worker_details(stdout, stderr):
    """The worker's error without MediaPipe log lines and Python warning noise."""
    lines, skip = [], False
    for line in stderr.splitlines():
        if skip and line.startswith((" ", "\t")):
            continue
        skip = bool(_LOG_NOISE.match(line))
        if not skip and line.strip():
            lines.append(line)
    return "\n".join(lines).strip() or stdout.strip() or "Worker produced no error details."


def _source_path(source_glb, work_dir):
    if not isinstance(source_glb, Types.File3D) or source_glb.format != "glb":
        raise ValueError("GLBFaceRetexture requires a static textured GLB from the native Load 3D node.")
    if work_dir is None:
        return None
    source = source_glb.get_source()
    if isinstance(source, str):
        source_path = Path(source).resolve()
    else:
        source_path = work_dir / "source.glb"
        source_glb.save_to(str(source_path))
    if not source_path.is_file():
        raise ValueError(f"GLBFaceRetexture source GLB does not exist: {source_path}")
    return source_path


def _run(command, python, repair, work_dir, outputs):
    timeout = worker_timeout()
    try:
        # Cancelling the prompt in ComfyUI raises here and kills the worker.
        returncode, stdout, stderr = run_worker(
            command, cwd=PACKAGE_DIR, env=worker_environment(), log_dir=work_dir, timeout=timeout,
            check=comfy.model_management.throw_exception_if_processing_interrupted,
        )
    except OSError as exc:
        raise RuntimeError(f"GLBFaceRetexture could not start the CPU worker ({python}): {exc}. Run: {repair}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"GLBFaceRetexture CPU worker exceeded {timeout:g} s and was stopped. "
                           "Lower render_resolution or raise GLB_FACE_RETEXTURE_TIMEOUT.") from exc
    if returncode == INPUT_ERROR:
        messages = [line[len("FaceTextureError: "):] for line in stderr.splitlines() if line.startswith("FaceTextureError: ")]
        if messages:
            raise RuntimeError(f"GLBFaceRetexture: {messages[-1]}")
    if returncode:
        raise RuntimeError(f"GLBFaceRetexture CPU worker failed (exit {returncode}):\n{_worker_details(stdout, stderr)}")
    for output in outputs:
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(f"GLBFaceRetexture worker did not produce its required output: {output}")


def _image(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).unsqueeze(0)


class GLBFaceRegions:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_glb": ("FILE_3D", {"tooltip": "Original static textured GLB (single primitive, unrigged)."}),
                "render_resolution": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 64}),
                "yaw": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0, "tooltip": "Source viewing yaw in degrees for face detection."}),
            },
            "optional": {
                "depth_window": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "How far behind the visible surface (in eye spans) hidden vertices still belong to the region in front of them, e.g. eye sockets and the inside of the mouth."}),
            }
        }

    RETURN_TYPES = ("FILE_3D", "IMAGE", "STRING")
    RETURN_NAMES = ("labelled_glb", "preview", "proof_metrics")
    OUTPUT_TOOLTIPS = ("The source GLB unchanged, plus per-vertex _FACE_REGION and _FACE_DEPTH attributes and extras.glb_face_regions.",
                       "Head render with the regions tinted; labelled vertices hidden behind the surface are drawn as white squares.",
                       "Region counts, landmarks in model coordinates and observations (JSON).")
    FUNCTION = "locate"
    CATEGORY = "3d/texture"
    DESCRIPTION = "Label eyes with lid rim, brows, lips and nose on every vertex from MediaPipe landmarks of a head render. Geometry, UVs, images and vertex order stay byte-identical; no photo needed. CPU worker runs in a separate process."

    def locate(self, source_glb, render_resolution, yaw, depth_window=0.3):
        _source_path(source_glb, None)
        python, repair, model_dir, work_dir = _prepare()
        with _workspace(work_dir) as keep:
            return self._locate(python, repair, model_dir, work_dir, keep, source_glb, render_resolution, yaw, depth_window)

    def _locate(self, python, repair, model_dir, work_dir, keep, source_glb, render_resolution, yaw, depth_window):
        source_path = _source_path(source_glb, work_dir)
        output_path = work_dir / "GLBFaceRegions.glb"
        preview_path = work_dir / "regions.png"
        proof_path = work_dir / "proof.json"
        command = [
            python, "-E", "-s", "-X", "utf8", str(PACKAGE_DIR / "worker.py"), "--locate",
            "--source-glb", str(source_path), "--output-glb", str(output_path),
            "--preview-png", str(preview_path), "--proof-json", str(proof_path), "--model-dir", str(model_dir),
            f"--render-resolution={render_resolution}", f"--yaw={yaw}", f"--depth-window={depth_window}",
        ]
        _run(command, python, repair, work_dir, (output_path, preview_path, proof_path))
        proof_text = json.dumps(json.loads(proof_path.read_text(encoding="utf-8")), ensure_ascii=False, indent=2)
        keep.append(output_path)
        return {"ui": {"text": [proof_text]},
                "result": (Types.File3D(str(output_path)), _image(preview_path), proof_text)}


NODE_CLASS_MAPPINGS = {"GLBFaceRetexture": GLBFaceRetexture, "GLBFaceRegions": GLBFaceRegions}
NODE_DISPLAY_NAME_MAPPINGS = {"GLBFaceRetexture": "GLB Face Retexture (Preserve Geometry)",
                              "GLBFaceRegions": "GLB Face Regions (Locate Only)"}
