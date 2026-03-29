from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _lazy_imports() -> dict:
    import cv2  # type: ignore
    import numpy as np  # type: ignore
    from skimage import transform as trans  # type: ignore

    return {"cv2": cv2, "np": np, "trans": trans}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_triton_url() -> str:
    host = os.getenv("TRITON_URL", "localhost")
    port = os.getenv("GRPC_PORT", "443")
    return f"{host}:{port}"


def _default_emap_path() -> str:
    env = os.getenv("EMAP_PATH")
    if env:
        return env
    return str((_project_root() / "weights" / "inswapper_emap.npy").resolve())


def _output_subdir(base_output_dir: Path) -> Path:
    d = base_output_dir / f"face_swap_{int(time.time())}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def quick_chin_fix(swapped_face, target_crop):
    m = _lazy_imports()
    np = m["np"]
    cv2 = m["cv2"]

    height = swapped_face.shape[0]
    y_positions = np.linspace(0, 1, height)
    mask = np.power(y_positions, 0.5).reshape(-1, 1)
    mask = np.tile(mask, (1, swapped_face.shape[1]))
    bottom_start = int(height * 0.6)
    mask[bottom_start:, :] = 1.0
    mask = cv2.GaussianBlur(mask, (0, 0), 15)
    mask_3d = mask[..., np.newaxis]
    blended = target_crop.astype(np.float32) * (1 - mask_3d) + swapped_face.astype(np.float32) * mask_3d
    return blended.astype(np.uint8)


def apply_inswapper_emap(normed_embedding_512, emap):
    m = _lazy_imports()
    np = m["np"]

    if emap.shape != (512, 512):
        raise ValueError(f"inswapper emap must be (512, 512), got {emap.shape}")
    e = normed_embedding_512.reshape(1, -1).astype(np.float32)
    latent = np.dot(e, emap.astype(np.float32))
    n = np.linalg.norm(latent)
    if n < 1e-6:
        return latent.reshape(-1)
    return (latent / n).reshape(-1)


arcface_dst = None


def _arcface_dst():
    m = _lazy_imports()
    np = m["np"]
    return np.array(
        [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
        dtype=np.float32,
    )


def estimate_norm(lmk, image_size: int = 112) -> "Any":
    m = _lazy_imports()
    np = m["np"]
    trans = m["trans"]

    assert lmk.shape == (5, 2)
    if image_size % 112 == 0:
        ratio = float(image_size) / 112.0
        diff_x = 0.0
    else:
        ratio = float(image_size) / 128.0
        diff_x = 8.0 * ratio
    dst = _arcface_dst() * ratio
    dst[:, 0] += diff_x
    tform = trans.SimilarityTransform()
    tform.estimate(lmk, dst)
    return tform.params[0:2, :].astype(np.float32)


def norm_crop(img, landmark, image_size: int = 112):
    m = _lazy_imports()
    cv2 = m["cv2"]

    mat = estimate_norm(landmark, image_size)
    return cv2.warpAffine(img, mat, (image_size, image_size), borderValue=0.0)


def norm_crop2(img, landmark, image_size: int = 112):
    m = _lazy_imports()
    cv2 = m["cv2"]

    mat = estimate_norm(landmark, image_size)
    warped = cv2.warpAffine(img, mat, (image_size, image_size), borderValue=0.0)
    return warped, mat


RESNETFACE_INPUT = "input.1"
RESNETFACE_OUTPUTS = ["448", "471", "494", "451", "474", "497", "454", "477", "500"]


def distance2bbox(points, distance):
    m = _lazy_imports()
    np = m["np"]
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def distance2kps(points, distance):
    m = _lazy_imports()
    np = m["np"]
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, i % 2] + distance[:, i]
        py = points[:, i % 2 + 1] + distance[:, i + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)


def nms(dets, thresh: float = 0.4) -> List[int]:
    m = _lazy_imports()
    np = m["np"]
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


@dataclass
class ResNetFaceParams:
    input_size: Tuple[int, int] = (640, 640)
    input_mean: float = 127.5
    input_std: float = 128.0
    det_thresh: float = 0.5
    nms_thresh: float = 0.4
    max_faces: int = 10
    fmc: int = 3
    feat_stride_fpn: Tuple[int, ...] = (8, 16, 32)
    num_anchors: int = 2


def preprocess_resnetface(img, p: ResNetFaceParams):
    m = _lazy_imports()
    np = m["np"]
    cv2 = m["cv2"]

    im_ratio = float(img.shape[0]) / img.shape[1]
    model_ratio = float(p.input_size[1]) / p.input_size[0]
    if im_ratio > model_ratio:
        new_height = p.input_size[1]
        new_width = int(new_height / im_ratio)
    else:
        new_width = p.input_size[0]
        new_height = int(new_width * im_ratio)
    det_scale = float(new_height) / img.shape[0]
    resized = cv2.resize(img, (new_width, new_height))
    det_img = np.zeros((p.input_size[1], p.input_size[0], 3), dtype=np.uint8)
    det_img[:new_height, :new_width, :] = resized
    blob = cv2.dnn.blobFromImage(
        det_img,
        1.0 / p.input_std,
        p.input_size,
        (p.input_mean, p.input_mean, p.input_mean),
        swapRB=True,
    )
    return blob, det_scale


def postprocess_resnetface(net_outs: Sequence["Any"], det_scale: float, p: ResNetFaceParams, center_cache: dict):
    m = _lazy_imports()
    np = m["np"]

    scores_list, bboxes_list, kpss_list = [], [], []
    input_height, input_width = p.input_size[1], p.input_size[0]
    for idx, stride in enumerate(p.feat_stride_fpn):
        raw_scores = net_outs[idx]
        raw_bbox = net_outs[idx + p.fmc]
        raw_kps = net_outs[idx + p.fmc * 2]
        scores = np.asarray(raw_scores, dtype=np.float32).reshape(-1)
        bbox_preds = np.asarray(raw_bbox, dtype=np.float32).reshape(-1, 4) * stride
        kps_preds = np.asarray(raw_kps, dtype=np.float32).reshape(-1, 10) * stride
        height = input_height // stride
        width = input_width // stride
        key = (height, width, stride)
        if key in center_cache:
            anchor_centers = center_cache[key]
        else:
            anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
            anchor_centers = (anchor_centers * stride).reshape((-1, 2))
            if p.num_anchors > 1:
                anchor_centers = np.stack([anchor_centers] * p.num_anchors, axis=1).reshape((-1, 2))
            center_cache[key] = anchor_centers
        pos_inds = np.where(scores >= p.det_thresh)[0]
        bboxes = distance2bbox(anchor_centers, bbox_preds)
        scores_list.append(scores[pos_inds])
        bboxes_list.append(bboxes[pos_inds])
        kpss = distance2kps(anchor_centers, kps_preds).reshape((len(anchor_centers), -1, 2))
        kpss_list.append(kpss[pos_inds])
    if sum(len(s) for s in scores_list) == 0:
        return np.array([]).reshape(0, 5), np.array([]).reshape(0, 5, 2)
    scores = np.concatenate(scores_list, axis=0).reshape(-1, 1)
    bboxes = np.concatenate(bboxes_list, axis=0) / det_scale
    kpss = np.concatenate(kpss_list, axis=0) / det_scale
    order = scores.ravel().argsort()[::-1]
    pre_det = np.hstack((bboxes, scores)).astype(np.float32)[order]
    kpss = kpss[order]
    keep = nms(pre_det, p.nms_thresh)
    det = pre_det[keep][: p.max_faces]
    kpss = kpss[keep][: p.max_faces]
    return det, kpss


def paste_reswapper_output(img, aimg, mat, swapped_face_bgr):
    m = _lazy_imports()
    np = m["np"]
    cv2 = m["cv2"]

    target_img = img.copy()
    fake_diff = swapped_face_bgr.astype(np.float32) - aimg.astype(np.float32)
    fake_diff = np.abs(fake_diff).mean(axis=2)
    fake_diff[:2, :] = 0
    fake_diff[-2:, :] = 0
    fake_diff[:, :2] = 0
    fake_diff[:, -2:] = 0
    im = cv2.invertAffineTransform(mat)
    img_white = np.full((aimg.shape[0], aimg.shape[1]), 255, dtype=np.float32)
    bgr_fake = cv2.warpAffine(swapped_face_bgr, im, (target_img.shape[1], target_img.shape[0]), borderValue=0.0)
    img_white = cv2.warpAffine(img_white, im, (target_img.shape[1], target_img.shape[0]), borderValue=0.0)
    fake_diff = cv2.warpAffine(fake_diff, im, (target_img.shape[1], target_img.shape[0]), borderValue=0.0)
    img_white[img_white > 20] = 255
    fthresh = 10
    fake_diff[fake_diff < fthresh] = 0
    fake_diff[fake_diff >= fthresh] = 255
    img_mask = img_white
    mask_h_inds, mask_w_inds = np.where(img_mask == 255)
    if len(mask_h_inds) > 0 and len(mask_w_inds) > 0:
        mask_h = np.max(mask_h_inds) - np.min(mask_h_inds)
        mask_w = np.max(mask_w_inds) - np.min(mask_w_inds)
        mask_size = int(np.sqrt(mask_h * mask_w))
        k = max(mask_size // 10, 10)
        kernel = np.ones((k, k), np.uint8)
        img_mask = cv2.erode(img_mask.astype(np.uint8), kernel, iterations=1).astype(np.float32)
        kernel = np.ones((2, 2), np.uint8)
        fake_diff = cv2.dilate(fake_diff.astype(np.uint8), kernel, iterations=1).astype(np.float32)
        k = max(mask_size // 20, 5)
        blur_size = (2 * k + 1, 2 * k + 1)
        img_mask = cv2.GaussianBlur(img_mask, blur_size, 0)
        blur_size2 = (2 * 5 + 1, 2 * 5 + 1)
        fake_diff = cv2.GaussianBlur(fake_diff, blur_size2, 0)
    img_mask = img_mask / 255.0
    img_mask = img_mask.reshape(img_mask.shape[0], img_mask.shape[1], 1)
    fake_merged = img_mask * bgr_fake.astype(np.float32) + (1.0 - img_mask) * target_img.astype(np.float32)
    return fake_merged.astype(np.uint8)


GFPGAN_FACE_TEMPLATE = None


def _gfpgan_template():
    m = _lazy_imports()
    np = m["np"]
    return np.array(
        [
            [192.98138, 239.94708],
            [318.90277, 240.1936],
            [256.63416, 314.01935],
            [201.26117, 371.41043],
            [313.08905, 371.15118],
        ],
        dtype=np.float32,
    )


def prepare_crop_frame(crop_frame):
    m = _lazy_imports()
    np = m["np"]
    try:
        x = crop_frame.astype(np.float32)
        x = x[:, :, ::-1] / 255.0
        x = (x - 0.5) / 0.5
        return np.expand_dims(x.transpose(2, 0, 1), axis=0).astype(np.float32)
    except Exception:
        return None


def normalize_crop_frame(chw):
    m = _lazy_imports()
    np = m["np"]
    try:
        x = np.clip(chw, -1, 1)
        x = (x + 1) / 2
        x = x.transpose(1, 2, 0)
        x = (x * 255.0).round()
        return x.astype(np.uint8)[:, :, ::-1]
    except Exception:
        return None


def warp_face_for_enhancement(kps, temp_frame):
    m = _lazy_imports()
    cv2 = m["cv2"]
    try:
        if kps.shape != (5, 2):
            kps = kps.reshape(5, 2)
        affine_matrix = cv2.estimateAffinePartial2D(kps, _gfpgan_template(), method=cv2.LMEDS)[0]
        crop = cv2.warpAffine(temp_frame, affine_matrix, (512, 512))
        return crop, affine_matrix
    except Exception:
        return None, None


def paste_back_enhanced(temp_frame, crop_frame, affine_matrix):
    m = _lazy_imports()
    np = m["np"]
    cv2 = m["cv2"]
    try:
        inverse_affine_matrix = cv2.invertAffineTransform(affine_matrix)
        th, tw = temp_frame.shape[0:2]
        ch, cw = crop_frame.shape[0:2]

        inverse_mask = np.ones((ch, cw, 3), dtype=np.float32)
        inverse_crop_frame = cv2.warpAffine(crop_frame, inverse_affine_matrix, (tw, th))
        inverse_mask_frame = cv2.warpAffine(inverse_mask, inverse_affine_matrix, (tw, th))

        inverse_mask_frame = cv2.erode(inverse_mask_frame, np.ones((2, 2), np.uint8))
        inverse_mask_border = inverse_mask_frame * inverse_crop_frame.astype(np.float32)
        inverse_mask_area = int(np.sum(inverse_mask_frame)) // 3
        inverse_mask_edge = max(int(inverse_mask_area**0.5) // 20, 1)
        inverse_mask_radius = inverse_mask_edge * 2

        kr = max(3, min(inverse_mask_radius, 63))
        if kr % 2 == 0:
            kr += 1
        inverse_mask_center = cv2.erode(inverse_mask_frame, np.ones((kr, kr), np.uint8))

        blur_size = inverse_mask_edge * 2 + 1
        if blur_size % 2 == 0:
            blur_size += 1
        blur_size = max(blur_size, 3)
        inverse_mask_blur_area = cv2.GaussianBlur(inverse_mask_center, (blur_size, blur_size), 0)

        out = inverse_mask_blur_area * inverse_mask_border + (1.0 - inverse_mask_blur_area) * temp_frame.astype(
            np.float32
        )
        return out.clip(0, 255).astype(np.uint8)
    except Exception:
        return temp_frame


def blend_frame_enhanced(temp_frame, paste_frame, blend: float = 0.5):
    m = _lazy_imports()
    cv2 = m["cv2"]
    b = float(max(0.0, min(1.0, blend)))
    return cv2.addWeighted(temp_frame, b, paste_frame, 1.0 - b, 0.0)


class TritonFaceSwapClient:
    def __init__(
        self,
        *,
        url: Optional[str] = None,
        use_grpc: bool = True,
        ssl: bool = True,
        emap_path: Optional[str] = None,
        resnetface_name: str = "resnetface",
        arcface_name: str = "arcface",
        reswapper_name: str = "reswapper",
        gfpgan_name: str = "gfpgan_1.4",
    ):
        m = _lazy_imports()
        np = m["np"]

        self.resnetface_name = resnetface_name
        self.arcface_name = arcface_name
        self.reswapper_name = reswapper_name
        self.gfpgan_name = gfpgan_name

        self._center_cache: dict = {}

        p = emap_path or _default_emap_path()
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Inswapper emap not found: {p}")
        self.emap = np.load(p)

        self._api_token = os.getenv("API_TOKEN")
        self._use_grpc = bool(use_grpc)

        server_url = url or _default_triton_url()
        if self._use_grpc:
            import tritonclient.grpc as grpcclient  # type: ignore

            self._mod = grpcclient
            self._client = grpcclient.InferenceServerClient(
                url=server_url,
                verbose=False,
                ssl=ssl,
            )
        else:
            import tritonclient.http as httpclient  # type: ignore

            self._mod = httpclient
            self._client = httpclient.InferenceServerClient(url=server_url, verbose=False)

    def infer(self, model_name: str, inputs: List[Tuple[str, "Any"]], output_names: Sequence[str]) -> Dict[str, "Any"]:
        m = _lazy_imports()
        np = m["np"]
        infer_inputs = []
        for name, arr in inputs:
            inp = self._mod.InferInput(name, list(arr.shape), "FP32")
            inp.set_data_from_numpy(arr.astype(np.float32))
            infer_inputs.append(inp)
        requested = [self._mod.InferRequestedOutput(n) for n in output_names]
        kwargs = {}
        if self._api_token:
            kwargs["headers"] = {"authorization": f"Bearer {self._api_token}"}
        result = self._client.infer(model_name, infer_inputs, outputs=requested, **kwargs)
        return {n: result.as_numpy(n) for n in output_names}

    def detect_faces(self, img_bgr, det: Optional[ResNetFaceParams] = None):
        det = det or ResNetFaceParams()
        blob, det_scale = preprocess_resnetface(img_bgr, det)
        outs = self.infer(self.resnetface_name, [(RESNETFACE_INPUT, blob)], RESNETFACE_OUTPUTS)
        net_outs = [outs[n] for n in RESNETFACE_OUTPUTS]
        return postprocess_resnetface(net_outs, det_scale, det, self._center_cache)

    def arcface_embedding(self, aligned_bgr_112):
        m = _lazy_imports()
        np = m["np"]
        cv2 = m["cv2"]

        blob = cv2.dnn.blobFromImages(
            [aligned_bgr_112],
            1.0 / 127.5,
            (112, 112),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        out = self.infer(self.arcface_name, [("input.1", blob)], ["683"])["683"]
        emb = out.reshape(-1).astype(np.float32)
        n = np.linalg.norm(emb)
        if n < 1e-6:
            return emb
        return emb / n

    def reswapper_infer(self, target_nchw_128, source_latent_512):
        m = _lazy_imports()
        np = m["np"]

        t = target_nchw_128.astype(np.float32)
        if t.ndim == 3:
            t = np.expand_dims(t, 0)
        s = source_latent_512.reshape(512).astype(np.float32)
        if s.ndim == 1:
            s = np.expand_dims(s, 0)
        out = self.infer(self.reswapper_name, [("target", t), ("source", s)], ["output"])["output"]
        if out.ndim == 4:
            out = out[0]
        return out

    def enhance_face_triton(self, kps, temp_frame_bgr, enhancer_blend: float = 0.5):
        crop_bgr, affine_matrix = warp_face_for_enhancement(kps, temp_frame_bgr)
        if crop_bgr is None or affine_matrix is None:
            return temp_frame_bgr
        crop_in = prepare_crop_frame(crop_bgr)
        if crop_in is None:
            return temp_frame_bgr
        result = self.infer(self.gfpgan_name, [("input", crop_in)], ["output"])["output"]
        chw = result[0] if getattr(result, "ndim", 0) == 4 else result
        crop_uint8 = normalize_crop_frame(chw)
        if crop_uint8 is None:
            return temp_frame_bgr
        paste_frame = paste_back_enhanced(temp_frame_bgr, crop_uint8, affine_matrix)
        return blend_frame_enhanced(temp_frame_bgr, paste_frame, enhancer_blend)

    def _swap_one(
        self,
        source_bgr,
        src_kps,
        result_bgr,
        tgt_kps,
        *,
        use_gfpgan: bool,
        enhancer_blend: float,
    ):
        m = _lazy_imports()
        np = m["np"]
        cv2 = m["cv2"]

        aligned_src = norm_crop(source_bgr, src_kps, image_size=112)
        src_emb = self.arcface_embedding(aligned_src)
        src_latent = apply_inswapper_emap(src_emb, self.emap)

        aimg, mat = norm_crop2(result_bgr, tgt_kps, image_size=128)
        target_blob = cv2.dnn.blobFromImage(
            aimg,
            scalefactor=1.0 / 255.0,
            size=(128, 128),
            mean=(0.0, 0.0, 0.0),
            swapRB=True,
        )
        raw = self.reswapper_infer(target_blob, src_latent)
        pred = raw[np.newaxis, ...] if raw.ndim == 3 else raw
        img_fake = pred.transpose((0, 2, 3, 1))[0]
        swapped = np.clip(255.0 * img_fake, 0, 255).astype(np.uint8)[:, :, ::-1]
        swapped = quick_chin_fix(swapped, aimg)
        merged = paste_reswapper_output(result_bgr, aimg, mat, swapped)
        if not use_gfpgan:
            return merged
        return self.enhance_face_triton(tgt_kps, merged, enhancer_blend=enhancer_blend)

    def swap_faces_multi(
        self,
        source_bgr,
        target_bgr,
        *,
        mappings: Dict[int, int],
        use_gfpgan: bool = True,
        enhancer_blend: float = 0.5,
    ):
        m = _lazy_imports()
        np = m["np"]

        sb, src_kpss = self.detect_faces(source_bgr)
        tb, tgt_kpss = self.detect_faces(target_bgr)
        if len(sb) == 0:
            raise RuntimeError("No face detected in source image.")
        if len(tb) == 0:
            raise RuntimeError("No face detected in target image.")

        result = target_bgr.copy()
        for tgt_idx, src_idx in sorted(mappings.items()):
            if tgt_idx < 0 or tgt_idx >= len(tgt_kpss):
                raise ValueError(f"Target index {tgt_idx} out of range (0..{len(tgt_kpss)-1})")
            if src_idx < 0 or src_idx >= len(src_kpss):
                raise ValueError(f"Source index {src_idx} out of range (0..{len(src_kpss)-1})")
            result = self._swap_one(
                source_bgr,
                src_kpss[src_idx],
                result,
                tgt_kpss[tgt_idx],
                use_gfpgan=use_gfpgan,
                enhancer_blend=enhancer_blend,
            )
        return result, src_kpss, tgt_kpss


def save_face_previews(img_bgr, kpss, *, output_dir: Path, prefix: str) -> List[str]:
    m = _lazy_imports()
    cv2 = m["cv2"]
    paths: List[str] = []
    for i, kps in enumerate(kpss):
        crop = norm_crop(img_bgr, kps, image_size=112)
        p = (output_dir / f"preview_{prefix}_{i}.jpg").resolve()
        cv2.imwrite(str(p), crop)
        paths.append(str(p))
    return paths


def list_faces(
    *,
    image_path: str,
    base_output_dir: Path,
    prefix: str,
    url: Optional[str] = None,
    use_grpc: bool = True,
    ssl: bool = True,
    emap_path: Optional[str] = None,
) -> dict:
    m = _lazy_imports()
    cv2 = m["cv2"]

    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    img = cv2.imread(image_path)
    if img is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    client = TritonFaceSwapClient(url=url, use_grpc=use_grpc, ssl=ssl, emap_path=emap_path)
    det, kpss = client.detect_faces(img)
    out_dir = _output_subdir(base_output_dir)
    previews = save_face_previews(img, kpss, output_dir=out_dir, prefix=prefix)
    return {
        "count": int(len(kpss)),
        "preview_dir": str(out_dir.resolve()),
        "previews": previews,
    }


def swap_images(
    *,
    source_image_path: str,
    target_image_path: str,
    base_output_dir: Path,
    mappings: Optional[Dict[int, int]] = None,
    source_face_index: int = 0,
    target_face_index: int = 0,
    output_filename: Optional[str] = None,
    use_gfpgan: bool = True,
    enhancer_blend: float = 0.5,
    url: Optional[str] = None,
    use_grpc: bool = True,
    ssl: bool = True,
    emap_path: Optional[str] = None,
) -> dict:
    m = _lazy_imports()
    cv2 = m["cv2"]

    if not os.path.isfile(source_image_path):
        raise FileNotFoundError(f"Source image not found: {source_image_path}")
    if not os.path.isfile(target_image_path):
        raise FileNotFoundError(f"Target image not found: {target_image_path}")

    src = cv2.imread(source_image_path)
    tgt = cv2.imread(target_image_path)
    if src is None:
        raise RuntimeError(f"Could not read source image: {source_image_path}")
    if tgt is None:
        raise RuntimeError(f"Could not read target image: {target_image_path}")

    if mappings is None:
        mappings = {int(target_face_index): int(source_face_index)}

    client = TritonFaceSwapClient(url=url, use_grpc=use_grpc, ssl=ssl, emap_path=emap_path)
    out_img, src_kpss, tgt_kpss = client.swap_faces_multi(
        src, tgt, mappings=mappings, use_gfpgan=use_gfpgan, enhancer_blend=enhancer_blend
    )

    out_dir = _output_subdir(base_output_dir)
    out_name = output_filename or "face_swap_output.jpg"
    out_path = (out_dir / out_name).resolve()
    cv2.imwrite(str(out_path), out_img)

    previews_src = save_face_previews(src, src_kpss, output_dir=out_dir, prefix="src")
    previews_tgt = save_face_previews(tgt, tgt_kpss, output_dir=out_dir, prefix="tgt")

    return {
        "output_path": str(out_path),
        "output_dir": str(out_dir.resolve()),
        "source_faces": int(len(src_kpss)),
        "target_faces": int(len(tgt_kpss)),
        "source_previews": previews_src,
        "target_previews": previews_tgt,
        "mappings": {str(k): int(v) for k, v in mappings.items()},
        "triton_url": url or _default_triton_url(),
        "use_grpc": bool(use_grpc),
        "ssl": bool(ssl),
    }

