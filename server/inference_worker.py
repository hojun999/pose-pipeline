"""
GCTStream singleton + per-session KV-cache manager.

Usage:
    worker = InferenceWorker.get_instance()
    result = await worker.infer(session_id, frames_tensor)
    await worker.reset_session(session_id)
"""

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Optional

import torch

from lingbot_map.models.gct_stream import GCTStream
from lingbot_map.models.gct_stream_window import GCTStreamWindow
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
from lingbot_map.utils.geometry import unproject_depth_map_to_point_map
from lingbot_map.utils.load_fn import load_and_preprocess_images


MODEL_HUB_ID = "hojun999/lingbot-map"  # HuggingFace repo id — update as needed
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32


@dataclass
class SessionState:
    session_id: str
    frame_count: int = 0
    # GCTStream keeps KV-cache state internally;
    # we track frame count for windowing decisions.


class InferenceWorker:
    _instance: Optional["InferenceWorker"] = None

    def __init__(self):
        self.model: Optional[GCTStream] = None
        self._sessions: dict[str, SessionState] = {}
        self._lock = asyncio.Lock()  # serialise GPU calls

    @classmethod
    def get_instance(cls) -> "InferenceWorker":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------
    # Model lifecycle
    # ------------------------------------------------------------------

    def load_model(self, hub_id: str = MODEL_HUB_ID) -> None:
        """Load GCTStream from HuggingFace Hub (call once at server startup)."""
        self.model = GCTStream.from_pretrained(hub_id)
        self.model.to(DEVICE, dtype=DTYPE)
        self.model.eval()

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def create_session(self) -> str:
        sid = str(uuid.uuid4())
        self._sessions[sid] = SessionState(session_id=sid)
        return sid

    async def reset_session(self, session_id: str) -> None:
        async with self._lock:
            if session_id in self._sessions:
                self.model.clean_kv_cache()
                del self._sessions[session_id]

    def session_exists(self, session_id: str) -> bool:
        return session_id in self._sessions

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    async def infer(
        self,
        session_id: str,
        images: torch.Tensor,
    ) -> dict:
        """
        Run streaming inference on a batch of preprocessed frames.

        Args:
            session_id: Active session identifier.
            images: Float tensor of shape (N, 3, H, W), values in [0, 1].

        Returns:
            dict with keys:
                poses       — list of (4, 4) numpy arrays (world←camera)
                intrinsics  — list of (4,) arrays [fx, fy, cx, cy]
                depth_maps  — list of (H, W) numpy float arrays
                confidence  — list of (H, W) numpy float arrays
                point_maps  — list of (H, W, 3) numpy arrays (world coords)
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        if session_id not in self._sessions:
            raise KeyError(f"Unknown session: {session_id}")

        state = self._sessions[session_id]

        async with self._lock:
            images = images.to(DEVICE, dtype=DTYPE)
            with torch.inference_mode():
                result = self.model.inference_streaming(
                    images,
                    output_device=torch.device("cpu"),
                )

        state.frame_count += images.shape[0]

        return _decode_result(result)


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _decode_result(raw: dict) -> dict:
    pose_enc = raw.get("pose_enc")  # (N, 9) on CPU
    depth = raw.get("depth")        # (N, H, W) on CPU
    conf = raw.get("confidence")    # (N, H, W) on CPU

    poses, intrinsics_list, point_maps = [], [], []

    if pose_enc is not None:
        extrinsics, intrinsics = pose_encoding_to_extri_intri(pose_enc)
        # extrinsics: (N, 4, 4), intrinsics: (N, 3, 3)
        for i in range(extrinsics.shape[0]):
            poses.append(extrinsics[i].numpy().tolist())
            K = intrinsics[i]
            intrinsics_list.append([
                float(K[0, 0]), float(K[1, 1]),
                float(K[0, 2]), float(K[1, 2]),
            ])

    depth_maps, confidence_maps = [], []
    if depth is not None:
        for i in range(depth.shape[0]):
            d = depth[i].numpy()
            depth_maps.append(d.tolist())
            if conf is not None:
                confidence_maps.append(conf[i].numpy().tolist())
            if pose_enc is not None:
                K_tensor = intrinsics[i].unsqueeze(0)  # (1, 3, 3)
                d_tensor = depth[i].unsqueeze(0)       # (1, H, W)
                pm = unproject_depth_map_to_point_map(d_tensor, K_tensor)
                point_maps.append(pm[0].numpy().tolist())

    return {
        "poses": poses,
        "intrinsics": intrinsics_list,
        "depth_maps": depth_maps,
        "confidence": confidence_maps,
        "point_maps": point_maps,
    }
