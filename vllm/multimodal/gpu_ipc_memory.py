# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admission control for frontend GPU-side multimodal work.

When multimodal media is decoded on the GPU in the API-server (frontend)
process, the decoded buffers compete for the same device memory that the
engine reserves for weights, activations, and the KV cache. To keep the
frontend's GPU usage within a sequestered budget (see
`MultiModalConfig.mm_ipc_gpu_memory_gb`), decode paths acquire the number of
bytes they need from a process-global `MultiModalGPUMemoryPool` before
allocating on the device and release them once the device memory is freed.

The pool is a simple byte-counting semaphore: `acquire` blocks until enough
budget is free, so concurrent requests serialize rather than oversubscribe the
GPU. It lives only in the frontend process; the engine carves the matching
amount out of its KV-cache budget so the headroom physically exists.

GPU-resident video (`media_io_kwargs["video"]["keep_gpu_frames"]`) keeps the
decoded frames on the device and hands them, or the tensors the processor
derives from them, to the engine over `torch_shm` CUDA IPC. Their memory then
stays allocated in this process until the engine releases it, so the lease
follows the data instead of the decode call:

1. The decoder acquires the decode's peak and, once the transient buffers are
   gone, shrinks the lease to the frames it returns. The lease is attached to
   the frames' CUDA storage (`attach_gpu_frames_lease`).
2. The renderer takes the leases of a request's frames after processing and
   resizes them to the CUDA storage its multimodal kwargs actually hold, which
   becomes a `MultiModalGPURequestLease` stored in the rendered input under
   `MM_GPU_REQUEST_LEASE_KEY`.
3. The engine client hands that lease to the output processor, which releases
   it when the request finishes or is aborted.

Each stage falls back to releasing the budget when its owner is garbage
collected, so a request that is rendered but never submitted cannot leak it.
"""

import threading
import weakref
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.mem_utils import format_gib

if TYPE_CHECKING:
    import torch

    from vllm.config.multimodal import MultiModalConfig

logger = init_logger(__name__)

# Transient device memory of an HF video processor running on the GPU, relative
# to the uint8 frames it is given: measured 9.4-14.4x for Qwen3VLVideoProcessor
# (fp32 working copies at the source and the target resolution), 32-64 frames at
# 720p-1080p. Leased with the frames, so preprocessing is admitted at decode time.
GPU_PREPROCESS_HEADROOM = 12.0

MM_GPU_REQUEST_LEASE_KEY = "_mm_gpu_request_lease"
"""Key of a rendered input's `MultiModalGPURequestLease`. Frontend only: the
engine client pops it before the input becomes an `EngineCoreRequest`."""


class MultiModalGPUMemoryLease:
    """A handle for bytes acquired from a `MultiModalGPUMemoryPool`.

    Releasing is idempotent and the lease doubles as a context manager so the
    budget is returned even if the decode raises.
    """

    def __init__(self, pool: "MultiModalGPUMemoryPool", lease_id: int, nbytes: int):
        self.lease_id = lease_id
        self.nbytes = nbytes
        self._pool = pool

    def release(self) -> None:
        self._pool._release(self)

    def resize(self, nbytes: int) -> None:
        """Change the bytes held to `nbytes` without blocking.

        Shrinking returns the difference to the pool. Growing charges memory
        that is already allocated, so it never waits: the pool may go over
        budget, and later `acquire` calls wait until it is back under.
        """
        self._pool._resize(self, nbytes)

    def absorb(self, other: "MultiModalGPUMemoryLease") -> None:
        """Take over the bytes of `other`, a lease from the same pool."""
        self._pool._absorb(self, other)

    def __enter__(self) -> "MultiModalGPUMemoryLease":
        return self

    def __exit__(self, *exc_info) -> None:
        self.release()


class MultiModalGPUMemoryPool:
    """Blocking byte-counting semaphore for frontend GPU multimodal memory.

    Thread-safe in both directions: `acquire` (blocking) and `release` are
    typically called from the renderer's multimodal executor threads.
    """

    def __init__(self, total_bytes: int, preprocess_headroom: float = 0.0):
        if total_bytes <= 0:
            raise ValueError(f"total_bytes must be positive, got {total_bytes}")
        if preprocess_headroom < 0:
            raise ValueError("preprocess_headroom must be non-negative")
        self._total_bytes = total_bytes
        # Extra bytes per byte of GPU-resident frames, held from decode until
        # the renderer has processed them (an on-device processor's transient).
        self.preprocess_headroom = preprocess_headroom
        self._available = total_bytes
        self._cond = threading.Condition()
        self._next_lease_id = 0
        # Outstanding lease ids, so a double release is a no-op.
        self._outstanding: set[int] = set()

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def available_bytes(self) -> int:
        with self._cond:
            return self._available

    def acquire(self, nbytes: int) -> MultiModalGPUMemoryLease:
        """Reserve `nbytes`, blocking until that much budget is free.

        Raises `ValueError` if `nbytes` exceeds the pool's total capacity,
        since such a request could never be satisfied.
        """
        if nbytes < 0:
            raise ValueError(f"Cannot acquire negative bytes: {nbytes}")
        if nbytes > self._total_bytes:
            raise ValueError(
                f"Multimodal GPU decode requested {nbytes} bytes, which exceeds "
                f"the total pool size of {self._total_bytes} bytes. Increase "
                f"--mm-ipc-gpu-memory-gb or reduce the multimodal input size."
            )
        with self._cond:
            while self._available < nbytes:
                self._cond.wait()
            self._available -= nbytes
            lease_id = self._next_lease_id
            self._next_lease_id += 1
            self._outstanding.add(lease_id)
        return MultiModalGPUMemoryLease(self, lease_id, nbytes)

    def _release(self, lease: MultiModalGPUMemoryLease) -> None:
        with self._cond:
            if lease.lease_id not in self._outstanding:
                # Already released — idempotent.
                return
            self._outstanding.discard(lease.lease_id)
            self._available += lease.nbytes
            self._cond.notify_all()

    def _resize(self, lease: MultiModalGPUMemoryLease, nbytes: int) -> None:
        if nbytes < 0:
            raise ValueError(f"Cannot resize a lease to negative bytes: {nbytes}")
        with self._cond:
            if lease.lease_id not in self._outstanding:
                raise RuntimeError("Cannot resize a released lease")
            delta = nbytes - lease.nbytes
            self._available -= delta
            lease.nbytes = nbytes
            if delta < 0:
                self._cond.notify_all()

    def _absorb(
        self, lease: MultiModalGPUMemoryLease, other: MultiModalGPUMemoryLease
    ) -> None:
        if other._pool is not self:
            raise ValueError("Cannot absorb a lease from a different pool")
        if other is lease:
            return
        with self._cond:
            if lease.lease_id not in self._outstanding:
                raise RuntimeError("Cannot absorb into a released lease")
            if other.lease_id not in self._outstanding:
                return
            self._outstanding.discard(other.lease_id)
            lease.nbytes += other.nbytes


_GLOBAL_POOL: MultiModalGPUMemoryPool | None = None


def set_mm_gpu_ipc_pool(pool: MultiModalGPUMemoryPool | None) -> None:
    """Install the process-global pool (frontend process only)."""
    global _GLOBAL_POOL
    _GLOBAL_POOL = pool


def get_mm_gpu_ipc_pool() -> MultiModalGPUMemoryPool | None:
    """Return the process-global pool, or `None` when gating is disabled."""
    return _GLOBAL_POOL


def maybe_init_mm_gpu_ipc_pool(
    mm_ipc_gpu_memory_gb: float,
    api_process_count: int = 1,
    preprocess_headroom: float = 0.0,
) -> MultiModalGPUMemoryPool | None:
    """Create and install the global pool from the configured GiB budget.

    Returns `None` (and leaves gating disabled) when the budget is 0. When
    multiple API-server processes share one engine, each process gets an equal
    slice of the user-provided frontend budget.
    """
    if mm_ipc_gpu_memory_gb <= 0:
        set_mm_gpu_ipc_pool(None)
        return None
    if api_process_count <= 0:
        raise ValueError(f"api_process_count must be positive, got {api_process_count}")
    total_bytes = int(mm_ipc_gpu_memory_gb * GiB_bytes) // api_process_count
    pool = MultiModalGPUMemoryPool(total_bytes, preprocess_headroom)
    set_mm_gpu_ipc_pool(pool)
    logger.info(
        "Initialized multimodal GPU IPC memory pool with %d bytes for this API "
        "process (%.2f GiB total budget across %d API process(es)).",
        total_bytes,
        mm_ipc_gpu_memory_gb,
        api_process_count,
    )
    return pool


def reserve_mm_ipc_gpu_memory(
    available_kv_cache_memory_bytes: int,
    mm_config: "MultiModalConfig | None",
    api_process_count: int = 1,
) -> int:
    """Return KV-cache memory remaining after frontend multimodal reservations.

    The reservation covers:

    * The total `mm_ipc_gpu_memory_gb` budget for transient decoded-frame
      buffers. This budget is divided among API processes, so it is not
      multiplied by `api_process_count`.
    * For GPU video backends, a fixed upper bound for each API process's
      retained decoder surfaces and CUDA context. The PyNvVideoCodec surface
      reservation scales with its configured `hw_decoders` value, and the
      entire decoder reservation scales with `api_process_count` because
      these resources are not shared between processes.

    Args:
        available_kv_cache_memory_bytes: KV-cache capacity before reserving
            memory for frontend multimodal processing.
        mm_config: Multimodal configuration, or `None` when multimodal
            processing is disabled.
        api_process_count: Number of frontend API processes sharing the GPU.
            Values below one are treated as one.

    Returns:
        KV-cache capacity after subtracting the frontend reservation.

    Raises:
        ValueError: If the reservation leaves no memory for the KV cache.

    """
    if mm_config is None:
        return available_kv_cache_memory_bytes

    from vllm import envs
    from vllm.multimodal.video_decoders import (
        PYNVVIDEOCODEC_DEFAULT_HW_DECODERS,
        PYNVVIDEOCODEC_VIDEO_BACKEND,
    )
    from vllm.multimodal.video_decoders.pynvvideocodec import (
        PYNVVIDEOCODEC_CUDA_CONTEXT_BYTES,
        PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES,
        get_pynvvideocodec_decoder_gpu_memory_bytes,
        validate_pynvvideocodec_hw_decoders,
    )

    raw_frame_reserved_bytes = int(mm_config.mm_ipc_gpu_memory_gb * GiB_bytes)
    # Each API server process runs its own decoder surfaces and NVDEC/CUVID CUDA
    # context on the GPU, outside the worker memory pool. Reserve that footprint
    # per process so gpu_memory_utilization bounds total GPU usage across them.
    num_api_servers = max(1, api_process_count)
    video_kwargs = mm_config.media_io_kwargs.get("video", {})
    video_loader_backend = (
        video_kwargs.get("video_backend") or envs.VLLM_VIDEO_LOADER_BACKEND
    )
    codec_backend = video_kwargs.get("backend")
    uses_pynvvideocodec = (
        video_loader_backend == PYNVVIDEOCODEC_VIDEO_BACKEND
        or codec_backend == PYNVVIDEOCODEC_VIDEO_BACKEND
    )
    hw_decoders = (
        validate_pynvvideocodec_hw_decoders(
            video_kwargs.get("hw_decoders", PYNVVIDEOCODEC_DEFAULT_HW_DECODERS)
        )
        if uses_pynvvideocodec
        else 1
    )
    decoder_bytes = (
        get_pynvvideocodec_decoder_gpu_memory_bytes(
            video_kwargs.get("max_width"), video_kwargs.get("max_height")
        )
        if uses_pynvvideocodec
        else PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES
    )
    per_server_decoder_bytes = (
        decoder_bytes * hw_decoders + PYNVVIDEOCODEC_CUDA_CONTEXT_BYTES
    )
    decoder_reserved_bytes = (
        num_api_servers * per_server_decoder_bytes
        if mm_config.use_gpu_video_backend()
        else 0
    )
    reserved_bytes = raw_frame_reserved_bytes + decoder_reserved_bytes
    if reserved_bytes <= 0:
        return available_kv_cache_memory_bytes

    remaining = available_kv_cache_memory_bytes - reserved_bytes
    if remaining <= 0:
        raise ValueError(
            f"frontend multimodal GPU decoding reserves "
            f"{format_gib(reserved_bytes)} GiB "
            f"({format_gib(raw_frame_reserved_bytes)} GiB raw-frame budget, "
            f"{format_gib(decoder_reserved_bytes)} GiB decoder cache budget), "
            f"but only {format_gib(available_kv_cache_memory_bytes)} GiB is "
            "available for the KV cache. Reduce mm_ipc_gpu_memory_gb or "
            "hw_decoders, use a different video backend, or increase "
            "gpu_memory_utilization."
        )
    logger.info_once(
        "Reserving %s GiB of GPU memory for frontend multimodal decoding "
        "(%s GiB raw-frame semaphore budget, %s GiB decoder+CUDA-context "
        "across %d API server(s) @ %s GiB/server); "
        "KV cache memory reduced to %s GiB.",
        format_gib(reserved_bytes),
        format_gib(raw_frame_reserved_bytes),
        format_gib(decoder_reserved_bytes),
        num_api_servers,
        format_gib(per_server_decoder_bytes),
        format_gib(remaining),
    )
    return remaining


# ---------------------------------------------------------------------------
# GPU-resident video: leases that follow the data.
# ---------------------------------------------------------------------------

# Decoded CUDA frames' leases, keyed by the data pointer of their storage so
# that views of the frames still find the lease.
_frames_leases: dict[int, MultiModalGPUMemoryLease] = {}
_frames_leases_lock = threading.Lock()


def _storage_key(tensor: "torch.Tensor") -> int:
    return tensor.untyped_storage().data_ptr()


def _release_unclaimed_frames_lease(key: int, lease: MultiModalGPUMemoryLease) -> None:
    with _frames_leases_lock:
        if _frames_leases.get(key) is not lease:
            # Claimed by the renderer, which owns its release now.
            return
        del _frames_leases[key]
    lease.release()


def attach_gpu_frames_lease(
    frames: "torch.Tensor", lease: MultiModalGPUMemoryLease
) -> None:
    """Hold `lease` for decoded CUDA `frames` until the renderer claims it.

    If the frames are dropped before that, e.g. because the request failed
    before it was rendered, the lease is released with them.
    """
    key = _storage_key(frames)
    with _frames_leases_lock:
        old_lease = _frames_leases.pop(key, None)
        _frames_leases[key] = lease
    if old_lease is not None:
        # Only possible if the old frames' finalizer has not run yet although
        # their memory was reused; their budget is free by now.
        old_lease.release()
    weakref.finalize(frames, _release_unclaimed_frames_lease, key, lease)


def take_gpu_frames_lease(
    tensor: "torch.Tensor",
) -> MultiModalGPUMemoryLease | None:
    """Claim the lease attached to the CUDA storage of `tensor`, if any."""
    with _frames_leases_lock:
        return _frames_leases.pop(_storage_key(tensor), None)


def iter_cuda_tensors(data: object) -> Iterable["torch.Tensor"]:
    """Yield the CUDA tensors in a nested structure of multimodal data.

    Understands tensors, mappings, sequences, `MediaWithBytes` and
    `MultiModalFieldElem` / `MultiModalKwargsItem(s)`.
    """
    import torch

    from vllm.multimodal.inputs import MultiModalFieldElem
    from vllm.multimodal.media import MediaWithBytes

    stack: list[Any] = [data]
    while stack:
        obj = stack.pop()
        if isinstance(obj, torch.Tensor):
            if obj.is_cuda:
                yield obj
        elif isinstance(obj, MediaWithBytes):
            stack.append(obj.media)
        elif isinstance(obj, MultiModalFieldElem):
            stack.append(obj.data)
        elif isinstance(obj, Mapping):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)
        elif hasattr(obj, "get_all") and callable(obj.get_all):
            # ProcessorBatchItems (e.g. VideoProcessorItems)
            stack.append(obj.get_all())


def unique_cuda_storage_bytes(tensors: Iterable["torch.Tensor"]) -> int:
    """Bytes of the distinct CUDA storages behind `tensors`."""
    storages: dict[int, int] = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def _release_request_lease(
    lease: MultiModalGPUMemoryLease | None, tensors: list["torch.Tensor"]
) -> None:
    had_tensors = bool(tensors)
    tensors.clear()
    if lease is not None:
        lease.release()
    if had_tensors:
        import torch

        # Memory shared over CUDA IPC goes to the IPC limbo once this process
        # drops it, and is freed when the receiver has dropped it too.
        torch.cuda.ipc_collect()


class MultiModalGPURequestLease:
    """Frontend GPU memory held by one rendered multimodal input.

    Holds the lease and the CUDA tensors it covers until every engine request
    created from the input has finished. With parallel sampling (`n > 1`),
    each child request takes a reference (`add_ref`); the lease is released
    when the last one is gone (`release_ref`), or straight away by
    `release_all`. A lease that no request ever references is released when it
    is garbage collected.
    """

    def __init__(
        self,
        lease: MultiModalGPUMemoryLease | None,
        tensors: list["torch.Tensor"],
    ) -> None:
        self._lock = threading.Lock()
        self._ref_count = 0
        self._released = False
        self._nbytes = 0 if lease is None else lease.nbytes
        self._finalizer = weakref.finalize(
            self, _release_request_lease, lease, list(tensors)
        )

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def released(self) -> bool:
        return self._released

    def add_ref(self) -> None:
        with self._lock:
            if self._released:
                raise RuntimeError("Cannot reference a released GPU request lease")
            self._ref_count += 1

    def release_ref(self) -> None:
        with self._lock:
            if self._released:
                return
            self._ref_count = max(0, self._ref_count - 1)
            if self._ref_count > 0:
                return
            self._released = True
        self._finalizer()

    def release_all(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            self._ref_count = 0
        self._finalizer()


def pop_mm_gpu_request_lease(engine_input: object) -> MultiModalGPURequestLease | None:
    """Remove the GPU request lease from a rendered input, if it has one.

    Accepts any prompt type: only rendered multimodal inputs (and the encoder or
    decoder parts of rendered encoder-decoder inputs) can carry a lease.
    """
    if not isinstance(engine_input, dict):
        return None
    lease = engine_input.pop(MM_GPU_REQUEST_LEASE_KEY, None)
    if engine_input.get("type") == "enc_dec":
        leases = [
            part.pop(MM_GPU_REQUEST_LEASE_KEY, None)
            for part in (
                engine_input.get("encoder_prompt"),
                engine_input.get("decoder_prompt"),
            )
            if isinstance(part, dict)
        ]
        leases = [lease, *leases]
        leases = [lease for lease in leases if lease is not None]
        if len(leases) > 1:
            raise NotImplementedError(
                "GPU-resident multimodal inputs in both the encoder and the "
                "decoder prompt are not supported."
            )
        lease = leases[0] if leases else None
    return lease
