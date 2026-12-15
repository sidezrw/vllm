# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-resident video (`keep_gpu_frames`): leases that follow the data."""

import gc
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.config.multimodal import MultiModalConfig
from vllm.multimodal.gpu_ipc_memory import (
    MM_GPU_REQUEST_LEASE_KEY,
    MultiModalGPUMemoryPool,
    MultiModalGPURequestLease,
    attach_gpu_frames_lease,
    iter_cuda_tensors,
    pop_mm_gpu_request_lease,
    set_mm_gpu_ipc_pool,
    take_gpu_frames_lease,
    unique_cuda_storage_bytes,
)
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItem
from vllm.multimodal.media import MediaWithBytes
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)


# ---------------------------------------------------------------------------
# Pool: resize / absorb
# ---------------------------------------------------------------------------


def test_lease_resize_shrink_returns_budget():
    pool = MultiModalGPUMemoryPool(100)
    lease = pool.acquire(60)
    lease.resize(25)
    assert lease.nbytes == 25
    assert pool.available_bytes == 75
    lease.release()
    assert pool.available_bytes == 100


def test_lease_resize_grow_charges_without_blocking():
    pool = MultiModalGPUMemoryPool(100)
    lease = pool.acquire(90)
    # Growing charges memory that already exists: it must not wait.
    lease.resize(130)
    assert pool.available_bytes == -30
    lease.release()
    assert pool.available_bytes == 100


def test_acquire_waits_while_pool_is_over_budget():
    pool = MultiModalGPUMemoryPool(100)
    lease = pool.acquire(50)
    lease.resize(120)
    acquired = threading.Event()

    def acquire():
        pool.acquire(10).release()
        acquired.set()

    thread = threading.Thread(target=acquire)
    thread.start()
    time.sleep(0.05)
    assert not acquired.is_set()
    lease.resize(20)
    thread.join(timeout=5)
    assert acquired.is_set()
    lease.release()
    assert pool.available_bytes == 100


def test_resize_released_lease_raises():
    pool = MultiModalGPUMemoryPool(100)
    lease = pool.acquire(10)
    lease.release()
    with pytest.raises(RuntimeError):
        lease.resize(5)


def test_lease_absorb_moves_bytes():
    pool = MultiModalGPUMemoryPool(100)
    first = pool.acquire(30)
    second = pool.acquire(20)
    first.absorb(second)
    assert first.nbytes == 50
    # The absorbed lease is spent: releasing it returns nothing.
    second.release()
    assert pool.available_bytes == 50
    first.release()
    assert pool.available_bytes == 100


def test_lease_absorb_rejects_other_pool():
    lease = MultiModalGPUMemoryPool(100).acquire(10)
    other = MultiModalGPUMemoryPool(100).acquire(10)
    with pytest.raises(ValueError):
        lease.absorb(other)


# ---------------------------------------------------------------------------
# Frame leases
# ---------------------------------------------------------------------------


def test_frames_lease_take_by_view():
    pool = MultiModalGPUMemoryPool(1000)
    frames = torch.zeros((4, 2, 2, 3), dtype=torch.uint8)
    lease = pool.acquire(48)
    attach_gpu_frames_lease(frames, lease)

    # Views share the storage and find the same lease, once.
    assert take_gpu_frames_lease(frames[1:]) is lease
    assert take_gpu_frames_lease(frames) is None
    # Claimed leases are not released with the frames.
    del frames
    gc.collect()
    assert pool.available_bytes == 952
    lease.release()


def test_unclaimed_frames_lease_released_with_frames():
    pool = MultiModalGPUMemoryPool(1000)
    frames = torch.zeros((4, 2, 2, 3), dtype=torch.uint8)
    attach_gpu_frames_lease(frames, pool.acquire(48))
    assert pool.available_bytes == 952
    del frames
    gc.collect()
    assert pool.available_bytes == 1000


# ---------------------------------------------------------------------------
# Request leases
# ---------------------------------------------------------------------------


def test_request_lease_refcount():
    pool = MultiModalGPUMemoryPool(1000)
    tensor = torch.zeros(10)
    request_lease = MultiModalGPURequestLease(pool.acquire(100), [tensor])
    request_lease.add_ref()
    request_lease.add_ref()
    request_lease.release_ref()
    assert pool.available_bytes == 900
    assert not request_lease.released
    request_lease.release_ref()
    assert request_lease.released
    assert pool.available_bytes == 1000
    # Idempotent.
    request_lease.release_ref()
    request_lease.release_all()
    assert pool.available_bytes == 1000
    with pytest.raises(RuntimeError):
        request_lease.add_ref()


def test_unregistered_request_lease_released_on_gc():
    pool = MultiModalGPUMemoryPool(1000)
    request_lease = MultiModalGPURequestLease(pool.acquire(100), [])
    assert pool.available_bytes == 900
    del request_lease
    gc.collect()
    assert pool.available_bytes == 1000


def test_request_lease_release_all():
    pool = MultiModalGPUMemoryPool(1000)
    request_lease = MultiModalGPURequestLease(pool.acquire(100), [])
    request_lease.add_ref()
    request_lease.add_ref()
    request_lease.release_all()
    assert pool.available_bytes == 1000


def test_pop_mm_gpu_request_lease():
    pool = MultiModalGPUMemoryPool(1000)
    lease = MultiModalGPURequestLease(pool.acquire(10), [])
    engine_input = {"type": "multimodal", MM_GPU_REQUEST_LEASE_KEY: lease}
    assert pop_mm_gpu_request_lease(engine_input) is lease
    assert MM_GPU_REQUEST_LEASE_KEY not in engine_input
    assert pop_mm_gpu_request_lease(engine_input) is None
    assert pop_mm_gpu_request_lease("a prompt") is None

    enc_dec = {
        "type": "enc_dec",
        "encoder_prompt": {"type": "multimodal", MM_GPU_REQUEST_LEASE_KEY: lease},
        "decoder_prompt": {"type": "token"},
    }
    assert pop_mm_gpu_request_lease(enc_dec) is lease
    assert MM_GPU_REQUEST_LEASE_KEY not in enc_dec["encoder_prompt"]
    lease.release_all()


# ---------------------------------------------------------------------------
# Config and cache
# ---------------------------------------------------------------------------


def _gpu_video_config(**overrides) -> MultiModalConfig:
    kwargs: dict = dict(
        media_io_kwargs={
            "video": {"backend": "pynvvideocodec", "keep_gpu_frames": True}
        },
        mm_tensor_ipc="torch_shm",
        mm_ipc_gpu_memory_gb=4,
    )
    kwargs.update(overrides)
    return MultiModalConfig(**kwargs)


@requires_cuda
def test_config_accepts_gpu_video_frames():
    config = _gpu_video_config()
    assert config.keeps_gpu_video_frames()


@requires_cuda
@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"mm_tensor_ipc": "direct_rpc"}, "torch_shm"),
        ({"mm_ipc_gpu_memory_gb": 0}, "mm-ipc-gpu-memory-gb"),
        (
            {"media_io_kwargs": {"video": {"keep_gpu_frames": True}}},
            "pynvvideocodec",
        ),
        (
            {
                "media_io_kwargs": {
                    "video": {"backend": "pynvvideocodec", "keep_gpu_frames": 1}
                }
            },
            "boolean",
        ),
    ],
)
def test_config_rejects_incomplete_gpu_video_frames(overrides, match):
    with pytest.raises(ValueError, match=match):
        _gpu_video_config(**overrides)


def test_config_without_gpu_video_frames():
    assert not MultiModalConfig().keeps_gpu_video_frames()


@requires_cuda
def test_processor_cache_disabled_for_gpu_video_frames():
    from vllm.multimodal.cache import factories

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            supports_multimodal_inputs=True,
            get_multimodal_config=lambda: _gpu_video_config(),
        ),
        parallel_config=SimpleNamespace(
            _api_process_count=1,
            data_parallel_size=1,
            data_parallel_external_lb=False,
        ),
    )
    assert factories._get_cache_type(vllm_config) is None


# ---------------------------------------------------------------------------
# keep_device_tensors fields
# ---------------------------------------------------------------------------


def _raw_video_elem(data: torch.Tensor):
    config = MultiModalFieldConfig.batched(
        "video", keep_on_cpu=True, keep_device_tensors=True
    )
    return config.field.build_elems("video", "pixel_values_raw_video", [data])[0]


def test_keep_device_tensors_roundtrips_through_msgpack():
    elem = _raw_video_elem(torch.zeros((2, 4, 4, 3), dtype=torch.uint8))
    item = MultiModalKwargsItem({"pixel_values_raw_video": elem})
    encoder, decoder = MsgpackEncoder(), MsgpackDecoder(MultiModalKwargsItem)
    decoded = decoder.decode(encoder.encode(item))
    field = decoded["pixel_values_raw_video"].field
    assert field.keep_on_cpu
    assert field.keep_device_tensors


def test_keep_device_tensors_host_data_stays_on_cpu():
    elem = _raw_video_elem(torch.zeros((2, 4, 4, 3), dtype=torch.uint8))
    out = elem.field.reduce_data([elem], device="cuda", pin_memory=True)
    assert all(t.is_cpu for t in (out if isinstance(out, list) else [out]))


@requires_cuda
def test_keep_device_tensors_device_data_stays_on_device():
    frames = torch.zeros((2, 4, 4, 3), dtype=torch.uint8, device="cuda")
    elem = _raw_video_elem(frames)
    out = elem.field.reduce_data([elem], device="cuda", pin_memory=True)
    tensors = out if isinstance(out, list) else [out]
    assert all(t.is_cuda for t in tensors)
    assert tensors[0].untyped_storage().data_ptr() == (
        frames.untyped_storage().data_ptr()
    )


@requires_cuda
def test_keep_on_cpu_without_opt_in_still_copies_to_host():
    config = MultiModalFieldConfig.batched("video", keep_on_cpu=True)
    frames = torch.zeros((2, 4, 4, 3), dtype=torch.uint8, device="cuda")
    elem = config.field.build_elems("video", "k", [frames])[0]
    out = elem.field.reduce_data([elem], device="cuda")
    tensors = out if isinstance(out, list) else [out]
    assert all(t.is_cpu for t in tensors)


# ---------------------------------------------------------------------------
# Renderer: frame leases become one request lease
# ---------------------------------------------------------------------------


@requires_cuda
def test_iter_cuda_tensors_and_storage_bytes():
    frames = torch.zeros((4, 8, 8, 3), dtype=torch.uint8, device="cuda")
    data = {
        "video": [
            (MediaWithBytes(frames, b""), {"fps": 1.0}),
            (MediaWithBytes(frames[:2], b""), {"fps": 1.0}),
        ],
        "image": [torch.zeros(3)],
    }
    tensors = list(iter_cuda_tensors(data))
    assert len(tensors) == 2
    # Both views share one storage.
    assert unique_cuda_storage_bytes(tensors) == frames.nbytes


@requires_cuda
@pytest.mark.parametrize("output_on_device", [True, False])
def test_renderer_converts_frame_leases(output_on_device):
    from vllm.renderers.base import BaseRenderer

    pool = MultiModalGPUMemoryPool(1 << 30)
    frames_a = torch.zeros((4, 8, 8, 3), dtype=torch.uint8, device="cuda")
    frames_b = torch.zeros((2, 8, 8, 3), dtype=torch.uint8, device="cuda")
    # Decode peaks are already shrunk to the frames' storage by the decoder.
    attach_gpu_frames_lease(frames_a, pool.acquire(frames_a.nbytes))
    attach_gpu_frames_lease(frames_b, pool.acquire(frames_b.nbytes))
    mm_data_items = {
        "video": [(MediaWithBytes(frames_a, b""), {}), (frames_b, {})],
    }

    if output_on_device:
        # device_resize: the processed inputs are the frames themselves.
        outputs = [frames_a, frames_b]
    else:
        outputs = [frames_a.cpu(), frames_b.cpu()]
    mm_inputs = {
        "type": "multimodal",
        "mm_kwargs": {"video": [{"pixel_values_raw_video": outputs}]},
    }

    BaseRenderer._attach_mm_gpu_request_lease(mm_data_items, mm_inputs)

    total = frames_a.nbytes + frames_b.nbytes
    if output_on_device:
        request_lease = mm_inputs[MM_GPU_REQUEST_LEASE_KEY]
        assert request_lease.nbytes == total
        assert pool.available_bytes == pool.total_bytes - total
        request_lease.add_ref()
        request_lease.release_ref()
    else:
        assert MM_GPU_REQUEST_LEASE_KEY not in mm_inputs
    assert pool.available_bytes == pool.total_bytes


# ---------------------------------------------------------------------------
# Decoder: keep_gpu_frames leasing
# ---------------------------------------------------------------------------


@requires_cuda
def test_decode_gpu_resident_leases_frames():
    from vllm.multimodal.video_decoders.pynvvideocodec import (
        PyNvVideoCodecVideoBackendMixin as Mixin,
    )

    pool = MultiModalGPUMemoryPool(1 << 30)
    set_mm_gpu_ipc_pool(pool)
    frame_bytes = 8 * 8 * 3
    peak = {}

    def fake_decode(cls, data, frame_idx, nvc, max_width, max_height):
        peak["available"] = pool.available_bytes
        return torch.zeros((len(frame_idx), 8, 8, 3), dtype=torch.uint8, device="cuda")

    try:
        with patch.object(Mixin, "_decode_to_device", classmethod(fake_decode)):
            frames = Mixin._decode_gpu_resident(
                b"", list(range(5)), None, 8, 8, frame_bytes=frame_bytes
            )
        # The decode held the output plus the transient batch buffers.
        assert peak["available"] < pool.total_bytes - 5 * frame_bytes
        # Afterwards only the frames' storage stays leased, on the frames.
        assert pool.available_bytes == pool.total_bytes - frames.nbytes
        lease = take_gpu_frames_lease(frames)
        assert lease is not None and lease.nbytes == frames.nbytes
        lease.release()
        assert pool.available_bytes == pool.total_bytes
    finally:
        set_mm_gpu_ipc_pool(None)


@requires_cuda
def test_decode_gpu_resident_releases_lease_on_error():
    from vllm.multimodal.video_decoders.pynvvideocodec import (
        PyNvVideoCodecVideoBackendMixin as Mixin,
    )

    pool = MultiModalGPUMemoryPool(1 << 30)
    set_mm_gpu_ipc_pool(pool)

    def failing_decode(cls, *args, **kwargs):
        raise ValueError("Invalid or unsupported video file.")

    try:
        with (
            patch.object(Mixin, "_decode_to_device", classmethod(failing_decode)),
            pytest.raises(ValueError),
        ):
            Mixin._decode_gpu_resident(b"", [0, 1], None, 8, 8, frame_bytes=192)
        assert pool.available_bytes == pool.total_bytes
    finally:
        set_mm_gpu_ipc_pool(None)


def test_decode_gpu_resident_requires_pool():
    from vllm.multimodal.video_decoders.pynvvideocodec import (
        PyNvVideoCodecVideoBackendMixin as Mixin,
    )

    set_mm_gpu_ipc_pool(None)
    with pytest.raises(RuntimeError, match="mm-ipc-gpu-memory-gb"):
        Mixin._decode_gpu_resident(b"", [0], None, 8, 8, frame_bytes=192)


# ---------------------------------------------------------------------------
# Output processor: request lifetime
# ---------------------------------------------------------------------------


def _pooling_request(request_id: str):
    from vllm.pooling_params import PoolingParams
    from vllm.v1.engine import EngineCoreRequest

    return EngineCoreRequest(
        request_id=request_id,
        external_req_id=f"external-{request_id}",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        sampling_params=None,
        pooling_params=PoolingParams(task="embed"),
    )


@pytest.mark.parametrize("abort", [False, True])
def test_output_processor_releases_lease(abort):
    from vllm.v1.engine.output_processor import OutputProcessor

    pool = MultiModalGPUMemoryPool(1000)
    lease = MultiModalGPURequestLease(pool.acquire(100), [])
    output_processor = OutputProcessor(None, collect_stats=False)
    requests = [_pooling_request("a"), _pooling_request("b")]
    # As with parallel sampling: two requests share one rendered input.
    for request in requests:
        output_processor.add_request(request, None, mm_gpu_lease=lease)
    assert pool.available_bytes == 900

    if abort:
        output_processor.abort_requests(["a"], internal=True)
    else:
        output_processor._finish_request(output_processor.request_states["a"])
    assert pool.available_bytes == 900
    if abort:
        output_processor.abort_requests(["b"], internal=True)
    else:
        output_processor._finish_request(output_processor.request_states["b"])
    assert pool.available_bytes == 1000


def test_output_processor_releases_leases_on_engine_error():
    from vllm.v1.engine.output_processor import OutputProcessor

    pool = MultiModalGPUMemoryPool(1000)
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.output_processor import RequestOutputCollector

    output_processor = OutputProcessor(None, collect_stats=False)
    output_processor.add_request(
        _pooling_request("a"),
        None,
        queue=RequestOutputCollector(RequestOutputKind.FINAL_ONLY, "a"),
        mm_gpu_lease=MultiModalGPURequestLease(pool.acquire(100), []),
    )
    output_processor.propagate_error(RuntimeError("engine dead"))
    assert pool.available_bytes == 1000


# ---------------------------------------------------------------------------
# On-device HF processors (Qwen family): allowed only with GPU-resident frames,
# and their transient memory is admitted with the frames
# ---------------------------------------------------------------------------


@requires_cuda
def test_device_processor_allowed_with_gpu_video_frames():
    config = _gpu_video_config(mm_processor_kwargs={"device": "cuda"})
    assert config.runs_processor_on_accelerator()
    config.validate_mm_processor_device(None)


@requires_cuda
def test_device_processor_still_rejected_without_gpu_video_frames():
    config = MultiModalConfig(mm_processor_kwargs={"device": "cuda"})
    with pytest.raises(ValueError, match="also runs the language model"):
        config.validate_mm_processor_device(None)


@requires_cuda
@pytest.mark.parametrize("headroom", [0.0, 12.0])
def test_decode_gpu_resident_admits_preprocessing_headroom(headroom):
    from vllm.multimodal.video_decoders.pynvvideocodec import (
        PyNvVideoCodecVideoBackendMixin as Mixin,
    )

    pool = MultiModalGPUMemoryPool(1 << 30, preprocess_headroom=headroom)
    set_mm_gpu_ipc_pool(pool)

    def fake_decode(cls, data, frame_idx, nvc, max_width, max_height):
        return torch.zeros((len(frame_idx), 8, 8, 3), dtype=torch.uint8, device="cuda")

    try:
        with patch.object(Mixin, "_decode_to_device", classmethod(fake_decode)):
            frames = Mixin._decode_gpu_resident(
                b"", list(range(5)), None, 8, 8, frame_bytes=192
            )
        lease = take_gpu_frames_lease(frames)
        assert lease is not None
        # Held until the renderer resizes it to the processed tensors.
        assert lease.nbytes == int(frames.nbytes * (1 + headroom))
        lease.release()
    finally:
        set_mm_gpu_ipc_pool(None)


@requires_cuda
def test_decode_gpu_resident_headroom_clamped_to_pool():
    from vllm.multimodal.video_decoders.pynvvideocodec import (
        PyNvVideoCodecVideoBackendMixin as Mixin,
    )

    frame_bytes = 8 * 8 * 3
    # Frames fit, frames + headroom do not: the request is admitted alone.
    pool = MultiModalGPUMemoryPool(20 * frame_bytes, preprocess_headroom=12.0)
    set_mm_gpu_ipc_pool(pool)

    def fake_decode(cls, data, frame_idx, nvc, max_width, max_height):
        return torch.zeros((len(frame_idx), 8, 8, 3), dtype=torch.uint8, device="cuda")

    try:
        with patch.object(Mixin, "_decode_to_device", classmethod(fake_decode)):
            frames = Mixin._decode_gpu_resident(
                b"", list(range(5)), None, 8, 8, frame_bytes=frame_bytes
            )
        lease = take_gpu_frames_lease(frames)
        assert lease is not None and lease.nbytes == pool.total_bytes
        lease.release()
    finally:
        set_mm_gpu_ipc_pool(None)
