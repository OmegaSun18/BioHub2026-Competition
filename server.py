"""gRPC serving layer for CellDetection and CellTracking (fail-loud, no passthrough fallback)."""
from __future__ import annotations

import importlib
import importlib.util
import itertools
import os
import queue
import sys
import threading
import time
from concurrent import futures
from pathlib import Path

import grpc
from prometheus_client import Counter, Gauge, Histogram, start_http_server

import pipeline_pb2
import pipeline_pb2_grpc

# --- Prometheus Metrics ---
REQ_COUNT = Counter("request_count_total", "Total requests processed", ["stage"])
REQ_ERRORS = Counter("request_errors_total", "Total failed requests", ["stage"])
LATENCY = Histogram(
    "request_latency_seconds",
    "Batch inference latency in seconds",
    ["stage"],
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0, 300.0],
)
QUEUE_LENGTH = Gauge("queue_length", "Current number of requests waiting in queue", ["stage"])
BATCH_SIZE_GAUGE = Gauge("current_batch_size", "Number of items in the current active batch", ["stage"])
ASSERTION_PASS = Counter("assertion_pass_total", "Passed structural checks", ["stage"])
ASSERTION_FAIL = Counter("assertion_fail_total", "Failed structural checks", ["stage"])

MAX_MSG_BYTES = 64 * 1024 * 1024


def _load_module_from_spec(spec_str: str):
    """Load an inference module either by filesystem path (.py) or dotted module name."""
    path = Path(spec_str)
    if path.suffix == ".py" or os.sep in spec_str:
        if not path.is_file():
            raise FileNotFoundError(f"INFERENCE_CODE file not found: {path}")
        mod_name = f"_dyn_inference_{path.stem}"
        spec = importlib.util.spec_from_file_location(mod_name, str(path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not create module spec for {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod, str(path)

    candidates = [f"inference_codes.{spec_str}", spec_str]
    last_err: Exception | None = None
    for name in candidates:
        try:
            return importlib.import_module(name), name
        except ModuleNotFoundError as exc:
            last_err = exc
            continue
    raise ModuleNotFoundError(f"Could not import INFERENCE_CODE '{spec_str}': {last_err}")


class BatchingServer:
    def __init__(self) -> None:
        self.stage = (os.environ.get("SERVICE_TYPE") or os.environ.get("STAGE_TYPE") or "").strip().lower()
        if self.stage not in {"detection", "tracking"}:
            raise ValueError(
                f"SERVICE_TYPE/STAGE_TYPE must be 'detection' or 'tracking', got '{self.stage}'."
            )

        self.inference_code = os.environ.get("INFERENCE_CODE", "").strip()
        if not self.inference_code or self.inference_code.lower() in {"none", "null"}:
            raise ValueError(
                f"[{self.stage}] INFERENCE_CODE must be set (silent passthrough mode is disabled)."
            )

        self.max_batch_size = int(os.environ.get("MAX_BATCH_SIZE", "1"))
        self.batch_timeout = float(os.environ.get("BATCH_TIMEOUT", "0.05"))
        if self.max_batch_size < 1:
            raise ValueError(f"MAX_BATCH_SIZE must be >= 1, got {self.max_batch_size}")

        print(f"[{self.stage}] Loading inference code: {self.inference_code}", flush=True)
        self.model_module, resolved_name = _load_module_from_spec(self.inference_code)
        if not hasattr(self.model_module, "load_model"):
            raise AttributeError(f"[{self.stage}] Module '{resolved_name}' missing required load_model()")

        # Fail loudly on startup if MinIO fetch, config check, or model init fails
        self.model = self.model_module.load_model()
        if self.model is None or not hasattr(self.model, "predict_batch"):
            raise RuntimeError(
                f"[{self.stage}] '{resolved_name}.load_model()' must return an object with predict_batch()."
            )
        print(f"[{self.stage}] Loaded '{resolved_name}' successfully.", flush=True)

        self._id_gen = itertools.count(1)
        self._id_lock = threading.Lock()
        self.req_queue: queue.Queue[dict] = queue.Queue()
        self.results: dict[int, object] = {}
        self.condition = threading.Condition()

        worker = threading.Thread(target=self._process_batches, name=f"{self.stage}-batcher", daemon=True)
        worker.start()

    def _next_req_id(self) -> int:
        with self._id_lock:
            return next(self._id_gen)

    def _process_batches(self) -> None:
        while True:
            batch: list[dict] = []
            try:
                first_item = self.req_queue.get(timeout=1.0)
                batch.append(first_item)
                QUEUE_LENGTH.labels(stage=self.stage).dec()

                deadline = time.monotonic() + self.batch_timeout
                while len(batch) < self.max_batch_size:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        item = self.req_queue.get(timeout=remaining)
                        batch.append(item)
                        QUEUE_LENGTH.labels(stage=self.stage).dec()
                    except queue.Empty:
                        break
            except queue.Empty:
                continue

            BATCH_SIZE_GAUGE.labels(stage=self.stage).set(len(batch))
            req_ids = [item["id"] for item in batch]
            inputs = [item["payload"] for item in batch]

            t0 = time.perf_counter()
            failed = False
            try:
                outputs = self.model.predict_batch(inputs)
                if len(outputs) != len(batch):
                    raise RuntimeError(
                        f"predict_batch returned {len(outputs)} outputs for {len(batch)} inputs."
                    )
            except Exception as exc:
                failed = True
                outputs = [exc] * len(batch)

            elapsed = time.perf_counter() - t0
            LATENCY.labels(stage=self.stage).observe(elapsed)
            if failed:
                REQ_ERRORS.labels(stage=self.stage).inc(len(batch))
            else:
                REQ_COUNT.labels(stage=self.stage).inc(len(batch))

            with self.condition:
                for req_id, out in zip(req_ids, outputs):
                    self.results[req_id] = out
                self.condition.notify_all()

    def submit_request(self, payload: dict) -> dict:
        req_id = self._next_req_id()
        QUEUE_LENGTH.labels(stage=self.stage).inc()
        self.req_queue.put({"id": req_id, "payload": payload})

        with self.condition:
            while req_id not in self.results:
                self.condition.wait()
            res = self.results.pop(req_id)

        if isinstance(res, Exception):
            raise res
        return res


class CellDetectionService(pipeline_pb2_grpc.CellDetectionServicer):
    def __init__(self, backend: BatchingServer) -> None:
        self.backend = backend

    def Detect(self, request: pipeline_pb2.DetectRequest, context: grpc.ServicerContext):
        if not request.run_id or not request.video_id or not request.zarr_path:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "run_id, video_id, and zarr_path are required.")
        if request.total_frames <= 0 or not (0 <= request.t < request.total_frames):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"Invalid frame index t={request.t} for total_frames={request.total_frames}.",
            )
        if len(request.frame_indices) != 3:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"frame_indices must have length 3 ([t_prev, t, t_next]), got {list(request.frame_indices)}.",
            )

        payload = {
            "run_id": request.run_id,
            "video_id": request.video_id,
            "zarr_path": request.zarr_path,
            "t": int(request.t),
            "total_frames": int(request.total_frames),
            "frame_indices": [int(i) for i in request.frame_indices],
        }
        try:
            out = self.backend.submit_request(payload)
            return pipeline_pb2.DetectResponse(
                run_id=out["run_id"],
                video_id=out["video_id"],
                t=int(out["t"]),
                total_frames=int(out["total_frames"]),
                det_shard_path=out["det_shard_path"],
                feat_shard_path=out["feat_shard_path"],
                num_detections=int(out["num_detections"]),
                dup_frame=bool(out["dup_frame"]),
            )
        except Exception as exc:
            print(f"[detection] Detect FAILED ({request.video_id} t={request.t}): {exc}", file=sys.stderr, flush=True)
            context.abort(grpc.StatusCode.INTERNAL, str(exc))


class CellTrackingService(pipeline_pb2_grpc.CellTrackingServicer):
    def __init__(self, backend: BatchingServer) -> None:
        self.backend = backend

    def Track(self, request: pipeline_pb2.TrackRequest, context: grpc.ServicerContext):
        if not request.run_id or not request.video_id:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "run_id and video_id are required.")
        if request.total_frames <= 0:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"total_frames must be > 0, got {request.total_frames}.",
            )
        if not request.det_shard_dir or not request.feat_shard_dir:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "det_shard_dir and feat_shard_dir are required.",
            )

        payload = {
            "run_id": request.run_id,
            "video_id": request.video_id,
            "total_frames": int(request.total_frames),
            "det_shard_dir": request.det_shard_dir,
            "feat_shard_dir": request.feat_shard_dir,
        }
        try:
            out = self.backend.submit_request(payload)
            if "structural_ok" in out:
                if out["structural_ok"]:
                    ASSERTION_PASS.labels(stage="tracking").inc()
                else:
                    ASSERTION_FAIL.labels(stage="tracking").inc()

            return pipeline_pb2.TrackResponse(
                run_id=out["run_id"],
                video_id=out["video_id"],
                geff_path=out["geff_path"],
                num_nodes=int(out["num_nodes"]),
                num_edges=int(out["num_edges"]),
                read_s=float(out["read_s"]),
                link_s=float(out["link_s"]),
                assemble_s=float(out["assemble_s"]),
                track_s=float(out["track_s"]),
                write_s=float(out["write_s"]),
                timing_json_path=out["timing_json_path"],
            )
        except Exception as exc:
            ASSERTION_FAIL.labels(stage="tracking").inc()
            print(f"[tracking] Track FAILED ({request.video_id}): {exc}", file=sys.stderr, flush=True)
            context.abort(grpc.StatusCode.INTERNAL, str(exc))


def serve() -> None:
    metrics_port = int(os.environ.get("METRICS_PORT", "8000"))
    grpc_port = int(os.environ.get("GRPC_PORT", "50051"))
    max_workers = int(os.environ.get("GRPC_WORKERS", "16"))

    start_http_server(metrics_port)
    backend = BatchingServer()

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        options=[
            ("grpc.max_send_message_length", MAX_MSG_BYTES),
            ("grpc.max_receive_message_length", MAX_MSG_BYTES),
        ],
    )

    if backend.stage == "detection":
        pipeline_pb2_grpc.add_CellDetectionServicer_to_server(CellDetectionService(backend), server)
    else:
        pipeline_pb2_grpc.add_CellTrackingServicer_to_server(CellTrackingService(backend), server)

    server.add_insecure_port(f"[::]:{grpc_port}")
    server.start()
    print(
        f"[{backend.stage}] gRPC listening on :{grpc_port} | Prometheus metrics on :{metrics_port}",
        flush=True,
    )
    server.wait_for_termination()


if __name__ == "__main__":
    serve()