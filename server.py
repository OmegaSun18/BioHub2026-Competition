import importlib
import importlib.util
import itertools
import os
import queue
import signal
import socket
import threading
import time
from concurrent import futures
from pathlib import Path

import grpc
from prometheus_client import Counter, Gauge, Histogram, start_http_server

import pipeline_pb2
import pipeline_pb2_grpc

POD_NAME = (
    os.environ.get("POD_NAME", "").strip()
    or os.environ.get("HOSTNAME", "").strip()
    or socket.gethostname()
)
MAX_MSG_BYTES = int(os.environ.get("GRPC_MAX_MESSAGE_BYTES", str(64 * 1024 * 1024)))

# Configure PyTorch CPU threads if torch is installed in this image
try:
    import torch

    if os.environ.get("TORCH_NUM_THREADS"):
        torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))
    if os.environ.get("TORCH_INTEROP_THREADS"):
        try:
            torch.set_num_interop_threads(int(os.environ["TORCH_INTEROP_THREADS"]))
        except RuntimeError:
            pass
except ImportError:
    pass

HIST_BUCKETS = (
    0.01,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    15.0,
    20.0,
    30.0,
    45.0,
    60.0,
    90.0,
    120.0,
    180.0,
    300.0,
    600.0,
    900.0,
    1200.0,
    1800.0,
)

# --- Prometheus Metrics ---
REQ_COUNT = Counter(
    "request_count_total",
    "Total RPC requests processed successfully",
    ["stage", "pod"],
)
LATENCY = Histogram(
    "request_latency_seconds",
    "Pure predict_batch compute latency in seconds",
    ["stage", "pod"],
    buckets=HIST_BUCKETS,
)
QUEUE_WAIT = Histogram(
    "request_queue_wait_seconds",
    "Queue + batch wait time inside BatchingServer in seconds",
    ["stage", "pod"],
    buckets=HIST_BUCKETS,
)
IO_READ = Histogram(
    "request_io_read_seconds",
    "Stage-internal I/O read (+ normalization for detection) latency in seconds",
    ["stage", "pod"],
    buckets=HIST_BUCKETS,
)
INFER = Histogram(
    "request_infer_seconds",
    "Stage-internal compute latency (U-Net+features or tracking) in seconds",
    ["stage", "pod"],
    buckets=HIST_BUCKETS,
)
IO_WRITE = Histogram(
    "request_io_write_seconds",
    "Stage-internal output write latency in seconds",
    ["stage", "pod"],
    buckets=HIST_BUCKETS,
)
E2E_SERVER = Histogram(
    "request_e2e_server_seconds",
    "Full gRPC handler duration on server in seconds",
    ["stage", "pod"],
    buckets=HIST_BUCKETS,
)
QUEUE_LENGTH = Gauge(
    "queue_length",
    "Current number of requests waiting in BatchingServer queue",
    ["stage", "pod"],
)
BATCH_SIZE_GAUGE = Gauge(
    "current_batch_size",
    "Number of requests in the active batch",
    ["stage", "pod"],
)
ASSERTION_PASS = Counter(
    "assertion_pass_total",
    "Passed tracking assertions",
    ["stage", "pod"],
)
ASSERTION_FAIL = Counter(
    "assertion_fail_total",
    "Failed tracking assertions",
    ["stage", "pod"],
)


class BatchingServer:
    def __init__(self):
        # Accept SERVICE_TYPE (k8s/pipeline.yaml) with fallback to STAGE_TYPE
        self.stage = (
            os.environ.get("SERVICE_TYPE") or os.environ.get("STAGE_TYPE") or "detection"
        ).strip().lower()
        if self.stage not in {"detection", "tracking"}:
            raise ValueError(
                f"Unknown SERVICE_TYPE/STAGE_TYPE '{self.stage}'. Must be 'detection' or 'tracking'."
            )

        self.inference_code = os.environ.get("INFERENCE_CODE", "").strip()
        self.max_batch_size = int(os.environ.get("MAX_BATCH_SIZE", "1"))
        self.batch_timeout = float(os.environ.get("BATCH_TIMEOUT", "0.05"))
        if self.max_batch_size < 1:
            raise ValueError(f"MAX_BATCH_SIZE must be >= 1, got {self.max_batch_size}")

        self.model_module = None
        self.model = None
        self._load_inference_code()

        self._id_counter = itertools.count(1)
        self._id_lock = threading.Lock()
        self.req_queue: queue.Queue = queue.Queue()
        self.results: dict[int, tuple[object, dict[str, float]]] = {}
        self.condition = threading.Condition()

        # Initialize gauge series so Prometheus sees 0 immediately
        QUEUE_LENGTH.labels(stage=self.stage, pod=POD_NAME).set(0)
        BATCH_SIZE_GAUGE.labels(stage=self.stage, pod=POD_NAME).set(0)

        threading.Thread(target=self._process_batches, daemon=True).start()

    def _next_req_id(self) -> int:
        with self._id_lock:
            return next(self._id_counter)

    def _load_module_from_path(self, file_path: Path):
        if not file_path.is_file():
            raise FileNotFoundError(f"INFERENCE_CODE file not found: {file_path}")
        mod_name = f"_biohub_inf_{self.stage}_{file_path.stem}"
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not create module spec for {file_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _load_inference_code(self):
        """Load module/file from INFERENCE_CODE. Fail loudly if set and loading fails."""
        if not self.inference_code or self.inference_code.lower() in {"null", "none"}:
            print(
                f"[{self.stage}][{POD_NAME}] INFERENCE_CODE is unset/null; running in null passthrough mode.",
                flush=True,
            )
            self.model_module = None
            self.model = None
            return

        if self.inference_code.endswith(".py") or os.sep in self.inference_code:
            mod = self._load_module_from_path(Path(self.inference_code))
            if not hasattr(mod, "load_model"):
                raise AttributeError(
                    f"Inference file '{self.inference_code}' does not define load_model()."
                )
            self.model_module = mod
            self.model = mod.load_model()
            print(
                f"[{self.stage}][{POD_NAME}] Loaded '{self.inference_code}' successfully.",
                flush=True,
            )
            return

        candidate_modules = [
            f"inference_codes.{self.inference_code}",
            self.inference_code,
        ]
        last_err: Exception | None = None
        for mod_name in candidate_modules:
            try:
                mod = importlib.import_module(mod_name)
            except ModuleNotFoundError as exc:
                last_err = exc
                continue
            if not hasattr(mod, "load_model"):
                raise AttributeError(
                    f"Module '{mod_name}' does not define load_model()."
                )
            self.model_module = mod
            self.model = mod.load_model()
            print(
                f"[{self.stage}][{POD_NAME}] Loaded '{mod_name}' successfully.",
                flush=True,
            )
            return

        raise RuntimeError(
            f"[{self.stage}][{POD_NAME}] Failed to load INFERENCE_CODE='{self.inference_code}' "
            f"(tried {candidate_modules}): {last_err}"
        )

    def _run_null_inference(self, inputs):
        if self.stage == "detection":
            return [
                {
                    "run_id": req["run_id"],
                    "video_id": req["video_id"],
                    "window_id": req["window_id"],
                    "t_start": req["t_start"],
                    "t_end": req["t_end"],
                    "total_frames": req["total_frames"],
                    "shards": [],
                    "io_read_s": 0.0,
                    "infer_s": 0.0,
                    "io_write_s": 0.0,
                }
                for req in inputs
            ]
        return [
            {
                "run_id": req["run_id"],
                "video_id": req["video_id"],
                "geff_path": "",
                "num_nodes": 0,
                "num_edges": 0,
                "read_s": 0.0,
                "link_s": 0.0,
                "assemble_s": 0.0,
                "track_s": 0.0,
                "write_s": 0.0,
                "timing_json_path": "",
                "assertion_passed": True,
            }
            for req in inputs
        ]

    def _process_batches(self):
        while True:
            batch = []
            try:
                first_item = self.req_queue.get(timeout=1.0)
                first_item["t_dequeue"] = time.perf_counter()
                batch.append(first_item)
                QUEUE_LENGTH.labels(stage=self.stage, pod=POD_NAME).dec()

                deadline = time.perf_counter() + self.batch_timeout
                while len(batch) < self.max_batch_size:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    try:
                        item = self.req_queue.get(timeout=remaining)
                        item["t_dequeue"] = time.perf_counter()
                        batch.append(item)
                        QUEUE_LENGTH.labels(stage=self.stage, pod=POD_NAME).dec()
                    except queue.Empty:
                        break
            except queue.Empty:
                continue

            BATCH_SIZE_GAUGE.labels(stage=self.stage, pod=POD_NAME).set(len(batch))
            req_ids = [item["id"] for item in batch]
            inputs = [item["req"] for item in batch]

            t_batch_start = time.perf_counter()
            batch_failed = False
            try:
                if self.model is None:
                    outputs = self._run_null_inference(inputs)
                else:
                    outputs = self.model.predict_batch(inputs)
                if len(outputs) != len(batch):
                    raise RuntimeError(
                        f"predict_batch returned {len(outputs)} outputs for {len(batch)} inputs"
                    )
            except Exception as exc:
                batch_failed = True
                outputs = [exc] * len(batch)
            t_done = time.perf_counter()

            batch_compute_s = t_done - t_batch_start
            if not batch_failed:
                LATENCY.labels(stage=self.stage, pod=POD_NAME).observe(batch_compute_s)
                REQ_COUNT.labels(stage=self.stage, pod=POD_NAME).inc(len(batch))

            with self.condition:
                for item, req_id, out in zip(batch, req_ids, outputs):
                    queue_wait_s = t_batch_start - item["t_enter"]
                    server_total_s = t_done - item["t_enter"]
                    meta = {
                        "queue_wait_s": float(queue_wait_s),
                        "batch_compute_s": float(batch_compute_s),
                        "server_total_s": float(server_total_s),
                    }
                    self.results[req_id] = (out, meta)
                self.condition.notify_all()

    def submit_request(self, payload: dict) -> tuple[dict, dict[str, float]]:
        req_id = self._next_req_id()
        t_enter = time.perf_counter()
        QUEUE_LENGTH.labels(stage=self.stage, pod=POD_NAME).inc()
        self.req_queue.put({"id": req_id, "req": payload, "t_enter": t_enter})

        with self.condition:
            while req_id not in self.results:
                self.condition.wait()
            res, meta = self.results.pop(req_id)

        if isinstance(res, Exception):
            raise res
        return res, meta


class CellDetectionService(pipeline_pb2_grpc.CellDetectionServicer):
    def __init__(self, backend: BatchingServer):
        self.backend = backend

    def Detect(self, request, context):
        t_rpc0 = time.perf_counter()
        window_id = int(request.window_id)
        t_start = int(request.t_start)
        t_end = int(request.t_end)
        total_frames = int(request.total_frames)
        frame_indices = [int(i) for i in request.frame_indices]

        if window_id < 0:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"window_id must be >= 0, got {window_id}")
        if total_frames <= 0:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"total_frames must be > 0, got {total_frames}")
        if not (0 <= t_start <= t_end < total_frames):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"Invalid window [{t_start}, {t_end}] for total_frames={total_frames}",
            )
        expected_targets = list(range(t_start, t_end + 1))
        expected_indices = [max(0, t_start - 1)] + expected_targets + [min(total_frames - 1, t_end + 1)]
        if frame_indices != expected_indices:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"Invalid frame_indices: expected {expected_indices}, got {frame_indices}",
            )

        payload = {
            "run_id": request.run_id,
            "video_id": request.video_id,
            "zarr_path": request.zarr_path,
            "window_id": window_id,
            "t_start": t_start,
            "t_end": t_end,
            "total_frames": total_frames,
            "frame_indices": frame_indices,
            "request_id": request.request_id,
        }
        out_data, meta = self.backend.submit_request(payload)

        shards_pb = [
            pipeline_pb2.FrameShard(
                t=int(s["t"]),
                det_shard_path=str(s["det_shard_path"]),
                feat_shard_path=str(s["feat_shard_path"]),
                num_detections=int(s["num_detections"]),
                dup_frame=bool(s["dup_frame"]),
            )
            for s in out_data["shards"]
        ]

        io_read_s = float(out_data.get("io_read_s", 0.0))
        infer_s = float(out_data.get("infer_s", 0.0))
        io_write_s = float(out_data.get("io_write_s", 0.0))
        queue_wait_s = float(meta["queue_wait_s"])
        server_total_s = float(meta["server_total_s"])

        QUEUE_WAIT.labels(stage="detection", pod=POD_NAME).observe(queue_wait_s)
        IO_READ.labels(stage="detection", pod=POD_NAME).observe(io_read_s)
        INFER.labels(stage="detection", pod=POD_NAME).observe(infer_s)
        IO_WRITE.labels(stage="detection", pod=POD_NAME).observe(io_write_s)
        E2E_SERVER.labels(stage="detection", pod=POD_NAME).observe(time.perf_counter() - t_rpc0)

        return pipeline_pb2.DetectResponse(
            run_id=str(out_data.get("run_id", request.run_id)),
            video_id=str(out_data.get("video_id", request.video_id)),
            window_id=int(out_data.get("window_id", window_id)),
            t_start=int(out_data.get("t_start", t_start)),
            t_end=int(out_data.get("t_end", t_end)),
            total_frames=int(out_data.get("total_frames", total_frames)),
            shards=shards_pb,
            pod_name=POD_NAME,
            queue_wait_s=queue_wait_s,
            io_read_s=io_read_s,
            infer_s=infer_s,
            io_write_s=io_write_s,
            server_total_s=server_total_s,
        )


class CellTrackingService(pipeline_pb2_grpc.CellTrackingServicer):
    def __init__(self, backend: BatchingServer):
        self.backend = backend

    def Track(self, request, context):
        t_rpc0 = time.perf_counter()
        payload = {
            "run_id": request.run_id,
            "video_id": request.video_id,
            "total_frames": int(request.total_frames),
            "det_shard_dir": request.det_shard_dir,
            "feat_shard_dir": request.feat_shard_dir,
        }
        out_data, meta = self.backend.submit_request(payload)

        if "assertion_passed" in out_data:
            if bool(out_data["assertion_passed"]):
                ASSERTION_PASS.labels(stage="tracking", pod=POD_NAME).inc()
            else:
                ASSERTION_FAIL.labels(stage="tracking", pod=POD_NAME).inc()

        read_s = float(out_data["read_s"])
        link_s = float(out_data["link_s"])
        assemble_s = float(out_data["assemble_s"])
        track_s = float(out_data["track_s"])
        write_s = float(out_data["write_s"])
        queue_wait_s = float(meta["queue_wait_s"])
        server_total_s = float(meta["server_total_s"])

        QUEUE_WAIT.labels(stage="tracking", pod=POD_NAME).observe(queue_wait_s)
        IO_READ.labels(stage="tracking", pod=POD_NAME).observe(read_s)
        INFER.labels(stage="tracking", pod=POD_NAME).observe(track_s)
        IO_WRITE.labels(stage="tracking", pod=POD_NAME).observe(write_s)
        E2E_SERVER.labels(stage="tracking", pod=POD_NAME).observe(time.perf_counter() - t_rpc0)

        return pipeline_pb2.TrackResponse(
            run_id=str(out_data.get("run_id", request.run_id)),
            video_id=str(out_data.get("video_id", request.video_id)),
            geff_path=str(out_data["geff_path"]),
            num_nodes=int(out_data["num_nodes"]),
            num_edges=int(out_data["num_edges"]),
            read_s=read_s,
            link_s=link_s,
            assemble_s=assemble_s,
            track_s=track_s,
            write_s=write_s,
            timing_json_path=str(out_data.get("timing_json_path", "")),
            pod_name=POD_NAME,
            queue_wait_s=queue_wait_s,
            server_total_s=server_total_s,
        )


def serve():
    grpc_port = int(os.environ.get("GRPC_PORT", "50051"))
    metrics_port = int(os.environ.get("METRICS_PORT", "8000"))
    max_workers = int(os.environ.get("GRPC_MAX_WORKERS", "64"))
    shutdown_grace_s = int(os.environ.get("GRPC_SHUTDOWN_GRACE_S", "120"))

    start_http_server(metrics_port)
    backend = BatchingServer()

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        options=[
            ("grpc.max_send_message_length", MAX_MSG_BYTES),
            ("grpc.max_receive_message_length", MAX_MSG_BYTES),
            ("grpc.keepalive_permit_without_calls", 1),
            ("grpc.http2.min_recv_ping_interval_without_data_ms", 30000),
            ("grpc.http2.max_ping_strikes", 2),
        ],
    )
    if backend.stage == "detection":
        pipeline_pb2_grpc.add_CellDetectionServicer_to_server(
            CellDetectionService(backend), server
        )
    else:
        pipeline_pb2_grpc.add_CellTrackingServicer_to_server(
            CellTrackingService(backend), server
        )

    server.add_insecure_port(f"[::]:{grpc_port}")

    stop_event = threading.Event()

    def _handle_shutdown(signum, _frame):
        print(
            f"[{backend.stage}][{POD_NAME}] Signal {signum} received; draining RPCs (grace={shutdown_grace_s}s)...",
            flush=True,
        )
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_shutdown)
    signal.signal(signal.SIGINT, _handle_shutdown)

    server.start()
    print(
        f"[{backend.stage}][{POD_NAME}] gRPC listening on :{grpc_port} (max_workers={max_workers}, "
        f"max_batch={backend.max_batch_size}, batch_timeout={backend.batch_timeout}s) | "
        f"Prometheus on :{metrics_port}",
        flush=True,
    )

    while not stop_event.wait(timeout=0.5):
        pass

    done = server.stop(grace=shutdown_grace_s)
    done.wait(timeout=shutdown_grace_s + 5)
    print(f"[{backend.stage}][{POD_NAME}] Shutdown complete.", flush=True)


if __name__ == "__main__":
    serve()