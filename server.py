import importlib
import importlib.util
import itertools
import os
import queue
import threading
import time
from concurrent import futures
from pathlib import Path

import grpc
from prometheus_client import Counter, Gauge, Histogram, start_http_server

import pipeline_pb2
import pipeline_pb2_grpc

try:
    import torch

    _torch_threads = int(os.environ.get("TORCH_NUM_THREADS", os.cpu_count() or 4))
    torch.set_num_threads(_torch_threads)
    try:
        torch.set_num_interop_threads(int(os.environ.get("TORCH_INTEROP_THREADS", "1")))
    except RuntimeError:
        pass
except ImportError:
    pass

MAX_MSG_BYTES = 64 * 1024 * 1024

# --- Prometheus Metrics ---
REQ_COUNT = Counter("request_count_total", "Total requests processed", ["stage"])
LATENCY = Histogram(
    "request_latency_seconds",
    "Batch inference latency in seconds",
    ["stage"],
    buckets=[0.1, 0.5, 1, 2.5, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300],
)
QUEUE_LENGTH = Gauge("queue_length", "Current number of requests waiting in queue", ["stage"])
BATCH_SIZE_GAUGE = Gauge("current_batch_size", "Number of requests in the current active batch", ["stage"])
ASSERTION_PASS = Counter("assertion_pass_total", "Passed tracking assertions", ["stage"])
ASSERTION_FAIL = Counter("assertion_fail_total", "Failed tracking assertions", ["stage"])


class BatchingServer:
    def __init__(self) -> None:
        self.stage = (os.environ.get("SERVICE_TYPE") or os.environ.get("STAGE_TYPE") or "detection").strip().lower()
        self.inference_code = os.environ.get("INFERENCE_CODE", "").strip()
        self.max_batch_size = int(os.environ.get("MAX_BATCH_SIZE", "1"))
        self.batch_timeout = float(os.environ.get("BATCH_TIMEOUT", "0.05"))

        self.model_module = None
        self.model = None
        self._load_inference_code()

        self._id_counter = itertools.count(1)
        self._id_lock = threading.Lock()
        self.req_queue: queue.Queue = queue.Queue()
        self.results: dict = {}
        self.condition = threading.Condition()

        threading.Thread(target=self._process_batches, daemon=True).start()

    def _load_inference_code(self) -> None:
        if not self.inference_code or self.inference_code.lower() in {"null", "none"}:
            print(f"[{self.stage}] INFERENCE_CODE is unset/null. Running in null passthrough mode.", flush=True)
            return

        print(f"[{self.stage}] Loading inference code: {self.inference_code}", flush=True)
        path_candidate = Path(self.inference_code)
        if path_candidate.is_file() and path_candidate.suffix == ".py":
            spec = importlib.util.spec_from_file_location("loaded_inference_module", str(path_candidate))
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not create module spec for {path_candidate}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if not hasattr(mod, "load_model"):
                raise AttributeError(f"Inference module {path_candidate} missing required load_model()")
            self.model_module = mod
            self.model = mod.load_model()
            print(f"[{self.stage}] Loaded '{path_candidate}' successfully.", flush=True)
            return

        candidates = [f"inference_codes.{self.inference_code}", self.inference_code]
        last_err: Exception | None = None
        for mod_name in candidates:
            try:
                mod = importlib.import_module(mod_name)
                if not hasattr(mod, "load_model"):
                    raise AttributeError(f"Inference module '{mod_name}' missing required load_model()")
                self.model_module = mod
                self.model = mod.load_model()
                print(f"[{self.stage}] Loaded '{mod_name}' successfully.", flush=True)
                return
            except ModuleNotFoundError as exc:
                last_err = exc
                continue

        raise RuntimeError(
            f"[{self.stage}] Failed to load INFERENCE_CODE='{self.inference_code}' "
            f"(tried {candidates}): {last_err}"
        )

    def _next_req_id(self) -> int:
        with self._id_lock:
            return next(self._id_counter)

    def _run_null_inference(self, inputs: list[dict]) -> list[dict]:
        if self.stage == "detection":
            return [
                {
                    "run_id": r["run_id"],
                    "video_id": r["video_id"],
                    "window_id": r["window_id"],
                    "t_start": r["t_start"],
                    "t_end": r["t_end"],
                    "total_frames": r["total_frames"],
                    "shards": [
                        {
                            "t": t,
                            "det_shard_path": "",
                            "feat_shard_path": "",
                            "num_detections": 0,
                            "dup_frame": False,
                        }
                        for t in range(r["t_start"], r["t_end"] + 1)
                    ],
                }
                for r in inputs
            ]
        return [
            {
                "run_id": r["run_id"],
                "video_id": r["video_id"],
                "geff_path": "",
                "num_nodes": 0,
                "num_edges": 0,
                "read_s": 0.0,
                "link_s": 0.0,
                "assemble_s": 0.0,
                "track_s": 0.0,
                "write_s": 0.0,
                "timing_json_path": "",
                "structural_ok": True,
            }
            for r in inputs
        ]

    def _process_batches(self) -> None:
        while True:
            batch = []
            try:
                first_item = self.req_queue.get(timeout=1.0)
                batch.append(first_item)
                QUEUE_LENGTH.labels(stage=self.stage).dec()

                deadline = time.time() + self.batch_timeout
                while len(batch) < self.max_batch_size:
                    remaining = deadline - time.time()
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
            inputs = [item["req"] for item in batch]

            start_time = time.time()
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
                outputs = [exc] * len(batch)

            latency = time.time() - start_time
            LATENCY.labels(stage=self.stage).observe(latency)
            REQ_COUNT.labels(stage=self.stage).inc(len(batch))

            with self.condition:
                for req_id, out in zip(req_ids, outputs):
                    self.results[req_id] = out
                self.condition.notify_all()

    def submit_request(self, payload: dict) -> dict:
        req_id = self._next_req_id()
        QUEUE_LENGTH.labels(stage=self.stage).inc()
        self.req_queue.put({"id": req_id, "req": payload})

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

    def Detect(self, request, context):
        run_id = request.run_id.strip()
        video_id = request.video_id.strip()
        zarr_path = request.zarr_path.strip()
        window_id = int(request.window_id)
        t_start = int(request.t_start)
        t_end = int(request.t_end)
        total_frames = int(request.total_frames)
        frame_indices = [int(i) for i in request.frame_indices]

        if not run_id or not video_id or not zarr_path:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "run_id, video_id, and zarr_path must be non-empty",
            )
        if window_id < 0:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"window_id must be >= 0, got {window_id}",
            )
        if total_frames <= 0:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"total_frames must be > 0, got {total_frames}",
            )
        if not (0 <= t_start <= t_end < total_frames):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"Invalid target window [{t_start}, {t_end}] for total_frames={total_frames}",
            )

        expected_targets = list(range(t_start, t_end + 1))
        expected_indices = [max(0, t_start - 1)] + expected_targets + [min(total_frames - 1, t_end + 1)]
        if frame_indices != expected_indices:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"Invalid frame_indices for window [{t_start}, {t_end}] (T={total_frames}): "
                f"expected {expected_indices}, got {frame_indices}",
            )

        payload = {
            "run_id": run_id,
            "video_id": video_id,
            "zarr_path": zarr_path,
            "window_id": window_id,
            "t_start": t_start,
            "t_end": t_end,
            "total_frames": total_frames,
            "frame_indices": frame_indices,
        }

        try:
            out = self.backend.submit_request(payload)
        except Exception as exc:
            print(
                f"[detection] Detect FAILED ({video_id} win={window_id} [{t_start}..{t_end}]): {exc}",
                flush=True,
            )
            context.abort(grpc.StatusCode.INTERNAL, str(exc))

        shards = out.get("shards")
        if not isinstance(shards, list) or [int(s["t"]) for s in shards] != expected_targets:
            msg = (
                f"Backend returned mismatched shards for {video_id} win={window_id} "
                f"[{t_start}..{t_end}]"
            )
            print(f"[detection] Detect FAILED: {msg}", flush=True)
            context.abort(grpc.StatusCode.INTERNAL, msg)

        shard_msgs = [
            pipeline_pb2.FrameShard(
                t=int(s["t"]),
                det_shard_path=str(s["det_shard_path"]),
                feat_shard_path=str(s["feat_shard_path"]),
                num_detections=int(s["num_detections"]),
                dup_frame=bool(s["dup_frame"]),
            )
            for s in shards
        ]
        return pipeline_pb2.DetectResponse(
            run_id=str(out["run_id"]),
            video_id=str(out["video_id"]),
            window_id=int(out["window_id"]),
            t_start=int(out["t_start"]),
            t_end=int(out["t_end"]),
            total_frames=int(out["total_frames"]),
            shards=shard_msgs,
        )


class CellTrackingService(pipeline_pb2_grpc.CellTrackingServicer):
    def __init__(self, backend: BatchingServer) -> None:
        self.backend = backend

    def Track(self, request, context):
        payload = {
            "run_id": request.run_id,
            "video_id": request.video_id,
            "total_frames": int(request.total_frames),
            "det_shard_dir": request.det_shard_dir,
            "feat_shard_dir": request.feat_shard_dir,
        }
        try:
            out = self.backend.submit_request(payload)
        except Exception as exc:
            print(f"[tracking] Track FAILED ({request.video_id}): {exc}", flush=True)
            context.abort(grpc.StatusCode.INTERNAL, str(exc))

        passed = bool(out.get("structural_ok", out.get("assertion_passed", True)))
        if passed:
            ASSERTION_PASS.labels(stage="tracking").inc()
        else:
            ASSERTION_FAIL.labels(stage="tracking").inc()

        return pipeline_pb2.TrackResponse(
            run_id=str(out["run_id"]),
            video_id=str(out["video_id"]),
            geff_path=str(out["geff_path"]),
            num_nodes=int(out["num_nodes"]),
            num_edges=int(out["num_edges"]),
            read_s=float(out["read_s"]),
            link_s=float(out["link_s"]),
            assemble_s=float(out["assemble_s"]),
            track_s=float(out["track_s"]),
            write_s=float(out["write_s"]),
            timing_json_path=str(out["timing_json_path"]),
        )


def serve() -> None:
    grpc_port = os.environ.get("GRPC_PORT", "50051").strip()
    metrics_port = int(os.environ.get("METRICS_PORT", "8000"))

    start_http_server(metrics_port)
    options = [
        ("grpc.max_send_message_length", MAX_MSG_BYTES),
        ("grpc.max_receive_message_length", MAX_MSG_BYTES),
    ]
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16), options=options)
    backend = BatchingServer()

    if backend.stage == "detection":
        pipeline_pb2_grpc.add_CellDetectionServicer_to_server(CellDetectionService(backend), server)
    elif backend.stage == "tracking":
        pipeline_pb2_grpc.add_CellTrackingServicer_to_server(CellTrackingService(backend), server)
    else:
        raise ValueError(f"Unknown SERVICE_TYPE/STAGE_TYPE '{backend.stage}'. Must be 'detection' or 'tracking'.")

    server.add_insecure_port(f"[::]:{grpc_port}")
    print(f"[{backend.stage}] gRPC listening on :{grpc_port} | Prometheus metrics on :{metrics_port}", flush=True)
    server.start()
    server.wait_for_termination()


if __name__ == "__main__":
    serve()