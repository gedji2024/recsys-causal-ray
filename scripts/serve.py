"""Start one server in the foreground: simple | ray | ray_batch."""
import os
import sys
import time

kind, port = sys.argv[1], int(sys.argv[2])
path = os.path.abspath(os.environ.get("RCR_ONNX", "artifacts/model.onnx"))
if kind == "simple":
    import uvicorn

    from rcr.serving import simple_app
    uvicorn.run(simple_app(path), host="127.0.0.1", port=port, log_level="warning")
else:
    import ray
    from ray import serve

    from rcr.serving import ray_app
    ray.init(num_cpus=4, object_store_memory=200_000_000, include_dashboard=False, log_to_driver=False,
             runtime_env={"env_vars": {"PYTHONPATH": os.path.abspath("src"), "OMP_NUM_THREADS": "1"}})
    serve.start(http_options={"host": "127.0.0.1", "port": port}, logging_config={"enable_access_log": False})
    serve.run(ray_app(path, batching=kind == "ray_batch"), route_prefix="/")
    print("ready", flush=True)
    while True:
        time.sleep(60)
