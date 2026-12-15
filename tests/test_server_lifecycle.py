"""HTTP server startup cleanup without an inference device."""

import socket

import pytest

import cero1.server as server_module


def test_bind_failure_releases_the_created_executor_and_engine(monkeypatch):
    closed = []

    class Engine:
        model_fingerprint = "test"

        def close(self):
            closed.append("engine")

    class Executor(server_module.ThreadPoolExecutor):
        def shutdown(self, wait=True, **kwargs):
            closed.append("executor")
            return super().shutdown(wait=wait, **kwargs)

    monkeypatch.setattr(server_module, "ThreadPoolExecutor", Executor)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        with pytest.raises(OSError):
            server_module.serve_http(Engine(), port=listener.getsockname()[1])
    assert closed == ["executor", "engine"]
