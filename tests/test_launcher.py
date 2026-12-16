from unittest.mock import MagicMock, Mock

import pytest

import run


def test_launcher_shares_secret_and_stops_both(monkeypatch):
    api, ui = Mock(), Mock()
    api.poll.return_value = ui.poll.return_value = None
    spawn = Mock(side_effect=[api, ui])
    monkeypatch.setattr(run.subprocess, "Popen", spawn)
    monkeypatch.setattr(run.socket, "socket", MagicMock())
    ready = Mock()
    monkeypatch.setattr(run, "wait_for_api", ready)
    monkeypatch.setattr(run.time, "sleep", Mock(side_effect=KeyboardInterrupt))
    assert run.main(["--offline", "--no-warmup", "--port", "8080"]) == 130
    back, front = spawn.call_args_list
    token = back.kwargs["env"]["IR_BACKEND_TOKEN"]
    assert token and front.kwargs["env"]["IR_BACKEND_TOKEN"] == token
    ready.assert_called_once_with(api, 7861, token)
    assert "--offline" in back.args[0] and "--no-warmup" in back.args[0]
    assert "--offline" not in front.args[0] and "8080" in front.args[0]
    for child in (api, ui):
        child.terminate.assert_called_once()
        child.wait.assert_called_once()


def test_launcher_rejects_port_collision():
    with pytest.raises(SystemExit, match="2"):
        run.main(["--port", "7861"])


def test_failed_backend_does_not_wait():
    api = Mock(returncode=7)
    api.poll.return_value = 7
    with pytest.raises(SystemExit, match="7"):
        run.wait_for_api(api, 7861, "test")
