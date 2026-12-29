"""Exercise native slot-probe policy using only synthetic argv, environment and file metadata."""
from types import MappingProxyType

import pytest

from vastarmorai_service_manager import resource_capability as capability


_WORKER = ("llama-server", "--sleep-idle-seconds", "-1")


@pytest.mark.parametrize("args, flags, expected", [
    (["llama-server", "--ctx_size", "262144"], ("--ctx-size", "-c"), 262144),
    (("--ctx-size=65536", "-c", "65536"), ("--ctx-size", "-c"), 65536),
    (["-c=2147483647"], ("--ctx-size", "-c"), 2**31 - 1),
    (["--parallel=8", "-np", "8"], ("--parallel", "-np"), 8),
    (["-np=2", "--parallel", "4"], ("--parallel", "-np"), None),
    (["--parallel", "8", "-np"], ("--parallel", "-np"), None),
    (["--parallelism", "8"], ("--parallel", "-np"), None),
    (["-c", "0"], ("--ctx-size", "-c"), None),
    (["-np", "-1"], ("--parallel", "-np"), None),
    (["-np", "2147483648"], ("--parallel", "-np"), None),
    (["-np", "9" * 5000], ("--parallel", "-np"), None),
    (["-np", "８"], ("--parallel", "-np"), None),
    (["-np", "2x"], ("--parallel", "-np"), None),
    (["-np", 8], ("--parallel", "-np"), None),
    (None, ("--parallel", "-np"), None),
])
def test_option_requires_a_consistent_positive_native_integer(args, flags, expected):
    assert capability.option(args, flags) == expected


@pytest.mark.parametrize("argv, env, expected", [
    ([], {}, None),
    (["--metrics", "--slots", "--log_verbosity=4"], {"LLAMA_SERVER_SLOTS_DEBUG": "0"}, None),
    (["--slots=enabled", "-lv", "3"], {"LLAMA_ARG_LOG_VERBOSITY": "3"}, None),
    (["--sleep_idle_seconds=-1"], {"LLAMA_ARG_ENDPOINT_SLOTS": "on"}, None),
    (["--no-slots", "--slots"], {}, "disabled"),
    (["--no_slots=0"], {}, "disabled"),
    (["--slots=false"], {}, "disabled"),
    (["--slots", "0"], {}, "disabled"),
    (["--slots=maybe"], {}, "unverified"),
    (["--slots", "-1"], {}, "unverified"),
    (["--slots"], {"LLAMA_ARG_ENDPOINT_SLOTS": "disabled"}, "disabled"),
    (["--slots"], {"LLAMA_ARG_NO_ENDPOINT_SLOTS": "0", "LLAMA_ARG_ENDPOINT_SLOTS": "true"}, "disabled"),
    ([], {"LLAMA_ARG_NO_ENDPOINT_SLOTS": ""}, "disabled"),
    ([], {"LLAMA_ARG_ENDPOINT_SLOTS": "unknown"}, "unverified"),
    ([], {"LLAMA_SERVER_SLOTS_DEBUG": "1"}, "unsafe"),
    ([], {"LLAMA_SERVER_SLOTS_DEBUG": "-1"}, "unsafe"),
    ([], {"LLAMA_SERVER_SLOTS_DEBUG": "?"}, "unsafe"),
    (["-v"], {}, "unsafe"),
    (["--verbose", "--log-disable"], {}, "unsafe"),
    (["--log_verbose=0"], {}, "unsafe"),
    (["--log-prompts-dir", "example"], {}, "unsafe"),
    (["-lv=5"], {}, "unsafe"),
    (["--verbosity", "6", "--log-verbosity=2"], {}, "unsafe"),
    (["--log_verbosity", "5"], {}, "unsafe"),
    (["-lv", "1"], {"LLAMA_ARG_LOG_VERBOSITY": "5"}, "unsafe"),
    (["--log-verbosity=4"], {"LLAMA_ARG_LOG_VERBOSITY": "3"}, "unverified"),
    ([], {"LLAMA_ARG_LOG_VERBOSITY": "5debug"}, "unverified"),
    (["-lv5"], {}, "unverified"),
    (["--verbosity"], {}, "unverified"),
    (["--sleep-idle-seconds", "10", "--sleep_idle_seconds=-1"], {}, "sleep"),
    (["--sleep-idle-seconds", "0"], {}, "unverified"),
    (["--sleep-idle-seconds=-1junk"], {}, "unverified"),
])
def test_either_process_can_veto_a_probe(argv, env, expected):
    settings = MappingProxyType(env)
    assert capability.restriction(argv, _WORKER, settings, {}) == expected
    assert capability.restriction((), [*_WORKER, *argv], {}, settings) == expected


@pytest.mark.parametrize("worker", [None, [], "--sleep-idle-seconds=-1", ["--sleep-idle-seconds"],
                                    ["--sleep-idle-seconds", -1], [*_WORKER, None], [*_WORKER, "bad\0arg"]])
def test_router_sleep_policy_cannot_substitute_for_worker_evidence(worker):
    assert capability.restriction(_WORKER, worker, {}, {}) == "unverified"


def test_joined_worker_policy_and_windows_environment(monkeypatch):
    monkeypatch.setattr(capability, "_WINDOWS", True)
    worker = ("llama-server", "--model", "model file.gguf", "--sleep_idle_seconds=-1")
    assert capability.restriction([], worker, {}, {}) is None
    assert capability.restriction([], worker, {}, {"llama_arg_no_endpoint_slots": "0"}) == "disabled"
    assert capability.restriction([], worker, {"Llama_Arg_Log_Verbosity": "5"}, {}) == "unsafe"


def test_unverified_inputs_do_not_fall_back_to_the_observers_environment():
    assert capability.restriction([], _WORKER, None, {}) == "unverified"
    assert capability.restriction([], _WORKER, {}, {"LLAMA_ARG_ENDPOINT_SLOTS": None}) == "unverified"
    assert capability.restriction(["llama-server", None], _WORKER, {}, {}) == "unverified"


@pytest.mark.parametrize("windows, env, roots", [
    (False, {"HOME": "/profile"}, ("/etc", "/profile/.config")),
    (False, {"HOME": "/profile", "XDG_CONFIG_HOME": ""}, ("/etc", "/profile/.config")),
    (False, {"HOME": "/unused", "XDG_CONFIG_HOME": "/settings"}, ("/etc", "/settings")),
    (True, {"ProgramData": r"C:\ProgramData", "APPDATA": r"D:\Roaming"}, (r"C:\ProgramData", r"D:\Roaming")),
])
def test_external_configuration_checks_native_paths_without_reading_files(monkeypatch, windows, env, roots):
    monkeypatch.setattr(capability, "_WINDOWS", windows)
    separator = "\\" if windows else "/"
    paths = [separator.join((root, name, "config.ini")) for root in roots for name in ("llama.cpp", "llama")]
    present = None
    checked = []

    def metadata(path):
        checked.append(path)
        if path != present:
            raise FileNotFoundError
        return object()

    monkeypatch.setattr(capability, "lstat", metadata)
    assert not capability.external_config(env) and checked == paths
    for present in paths:
        assert capability.external_config(env)


def test_unknown_configuration_location_or_access_blocks_probes(monkeypatch):
    def denied(path):
        if path.startswith("/etc/"):
            raise FileNotFoundError
        assert path.startswith("/profile/")
        raise PermissionError

    monkeypatch.setattr(capability, "_WINDOWS", False)
    monkeypatch.setattr(capability, "lstat", denied)
    assert capability.external_config({"HOME": "/profile"})
    assert capability.external_config({})
    assert capability.external_config({"XDG_CONFIG_HOME": "relative"})
