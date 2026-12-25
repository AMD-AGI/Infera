"""CPU regressions for the published serving smoke and Tool 3 launch paths."""

import json
import os
import re
import runpy
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

GUIDE = Path(__file__).resolve().parents[2] / "inference_wiki"
SMOKE = GUIDE / "utils/serving_smoke.sh"
TOOL = GUIDE / (
    "tasks/decode_bench_tool_build/assets/examples/tool-inprocess-step-bench/"
    "items/codes/sglang_decode_internal_bench/scripts"
)


@pytest.mark.skipif(
    not shutil.which("curl") or not shutil.which("jq"), reason="requires curl and jq"
)
@pytest.mark.parametrize(
    "response",
    [
        "valid",
        "reasoning",
        "long-needle",
        "wrong-basic",
        "http-failure",
        "wrong-needle",
        "truncated-needle",
        "reasoning-limit",
    ],
)
def test_serving_smoke_checks_whole_answer_and_finish_reason(response, tmp_path):
    prompts = []
    # A curl wrapper first on PATH records curl's argument list, which other
    # local users can read in /proc/<pid>/cmdline, then runs the real curl.
    argv_log = tmp_path / "curl-argv.txt"
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "curl").write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$@" >> "{argv_log}"\nexec "{shutil.which("curl")}" "$@"\n'
    )
    (shim / "curl").chmod(0o755)
    requests = []
    authorization = []

    class Router(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            authorization.append(self.headers.get("Authorization"))
            prompt = request["messages"][0]["content"]
            prompts.append(prompt)
            if len(prompts) == 1 and response == "http-failure":
                self.send_error(503)
                return
            reason = "stop"
            if len(prompts) == 1:
                answer = "44" if response == "wrong-basic" else " 4\n"
            else:
                key = re.search(r"The requested passkey is (MAPLE-[a-f0-9]{12})\.", prompt)[1]
                answer = f"{key} is incorrect" if response == "wrong-needle" else key
                if response == "reasoning-limit":
                    answer, reason = None, "length"
                if response == "truncated-needle":
                    reason = "length"
            body = json.dumps(
                {
                    "usage": {"completion_tokens": 512},
                    "choices": [
                        {
                            "message": {"content": answer, "reasoning_content": "reasoning"},
                            "finish_reason": reason,
                        }
                    ],
                }
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Router) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            result = subprocess.run(
                ["sh", str(SMOKE)],
                env={
                    **os.environ,
                    "PATH": f"{shim}{os.pathsep}{os.environ['PATH']}",
                    "INFERA_API_BASE": f"http://127.0.0.1:{server.server_port}/v1",
                    "INFERA_MODEL": "test-model",
                    "INFERA_API_KEY": "mock" if response == "long-needle" else "",
                    "NEEDLE_FILLER_LINES": "1100" if response == "long-needle" else "1",
                    "INFERA_SMOKE_MAX_TOKENS": "768" if response == "reasoning" else "512",
                    "INFERA_SMOKE_CHAT_TEMPLATE_KWARGS": (
                        '{"enable_thinking":false}' if response == "reasoning" else "null"
                    ),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
        finally:
            server.shutdown()
            thread.join()

    assert len(prompts) == 2, result.stderr
    assert result.stdout.count("max_tokens=") == 1
    if response == "long-needle":
        assert len(prompts[1]) > 131072
        assert authorization == ["Bearer mock"] * 2
        assert "mock" not in result.stdout + result.stderr
        # The credential reaches curl through fd 3, never as an argument.
        argv = argv_log.read_text().splitlines()
        assert argv.count("@/dev/fd/3") == 2
        assert not any("mock" in arg for arg in argv)
    else:
        assert authorization == [None, None]
    assert all(r["max_tokens"] == (768 if response == "reasoning" else 512) for r in requests)
    if response == "reasoning":
        assert 'max_tokens=768 chat_template_kwargs={"enable_thinking":false}' in result.stdout
        assert all(r["chat_template_kwargs"] == {"enable_thinking": False} for r in requests)
    else:
        assert all("chat_template_kwargs" not in r for r in requests)
    if response in {"valid", "reasoning", "long-needle"}:
        assert result.returncode == 0, result.stderr
        assert "PASS known-answer needle" in result.stdout
    else:
        assert result.returncode != 0
        assert "FAIL" in result.stderr
        if response in {"reasoning-limit", "truncated-needle"}:
            assert 'stop=false finish_reason="length" completion_tokens=512' in result.stderr
            expected = "false" if response == "reasoning-limit" else "true"
            assert f"exact={expected}" in result.stderr
        elif response == "wrong-basic":
            assert 'exact=false stop=true finish_reason="stop"' in result.stderr
            assert 'content="44"' in result.stderr


@pytest.mark.parametrize("writable", [True, False])
def test_tool3_checks_most_specific_same_path_mount(tmp_path, writable):
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\nprintf "%s" "$MOCK_DOCKER_MOUNTS"\n')
    docker.chmod(0o755)
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; check_tool3_output_mount kb-test "$2"',
            "tool3-test",
            str(TOOL / "output_workspace.sh"),
            "/workspace/iterations/run",
        ],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "MOCK_DOCKER_MOUNTS": (
                "/workspace\t/workspace\ttrue\n"
                f"/workspace/iterations\t/workspace/iterations\t{str(writable).lower()}\n"
            ),
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert (result.returncode == 0) == writable
    if not writable:
        assert "lacks a writable same-path bind" in result.stderr


@pytest.mark.parametrize("use_override", [True, False])
def test_tool3_creator_binds_external_iterations_and_image_tables(tmp_path, use_override):
    work = tmp_path / "work"
    model = tmp_path / "model"
    configs = tmp_path / "aiter"
    for directory in (work, model, configs):
        directory.mkdir()
    (configs / "bf16_tuned_gemm.csv").touch()
    docker = tmp_path / "docker"
    docker.write_text(
        '#!/bin/sh\ncase "$1" in\n'
        'image) printf "%s\\n" "$IMAGE" ;;\ncontainer) exit 1 ;;\n'
        "run)\n"
        '  if [ "$2" = --rm ]; then\n'
        '    printf "%s\\n" "$IMAGE" >> "$MOCK_DOCKER_ARGUMENTS.extractions"\n'
        '    mkdir -p "$MOCK_DOCKER_ARGUMENTS.tables"\n'
        '    printf "%s\\n" "$IMAGE" > "$MOCK_DOCKER_ARGUMENTS.tables/bf16_tuned_gemm.csv"\n'
        '    tar -C "$MOCK_DOCKER_ARGUMENTS.tables" -cf - .\n'
        "  else\n"
        '    printf "%s\\0" "$@" > "$MOCK_DOCKER_ARGUMENTS"\n'
        "  fi ;;\n"
        "esac\n"
    )
    docker.chmod(0o755)
    getent = tmp_path / "getent"
    getent.write_text("#!/bin/sh\nexit 0\n")
    getent.chmod(0o755)
    arguments = tmp_path / "arguments"

    def create(digit):
        image = "sha256:" + digit * 64
        result = subprocess.run(
            ["bash", str(TOOL / "create_container.sh")],
            env={
                **os.environ,
                "PATH": f"{tmp_path}:{os.environ['PATH']}",
                "USER": "reviewer",
                "IMAGE": image,
                "CONTAINER": "kb-test",
                "MODEL": str(model),
                "WS": str(work),
                "OUTPUT_ROOT": "",
                "HOST_SCRATCH": str(tmp_path / "scratch"),
                "NSS_DIR": str(tmp_path / "nss"),
                "AITER_CONFIGS": str(configs) if use_override else "",
                "MOCK_DOCKER_ARGUMENTS": str(arguments),
            },
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        output = (work / "iterations").resolve()
        assert output.is_dir()
        command = arguments.read_text().split("\0")
        assert command[command.index(f"{output}:{output}") - 1] == "-v"
        table = (
            configs if use_override else tmp_path / "scratch" / "glm52-aiter-configs" / (digit * 64)
        )
        assert f"{table}:/tmp/aiter_configs" in command
        if not use_override:
            assert (table / "bf16_tuned_gemm.csv").read_text().strip() == image
        return image

    first = create("a")
    extractions = arguments.with_suffix(".extractions")
    if use_override:
        assert not extractions.exists()
    else:
        second = create("b")
        create("a")
        assert extractions.read_text().splitlines() == [first, second]


@pytest.mark.skipif(not shutil.which("git"), reason="requires Git for tracked source control")
def test_tool3_uses_package_source_unless_checkout_is_explicit(tmp_path):
    tool = tmp_path / "tool"
    bench = tool / "bench"
    bench.mkdir(parents=True)
    driver = bench / "profile_decode.py"
    driver.write_text("# original driver\n")
    irrelevant = tmp_path / "unrelated.txt"
    irrelevant.write_text("original\n")
    env = dict(os.environ)
    env.pop("TOOL3_SOURCE_CHECKOUT", None)
    shell = [
        "bash",
        "-ec",
        'source "$1"; TOOL_ROOT=$2; checkout=$(tool3_source_checkout "$2/bench"); '
        'reserve_tool3_iteration "$3"; snapshot_tool3_source "$3" "$2/bench" "$checkout"',
        "tool3-test",
        str(TOOL / "output_workspace.sh"),
        str(tool),
    ]

    def snapshot(name):
        output = tmp_path / name
        subprocess.run([*shell, str(output)], env=env, check=True, timeout=10)
        return output

    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()

    exported = snapshot("exported")
    assert "mode=package-snapshot" in (exported / "source_provenance.txt").read_text()
    assert (exported / "bench_snapshot" / driver.name).read_text() == driver.read_text()
    assert not (exported / "git_head.txt").exists()

    git("init", "-q")
    git("add", "tool", "unrelated.txt")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "fixture")
    irrelevant.write_text("SYNTHETIC_UNRELATED_DIFF\n")
    driver.write_text("# changed driver\n")
    nested = snapshot("nested")
    assert not (nested / "git_head.txt").exists()
    assert not (nested / "code.diff").exists()

    env["TOOL3_SOURCE_CHECKOUT"] = str(tmp_path)
    tracked = snapshot("tracked")
    assert (tracked / "git_head.txt").read_text().strip() == git("rev-parse", "HEAD")
    assert "changed driver" in (tracked / "code.diff").read_text()
    assert "SYNTHETIC_UNRELATED_DIFF" not in (tracked / "code.diff").read_text()


def test_tool3_iteration_reservation_is_exclusive(tmp_path):
    target = tmp_path / "iterations" / "same-name"
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1" || exit 2; '
            '(reserve_tool3_iteration "$2") & first=$!; '
            '(reserve_tool3_iteration "$2") & second=$!; '
            'wait "$first"; a=$?; wait "$second"; b=$?; printf "%s %s\\n" "$a" "$b"',
            "tool3-test",
            str(TOOL / "output_workspace.sh"),
            str(target),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert sorted(result.stdout.split()) == ["0", "1"], (result.stdout, result.stderr)
    assert result.stderr.count("Could not reserve a new iteration directory") == 1
    assert target.is_dir()


@pytest.mark.parametrize("launcher", ["run_decode.sh", "run_profile.sh"])
def test_tool3_launches_the_reserved_snapshot_with_a_pinned_manifest(tmp_path, launcher):
    exported = tmp_path / "export"
    scripts = exported / "scripts"
    bench = exported / "bench"
    shutil.copytree(TOOL, scripts)
    bench.mkdir()
    driver = bench / "profile_decode.py"
    driver.write_text('print("snapshot driver")\n')
    docker = tmp_path / "docker"
    docker.write_text(
        '#!/bin/sh\ncase "$1" in\n'
        'image) printf "%s\\n" "$MOCK_IMAGE_ID" ;;\n'
        'inspect) case "${3-}" in\n'
        '  "{{.Image}}") printf "%s\\n" "$MOCK_IMAGE_ID" ;;\n'
        '  *Labels*) printf "%s\\n" "$USER" ;;\n'
        '  *Mounts*) printf "%s\\t%s\\ttrue\\n" "$OUTPUT_ROOT" "$OUTPUT_ROOT" ;;\n'
        '  *) printf "{}\\n" ;;\n'
        "esac ;;\n"
        "exec)\n"
        '  printf "%s\\n" "raise SystemExit(9)" > "$MOCK_DRIVER"\n'
        "  for last do :; done\n"
        '  exec bash -lc "$last" ;;\n'
        "esac\n"
    )
    docker.chmod(0o755)
    output = tmp_path / "iterations"
    result = subprocess.run(
        ["bash", str(scripts / launcher), "point"],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "IMAGE": "example/sglang@sha256:" + "b" * 64,
            "MOCK_IMAGE_ID": "sha256:" + "a" * 64,
            "MOCK_DRIVER": str(driver),
            "USER": "reviewer",
            "MODEL": "/model",
            "BENCH_ROOT": str(exported),
            "TOOL3_SOURCE_CHECKOUT": "",
            "OUTPUT_ROOT": str(output),
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    point = output / "point"
    assert (point / "runtime.log").read_text() == "snapshot driver\n"
    assert not (point / "git_head.txt").exists()
    assert "bench_snapshot/profile_decode.py" in (point / "code_hashes.sha256").read_text()


@pytest.mark.parametrize(
    "checker,example",
    [
        (
            "tasks/serving-experiment/assets/check_serving_experiment.validator/check.py",
            "tasks/serving-experiment/assets/examples/hicache-backup-quota-c104",
        ),
        (
            "workflows/serving-optimization/assets/lib/check_record.py",
            "workflows/serving-optimization/assets/examples/hicache-backup-quota-c104/serving_baseline",
        ),
    ],
)
def test_recorded_smoke_settings_are_typed(checker, example):
    module = runpy.run_path(str(GUIDE / checker))
    check = module.get("check_baseline") or module["check_record"]
    record = json.loads((GUIDE / example / "items/text.json").read_text())
    check(record)
    smoke = record["smoke"]
    smoke.update(max_tokens=768, chat_template_kwargs={"enable_thinking": False})
    check(record)
    smoke["chat_template_kwargs"] = None
    check(record)
    for key, value in [("max_tokens", 0), ("max_tokens", True), ("chat_template_kwargs", "null")]:
        with pytest.raises(ValueError, match=key):
            check(dict(record, smoke={**smoke, key: value}))
