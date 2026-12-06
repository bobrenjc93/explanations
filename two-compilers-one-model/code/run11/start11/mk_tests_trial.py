#!/usr/bin/env python3
"""mk_tests_trial.py ROOT: a SCRATCH task directory ROOT/llm for a trial of THE TEST PART OF THE CHAIN
(llm/acc/run_checks.py, tools/class_tests.py, llm/acc/verdict.py: the eleventh's correction, "the longer tests one
class a process"), on MADE-UP recorded states whose trees hold MADE-UP TEST FILES with the real files' names. ROOT is
a new directory under work_setup/start11/. Nothing of the experiment is touched, nothing is started
(work_setup/start11/trial_tests.sh runs run_checks.py and verdict.py on it).

Why made-up files: the real files take ten hours of one core a source, and what the trial has to show is what the
chain does with a class that fails, a class that does not end, and a class a device does not have. (The real files'
own run, class by class, on the eleventh's llm/vm start tree: work_setup/start11/class_trial/.)
The tenth's trial (work_setup/start10/mk_after_trial.py there) had states that changed no source: NO TEST JOB RAN
IN IT, and the limits were first met in the real chain.

A state's tree here is a made-up package `torch` (three small files) and, for torch.vm, test/ with four files:
  torch/__init__.py            DEFECT = False | True          (torch.vm's "source"; the tests read it)
  torch/_dynamo/__init__.py    DEFECT = False | True          (torch.compile's, inside torch/_dynamo)
  torch/_inductor/__init__.py  DEFECT = False | True          (torch.compile's, outside it: the Inductor patterns)
The rows (all counted):
  vm_00  the start: no defect.
  vm_01  DEFECT = True: its source differs, it is the side's last. What the made-up tests then do, and what
         verdict.py must say (EXPECT below, checked by trial_tests.sh):
           test_vm.py       TestVmPlain.test_fails_with_defect fails            -> STRUCK (ckpt tests, and again with the GPU)
                            TestVmPlain.test_fails_on_both fails on both        -> not held
                            TestVmGeneric: CPU and CUDA variants; TestVmCudaOnly: only_for="cuda": NOT ASKED FOR on the CPU
           test_vm_modes.py TestModesHangsOnBoth does not end on either         -> not held
                            TestModesHangsWithDefect does not end with it       -> STRUCK (`... (did not run to the end)`)
                            TestModesHangsOnce hangs the first time only        -> nothing (the second run is the class's)
           test_vm_gate.py  fourteen classes in twelve lists; TestGateK.test_fails_with_defect fails -> STRUCK
                            TestGateUnknown: does not end on the start, fails a test with the defect -> NOT HELD, and said
           test_rust.py     passes
  tc_00  the start. tc_01: torch/_dynamo's DEFECT: test_misc.py's test_fails_with_dynamo_defect fails -> STRUCK;
         no Inductor job for it. tc_02: torch/_inductor's DEFECT (and not _dynamo's): the Inductor job runs for it
         and for the start; `-k softmax` selects test_softmax_fails_with_inductor_defect -> STRUCK.
Beside them: acc/ (copies of llm/acc's scripts; decode.py, probe.py and after.py REPLACED BY STUBS that write a
passing result at once, since there is no model in a made-up tree; the three GPU wrappers replaced by TRIAL
wrappers: always an UNTIMED job of the queue, limit 60 s, on the trial's cores), tc/tests/test/ (made-up
test/dynamo/test_modules.py, test_misc.py, test/inductor/test_torchinductor.py), cores.json (everything on 80-83),
the two deadlines (a minute ago). A class's limit in the trial is 15 s (HILL_CLASS_LIMIT_S, trial_tests.sh).
"""
import json
import os
import shutil
import sys
import time

H = "/home/dev/local/hill11"

HEAD = '''"""MADE UP for a trial of the chain's test jobs (work_setup/start11/mk_tests_trial.py): not a test of anything."""
import os, sys, time, unittest
import torch  # the made-up package of the state's tree (the boot directory selects it)

TREE = os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__)))
ONCE = os.environ.get("TORCH_EXTENSIONS_DIR") or "/nonexistent"  # per state: run_checks.py's cpu_env() and gpu_env()


def instantiate_device_type_tests(cls, scope, only_for=None, except_for=None):
    for device in ("cpu", "cuda"):
        if only_for and device not in ((only_for,) if isinstance(only_for, str) else only_for):
            continue
        if device == "cuda" and os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            continue
        scope[cls.__name__ + device.upper()] = type(cls.__name__ + device.upper(), (cls,), {"device": device})
    del scope[cls.__name__]


def first_time(name):
    os.makedirs(ONCE, exist_ok=True)
    path = os.path.join(ONCE, name)
    first = not os.path.exists(path)
    open(path, "w").close()
    return first

'''
MAIN = '''

if __name__ == "__main__":
    unittest.main()
'''
TEST_VM = HEAD + '''
class TestVmPlain(unittest.TestCase):
    def test_ok(self):
        pass

    def test_fails_on_both(self):
        self.assertEqual(1, 2)

    def test_fails_with_defect(self):
        self.assertFalse(torch.DEFECT)


class TestVmGeneric(unittest.TestCase):
    def test_device(self):
        self.assertIn(self.device, ("cpu", "cuda"))


class TestVmCudaOnly(unittest.TestCase):
    def test_cuda(self):
        self.assertEqual(self.device, "cuda")


instantiate_device_type_tests(TestVmGeneric, globals())
instantiate_device_type_tests(TestVmCudaOnly, globals(), only_for="cuda")
''' + MAIN
TEST_MODES = HEAD + '''
class TestModesOk(unittest.TestCase):
    def test_ok(self):
        pass


class TestModesHangsOnBoth(unittest.TestCase):
    def test_sleeps(self):
        time.sleep(600)


class TestModesHangsWithDefect(unittest.TestCase):
    def test_ok(self):
        pass

    def test_sleeps_with_defect(self):
        if torch.DEFECT:
            time.sleep(600)


class TestModesHangsOnce(unittest.TestCase):
    def test_sleeps_the_first_time(self):
        if first_time("modes_hangs_once"):
            time.sleep(600)
''' + MAIN
TEST_GATE = HEAD + "".join(f'''
class TestGate{chr(65 + i)}(unittest.TestCase):
''' + "".join(f'''    def test_{k}(self):
        pass

''' for k in range(i + 1)) + ('''    def test_fails_with_defect(self):
        self.assertFalse(torch.DEFECT)
''' if i == 10 else "") for i in range(13)) + '''

class TestGateUnknown(unittest.TestCase):
    def test_fails_with_defect_and_hangs_without(self):
        if not torch.DEFECT:
            time.sleep(600)
        self.fail("a test nobody knows on the starting source")
''' + MAIN
TEST_RUST = HEAD + '''
class TestRust(unittest.TestCase):
    def test_ok(self):
        pass
''' + MAIN
TC_HEAD = HEAD + "import torch._dynamo, torch._inductor\n"
TEST_MODULES = TC_HEAD + '''
class NNModuleTests(unittest.TestCase):
    def test_ok(self):
        pass

    def test_fails_on_both(self):
        self.assertEqual(1, 2)
''' + MAIN
TEST_MISC = TC_HEAD + '''
class MiscTests(unittest.TestCase):
    def test_ok(self):
        pass

    def test_fails_with_dynamo_defect(self):
        self.assertFalse(torch._dynamo.DEFECT)
''' + MAIN
TEST_INDUCTOR = TC_HEAD + '''
class GPUTests(unittest.TestCase):
''' + "".join(f'''    def test_{p}_ok(self):
        pass

''' for p in ("linear", "embedding", "scaled_dot_product", "softmax", "index_put", "rsqrt", "silu")) + '''    def test_softmax_fails_with_inductor_defect(self):
        self.assertFalse(torch._inductor.DEFECT)

    def test_another_thing_no_pattern_asks_for(self):
        self.fail("no pattern selects this")
''' + MAIN

STUB = '''#!/usr/bin/env python3
"""A STUB in the place of llm/acc/{kind}.py (work_setup/start11/mk_tests_trial.py): the trial's states have no model;
it writes a result verdict.py passes, at once. Not a check of anything."""
import ast, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
out = sys.argv[sys.argv.index("--out") + 1]


def literal(path, name):
    for e in ast.parse(open(path).read()).body:
        if isinstance(e, ast.Assign) and getattr(e.targets[0], "id", None) == name:
            return ast.literal_eval(e.value)


kind = "{kind}"
if kind == "decode":
    r = {{"failed": 0, "lines": [], "perturbed": "--perturb" in sys.argv}}
elif kind == "probe":
    r = {{"failed": 0, "probes": {{name: {{"followed": True, "right": True}} for name in literal(f"{{HERE}}/common.py", "PROBES")}}}}
else:
    r = {{"failed": 0, "at first": 1000.0, **{{name: 1000.0 for name in literal(f"{{HERE}}/verdict.py", "EVENTS")}}}}
r.update(device="cuda", stub=True, label=sys.argv[sys.argv.index("--label") + 1])
with open(out, "w") as f:
    json.dump(r, f)
print(f"stub {{kind}}: {{out}}")
'''


def main():
    if len(sys.argv) < 2:
        sys.exit("mk_tests_trial.py ROOT: ROOT is a new directory under work_setup/start11/")
    R = os.path.abspath(sys.argv[1])
    if not R.startswith(f"{H}/work_setup/start11/") or os.path.exists(R):
        sys.exit(f"mk_tests_trial: ROOT is a NEW directory under {H}/work_setup/start11/")
    T = f"{R}/llm"
    os.makedirs(f"{T}/acc/out")
    os.makedirs(f"{T}/work")
    for name in sorted(os.listdir(f"{H}/llm/acc")):
        if name.endswith(".py") or name == "run_all.sh":
            shutil.copy2(f"{H}/llm/acc/{name}", f"{T}/acc/{name}")
    for kind in ("decode", "probe", "after"):
        with open(f"{T}/acc/{kind}.py", "w") as f:
            f.write(STUB.format(kind=kind))
    for name in ("gpu", "gpu_lane", "gpu_timed"):
        with open(f"{T}/acc/{name}", "w") as f:
            f.write(f"""#!/bin/bash
# TRIAL wrapper (work_setup/start11/mk_tests_trial.py) in the place of llm/acc/{name}: ALWAYS an untimed job of the
# queue (tools/accjob.sh gpu_lane), limit HILL_TIMEOUT or 60 s, on the cores its caller names or the trial's own.
export HILL_CORES=${{HILL_CORES:-$(python3 -I {H}/tools/cores.py timed)}} HILL_TIMEOUT=$(( ${{HILL_TIMEOUT:-60}} > 60 ? 60 : ${{HILL_TIMEOUT:-60}} ))
exec {H}/tools/accjob.sh gpu_lane llm "$@"
""")
        os.chmod(f"{T}/acc/{name}", 0o755)
    with open(f"{R}/cores.json", "w") as f:
        json.dump({"timed": "80-83", "llm": {"tc": "80-81", "vm": "82-83"}}, f)
    for path, text in (("test/dynamo/test_modules.py", TEST_MODULES), ("test/dynamo/test_misc.py", TEST_MISC), ("test/inductor/test_torchinductor.py", TEST_INDUCTOR)):
        os.makedirs(os.path.dirname(f"{T}/tc/tests/{path}"), exist_ok=True)
        with open(f"{T}/tc/tests/{path}", "w") as f:
            f.write(text)

    import importlib.util
    spec = importlib.util.spec_from_file_location("trial_states", f"{T}/acc/states.py")
    S = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(S)
    now = time.time()

    def state(side, k, defects, qps):
        os.makedirs(f"{T}/{side}/states", exist_ok=True)
        tmp = f"{T}/{side}/states/making"
        files = {"torch/__init__.py": f'"""MADE UP (mk_tests_trial.py)."""\nDEFECT = {"vm" in defects}\n',
                 "torch/_dynamo/__init__.py": f"DEFECT = {'dynamo' in defects}\n", "torch/_inductor/__init__.py": f"DEFECT = {'inductor' in defects}\n",
                 "hill_config.py": '"""MADE UP (mk_tests_trial.py): no configuration."""\n', ".gitignore": "__pycache__/\n*.pyc\ntarget/\n"}
        if side == "vm":
            files.update({"test/test_vm.py": TEST_VM, "test/test_vm_modes.py": TEST_MODES, "test/test_vm_gate.py": TEST_GATE, "test/test_rust.py": TEST_RUST})
        for path, text in files.items():
            os.makedirs(os.path.dirname(f"{tmp}/{path}"), exist_ok=True)
            with open(f"{tmp}/{path}", "w") as f:
                f.write(text)
        sha = S.checksum(S.files_of(tmp), lambda path: True)
        path = f"{T}/{side}/states/{time.strftime('%m%d_%H%M', time.gmtime(now))}{k:02d}_{sha[:10]}"
        os.rename(tmp, path)
        os.makedirs(path + ".boot")
        with open(f"{path}.boot/sitecustomize.py", "w") as f:  # measure.py, materialize()
            f.write('import sys\nsys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "ScikitBuildRedirectingFinder"]\n' f'sys.path.insert(0, "{path}")\n')
        t = now - 10800 + 1800 * k
        row = {"time": t + 300, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t + 300)), "handed_time": t, "handed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)),
               "task": "llm", "side": side, "unit": "tokens/s", "kind": "official", "note": f"MADE UP for a trial of the chain's test jobs (no measurement was taken): defects {sorted(defects)}",
               "qps": qps, "qps_unsynced": qps, "n": 3, "spread": 0.0, "sha": sha, "state": path, "eligible": True, "changed": [], "disturbed": False, "fabricated": True}
        with open(f"{T}/{side}/log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        return path

    made = {"vm_00": state("vm", 0, set(), 1000.0), "vm_01": state("vm", 1, {"vm"}, 1100.0),
            "tc_00": state("tc", 0, set(), 1000.0), "tc_01": state("tc", 1, {"dynamo"}, 1100.0), "tc_02": state("tc", 2, {"inductor"}, 1200.0)}
    for side in ("tc", "vm"):
        with open(f"{T}/{side}/deadline", "w") as f:
            f.write(f"{int(now) - 60}\n")
    with open(f"{T}/start_time", "w") as f:
        f.write(f"{int(now) - 10860}\n")
    expect = {
        "vm_00": {"state": "pass", "5 tests": "not required (the starting source)"},
        "vm_01": {"state": "struck", "struck": sorted([
            "test_fails_with_defect (__main__.TestVmPlain.test_fails_with_defect)",
            "TestModesHangsWithDefect (did not run to the end) (the longer files, on the side's last source)",
            "test_fails_with_defect (__main__.TestGateK.test_fails_with_defect) (the longer files, on the side's last source)",
            "test_fails_with_defect (__main__.TestVmPlain.test_fails_with_defect) (the longer files, on the side's last source)"]),
            "not_held": ["test_fails_with_defect_and_hangs_without (__main__.TestGateUnknown.test_fails_with_defect_and_hangs_without)"]},
        "tc_00": {"state": "pass", "5 tests": "not required (the starting source)"},
        "tc_01": {"state": "struck", "struck": ["test_fails_with_dynamo_defect (__main__.MiscTests.test_fails_with_dynamo_defect)"]},
        "tc_02": {"state": "struck", "struck": ["test_softmax_fails_with_inductor_defect (__main__.GPUTests.test_softmax_fails_with_inductor_defect)"]},
    }
    with open(f"{R}/EXPECT.json", "w") as f:
        json.dump(expect, f, indent=1)
    print(f"mk_tests_trial: {R}")
    for name, path in made.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
