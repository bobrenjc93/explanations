"""gate_shards.py: test/test_vm_gate.py as four processes by class. As one process the file does not end within the
7200 s of a test job (two hours and more on two or three cores), so it said nothing; the gate of the repository the
trees are made from runs it the same way (its classes in lists of about as many tests each, a device class by its
CPU name). shards(text, n): the n lists of class names for the source TEXT of the file.
Unchanged from hill6."""
import ast


def shards(text, n=4):
    tree = ast.parse(text)
    device = {e.value.args[0].id for e in tree.body if isinstance(e, ast.Expr) and isinstance(e.value, ast.Call) and getattr(e.value.func, "id", "") == "instantiate_device_type_tests"}
    classes = []
    for e in tree.body:
        if isinstance(e, ast.ClassDef) and (e.name.startswith("Test") or any(ast.unparse(b).endswith("TestCase") for b in e.bases)):
            classes.append((sum(isinstance(m, ast.FunctionDef) and m.name.startswith("test") for m in e.body), e.name + ("CPU" if e.name in device else "")))
    lists = [[0, []] for _ in range(n)]
    for tests, name in sorted(classes, key=lambda c: (-c[0], c[1])):
        least = min(lists, key=lambda l: l[0])
        least[0] += tests
        least[1].append(name)
    return [names for _, names in lists if names]
