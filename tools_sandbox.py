"""Tiny sandboxed tools (web_search stub, change_directory, list_files, read_file, calculator) used to test tool calling.
No shell access: paths cannot leave the virtual sandbox, and the calculator parses arithmetic itself (no eval)."""
import ast, operator

SCHEMAS = {
    "web_search": {"name": "web_search", "parameters": {"query": "string"}},
    "change_directory": {"name": "change_directory", "parameters": {"path": "string"}},
    "list_files": {"name": "list_files", "parameters": {}},
    "read_file": {"name": "read_file", "parameters": {"path": "string"}},
    "calculator": {"name": "calculator", "parameters": {"expression": "string"}},
}
ARGS = {k: set(v["parameters"]) for k, v in SCHEMAS.items()}

# ---------------- sandbox ----------------
class Sandbox:
    def __init__(self, files, search):
        self.files = {k.strip("/"): str(v) for k, v in files.items()}  # "logs/auth.log" -> text
        self.dirs = {""} | {k.rsplit("/", 1)[0] for k in self.files if "/" in k}
        for d in list(self.dirs):  # add parents
            while "/" in d:
                d = d.rsplit("/", 1)[0]; self.dirs.add(d)
        self.search = search if isinstance(search, list) else []
        self.cwd = ""

    def _resolve(self, p):
        parts = [] if p.startswith("/") else ([x for x in self.cwd.split("/") if x])
        for x in p.split("/"):
            if x in ("", "."): continue
            if x == "..":
                if not parts: return None
                parts.pop()
            else: parts.append(x)
        return "/".join(parts)

    def run(self, name, a):
        if name == "change_directory":
            r = self._resolve(a["path"])
            if r is None or r not in self.dirs: return {"error": f"no such directory: {a['path']}"}
            self.cwd = r; return {"cwd": "/sandbox" + ("/" + r if r else "")}
        if name == "list_files":
            pre = self.cwd + "/" if self.cwd else ""
            names = {k[len(pre):].split("/")[0] + ("/" if "/" in k[len(pre):] else "") for k in self.files if k.startswith(pre)}
            return sorted(names)
        if name == "read_file":
            r = self._resolve(a["path"])
            if r is None or r not in self.files: return {"error": f"no such file: {a['path']}"}
            t = self.files[r]; return t if len(t) <= 600 else t[:600] + "...[truncated]"
        if name == "calculator":
            try: return _calc(a["expression"])
            except Exception: return {"error": "invalid expression"}
        if name == "web_search":
            return self.search[:3] or {"error": "no results"}
        return {"error": "unknown tool"}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg}

def _calc(expr):
    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100: raise ValueError
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS: return _OPS[type(n.op)](ev(n.operand))
        raise ValueError
    v = ev(ast.parse(expr.replace("^", "**").replace("%", "/100*") if "%" in expr else expr, mode="eval"))
    return round(v, 6) if isinstance(v, float) else v


# ---------------- validation ----------------
def validate(messages):
    expect = {"user": {"call", "answer"}, "call": {"result"}, "result": {"call", "answer"}, "answer": {"user"}}
    prev = "answer"
    for m in messages:
        role, c = m["role"], m["content"]
        if role not in expect.get(prev, ()): return False
        if role == "call":
            if not isinstance(c, dict) or set(c) != {"name", "arguments"} or c["name"] not in SCHEMAS: return False
            a = c["arguments"]
            if not isinstance(a, dict) or set(a) != ARGS[c["name"]] or not all(isinstance(v, str) and v for v in a.values()): return False
        if role in ("user", "answer") and (not isinstance(c, str) or not c.strip() or "<|" in c): return False
        prev = role
    return prev == "answer"


