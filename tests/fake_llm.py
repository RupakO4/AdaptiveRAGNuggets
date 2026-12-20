"""Tiny fake OpenAI-compatible server for plumbing tests (no real LLM).
Grades by word overlap between question and passage, answers in DSPy chat format.
Questions containing the word FAILME get an unparsable answer, to test failure handling.
Questions containing NOGRADE get a well-formed answer whose grade field has no digit ("not applicable"),
which the starterkit silently turns into 0: tests the parse_ok flag.
GET /metrics returns vLLM-style token counters (prompt = characters/4 of the user message, 30 generated per call)."""
import json, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def grade(text):
    q = re.search(r"\[\[ ## question ## \]\]\s*(.*?)\s*\[\[ ##", text, re.S)
    p = re.search(r"\[\[ ## passage ## \]\]\s*(.*?)\s*(\[\[ ##|$)", text, re.S)
    if not q or not p:
        return 0
    qw = set(re.findall(r"[a-z]{4,}", q.group(1).lower()))
    pw = set(re.findall(r"[a-z]{4,}", p.group(1).lower()))
    return min(5, round(5 * len(qw & pw) / max(1, len(qw)) * 1.5))

COUNTERS = {"prompt": 0, "generation": 0}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path.startswith("/metrics"):
            self.send_response(200); self.send_header("Content-Type", "text/plain"); self.end_headers()
            self.wfile.write((f'# HELP vllm:prompt_tokens_total x\nvllm:prompt_tokens_total{{model_name="fake"}} {COUNTERS["prompt"]}.0\n'
                              f'vllm:generation_tokens_total{{model_name="fake"}} {COUNTERS["generation"]}.0\n').encode())
            return
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": "fake"}]}).encode())
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = "\n".join(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]) for m in body["messages"] if m["role"] == "user")
        g = grade(user)
        COUNTERS["prompt"] += len(user) // 4; COUNTERS["generation"] += 30
        content = f"[[ ## reasoning ## ]]\noverlap based\n\n[[ ## grade ## ]]\n{g}\n\n[[ ## confidence ## ]]\n0.9\n\n[[ ## completed ## ]]"
        if "NOGRADE" in user:
            content = content.replace(f"[[ ## grade ## ]]\n{g}", "[[ ## grade ## ]]\nnot applicable")
        if "FAILME" in user:
            content = "I cannot answer that."
        resp = {"id": "x", "object": "chat.completion", "model": body.get("model"), "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}}
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps(resp).encode())

ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
