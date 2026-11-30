import http.server, json, sys, time
RESET = int(time.time()) + 3 * 3600
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        sys.stderr.write("MOCK %s %s\n" % (self.command, self.path))
    def _reply(self):
        n = int(self.headers.get("content-length") or 0)
        if n: self.rfile.read(n)
        body = json.dumps({"type": "error", "error": {"type": "rate_limit_error", "message": "This request would exceed your account's rate limit. Please try again later."}}).encode()
        self.send_response(429)
        self.send_header("content-type", "application/json")
        self.send_header("anthropic-ratelimit-unified-status", "rejected")
        self.send_header("anthropic-ratelimit-unified-reset", str(RESET))
        self.send_header("anthropic-ratelimit-unified-representative-claim", "five_hour")
        self.send_header("anthropic-ratelimit-unified-5h-status", "rejected")
        self.send_header("anthropic-ratelimit-unified-5h-reset", str(RESET))
        self.send_header("retry-after", "10800")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    do_POST = _reply
    do_GET = _reply
http.server.ThreadingHTTPServer(("127.0.0.1", 18429), H).serve_forever()
