#!/usr/bin/env python3
import argparse
import json
import os
import socketserver
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_UPSTREAM_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")
DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY", "sk-openclaw-local")
DEFAULT_MAX_TOKENS = 128
DEFAULT_TEMPERATURE = 0.2
MAX_OUTPUT_TOKENS = int(os.environ.get("WEB_MAX_OUTPUT_TOKENS", os.environ.get("MAX_MODEL_LEN", "131072")))


class ThreadingHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


class WebTestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory=None, upstream_base_url=None, default_api_key=None, **kwargs):
        self.upstream_base_url = upstream_base_url or DEFAULT_UPSTREAM_BASE_URL
        self.default_api_key = default_api_key or DEFAULT_API_KEY
        super().__init__(*args, directory=directory, **kwargs)

    def do_POST(self):
        if self.path not in {"/api/chat", "/api/tokenize"}:
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
            return

        client_payload = self.read_json_body()
        if client_payload is None:
            return

        if self.path == "/api/chat":
            self.handle_chat(client_payload)
            return

        self.handle_tokenize(client_payload)

    def read_json_body(self):
        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)

        try:
            return json.loads(raw_body.decode("utf-8"))
        except json.JSONDecodeError:
            self.send_error_json(HTTPStatus.BAD_REQUEST, "Invalid JSON body")
            return None

    def handle_chat(self, client_payload):
        upstream_base_url = normalize_base_url(client_payload.get("base_url") or self.upstream_base_url)
        api_key = str(client_payload.get("api_key") or self.default_api_key)
        max_tokens, max_tokens_error = coerce_int(
            client_payload.get("max_tokens"),
            field_name="max_tokens",
            default=DEFAULT_MAX_TOKENS,
            minimum=1,
            maximum=MAX_OUTPUT_TOKENS,
        )
        if max_tokens_error:
            self.send_error_json(HTTPStatus.BAD_REQUEST, max_tokens_error)
            return

        temperature, temperature_error = coerce_float(
            client_payload.get("temperature"),
            field_name="temperature",
            default=DEFAULT_TEMPERATURE,
            minimum=0,
            maximum=2,
        )
        if temperature_error:
            self.send_error_json(HTTPStatus.BAD_REQUEST, temperature_error)
            return

        upstream_payload = {
            "model": client_payload.get("model"),
            "messages": client_payload.get("messages") or [],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "return_token_ids": True,
        }

        request = urllib.request.Request(
            url=f"{upstream_base_url}/chat/completions",
            data=json.dumps(upstream_payload).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )

        try:
            with urllib.request.urlopen(request, timeout=600) as upstream_response:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                for line in upstream_response:
                    self.wfile.write(line)
                    self.wfile.flush()
                self.close_connection = True
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            self.send_error_json(exc.code, body)
        except Exception as exc:  # noqa: BLE001
            self.send_error_json(HTTPStatus.BAD_GATEWAY, str(exc))

    def handle_tokenize(self, client_payload):
        text = str(client_payload.get("text") or "")
        if not text:
            self.send_json(HTTPStatus.OK, {"count": 0})
            return

        upstream_base_url = normalize_base_url(client_payload.get("base_url") or self.upstream_base_url)
        upstream_root_url = root_url_from_openai_base(upstream_base_url)
        api_key = str(client_payload.get("api_key") or self.default_api_key)
        upstream_payload = {
            "model": client_payload.get("model"),
            "prompt": text,
            "add_special_tokens": False,
        }
        request = urllib.request.Request(
            url=f"{upstream_root_url}/tokenize",
            data=json.dumps(upstream_payload).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )

        try:
            with urllib.request.urlopen(request, timeout=600) as upstream_response:
                body = upstream_response.read()
                parsed = json.loads(body.decode("utf-8"))
                token_count = parsed.get("count")
                if token_count is None and isinstance(parsed.get("tokens"), list):
                    token_count = len(parsed["tokens"])
                if not isinstance(token_count, int):
                    self.send_error_json(HTTPStatus.BAD_GATEWAY, "Tokenizer response did not include a token count")
                    return
                self.send_json(HTTPStatus.OK, {"count": token_count})
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            self.send_error_json(exc.code, body)
        except Exception as exc:  # noqa: BLE001
            self.send_error_json(HTTPStatus.BAD_GATEWAY, str(exc))

    def send_error_json(self, code, detail):
        self.send_json(code, {"error": str(detail)})

    def send_json(self, code, data):
        payload = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def coerce_int(value, *, field_name, default, minimum=None, maximum=None):
    if value in (None, ""):
        return default, None
    if isinstance(value, bool):
        return None, f"{field_name} must be a number"

    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None, f"{field_name} must be a number"

    if str(value).strip() not in {str(parsed), f"{parsed}.0"}:
        return None, f"{field_name} must be a whole number"
    if minimum is not None and parsed < minimum:
        return None, f"{field_name} must be >= {minimum}"
    if maximum is not None and parsed > maximum:
        return None, f"{field_name} must be <= {maximum}"
    return parsed, None


def normalize_base_url(value):
    return str(value).rstrip("/")


def root_url_from_openai_base(base_url):
    return base_url[:-3] if base_url.endswith("/v1") else base_url


def coerce_float(value, *, field_name, default, minimum=None, maximum=None):
    if value in (None, ""):
        return default, None
    if isinstance(value, bool):
        return None, f"{field_name} must be a number"

    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None, f"{field_name} must be a number"

    if parsed != parsed or parsed in (float("inf"), float("-inf")):
        return None, f"{field_name} must be finite"
    if minimum is not None and parsed < minimum:
        return None, f"{field_name} must be >= {minimum}"
    if maximum is not None and parsed > maximum:
        return None, f"{field_name} must be <= {maximum}"
    return parsed, None


def parse_args():
    parser = argparse.ArgumentParser(description="Serve the local web test and proxy chat requests to vLLM.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind the web server")
    parser.add_argument("--port", type=int, default=4173, help="Port to bind the web server")
    parser.add_argument("--upstream-base-url", default=DEFAULT_UPSTREAM_BASE_URL, help="Upstream OpenAI-compatible base URL")
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="Default upstream API key")
    return parser.parse_args()


def main():
    args = parse_args()
    handler = lambda *handler_args, **handler_kwargs: WebTestHandler(  # noqa: E731
        *handler_args,
        directory=str(ROOT_DIR),
        upstream_base_url=args.upstream_base_url,
        default_api_key=args.api_key,
        **handler_kwargs,
    )
    with ThreadingHTTPServer((args.host, args.port), handler) as server:
        print(f"Serving web test at http://{args.host}:{args.port}/web_test.html")
        print(f"Proxying chat requests to {args.upstream_base_url}")
        server.serve_forever()


if __name__ == "__main__":
    main()
