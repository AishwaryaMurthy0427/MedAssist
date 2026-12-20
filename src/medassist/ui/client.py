"""HTTP client for the API. The interface keeps no data of its own; this is its only I/O."""

import os

import requests

DEFAULT_URL = "http://127.0.0.1:8000"


class UiError(RuntimeError):
    pass


class ApiClient:
    def __init__(self, base=None, timeout=300.0):
        self.base = (base or os.environ.get("MEDASSIST_API") or DEFAULT_URL).rstrip("/")
        self.timeout = timeout

    def _call(self, method, path, **kw):
        try:
            r = requests.request(method, self.base + path, timeout=self.timeout, **kw)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as err:
            raise UiError(str(err)[:160]) from err

    def check(self, message, profile=None):
        body = {"message": message}
        if profile:
            body["profile"] = profile
        return self._call("POST", "/check", json=body)

    def feedback(self, request_id, rating, comment=None):
        body = {"request_id": request_id, "rating": rating, "comment": comment}
        return self._call("POST", "/feedback", json=body)

    def triage(self, report):
        return self._call("POST", "/triage", json=report)

    def version(self):
        return self._call("GET", "/version")
