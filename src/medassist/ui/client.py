"""HTTP client for the API. The interface keeps no data of its own; this is its only I/O."""

import base64
import os

import requests

DEFAULT_URL = "http://127.0.0.1:8000"


def _detail(response):
    """The API's own text for a refused request, when it is a plain string."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        return None
    return detail if isinstance(detail, str) else None


class UiError(RuntimeError):
    """The API could not be reached (status None) or refused the request (status 4xx)."""

    def __init__(self, text, status=None):
        super().__init__(text)
        self.status = status


class ApiClient:
    def __init__(self, base=None, timeout=300.0):
        self.base = (base or os.environ.get("MEDASSIST_API") or DEFAULT_URL).rstrip("/")
        self.timeout = timeout

    def _call(self, method, path, **kw):
        try:
            r = requests.request(method, self.base + path, timeout=self.timeout, **kw)
            if 400 <= r.status_code < 500:
                detail = _detail(r)
                if detail:
                    raise UiError(detail[:160], r.status_code)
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

    def injury_questions(self):
        return self._call("GET", "/injury/questions")

    def injury(self, message, answers, photo=None):
        """photo is the raw bytes of an uploaded file, or None. It is sent once, not kept."""
        body = {"message": message, "answers": answers}
        if photo:
            body["photo_base64"] = base64.b64encode(photo).decode("ascii")
        return self._call("POST", "/injury", json=body)

    def version(self):
        return self._call("GET", "/version")
