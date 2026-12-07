"""Turn verifier results into dataset labels.

Labels are a proxy: "the sample hit an API that changed". The rules below try to separate that
from ordinary model bugs, and the dataset audit (README plan, step 9) measures how well they do.
"""

from __future__ import annotations

import re

from ..schemas import Label, VerifierResult

# Stdlib modules removed in 3.12/3.13 (PEP 594 and friends), plus common Python 2 names.
REMOVED_MODULES = frozenset(
    """imp distutils asyncore asynchat smtpd aifc audioop cgi cgitb chunk crypt imghdr mailcap
    msilib nis nntplib ossaudiodev pipes sndhdr spwd sunau telnetlib uu xdrlib lib2to3
    urllib2 urlparse ConfigParser Queue StringIO cPickle Tkinter HTMLParser httplib cookielib
    xmlrpclib SocketServer""".split()
)
# `'list' object has no attribute 'x'` is almost always a model bug, not API evolution.
_BUILTIN_TYPES = frozenset(
    """list dict str int float bool tuple set frozenset bytes bytearray NoneType complex range
    function generator type object method coroutine async_generator
    builtin_function_or_method""".split()
)
# Libraries raise custom errors for removed APIs that the patterns below would miss, e.g.
#   AttributeError: `np.alltrue` was removed in the NumPy 2.0 release. Use `np.all` instead.
#   RuntimeError: This function was deprecated since version 1.9 and is now removed. ...
_REMOVED_MSG = re.compile(r"\b(?:was|were|is now|has been|have been) removed\b", re.I)

_NO_MODULE = re.compile(r"No module named '([\w.]+)'")
_MODULE_ATTR = re.compile(r"module '[\w.]+' has no attribute '\w+'")
_OBJ_ATTR = re.compile(r"'(\w+)' object has no attribute '\w+'")
_TYPE_ATTR = re.compile(r"type object '(\w+)' has no attribute '\w+'")
_BAD_KWARG = re.compile(r"([\w.]+)\(\) got an unexpected keyword argument")


def _defined_in(name: str, code: str | None) -> bool:
    """True if `name` is a class or function defined by the sample itself."""
    return (
        bool(code)
        and re.search(rf"^\s*(?:class|def|async def)\s+{re.escape(name)}\b", code, re.M) is not None
    )


def _api_failure(r: VerifierResult, code: str | None) -> bool:
    msg = r.error_message or ""
    if r.error_type in ("AttributeError", "RuntimeError", "ImportError", "TypeError") and (
        _REMOVED_MSG.search(msg)
    ):
        return True
    if r.error_type == "ImportError":
        return "cannot import name" in msg
    if r.error_type == "ModuleNotFoundError":
        m = _NO_MODULE.search(msg)
        if not m:
            return False
        name = m.group(1)
        # `a.b` missing means `a` exists, i.e. a submodule was removed. A bare missing top-level
        # name is a missing dependency (broken sandbox/model hallucination) unless it was removed
        # from the stdlib.
        return "." in name or name in REMOVED_MODULES
    if r.error_type == "AttributeError":
        if _MODULE_ATTR.search(msg):
            return True
        m = _OBJ_ATTR.search(msg) or _TYPE_ATTR.search(msg)
        return bool(m) and m.group(1) not in _BUILTIN_TYPES and not _defined_in(m.group(1), code)
    if r.error_type == "TypeError":
        m = _BAD_KWARG.search(msg)
        return bool(m) and not _defined_in(m.group(1).split(".")[-1], code)
    return False


def label_run(
    new: VerifierResult, old: VerifierResult | None = None, code: str | None = None
) -> Label:
    """Label a sample from its run on the newest library versions.

    OUTDATED: ran but warned (from the sample's own frames), or failed with an API-evolution error.
    CURRENT: ran clean. BROKEN: everything else (wrong answers, bugs, timeouts, missing deps);
    callers drop these, they say nothing about API age.

    `old` (a run on a pinned older environment) is optional: failing there too means BROKEN.
    `code` lets the rules ignore errors on classes/functions the sample defined itself.
    """
    if new.timed_out:
        return Label.BROKEN
    if old is not None and (old.timed_out or old.exit_code != 0):
        return Label.BROKEN
    if new.exit_code == 0:
        return Label.OUTDATED if new.warnings else Label.CURRENT
    if _api_failure(new, code):
        return Label.OUTDATED
    return Label.BROKEN
