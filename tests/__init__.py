"""Makes `tests` a package so a test module can import shared helpers from `.conftest`.

Without this file pytest imports each test module top-level, `from .conftest import ...` raises
"attempted relative import with no known parent package", and the usual workaround -- a bare
`import conftest` -- only works because pytest happens to prepend the test directory to `sys.path`.
"""
