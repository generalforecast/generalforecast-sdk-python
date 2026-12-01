"""Removes assistant footers from a pull request's description, read on stdin and written to stdout.

Claude Code's "Generated with/by" line and session link, and Devin's session link and "Requested by"
line, go; so does a separator or blank lines they leave at the end. A description without them is
written back unchanged. The attribution check and the merge workflow both use it.
"""

import re
import sys

FOOTER = re.compile(
    r"^\s*(_?(\U0001F916\s*)?generated (with|by) \[?(claude|devin)"
    r"|claude-session:|<?https://claude\.ai/code/session_\S*>?\s*$"
    r"|link to devin (run|session)|requested by:.*)",
    re.I,
)

body = sys.stdin.read()
lines = body.split("\n")
devin = any(re.search(r"devin", line, re.I) for line in lines)
# "Requested by" is only Devin's when Devin shows up elsewhere in the description.
kept = [
    line
    for line in lines
    if not (FOOTER.match(line) and (devin or not line.lower().lstrip().startswith("requested by")))
]
if len(kept) == len(lines):
    sys.stdout.write(body)
else:
    while kept and kept[-1].strip() in ("", "---", "***", "___"):
        kept.pop()
    sys.stdout.write("\n".join(kept).rstrip() + "\n")
