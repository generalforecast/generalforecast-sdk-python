"""Removes assistant footers from a pull request's description, read on stdin and written to stdout.

Claude Code's "Generated with/by" line and session link, Devin's session link and "Requested by"
line, and any Co-authored-by line crediting Claude, Devin or another assistant go; so does a separator
or blank lines they leave at the end. A description without them is written back unchanged. The
attribution check and the merge workflow both use it, so a squash-merge's message never credits one.
"""

import re
import sys

FOOTER = re.compile(
    r"^\s*(_?(\U0001F916\s*)?generated (with|by) \[?(claude|devin)"
    r"|co-authored-by:.*(claude|anthropic|devin|blacksmith|codesmith)"
    r"|claude-session:|<?https://claude\.ai/code/session_\S*>?\s*$"
    r"|link to devin (run|session)|open in devin desktop: https://app\.devin\.ai/desktop/session/\S+\s*$"
    r"|requested by:.*)",
    re.IGNORECASE,
)

body = sys.stdin.read()
# Review updates add a marked block independently of the session footer.
# Leave incomplete blocks for the attribution check to flag.
cleaned = re.sub(
    r"(?m)^[ \t]*<!-- devin-review-badge(?:-begin|-start)? -->"
    r"(?:(?!<!-- devin-review-badge)[\s\S])*?<!-- devin-review-badge-end -->[ \t]*\r?$",
    "",
    body,
)
lines = cleaned.split("\n")
devin = any(re.search(r"devin", line, re.IGNORECASE) for line in lines)


def is_footer(line: str) -> bool:
    """Whether the line is an assistant's footer.

    "Requested by" is only Devin's when Devin shows up elsewhere in the description.
    """
    if not FOOTER.match(line):
        return False
    return devin or not line.lower().lstrip().startswith("requested by")


kept = [line for line in lines if not is_footer(line)]
if cleaned == body and len(kept) == len(lines):
    sys.stdout.write(body)
else:
    while kept and kept[-1].strip() in ("", "---", "***", "___"):
        kept.pop()
    sys.stdout.write("\n".join(kept).rstrip() + "\n")
