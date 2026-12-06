"""Keep PX4's command socket alive when poll is interrupted by a signal."""
from pathlib import Path

source = Path("platforms/posix/src/px4/common/px4_daemon/server.cpp")
text = source.read_text()
needle = "\t\tif (n_ready < 0) {\n"
assert text.count(needle) == 1, "PX4 source changed; review the EINTR fix"
source.write_text(text.replace(
    needle,
    needle + "\t\t\tif (errno == EINTR) { continue; }\n",
))
