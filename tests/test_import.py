# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import subprocess
import sys


def test_import_keeps_warnings_visible():
    # an import-time warnings.filterwarnings("ignore") hid every warning in the process,
    # including the "falling back to the bundled datapool" one
    code = (
        "import warnings, topr_core\n"
        "assert not [f for f in warnings.filters if f[0] == 'ignore' and f[1] is None"
        " and f[2] is Warning and f[3] is None], warnings.filters\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
