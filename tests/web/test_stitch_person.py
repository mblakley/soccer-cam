"""Step 4 of "Line up the picture" opens on the person."""

import json
import re
import shutil
import subprocess

import pytest

from video_grouper.web import stitch_calibration


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page script")
@pytest.mark.parametrize(
    ("found", "row"),
    [
        ({"rows": [[404, 507], [1300, 1600]], "best_rows": [1400, 1500]}, 1350),
        ({"rows": [[404, 506]], "best_rows": None}, 355),
        ({"rows": []}, 1080),  # nobody: it stays in the middle
        (None, 1080),
    ],
)
def test_the_view_goes_to_the_clearest_person(found, row):
    source = open(stitch_calibration.__file__, encoding="utf-8").read()
    functions = re.search(
        r"^function personRows.*?(?=^function renderVertical)", source, re.M | re.S
    )[0]
    script = (
        f"const S = {{ cursorRow: 1080, spanX: 700 }};\n{functions}\n"
        f"showPerson({json.dumps(found)}); console.log(S.cursorRow);"
    )
    done = subprocess.run(
        ["node", "-"], input=script, capture_output=True, text=True, check=True
    )
    assert float(done.stdout) == row


def test_a_new_picture_moves_the_view_once():
    source = open(stitch_calibration.__file__, encoding="utf-8").read()
    assert source.count("S.newPicture = true;") == 1
    assert "if (S.newPicture) { S.newPicture = false; showPerson(" in source
