"""The viewer is a static page (no build step): check it loads the bundled replay index and that
committed replays carry everything it renders."""

import json
import re
from pathlib import Path

import pytest

VIEWER = Path(__file__).resolve().parents[1] / "viewer"
REQUIRED = {
    "replay_version",
    "title",
    "controller",
    "scenario",
    "court",
    "ball_truth",
    "observations",
    "frames",
    "event",
}


def test_viewer_page_references_bundle():
    html = (VIEWER / "index.html").read_text()
    assert 'src="replays/replays.js"' in html
    # fully offline: no remote scripts or stylesheets (plain links to results are fine)
    assert not re.search(r'src="https?://', html)
    assert not re.search(r'<link[^>]+href="https?://', html)


def committed_replays():
    return sorted((VIEWER / "replays").glob("*.json"))


@pytest.mark.skipif(not committed_replays(), reason="no committed replays")
def test_committed_replays_are_complete_and_bundled():
    bundle = (VIEWER / "replays" / "replays.js").read_text()
    prefix = "window.BALLCATCH_REPLAYS = "
    bundled = json.loads(bundle[len(prefix) :].rstrip().rstrip(";"))
    files = [json.loads(p.read_text()) for p in committed_replays()]
    assert bundled == files
    outcomes = {r["event"]["outcome"] for r in files}
    assert {"catch", "miss"} <= outcomes
    for r in files:
        assert REQUIRED <= r.keys()
        assert r["frames"] and r["ball_truth"] and r["observations"]
        assert r["event"]["before"] and r["event"]["after"]
