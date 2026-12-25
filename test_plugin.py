"""The Antigravity plugin follows the published format, and what its skill promises is what the service does.

The format: antigravity.google/docs/build-plugins, read on 25 Dec 2026.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "cloud_run"))
LIVE = re.compile(r"https://test-the-test[\w.-]*\.run\.app")
SKILL = (HERE / "skills" / "check-claim" / "SKILL.md").read_text()


def test_the_manifest_follows_the_schema():
    p = json.loads((HERE / "plugin.json").read_text())
    known = {"$schema", "name", "displayName", "description", "version", "disabled", "logo", "suggestedPrompts", "skills", "author",
             "homepage", "repository", "license", "keywords", "extensions"}
    assert set(p) <= known and set(p["author"]) <= {"name", "email", "url"}
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", p["name"]) and re.fullmatch(r"\d+\.\d+\.\d+", p["version"])
    assert 120 <= len(p["description"]) <= 160 and 1 <= len(p["suggestedPrompts"]) <= 3
    assert '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"' in (HERE / p["logo"]).read_text()


def test_the_skill_can_be_loaded():
    _, front, body = SKILL.split("---\n", 2)
    assert re.search(r"^name: (.+)$", front, re.M)[1] == "check-claim"
    about = " ".join(front.split("description: >-")[1].split())
    assert 200 < len(about) <= 1024 and "Use before reporting" in about and "Don't use for" in about
    assert len(body.encode()) < 24_000 and body.count("\n") < 500


def test_every_address_is_the_live_service():
    texts = [(HERE / f).read_text() for f in ("plugin.json", "mcp_config.json", "README.md")] + [SKILL]
    assert len({a for t in texts for a in LIVE.findall(t)}) == 1
    servers = json.loads((HERE / "mcp_config.json").read_text())["mcpServers"]
    assert [list(s) for s in servers.values()] == [["serverUrl"]] and servers["live"]["serverUrl"].endswith("/mcp")


def test_the_skill_names_the_real_limits():
    import app
    import impossible
    most = app.MOST
    assert f"{most['bytes'] // 1_000_000} MB, {most['rows']:,} rows, {most['individuals']} individuals and {most['signals']} signals" in SKILL
    assert f"At least {impossible.LEAST_PEOPLE} of them, with {impossible.LEAST_POINTS} complete rows each" in SKILL


def test_the_skill_never_lets_a_failed_check_pass():
    text = " ".join(SKILL.split())
    for rule in ("Never hide, soften or postpone a failed check", "Is the data private?** Then do not open the table", "the claim is unchecked, and why", "wait for the answer",
                 "I can run the same check on this computer, and nothing goes to that > service"):
        assert rule in text, rule


def test_the_page_says_where_a_table_goes():
    page, guide = (HERE / "cloud_run" / "page.html").read_text(), (HERE / "docs" / "quickstart.md").read_text()
    assert page.index("Your own CSV") < page.index("goes to this site's server") < page.index("</form>")
    assert "quickstart.md#run-the-check" in page and "## Run the check" in guide and "on your own computer" in guide
