import asyncio
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

import impossible

HERE = Path(__file__).resolve().parent
HEADER = b"individual,time,outcome,heart\n"
MISSING = "Missing individual, time, outcome. Found 'subject', 'date', 'score', 'heart'. Rename 'subject' to individual. Rename 'date' to time. Rename 'score' to outcome."
RENAMABLE = b"subject,date,score,heart\na,0,1,2\n"


def message(data, gap=None):
    with pytest.raises(ValueError) as error:
        impossible.check(impossible.read_csv(data), gap)
    return str(error.value)


def measurements(sizes, constant=None, empty=None, spaced=False):
    return HEADER + "".join(
        f"{person},{row * (10 ** index if spaced else 1)},{0 if person == constant else row},{'' if (person, row) == empty else row}\n"
        for index, (person, count) in enumerate(sizes.items()) for row in range(count)
    ).encode()


def test_missing_columns_and_renames():
    assert message(RENAMABLE) == MISSING
    assert message(b"time,outcome,heart\n0,1,2\n") == "Missing individual. Found 'time', 'outcome', 'heart'. Add the individual column."


def test_names_in_capitals():
    assert message(b"Subject_ID, Time,OUTCOME,heart\na,0,1,2\n") == (
        "Missing individual, time, outcome. Found 'Subject_ID', ' Time', 'OUTCOME', 'heart'. "
        "Rename 'Subject_ID' to individual. Rename ' Time' to time. Rename 'OUTCOME' to outcome.")


def test_row_numbers_are_not_a_signal():
    assert message(b",individual,time,outcome,heart\n0,a,0,1,2\n") == (
        "Column 1 has no name. Remove it if it holds row numbers, because every other column is tested as a signal. Otherwise give it a name.")


def test_no_signal():
    assert message(b"individual,time,outcome\na,0,1\n") == "Add a fourth column with the signal you want to test, such as heart rate."


def test_too_few_people():
    assert message(HEADER + b"a,0,1,2\nb,0,1,2\n") == (
        "The table has 2 people. It needs at least 6 because each person's signal is compared with strangers' signals. Add measurements from more people.")


def test_too_little_data():
    data = measurements(dict.fromkeys("abcdef", 50), empty=("f", 0))
    assert message(data) == (
        "At least 6 people need 50 complete rows each. Here 5 have that many. Fewer: 'f' (49). "
        "Rows left out because of empty cells: 1. Empty cells by column: 'heart' (1).")


def test_outcome_never_changes():
    data = measurements(dict.fromkeys("abcdef", 50), constant="a")
    assert message(data) == "Outcome never changes for 'a'. Use measurements where the outcome varies for at least 6 people."


@pytest.mark.parametrize(("body", "expected"), [
    (b"a,0,1,2\na,2026-12-25,1,2\n", "Column 'time' needs numbers. Row 3 has '2026-12-25'. Use a number, such as seconds or days since the start."),
    (b"a,0,1,fast\na,1,1,slow\n", "Column 'heart' needs numbers. Row 2 has 'fast'. Replace it with a number."),
    (b"a,0,1,2\n\na,1,1,fast\n", "Column 'heart' needs numbers. Row 4 has 'fast'. Replace it with a number."),
])
def test_text_in_numeric_column(body, expected):
    assert message(HEADER + body) == expected


def workbook():
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("xl/workbook.xml", "<workbook/>")
    return data.getvalue()


@pytest.mark.parametrize(("data", "expected"), [
    (workbook(), "This is an Excel file, not a CSV. Open the sheet and save it as CSV UTF-8."),
    (b"%PDF-1.7", "This is a PDF, not a CSV. Export the table from the PDF into a spreadsheet and save it as CSV UTF-8."),
    (b'[{"individual":"a"}]', "This is a JSON file, not a CSV. Import its table into a spreadsheet and export it as CSV UTF-8."),
    (b"\x89PNG\r\n\x1a\n", "This is an image, not a CSV. Put the measurements in a spreadsheet and save it as CSV UTF-8."),
    (b"PK\x03\x04", "This is a zip file, not a CSV. Unzip it and send the CSV inside."),
    (b"PAR1\x00PAR1", "This is a Parquet file, not a CSV. Open the table in a tool that reads Parquet and export it as CSV."),
])
def test_wrong_file_type(tmp_path, data, expected):
    path = tmp_path / "table.csv"
    path.write_bytes(data)
    assert message(path) == expected


@pytest.mark.parametrize("delimiter", [b";", b"\t"])
def test_other_delimiters(delimiter):
    assert message((HEADER + b"a,0,1,2\n").replace(b",", delimiter)) == (
        "This file separates columns with semicolons or tabs. Export it as a CSV with commas between columns.")


@pytest.mark.parametrize(("data", "expected"), [
    (b"", "The file is empty. Add a header and data rows, then save it as CSV UTF-8."),
    (HEADER, "The CSV has a header and no data rows. Add the measurements below the header and save it again."),
])
def test_empty_file_or_header_only(data, expected):
    assert message(data) == expected


def test_non_utf8():
    assert message(HEADER + b"\xe9,0,1,2\n") == (
        "This file is not UTF-8. Open it in your spreadsheet and save or download it as CSV UTF-8.")


def test_too_few_overlaps():
    data = measurements(dict.fromkeys("abcdef", 50), spaced=True)
    assert message(data, gap=0.5) == "Too few people overlap in time with a gap of 0.5. Give a larger gap to match points farther apart."


def test_post_check():
    from starlette.testclient import TestClient

    from cloud_run.app import app

    with TestClient(app) as web:
        reply = web.post("/check", content=RENAMABLE)
        assert reply.status_code == 400
        assert reply.json() == {"error": MISSING}


def test_local_mcp_tool(tmp_path):
    from mcp import ClientSession, StdioServerParameters, stdio_client

    path = tmp_path / "table.csv"
    path.write_bytes(RENAMABLE)

    async def call():
        async with stdio_client(StdioServerParameters(command=sys.executable, args=[str(HERE / "mcp_server.py")])) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await session.call_tool("check_claim", {"csv_path": str(path)})

    result = asyncio.run(call())
    assert json.loads(result.content[0].text) == {"error": MISSING}


@pytest.mark.parametrize("name", ["drift", "real"])
def test_example_unchanged(name):
    path = HERE / "examples" / f"{name}.csv"
    result = impossible.check(impossible.read_csv(path), pairs=True)
    assert result == json.loads(path.with_suffix(".json").read_text())
