"""Project notes: cutting, choosing and reading them."""

from stronghouse.core.project_docs import project_context, select_sections, split_sections
from stronghouse.services.project_notes import list_projects, load_sections

NOTES = """# Shop
Intro.

## Opening hours
Open Tuesday to Saturday.

## Deposits
A deposit is 50 pounds.

```sh
# not a heading
```
"""


def test_cut_at_headings_but_not_inside_code():
    headings = [s.heading for s in split_sections("a.md", NOTES)]
    assert headings == ["Shop", "Opening hours", "Deposits"]


def test_everything_is_sent_when_it_fits():
    sections = split_sections("a.md", NOTES)
    assert select_sections(sections, "anything", 10_000) == sections


def test_over_budget_keeps_what_matches_the_question():
    sections = split_sections("a.md", NOTES)
    chosen = select_sections(sections, "how much is the deposit?", 80)
    assert [s.heading for s in chosen] == ["Deposits"]
    assert "[a.md]" in project_context("shop", chosen)


def test_a_long_section_is_cut_up():
    assert all(len(s.text) <= 2000 for s in split_sections("a.md", "word line\n" * 1000))


def test_only_files_inside_a_named_project_are_read(tmp_path):
    root = tmp_path / "projects"
    (root / "shop" / "sub").mkdir(parents=True)
    (root / "shop" / "sub" / "a.md").write_text(NOTES)
    (tmp_path / "secret.md").write_text("# secret")
    (root / "shop" / "link.md").symlink_to(tmp_path / "secret.md")
    assert list_projects(root) == ["shop"]
    assert {s.file for s in load_sections(root, "shop")} == {"sub/a.md"}
    assert load_sections(root, "..") == [] and load_sections(root, "nope") == []
