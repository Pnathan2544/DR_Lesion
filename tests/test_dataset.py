from pathlib import Path

from dr_synthesis.dataset import parse_xml


def test_parse_xml_deduplicates_identical_objects(tmp_path: Path) -> None:
    xml = """<annotation><size><width>100</width><height>80</height></size>
    <object><name>ma</name><bndbox><xmin>10</xmin><ymin>11</ymin><xmax>14</xmax><ymax>15</ymax></bndbox></object>
    <object><name>ma</name><bndbox><xmin>10</xmin><ymin>11</ymin><xmax>14</xmax><ymax>15</ymax></bndbox></object>
    </annotation>"""
    path = tmp_path / "sample.xml"
    path.write_text(xml, encoding="utf-8")
    width, height, boxes = parse_xml(path)
    assert (width, height) == (100, 80)
    assert boxes["MA"] == [(10, 11, 14, 15)]
