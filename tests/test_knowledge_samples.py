"""Check the live sample pack and its answer key without depending on model output."""

import pytest

from tests.knowledge_samples import QUESTIONS, _CASES, _picture, samples
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments


@pytest.fixture(scope="module")
def documents():
    pytest.importorskip("PySide6.QtPdf")
    return samples()


def test_live_documents_are_distinct_reproducible_and_compact(documents):
    assert len(documents) == 14 and documents == samples() and documents.keys() == QUESTIONS.keys()
    assert sum(map(len, documents.values())) < 2 << 20
    assert len({value for _, correct, other in QUESTIONS.values() for value in (correct, other)}) == 28


@pytest.mark.parametrize("name", list(_CASES))
def test_live_mode_pairs(name, documents):
    from PySide6.QtGui import QImage

    question, correct, wrong_mode = QUESTIONS[name]
    rig, eco, boost = _CASES[name]
    assert rig in question and "ECO" in question
    assert correct == f"{eco} L/min" and wrong_mode == f"{boost} L/min"
    fragment, = iter_fragments(name, documents[name])
    assert not fragment["records"] and "999" not in fragment["text"]
    if name == "rotated.jpg":
        assert QImage.fromData(documents[name]).width() == 360
    if fragment["text"]:
        text = fragment["text"]
        assert rig in text and "L/min" in text
        assert text.index("ECO") < text.index(str(eco)) < text.index("BOOST") < text.index(str(boost))
        return

    # Distinguish genuine glyphs from a blank page or the opposite row, even after JPEG and scan resampling.
    view = QImage.fromData(fragment["image"])
    assert view.width() == 2 * view.height() > 0

    def pixels(image):
        gray = image.scaled(720, 360).convertToFormat(QImage.Format.Format_Grayscale8)
        return bytes(gray.constBits())

    actual = pixels(view)
    assert min(actual) < 64 and max(actual) > 192

    def difference(a, b):
        expected = pixels(_picture(rig, a, b, chart=name == "chart.png"))
        return sum(abs(p - q) for p, q in zip(actual, expected, strict=True))

    assert difference(eco, boost) < difference(boost, eco)
