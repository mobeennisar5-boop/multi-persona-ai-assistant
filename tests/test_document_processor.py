import pytest

import document_processor as dp


def test_chunks_have_the_right_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(400))
    chunks = dp.chunk_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= dp.CHUNK_SIZE for c in chunks)
    assert chunks[0][-50:] in text and chunks[1][:20] in chunks[0]


def test_txt_file_is_tagged_with_its_name():
    chunks = dp.process_file("notes.txt", b"Python is a programming language.")
    assert chunks == [{"text": "Python is a programming language.", "source": "notes.txt"}]


@pytest.mark.parametrize("name, data", [("photo.png", b"x"), ("empty.txt", b"   "), ("broken.pdf", b"not a pdf")])
def test_bad_files_give_a_clear_error(name, data):
    with pytest.raises(ValueError):
        dp.process_file(name, data)
