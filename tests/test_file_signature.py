from utils.molecule_io import file_signature


def test_signature_is_deterministic():
    a = b"hello world"
    assert file_signature(a) == file_signature(a)


def test_signature_changes_with_content():
    assert file_signature(b"a") != file_signature(b"b")


def test_signature_only_hashes_first_64kb():
    # Same first 64KB, different tail → same signature
    head = b"x" * 65536
    assert file_signature(head + b"tail1") == file_signature(head + b"tail2")
