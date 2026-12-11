from promptline.retrieval import BM25Index, find_evidence, format_passages, tokenize


def test_tokenize_drops_stopwords_and_maps_domain_synonyms():
    assert "yang" not in tokenize("stok yang tersisa")
    assert "simpan" in tokenize("martabak disimpan")


def test_refund_query_ranks_refund_section():
    evidence = find_evidence("Refund pesanan 200 ribu bisa dilakukan kasir?")
    assert evidence.sufficient
    assert evidence.passages[0].id == "SOP-REF-01#batas-refund-kasir"


def test_privacy_query_ranks_privacy_section():
    evidence = find_evidence("Data pelanggan boleh dibagikan ke vendor?")
    assert evidence.passages[0].id == "SOP-PRIV-01#larangan-berbagi-data"


def test_unrelated_query_is_rejected():
    evidence = find_evidence("Berapa gaji karyawan?")
    assert not evidence.sufficient
    assert evidence.passages == []


def test_passages_include_citation_ids():
    evidence = find_evidence("Promo GoFood bisa digabung dengan diskon outlet?")
    text = format_passages(evidence.passages)
    assert "[SOP-PROMO-01#promo-platform]" in text
