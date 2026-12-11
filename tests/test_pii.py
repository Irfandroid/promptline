from promptline.pii import mask


def test_mask_removes_email_phone_and_nik():
    text = "Hubungi 081234567890 atau +6281234567890, email budi@example.com, NIK 3174012501900001."
    masked = mask(text)
    assert "081234567890" not in masked
    assert "+6281234567890" not in masked
    assert "budi@example.com" not in masked
    assert "3174012501900001" not in masked
    assert masked.count("[PHONE]") == 2
