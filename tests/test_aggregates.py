from promptline.aggregates import latest_sales_path, load_sales, summarize

ROWS = load_sales(latest_sales_path())


def test_outlet_totals_exclude_void_rows():
    summary = summarize(ROWS, "Kelapa Dua", "2026-12-10")
    assert summary["sales_total"] == 385000
    assert summary["orders"] == 3
    assert summary["units"] == 8
    assert summary["discount_total"] == 20000
    assert summary["void_orders"] == 1


def test_all_outlets_and_top_items():
    summary = summarize(ROWS, "all", "2026-12-10")
    assert summary["sales_total"] == 790000
    assert summary["orders"] == 7
    assert summary["top_items"][0] == {"item": "Martabak Telur Daging Ayam", "qty": 5, "revenue": 235000}


def test_date_filter_excludes_other_days():
    summary = summarize(ROWS, "BSD", "2026-12-09")
    assert summary["sales_total"] == 50000
    assert summary["orders"] == 1


def test_low_stock_only_reports_selected_outlet():
    summary = summarize(ROWS, "Kelapa Dua", "2026-12-10")
    items = {row["item"] for row in summary["low_stock"]}
    assert items == {"Keju Mozzarella", "Susu"}
