"""Tests for the image list of Stage 2 (no GPU needed). Ids and files are made up."""

import pandas as pd
import pytest

from dischem.vision import image_jobs


def setup(tmp_path, names):
    images = tmp_path / "product_images" / "images"
    images.mkdir(parents=True)
    for name in ("img_000001.jpg", "img_000002.jpg", "img_000003.jpg"):
        (images / name).write_bytes(b"x")
    (tmp_path / "Test_Masked.csv").write_text(
        "﻿record_id,Product Name\n0007,A\n0003,B\n0009,C\n", encoding="utf-8"
    )
    pd.DataFrame({"record_id": [r for r, _ in names], "img_filename": [n for _, n in names]}).to_excel(
        tmp_path / "image_mapping.xlsx", index=False
    )
    return tmp_path


def test_jobs_skip_blank_names_and_keep_a_fixed_order(tmp_path):
    data = setup(
        tmp_path,
        [
            ("0007", "images/img_000002.jpg"),
            ("0003", "images/img_000003.jpg"),
            ("0007", "images/img_000001.jpg"),
            ("0009", None),
            ("5555", "images/img_000001.jpg"),
        ],
    )
    jobs = image_jobs(data, "test")
    assert [(r, p.name) for r, p in jobs] == [
        ("0003", "img_000003.jpg"),
        ("0007", "img_000001.jpg"),
        ("0007", "img_000002.jpg"),
    ]  # 0009 has no image; 5555 is not a Test record
    assert [(r, p.name) for r, p in image_jobs(data, "test", limit=1)] == [
        ("0007", "img_000001.jpg"),
        ("0007", "img_000002.jpg"),
    ]


def test_missing_image_file_stops_the_run(tmp_path):
    data = setup(tmp_path, [("0007", "images/img_009999.jpg")])
    with pytest.raises(SystemExit, match="not on disk"):
        image_jobs(data, "test")


def test_scoped_first_image_is_filename_order(tmp_path):
    data = setup(tmp_path, [
        ("0007", "images/img_000002.jpg"),
        ("0003", "images/img_000003.jpg"),
        ("0007", "images/img_000001.jpg"),
    ])
    jobs = image_jobs(data, "test", record_ids={"0007", "0003"}, first_only={"0007"})
    assert [(r, p.name) for r, p in jobs] == [
        ("0003", "img_000003.jpg"), ("0007", "img_000001.jpg")
    ]
