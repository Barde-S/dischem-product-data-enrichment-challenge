"""Frozen output of the upload 3 code (main before T12) on richer hand-made inputs.

The first golden test uses empty replies, no examples and no pack text. This one covers template
examples, pack text, real call A and call B replies and the pack path.
`rich_off.json` was produced by the src of the upload 3 commit 7d94627 (unchanged on main until the T12 merge), not by T12.
"""

import json
from pathlib import Path

from dischem.llm import FakeGenerator
from dischem.submission import serialise
from dischem.text_stage import text_rows

BASE = {k: "" for k in ("record_id", "category_group", "Product Name", "Short Description", "Product Description",
                        "Nutritional Information", "Specifications", "T_DEPARTMENT", "T_CATEGORY", "T_BMC", "T_BRAND",
                        "T_ARTICLE_CATEGORY", "T_WEIGHT_UNIT", "VOLUME", "T_VOLUME_UNIT")}
BASE["do_not_predict_fields"] = "[]"
BASE["Nutritional Information"] = "{}"


def rec(**kw):
    r = dict(BASE)
    r.update({k.replace("_", " ") if k in ("Product_Name", "Short_Description", "Product_Description",
                                           "Nutritional_Information") else k: v for k, v in kw.items()})
    return r


records = [
    rec(record_id="1001", Product_Name="Fruity Yoghurt Banana 450g", Short_Description="A smooth banana yoghurt for snacks.",
        Product_Description="A smooth yoghurt with fruity notes. It has a mild banana flavour.\n\nKey Features:\n• **Rich in calcium\n• No colourants*\n\nStorage: Keep refrigerated.",
        Nutritional_Information=json.dumps({"nutrients": {"Energy (kJ)": {"per_100g": "288", "per_serving": "337"}}, "serving_size": "117gram (g"}),
        Specifications="<table><tr><td>Colour</td><td>Pink</td></tr><tr><td>Size</td><td>25cm</td></tr><tr><td>Certifications</td><td>Halaal</td></tr></table>",
        T_CATEGORY="Baby Puree", T_BRAND="Purity", category_group="BABY FOOD"),
    rec(record_id="1002", Product_Name="Car Seat Deep Black 6.2kg", Product_Description="A high-back booster seat. Width 50cm and height 61cm. Weight: 6.2 kg.",
        T_CATEGORY="Car Seats", T_BRAND="Cybex", category_group="BABY HARDWARE"),
    rec(record_id="1003", Product_Name="Baby Oil 200ml", T_CATEGORY="Oil", T_BRAND="Peaches", category_group="BABY HYGIENE"),
    rec(record_id="1004", Product_Name="Educational Toy Corey", T_CATEGORY="Educational Toys", T_BRAND="John Deere"),
    rec(record_id="1005", Product_Name="Lip Balm Rose 4,8g", Short_Description="A buttery balm for lips and cheeks with SPF 30 sun protection for daily use.",
        Product_Description="Buildable colour from soft to intense. Gives 24-hour moisture.", T_CATEGORY="Lip Treatments", T_BRAND="Labello",
        do_not_predict_fields='["ingredient_information"]'),
]
tpl_in = [
    rec(record_id="9001", Product_Name="Candle Black Cherry 411g", Short_Description="A black cherry jar candle that burns for up to 150 hours in a classic jar.",
        Product_Description="A sweet fragrance of black cherries. Burns for 150 hours.", T_CATEGORY="Candles", T_BRAND="Prices"),
    rec(record_id="9002", Product_Name="Teether Avocado", T_CATEGORY="Teething Aids", T_BRAND="Nuby"),
]
tpl_out = [
    {"article_id": "9001", "short_description": "A black cherry jar candle.", "long_description": "Candle Black Cherry 411g is a jar candle that burns for up to 150 hours.",
     "variant_attributes": json.dumps({"shade": [], "flavour": [], "fragrance": ["Black Cherry"], "other": []}),
     "ingredient_information": "[]", "storage_instructions": "[]",
     "product_specifications": json.dumps({"pack_size": {"value": "411", "unit": "g"}, "application_area": [], "packaging_type": "Jar", "packaging_material": [], "other": [{"attribute": "model", "value": "Black Cherry"}]}),
     "weight": "{}", "dimensions": "{}", "nutritional_information": "{}"},
    {"article_id": "9002", "short_description": "A teether.", "long_description": "Teether Avocado is a teether.",
     "variant_attributes": "{}", "ingredient_information": "[]", "storage_instructions": "[]", "product_specifications": "{}",
     "weight": "{}", "dimensions": "{}", "nutritional_information": "{}"},
]
packs = {"1003": "PEACHES\nBaby Oil\nMoisturises and conditions skin.\nMild and gentle formula that locks in moisture.\n250ml"}


def reply(prompt, cap):
    user = prompt[-1]["content"]
    if "short_description" in prompt[0]["content"] or "long_description" in prompt[0]["content"]:
        rid = user.split("Record ID (metadata only): ")[1].split("\n")[0]
        name = {r["record_id"]: r["Product Name"] for r in records}[rid]
        return json.dumps({"short_description": f"{name} is a gentle product for everyday use at home with a smooth finish.",
                           "long_description": f"{name} is a product described in the record. It has a mild banana flavour and fruity notes. "
                                               "It is made for daily use and keeps its qualities over time in normal storage at home."})
    return "```json\n" + json.dumps({"ingredient_information": ["Milk", "Banana"], "variant_flavour": ["Banana", "fruity notes", "mild banana"],
                                     "variant_shade": ["soft to intense", "Rose"], "variant_fragrance": [], "variant_other": [],
                                     "storage_instructions": ["Keep refrigerated."], "packaging_type": "Pouch", "packaging_material": [],
                                     "application_area": ["Lips"], "other": [{"attribute": "certification", "value": "Halaal"}, {"attribute": "model", "value": "Deep Black"}],
                                     "pack_size": {"value": "450", "unit": "g"}, "weight": {"value": "6.2", "unit": "kg"},
                                     "dimensions": {"height": "61", "width": "50", "depth": "", "unit": "cm"}}) + "\n```"



def test_no_switches_reproduce_upload_three_on_rich_inputs():
    calls = []

    def logged(prompt, cap):
        calls.append({"cap": cap, "messages": prompt})
        return reply(prompt, cap)

    rows, stats = text_rows(records, list(zip(tpl_in, tpl_out)), FakeGenerator(logged), packs)
    for key in ("model", "call_a_stats", "call_b_stats", "text_fallbacks"):
        stats.pop(key, None)
    actual = json.dumps({"calls": calls, "rows": [serialise(r) for r in rows], "stats": stats},
                        ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    assert actual == (Path(__file__).parent / "golden/rich_off.json").read_text()
