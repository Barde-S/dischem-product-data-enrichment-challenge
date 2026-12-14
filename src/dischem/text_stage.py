"""Rules plus two short text-only model calls for upload 2."""

from collections import Counter, defaultdict
from copy import deepcopy

from dischem.baseline import rules_row
from dischem.evidence import NAME_VARIANT_PER_SLOT, accept_name_variants
from dischem.extract import (
    _WARNING_WORDS,
    apply_structured,
    apply_text,
    cut_at_sentence_end,
    ground_sentences,
    parse_json,
    salvage_json,
    short_needs_rewrite,
    short_rewrite_failure,
    template_text,
    text_failure_reason,
)
from dischem.gate import normalise
from dischem.pack import has_description, pack_adds_text
from dischem.parse import usable
from dischem.post import POST_SWITCHES, apply_post
from dischem.prompts import (
    VARIANT_SLOTS,
    prompt_short,
    prompt_structured,
    prompt_text,
    prompt_variants,
    record_text,
    select_examples,
    variant_examples,
)
from dischem.schema import EMPTY, blocked_fields

# Keep the supplied short description when there is one; the model writes only the long one.
# Reason (template pairs, 2026-12-01): the reference short descriptions stay close to the input,
# while the model's rewrites were shorter and dropped facts (proxy token F1 0.50 rules, 0.45 model).
KEEP_INPUT_SHORT = True
# Call D replies are short JSON objects; the empty object alone is about 20 tokens.
VARIANT_CALL_TOKENS = 48
VARIANT_CAP3 = 3  # per-slot cap of call D values under the switch variant_name_cap3


def _snapshot(generator) -> dict:
    return {key: generator.stats.get(key, 0) for key in ("input_tokens", "output_tokens", "seconds")}


def _delta(before: dict, after: dict) -> dict:
    return {key: after[key] - before[key] for key in before}


def text_rows(
    records: list[dict], templates: list[tuple[dict, dict]], generator,
    pack_texts: dict[str, str] | None = None,
    switches: frozenset[str] = frozenset(),
    vocabulary: dict | None = None,
) -> tuple[list[dict], dict]:
    if "long_cut" in switches and switches & {"long_cap1000", "long_cap1200"}:
        # A cut and an extended acceptance limit are mutually exclusive. Check before call A.
        raise ValueError("long_cut and long_cap1000/long_cap1200 cannot both be on")
    pack_texts = pack_texts or {}
    rows = [rules_row(record, switches) for record in records]
    examples = [select_examples(record, templates) for record in records]
    prompts = [prompt_structured(record, chosen, row, pack_texts.get(str(record["record_id"]), ""), switches)
               for record, chosen, row in zip(records, examples, rows)]
    before_a = _snapshot(generator)
    replies = generator.generate(prompts, max_new_tokens=256)
    call_a_stats = _delta(before_a, _snapshot(generator))
    if len(replies) != len(records):
        raise ValueError("generator returned the wrong number of structured replies")
    raw_a = list(replies) if "save_replies" in switches else None
    stats = {
        "parse_failures": {"structured": 0, "text": 0},
        "kept": defaultdict(int),
        "dropped": defaultdict(int),
        "text_fallbacks": {key: 0 for key in ("parse", "short_length", "long_length", "numbers",
                                                    "repeat", "pack_template")},
        "ingredients_dropped_no_list": 0,
        "pack_sentences_dropped": 0,
        "records_with_pack_text": sum(bool(pack_texts.get(str(record["record_id"]))) for record in records),
    }
    if "salvage_json" in switches:
        stats["structured_salvaged"] = 0  # only with the switch, so the default summary is unchanged
    if switches & {"long_cut", "pack_repeat_keep", "other_more", "long_cap1000", "long_cap1200"}:
        stats["rescued"] = {"long_cut": 0, "pack_repeat_keep": 0, "long_cap1000": 0}
        if "long_cap1200" in switches:
            stats["rescued"]["long_cap1200"] = 0
    for index, (record, reply) in enumerate(zip(records, replies)):
        parsed = parse_json(reply)
        if parsed is None and "salvage_json" in switches:
            parsed = salvage_json(reply)
            stats["structured_salvaged"] += parsed is not None
        if parsed is None:
            stats["parse_failures"]["structured"] += 1
        rows[index], counts = apply_structured(
            rows[index],
            parsed,
            [record_text(record), pack_texts.get(str(record["record_id"]), "")],
            blocked_fields(record.get("do_not_predict_fields", "")),
            record, pack_texts.get(str(record["record_id"]), ""), switches,
        )
        for kind in ("kept", "dropped"):
            for field, count in counts[kind].items():
                stats[kind][field] += count
        pack = pack_texts.get(str(record["record_id"]), "")
        if pack and not has_description(record) and "ingredient" not in pack.casefold():
            # Front-of-pack images show no ingredient list (data facts part 2). In the T11 smoke run
            # the model read the flavour names on a pack as ingredients, so a record with no
            # description takes ingredients from its pack text only when the pack has a list.
            stats["ingredients_dropped_no_list"] += len(rows[index]["ingredient_information"])
            rows[index]["ingredient_information"] = deepcopy(EMPTY["ingredient_information"])
    described = [index for index, record in enumerate(records) if has_description(record)]
    pack_path = [index for index, record in enumerate(records)
                 if index not in described and pack_adds_text(record, pack_texts.get(str(record["record_id"]), ""))]
    call_b_indices = described + pack_path
    if raw_a is not None:
        saved_replies = [
            {"record_id": str(record["record_id"]), "call": "A", "pack_path": index in pack_path,
             "reply": reply}
            for index, (record, reply) in enumerate(zip(records, raw_a))
        ]
    else:
        saved_replies = None
    described_templates = [
        pair
        for pair in templates
        if has_description(pair[0])
    ]
    text_prompts = []
    for index in call_b_indices:
        record = records[index]
        blocked = blocked_fields(record.get("do_not_predict_fields", ""))
        facts = {
            key: deepcopy(value)
            for key, value in rows[index].items()
            if key not in blocked
            and key not in {"article_id", "short_description", "long_description"}
            and value != EMPTY.get(key)
        }
        # Call B shows example descriptions as they are. Templates with no input description have
        # reference text whose facts are in no supplied field, so they would teach invention;
        # draw call B examples only from templates that have a description.
        text_prompts.append(prompt_text(record, select_examples(record, described_templates), facts,
                                        pack_texts.get(str(record["record_id"]), ""),
                                        pack_path=index in pack_path, switches=switches,
                                        keeps_short=bool(rows[index]["short_description"]),
                                        long_floor=min(190, max(60, len(rows[index]["long_description"])))))
    before_b = _snapshot(generator)
    text_replies = generator.generate(text_prompts, max_new_tokens=320) if text_prompts else []
    call_b_stats = _delta(before_b, _snapshot(generator))
    if len(text_replies) != len(call_b_indices):
        raise ValueError("generator returned the wrong number of text replies")
    if saved_replies is not None:
        for index, reply in zip(call_b_indices, text_replies):
            record = records[index]
            pack_only = index in pack_path
            keeps_short = bool(rows[index]["short_description"])
            long_floor = min(190, max(60, len(rows[index]["long_description"])))
            saved_replies.append({"record_id": str(record["record_id"]), "call": "B",
                                  "pack_path": pack_only, "keeps_short": keeps_short,
                                  "long_floor": long_floor, "reply": reply})
    fallbacks = 0
    for index, reply in zip(call_b_indices, text_replies):
        parsed = parse_json(reply)
        if parsed is None:
            stats["parse_failures"]["text"] += 1
        supplied_short = rows[index]["short_description"]
        pack = pack_texts.get(str(records[index]["record_id"]), "")
        pack_only = index in pack_path
        if pack_only and isinstance(parsed, dict):
            # The pack path has little evidence, and the T11 smoke run showed general-knowledge
            # sentences ("Store in a cool, dry place."). Keep only sentences grounded in the
            # record and its pack text; the length limits and the number gate apply afterwards.
            parsed = dict(parsed)
            for key in ("short_description", "long_description"):
                if isinstance(parsed.get(key), str):
                    parsed[key], dropped = ground_sentences(parsed[key], [record_text(records[index]), pack])
                    stats["pack_sentences_dropped"] += dropped
        sources = [record_text(records[index]), pack]
        short_limits = (40, 280) if pack_only else (90, 280)
        check_short = not ("long_gate" in switches and not pack_only and supplied_short)
        lower_long = min(190, max(60, len(rows[index]["long_description"]))) if not check_short \
            else (90 if pack_only else 190)
        # With long_cap1000 the model's long text may be up to 1,000 characters, with no cut.
        # The prompts still ask for at most 760, so call B replies do not change.
        accepted_limit = 1200 if "long_cap1200" in switches else 1000 if "long_cap1000" in switches else 760
        long_limits = (lower_long, accepted_limit)
        reason = text_failure_reason(parsed, sources, short_limits, long_limits, check_short)
        rescued = ""
        if accepted_limit > 760 and not reason:
            if accepted_limit == 1200:
                prior_1000 = text_failure_reason(parsed, sources, short_limits, (lower_long, 1000), check_short)
                if prior_1000 == "long_length":
                    rescued = "long_cap1200"
                elif "long_cap1000" in switches and \
                        text_failure_reason(parsed, sources, short_limits, (lower_long, 760), check_short) == "long_length":
                    rescued = "long_cap1000"
            elif text_failure_reason(parsed, sources, short_limits, (lower_long, 760), check_short) == "long_length":
                rescued = "long_cap1000"
        if "long_cut" in switches and reason == "long_length" and isinstance(parsed, dict):
            # Cut the cleaned text, as the length check and job K17 measure it.
            long_text = parsed.get("long_description")
            long_text = usable(long_text) if isinstance(long_text, str) else ""
            if len(long_text) > long_limits[1]:
                cut = cut_at_sentence_end(long_text, long_limits[1])
                if cut and not _WARNING_WORDS.search(long_text[len(cut):]):
                    candidate = dict(parsed, long_description=cut)
                    if not text_failure_reason(candidate, sources, short_limits, long_limits, check_short):
                        parsed = candidate
                        reason = ""
                        rescued = "long_cut"
        if "pack_repeat_keep" in switches and pack_only and reason == "repeat" and isinstance(parsed, dict):
            short_text = parsed.get("short_description")
            long_text = parsed.get("long_description")
            short_text = short_text if isinstance(short_text, str) else ""
            long_text = long_text if isinstance(long_text, str) else ""
            if normalise(usable(short_text)) != normalise(usable(long_text)) and \
                    not text_failure_reason(parsed, sources, short_limits, long_limits, check_short=False):
                reason = ""
                rescued = "pack_repeat_keep"
        if reason:
            stats["text_fallbacks"][reason] += 1
        if rescued == "pack_repeat_keep":
            rows[index] = apply_text(rows[index], parsed, sources, short_limits=short_limits,
                                     long_limits=long_limits, check_short=False)
            rows[index]["short_description"] = usable(parsed["short_description"])
            # A blocked short stays empty; the pack-path template fallback below then blanks the
            # blocked fields itself.
            if "short_description" in blocked_fields(records[index].get("do_not_predict_fields", "")):
                rows[index]["short_description"] = ""
        else:
            rows[index] = apply_text(rows[index], parsed, sources, short_limits=short_limits,
                                     long_limits=long_limits, check_short=check_short)
        if rescued:
            stats["rescued"][rescued] += 1
        if pack_only and not (rows[index]["short_description"] and rows[index]["long_description"]):
            short, long = template_text(records[index], switches)
            blocked = blocked_fields(records[index].get("do_not_predict_fields", ""))
            rows[index]["short_description"] = "" if "short_description" in blocked else short
            rows[index]["long_description"] = "" if "long_description" in blocked else long
            fallbacks += 1
            stats["text_fallbacks"]["pack_template"] += 1
        if KEEP_INPUT_SHORT and not pack_only and supplied_short:
            rows[index]["short_description"] = supplied_short
    for index, record in enumerate(records):
        if index not in call_b_indices:
            short, long = template_text(record, switches)
            blocked = blocked_fields(record.get("do_not_predict_fields", ""))
            rows[index]["short_description"] = "" if "short_description" in blocked else short
            rows[index]["long_description"] = "" if "long_description" in blocked else long
    if "short_rewrite" in switches:
        # Call C, after call B, so the call A and call B prompts and replies stay as before.
        described_set = set(described)
        gated = [index for index in call_b_indices
                 if index in described_set and rows[index]["short_description"]
                 and usable(records[index].get("Short Description", ""))
                 and "short_description" not in blocked_fields(records[index].get("do_not_predict_fields", ""))
                 and short_needs_rewrite(rows[index]["short_description"])]
        rewrite_examples = [pair for pair in templates
                            if short_needs_rewrite(pair[0].get("Short Description", ""))
                            and usable(pair[1].get("short_description", ""))
                            and normalise(usable(pair[0].get("Short Description", "")))
                            != normalise(usable(pair[1].get("short_description", "")))]
        short_prompts = [prompt_short(records[index], rows[index]["short_description"],
                                      select_examples(records[index], rewrite_examples)) for index in gated]
        before_c = _snapshot(generator)
        short_replies = generator.generate(short_prompts, max_new_tokens=120) if short_prompts else []
        stats["call_c_stats"] = _delta(before_c, _snapshot(generator))
        if len(short_replies) != len(gated):
            raise ValueError("generator returned the wrong number of short rewrite replies")
        outcome: Counter = Counter()
        for index, reply in zip(gated, short_replies):
            if saved_replies is not None:
                saved_replies.append({"record_id": str(records[index]["record_id"]), "call": "C", "reply": reply})
            parsed = parse_json(reply)
            short = parsed.get("short_description") if isinstance(parsed, dict) else None
            short = usable(short) if isinstance(short, str) else ""
            reason = "parse" if not short else short_rewrite_failure(
                short, rows[index]["short_description"], records[index].get("Product Name", ""),
                rows[index]["long_description"])
            if reason:
                outcome[reason] += 1
                continue
            rows[index]["short_description"] = short
            outcome["accepted"] += 1
        stats["short_rewrite"] = {"gated": len(gated), **dict(sorted(outcome.items()))}
        stats["call_c"] = len(gated)
    if switches & POST_SWITCHES:
        # After both model calls, so the prompts are the same as without these switches.
        post_stats: Counter = Counter()
        for index, record in enumerate(records):
            rows[index] = apply_post(rows[index], record, pack_texts.get(str(record["record_id"]), ""),
                                     switches, vocabulary or {}, post_stats,
                                     raw_call_a_reply=replies[index],
                                     sources=[record_text(record), pack_texts.get(str(record["record_id"]), "")])
        stats["post"] = dict(sorted(post_stats.items()))
    if "variant_name_call" in switches:
        # Round G4: call D, after the post rules, so calls A to C and every post rule run as before.
        # It runs only where every variant slot is still empty and the field is not blocked.
        gated = [index for index, record in enumerate(records)
                 if "variant_attributes" not in blocked_fields(record.get("do_not_predict_fields", ""))
                 and not any(rows[index]["variant_attributes"].get(slot) for slot in VARIANT_SLOTS)]
        variant_prompts = [prompt_variants(records[index], variant_examples(
            templates, str(records[index].get("record_id", "")))) for index in gated]
        before_d = _snapshot(generator)
        variant_replies = generator.generate(variant_prompts, max_new_tokens=VARIANT_CALL_TOKENS) \
            if variant_prompts else []
        stats["call_d_stats"] = _delta(before_d, _snapshot(generator))
        if len(variant_replies) != len(gated):
            raise ValueError("generator returned the wrong number of variant replies")
        outcome = Counter()
        # U12 switches act only on accepted values, so the call D prompts and replies stay the same.
        per_slot = VARIANT_CAP3 if "variant_name_cap3" in switches else NAME_VARIANT_PER_SLOT
        for index, reply in zip(gated, variant_replies):
            if saved_replies is not None:
                saved_replies.append({"record_id": str(records[index]["record_id"]), "call": "D", "reply": reply})
            accepted, counts = accept_name_variants(parse_json(reply), records[index], per_slot=per_slot)
            if "variant_name_no_other" in switches and accepted["other"]:
                counts["dropped_other"] += len(accepted["other"])
                accepted["other"] = []
            outcome.update(counts)
            if any(accepted.values()):
                rows[index]["variant_attributes"] = accepted
                outcome["records_filled"] += 1
        stats["variant_name_call"] = {"gated": len(gated), **dict(sorted(outcome.items()))}
        stats["call_d"] = len(gated)
    stats["kept"] = dict(stats["kept"])
    stats["dropped"] = dict(stats["dropped"])
    stats["model"] = dict(generator.stats)
    stats["call_a"] = len(records)
    stats["call_b"] = len(call_b_indices)
    stats["call_b_pack_path"] = len(pack_path)
    stats["pack_path_fallbacks"] = fallbacks
    stats["call_a_stats"] = call_a_stats
    stats["call_b_stats"] = call_b_stats
    if saved_replies is not None:
        stats["_replies"] = saved_replies
    return rows, stats
