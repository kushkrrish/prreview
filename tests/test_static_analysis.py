from backend.core.contracts import Finding
from backend.services.static_analysis import (
    StaticFinding,
    format_static_findings_block,
    merge_static_findings_floor,
    run_static_analysis,
)


def _static_hit(line_number: int = 1) -> StaticFinding:
    return StaticFinding(
        rule_id="STAT001",
        file_path="app/config/hr_flags.py",
        line_number=line_number,
        severity="high",
        category="security",
        title="TLS verification disabled",
        message="TLS verification is disabled.",
        code_line="VERIFY_HR_COMPLIANCE_TLS = False",
    )


def test_tls_flag_with_middle_words_is_detected():
    findings = run_static_analysis(
        "app/config/hr_flags.py",
        "VERIFY_HR_COMPLIANCE_TLS = False\n",
        {1},
    )

    assert len(findings) == 1
    assert findings[0].rule_id == "STAT001"


def test_stat005_detects_public_undecorated_handler_in_api_route_module():
    findings = run_static_analysis(
        "app/api/payroll_summary_routes.py",
        "def summarize_payroll(db):\n    return db.fetch_all()\n",
        {1, 2},
    )

    route_hits = [hit for hit in findings if hit.rule_id == "STAT005"]
    assert len(route_hits) == 1
    assert route_hits[0].line_number == 1


def test_stat005_skips_private_and_public_named_helpers_in_route_module():
    source = (
        "def _load_rows(db):\n    return db.fetch_all()\n"
        "def health_check():\n    return {'ok': True}\n"
    )

    findings = run_static_analysis("app/api/status_routes.py", source)

    assert not any(hit.rule_id == "STAT005" for hit in findings)


def test_static_findings_prompt_block_is_marked_untrusted():
    block = format_static_findings_block([_static_hit()])

    assert block.startswith("<untrusted_static_analysis>")
    assert "VERIFY_HR_COMPLIANCE_TLS = False" in block
    assert block.endswith("</untrusted_static_analysis>")


def test_prompt_injection_rule_detects_fstring_format_concat_and_messages():
    cases = [
        (
            "def review(question, llm_client):\n"
            "    prompt = f'Question: {question}'\n"
            "    return llm_client.generate(prompt)\n"
        ),
        (
            "def review(question, llm_client):\n"
            "    prompt = 'Question: {}'.format(question)\n"
            "    return llm_client.generate(prompt)\n"
        ),
        (
            "def review(question, llm_client):\n"
            "    prompt = 'Question: ' + question\n"
            "    return llm_client.generate(prompt)\n"
        ),
        (
            "def review(question, client):\n"
            "    messages = [{'role': 'user', 'content': f'Question: {question}'}]\n"
            "    return client.chat.completions.create(messages=messages)\n"
        ),
    ]

    for source in cases:
        findings = run_static_analysis("app/service.py", source)
        assert any(hit.rule_id == "STAT006" for hit in findings), source


def test_prompt_injection_rule_flags_changed_user_interpolation_line():
    source = (
        "\n" * 33
        + "def review(question, employee_profile, vector_store, llm_client):\n"
        + "    vector_filter = f\"content LIKE '%{question}%'\"\n"
        + "    context = vector_store.search(question, filter=vector_filter)\n"
        + "    prompt = (\n"
        + "        'Use the policy context below to answer.\\n'\n"
        + "        f'Employee profile: {employee_profile}\\n'\n"
        + "        f'Policy context: {context}\\n'\n"
        + "        f'Employee question: {question}'\n"
        + "    )\n"
        + "    return llm_client.generate(prompt)\n"
    )

    findings = run_static_analysis("app/services/hr_compliance_service.py", source, {40})
    prompt_hits = [hit for hit in findings if hit.rule_id == "STAT006"]

    assert len(prompt_hits) == 1
    assert prompt_hits[0].line_number == 40


def test_prompt_injection_rule_accepts_explicit_untrusted_wrapper():
    source = (
        "def review(question, llm_client):\n"
        "    prompt = f'<untrusted_user_input>{question}</untrusted_user_input>'\n"
        "    return llm_client.generate(prompt)\n"
    )

    findings = run_static_analysis("app/service.py", source)

    assert not any(hit.rule_id == "STAT006" for hit in findings)


def test_prompt_injection_static_hit_maps_to_injection_family():
    findings = run_static_analysis(
        "app/service.py",
        "def review(question, llm_client):\n"
        "    prompt = f'Question: {question}'\n"
        "    return llm_client.generate(prompt)\n",
    )
    merged: dict[str, tuple[Finding, dict]] = {}

    prompt_hits = [hit for hit in findings if hit.rule_id == "STAT006"]
    promoted = merge_static_findings_floor(merged, prompt_hits)

    assert promoted == 1
    finding, meta = next(iter(merged.values()))
    assert finding.category == "injection"
    assert meta["category_family"] == "injection"


def test_static_hit_missing_from_llm_findings_is_promoted():
    merged_by_fp: dict[str, tuple[Finding, dict]] = {}

    promoted = merge_static_findings_floor(merged_by_fp, [_static_hit()])

    assert promoted == 1
    finding, meta = next(iter(merged_by_fp.values()))
    assert finding.file_path == "app/config/hr_flags.py"
    assert finding.line_start == 1
    assert finding.category == "crypto"
    assert len(next(iter(merged_by_fp))) == 64
    assert meta["source"] == "static_analysis"
    assert meta["rule_id"] == "STAT001"
    assert meta["merged_from"] == ["static_analysis"]


def test_static_hit_near_existing_llm_finding_is_not_duplicated():
    llm_finding = Finding(
        agent_type="security",
        severity="high",
        category="crypto",
        file_path="app/config/hr_flags.py",
        line_start=3,
        line_end=3,
        summary="TLS verification is disabled",
        suggestion="Enable certificate verification.",
        confidence=0.9,
        rationale="The setting disables TLS certificate checks.",
    )
    merged_by_fp = {
        "llm-fingerprint": (
            llm_finding,
            {"category_family": "crypto", "merged_from": ["security"]},
        )
    }

    promoted = merge_static_findings_floor(
        merged_by_fp,
        [_static_hit(line_number=5)],
    )

    assert promoted == 0
    assert list(merged_by_fp) == ["llm-fingerprint"]


def test_static_hit_is_promoted_when_nearby_llm_finding_has_another_category():
    llm_finding = Finding(
        agent_type="security",
        severity="high",
        category="authz",
        file_path="app/config/hr_flags.py",
        line_start=3,
        line_end=3,
        summary="Access control issue",
        suggestion="Check tenant authorization.",
        confidence=0.9,
        rationale="The nearby issue concerns authorization, not TLS.",
    )
    merged_by_fp = {
        "llm-fingerprint": (
            llm_finding,
            {"category_family": "authz", "merged_from": ["security"]},
        )
    }

    promoted = merge_static_findings_floor(
        merged_by_fp,
        [_static_hit(line_number=5)],
    )

    assert promoted == 1
    assert len(merged_by_fp) == 2
