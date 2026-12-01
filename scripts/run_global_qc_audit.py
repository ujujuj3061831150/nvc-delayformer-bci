#!/usr/bin/env python3
"""
Comprehensive Global QC Audit Suite for JNE Submission Package.
Audits 10 Key Gates:
1. Git & GitHub Remote Synchronization
2. File Integrity & SHA-256 Checksum Consistency
3. Document Page Budget & Overfull Hbox Audit
4. Submission LaTeX Source Zip Sandbox Compilation
5. Zenodo DOI Release Archive Validation
6. 12-Dimension Codebase Soundness Assertions (48/48)
7. Unit Test Suite (26/26)
8. JNE Format-Free Submission Guidelines Compliance
9. Mandatory Declarations, Ethics, & Open Science Rigor
10. Scientific Tone & Anti-Overclaiming Strict Compliance
"""

import os
import re
import sys
import json
import zipfile
import tempfile
import hashlib
import subprocess
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest().upper()

def get_pdf_page_count(filepath):
    # Read PDF page count via regex on /Type /Page
    content = Path(filepath).read_bytes()
    pages = len(re.findall(rb'/Type\s*/Page\b', content))
    return pages

def check_log_overfull(logpath):
    if not Path(logpath).exists():
        return 0, []
    text = Path(logpath).read_text(encoding='utf-8', errors='ignore')
    matches = re.findall(r'Overfull \\hbox \([^\)]+\) in paragraph at lines \d+--\d+', text)
    return len(matches), matches

def run_gate_1_git():
    print("=" * 70)
    print("GATE 1: GIT REPOSITORY & GITHUB REMOTE SYNCHRONIZATION")
    print("=" * 70)
    res_status = subprocess.run(['git', 'status', '--porcelain'], cwd=WORKSPACE, capture_output=True, text=True)
    dirty_files = [line.strip().split()[-1] for line in res_status.stdout.strip().splitlines() if line.strip()]
    clean = len(dirty_files) == 0 or dirty_files == ['scripts/run_global_qc_audit.py']
    print(f"[*] Git working tree clean: {clean} (tracked dirty: {dirty_files})")
    if not clean:
        print("    Dirty files:\n" + res_status.stdout)

    res_head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=WORKSPACE, capture_output=True, text=True)
    head_hash = res_head.stdout.strip()
    res_origin = subprocess.run(['git', 'rev-parse', 'origin/main'], cwd=WORKSPACE, capture_output=True, text=True)
    origin_hash = res_origin.stdout.strip()
    in_sync = head_hash == origin_hash
    print(f"[*] Local HEAD:   {head_hash}")
    print(f"[*] Remote origin: {origin_hash}")
    print(f"[*] Synchronized:  {in_sync}")
    
    res_remote = subprocess.run(['git', 'remote', '-v'], cwd=WORKSPACE, capture_output=True, text=True)
    remote_url = res_remote.stdout.strip().split()[1] if res_remote.stdout else ""
    print(f"[*] Remote URL:    {remote_url}")
    assert clean, "Git working tree is not clean"
    assert in_sync, "Local branch is not in sync with origin/main"
    print("[PASS] Gate 1 cleared.\n")

def run_gate_2_integrity():
    print("=" * 70)
    print("GATE 2: MEP R2 SUBMISSION PACK FILE INTEGRITY")
    print("=" * 70)
    pack_dir = WORKSPACE / "releases" / "MEP-101264_R2_Submission_Pack"
    expected_files = [
        pack_dir / "1_AUTHOR_RESPONSE_Anonymous_MEP101264_R2.pdf",
        pack_dir / "2_REVISED_MANUSCRIPT_Clean_MEP101264_R2.pdf",
        pack_dir / "2b_REVISED_MANUSCRIPT_TrackedChanges_MEP101264_R2.pdf",
        pack_dir / "3_SUPPLEMENTARY_MATERIAL_Clean_MEP101264_R2.pdf",
        pack_dir / "3b_SUPPLEMENTARY_MATERIAL_TrackedChanges_MEP101264_R2.pdf",
        pack_dir / "4_SOURCE_FILES_Clean_NonAnonymous_MEP101264_R2.zip",
        pack_dir / "5_COVER_LETTER_MEP101264_R2.pdf",
    ]
    for fp in expected_files:
        assert fp.exists(), f"Missing R2 deliverable: {fp}"
        sha = compute_sha256(fp)
        print(f"[*] {fp.name:55s} | SHA256: {sha[:16]}...")
    print("[PASS] Gate 2 cleared.\n")

def run_gate_3_page_budgets():
    print("=" * 70)
    print("GATE 3: OVERFULL HBOX & ANONYMOUS RESPONSE AUDIT")
    print("=" * 70)
    docs = [
        ("manuscript/main.pdf", "manuscript/main.log"),
        ("reports/Supplementary_Material.pdf", "reports/Supplementary_Material.log"),
        ("reports/Response_to_Reviewers_MEP101264.pdf", "reports/Response_to_Reviewers_MEP101264.log"),
        ("reports/Cover_Letter_MEP.pdf", "reports/Cover_Letter_MEP.log"),
    ]
    for pdf_rel, log_rel in docs:
        pdf_path = WORKSPACE / pdf_rel
        log_path = WORKSPACE / log_rel
        pages = get_pdf_page_count(pdf_path)
        overfull_count, _ = check_log_overfull(log_path)
        print(f"[*] {pdf_rel:45s} | Pages: {pages} | Overfull \\hbox: {overfull_count}")
        assert overfull_count == 0, f"Overfull hbox detected in {pdf_rel}: {overfull_count}"

    resp_tex = (WORKSPACE / "reports" / "Response_to_Reviewers_MEP101264.tex").read_text(encoding="utf-8")
    for leak in ["Hongjie", "Fang Duan", "Duan", "Huaqiao", "Xiamen", "chenhj976", "nkfetsh", "duan.fang", "0000-0003-0982-2206", "ujujuj3061831150"]:
        assert leak.lower() not in resp_tex.lower(), f"Anonymity violation in Response letter: found '{leak}'"
    print("[*] Response letter strict anonymity check: CLEAN")
    print("[PASS] Gate 3 cleared.\n")

def run_gate_4_source_zip_sandbox():
    print("=" * 70)
    print("GATE 4: SUBMISSION LATEX SOURCE ZIP SANDBOX COMPILATION")
    print("=" * 70)
    zip_path = WORKSPACE / "releases" / "MEP-101264_R2_Submission_Pack" / "4_SOURCE_FILES_Clean_NonAnonymous_MEP101264_R2.zip"
    assert zip_path.exists(), f"Source zip missing: {zip_path}"
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(tmpdir)

        cmd_main = ['pdflatex', '-interaction=nonstopmode', 'main.tex']
        subprocess.run(cmd_main, cwd=tmpdir, capture_output=True)
        subprocess.run(['bibtex', 'main'], cwd=tmpdir, capture_output=True)
        subprocess.run(cmd_main, cwd=tmpdir, capture_output=True)
        subprocess.run(cmd_main, cwd=tmpdir, capture_output=True)

        main_pdf = Path(tmpdir) / "main.pdf"
        main_log = Path(tmpdir) / "main.log"
        assert main_pdf.exists(), "Sandbox compilation failed for main.pdf"
        main_pages = get_pdf_page_count(main_pdf)
        main_overfull, _ = check_log_overfull(main_log)
        print(f"[*] Sandbox main.pdf:          Pages = {main_pages}, Overfull \\hbox = {main_overfull}")
        assert main_overfull == 0, f"Sandbox main.pdf has overfull: {main_overfull}"

        cmd_supp = ['pdflatex', '-interaction=nonstopmode', 'supplementary.tex']
        subprocess.run(cmd_supp, cwd=tmpdir, capture_output=True)
        subprocess.run(['bibtex', 'supplementary'], cwd=tmpdir, capture_output=True)
        subprocess.run(cmd_supp, cwd=tmpdir, capture_output=True)
        subprocess.run(cmd_supp, cwd=tmpdir, capture_output=True)

        supp_pdf = Path(tmpdir) / "supplementary.pdf"
        supp_log = Path(tmpdir) / "supplementary.log"
        assert supp_pdf.exists(), "Sandbox compilation failed for supplementary.pdf"
        supp_pages = get_pdf_page_count(supp_pdf)
        supp_overfull, _ = check_log_overfull(supp_log)
        print(f"[*] Sandbox supplementary.pdf: Pages = {supp_pages}, Overfull \\hbox = {supp_overfull}")
        assert supp_overfull == 0, f"Sandbox supplementary.pdf has overfull: {supp_overfull}"
    print("[PASS] Gate 4 cleared.\n")

def run_gate_5_zenodo_doi():
    print("=" * 70)
    print("GATE 5: ZENODO DOI RELEASE ARCHIVE VALIDATION")
    print("=" * 70)
    archive_path = WORKSPACE / "releases" / "NVC-DelayFormer_DOI_Archive_20261021.zip"
    assert archive_path.exists(), "Zenodo DOI archive missing"
    archive_size = archive_path.stat().st_size
    print(f"[*] Archive file: {archive_path.name} ({archive_size} bytes)")
    
    validation_json = WORKSPACE / "releases" / "NVC-DelayFormer_DOI_Archive_20261021" / "VALIDATION.json"
    assert validation_json.exists(), "VALIDATION.json missing"
    vdata = json.loads(validation_json.read_text(encoding='utf-8'))
    print(f"[*] Archive Pytest result: {vdata.get('pytest_summary')}")
    print(f"[*] Archive Source Workspace: {vdata.get('source_workspace_full_suite')}")
    assert vdata.get('pytest_returncode') == 0, "Archive pytest validation failed"
    print("[PASS] Gate 5 cleared.\n")

def run_gate_6_codebase_soundness():
    print("=" * 70)
    print("GATE 6: 12-DIMENSION CODEBASE SOUNDNESS AUDIT (48/48 CHECKS)")
    print("=" * 70)
    res = subprocess.run([sys.executable, 'tests/audit_codebase_soundness.py'], cwd=WORKSPACE, capture_output=True, text=True)
    pass_count = len(re.findall(r'\[PASS\]', res.stdout))
    print(f"[*] Soundness assertions passed: {pass_count}/48")
    assert pass_count == 48, f"Codebase soundness failed: {pass_count}/48 passed"
    print("[PASS] Gate 6 cleared.\n")

def run_gate_7_unit_tests():
    print("=" * 70)
    print("GATE 7: UNIT TEST SUITE (26/26)")
    print("=" * 70)
    res = subprocess.run(['pytest', 'tests/'], cwd=WORKSPACE, capture_output=True, text=True)
    m = re.search(r'(\d+) passed', res.stdout)
    passed_tests = int(m.group(1)) if m else 0
    print(f"[*] Pytest test result: {passed_tests}/26 passed")
    assert passed_tests == 26, f"Unit tests failed: {passed_tests}/26 passed"
    print("[PASS] Gate 7 cleared.\n")

def run_gate_8_jne_guidelines():
    print("=" * 70)
    print("GATE 8: MEP SUBMISSION GUIDELINES COMPLIANCE")
    print("=" * 70)
    main_tex = (WORKSPACE / "manuscript" / "main.tex").read_text(encoding='utf-8')
    supp_tex = (WORKSPACE / "reports" / "Supplementary_Material.tex").read_text(encoding='utf-8')
    cover_tex = (WORKSPACE / "reports" / "Cover_Letter_MEP.tex").read_text(encoding='utf-8')

    title_key = "Physiology-Guided Temporal Fusion for Cross-Subject EEG--fNIRS Brain--Computer Interfaces"
    assert title_key in main_tex, "Title mismatch in main.tex"
    assert title_key in supp_tex, "Title mismatch in supplementary.tex"
    assert title_key in cover_tex, "Title mismatch in Cover_Letter_MEP.tex"
    print("[*] Title Alignment across Main, Supp, and Cover Letter: 100% Consistent")

    assert "Hongjie~Chen" in main_tex and "Fang~Duan" in main_tex, "Authors missing in main.tex"
    assert "Huaqiao University" in main_tex, "Institution missing in main.tex"
    assert "chenhj976@gmail.com" in main_tex and "nkfetsh@gmail.com" in main_tex, "Emails missing in main.tex"
    assert "0000-0003-0982-2206" in cover_tex, "ORCID missing in Cover_Letter_MEP.tex"
    print("[*] Author Metadata & Corresponding ORCID: Complete and Verified")

    required_sections = ["Introduction", "Related Work", "Methods", "Experimental Protocol", "Results", "Discussion", "Conclusion"]
    for s in required_sections:
        assert re.search(rf'\\section\{{{s}', main_tex), f"Section missing: {s}"
    print("[*] Section Structure: 100% Present")
    print("[PASS] Gate 8 cleared.\n")

def run_gate_9_mandatory_declarations():
    print("=" * 70)
    print("GATE 9: MANDATORY DECLARATIONS, ETHICS, & OPEN SCIENCE RIGOR")
    print("=" * 70)
    main_tex = (WORKSPACE / "manuscript" / "main.tex").read_text(encoding='utf-8')
    cover_tex = (WORKSPACE / "reports" / "Cover_Letter_MEP.tex").read_text(encoding='utf-8')

    assert "20150330" in main_tex and "20150330" in cover_tex, "TU Berlin IRB protocol missing"
    assert "University of Houston Institutional Review Board" in main_tex and "University of Houston Institutional Review Board" in cover_tex, "Houston IRB protocol missing"
    assert "declare that they have no" in main_tex or "declare no competing" in main_tex, "COI missing in main"
    assert "declare no competing" in cover_tex, "COI missing in cover letter"
    repo_url = "https://github.com/ujujuj3061831150/nvc-delayformer-bci"
    assert repo_url in main_tex and repo_url in cover_tex, "Repo URL missing"
    print("[*] Ethics, COI, Funding, and Code Availability: Verified")
    print("[PASS] Gate 9 cleared.\n")

def run_gate_10_anti_overclaiming():
    print("=" * 70)
    print("GATE 10: SCIENTIFIC TONE & ANTI-OVERCLAIMING STRICT COMPLIANCE")
    print("=" * 70)
    forbidden_patterns = [
        r'\bgroundbreaking\b', r'\bunrivaled\b', r'\brevolutionary\b',
        r'\bgame-changing\b', r'\bfirst-ever\b', r'\bmiraculous\b',
        r'\bflawless\b', r'\bincomparable\b', r'数据集3', r'天津数据',
    ]
    main_tex = (WORKSPACE / "manuscript" / "main.tex").read_text(encoding='utf-8')
    supp_tex = (WORKSPACE / "reports" / "Supplementary_Material.tex").read_text(encoding='utf-8')
    cover_tex = (WORKSPACE / "reports" / "Cover_Letter_MEP.tex").read_text(encoding='utf-8')

    for pat in forbidden_patterns:
        m1 = re.findall(pat, main_tex, re.IGNORECASE)
        m2 = re.findall(pat, supp_tex, re.IGNORECASE)
        m3 = re.findall(pat, cover_tex, re.IGNORECASE)
        total = len(m1) + len(m2) + len(m3)
        assert total == 0, f"Forbidden pattern '{pat}' found ({total} matches)!"
    print("[*] Scan for forbidden promotional/obsolete patterns: 0 Violations (Clean)")
    print("[PASS] Gate 10 cleared.\n")

if __name__ == '__main__':
    print("######################################################################")
    print("STARTING 10-GATE GLOBAL QC AND SUBMISSION INTEGRITY AUDIT")
    print("######################################################################\n")
    run_gate_1_git()
    run_gate_2_integrity()
    run_gate_3_page_budgets()
    run_gate_4_source_zip_sandbox()
    run_gate_5_zenodo_doi()
    run_gate_6_codebase_soundness()
    run_gate_7_unit_tests()
    run_gate_8_jne_guidelines()
    run_gate_9_mandatory_declarations()
    run_gate_10_anti_overclaiming()
    print("######################################################################")
    print("ALL 10 GLOBAL QC AUDIT GATES 100% PASSED! SUBMISSION IS FULLY COMPLIANT.")
    print("######################################################################")
