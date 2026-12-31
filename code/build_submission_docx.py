"""
Build Submission-Ready Word (.docx) Manuscript & Supplementary Information
Target Journal: npj Parkinson's Disease (Nature Portfolio)
- Parses finalized ../manuscript_draft.md cleanly (converts all LaTeX math & markdown to native Word runs)
- Formats academic 3-line tables (Tables 1-2) with zero vertical borders
- Embeds all 5 publication-grade 300 DPI Main Figures (Fig 1-5) with Nature Portfolio legends
- Builds separate Supplementary Information .docx with Supplementary Figures S1-S5
"""
import os, re, hashlib
from pathlib import Path
import pandas as pd
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

BASE_DIR = Path(__file__).resolve().parent
PKG = BASE_DIR.parent
MD_PATH = PKG / "manuscript_draft.md"
FIG_DIR = PKG / "figures"
QC_DIR = PKG / "qc"
OUT_MAIN = PKG / "Manuscript_npj_Parkinsons_Disease_Submission.docx"
OUT_SUPP = PKG / "Supplementary_Information_npj_Parkinsons_Disease.docx"


def clean_latex_to_unicode(s: str) -> str:
    """Convert inline LaTeX expressions to crisp publication Unicode."""
    # Unwrap $...$ math spans and convert LaTeX commands inside
    def repl_math(m):
        expr = m.group(1)
        expr = re.sub(r"\\text\{([^}]*)\}", r"\1", expr)
        # Convert superscripts & subscripts (e.g. 10^{-17} -> 10⁻¹⁷, b_0 -> b₀)
        sup_map = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")
        sub_map = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
        expr = re.sub(r"\^\{([^}]+)\}", lambda mm: mm.group(1).translate(sup_map), expr)
        expr = re.sub(r"\^([0-9\-+])", lambda mm: mm.group(1).translate(sup_map), expr)
        expr = re.sub(r"_\{([0-9]+)\}", lambda mm: mm.group(1).translate(sub_map), expr)
        expr = re.sub(r"_([0-9])", lambda mm: mm.group(1).translate(sub_map), expr)
        # Longest-first replacement order so \leftrightarrow is replaced BEFORE \le!
        reps = [
            (r"\leftrightarrow", "↔"), (r"\times", "×"), (r"\Delta", "Δ"),
            (r"\partial", "∂"), (r"\sigma", "σ"),
            (r"\alpha", "α"), (r"\beta", "β"), (r"\rho", "ρ"),
            (r"\pm", "±"), (r"\ge", "≥"), (r"\le", "≤"),
            (r"\to", "→"), (r"\mu", "μ"),
            (r"\log", "log"), (r"\det", "det"),
            (r"\%", "%"), (r"\,", " "), (r"\;", " "), (r"\ ", " "),
        ]
        for a, b in reps:
            expr = expr.replace(a, b)
        expr = re.sub(r"_\{([^}]+)\}", r"_\1", expr)
        # Minus sign
        expr = re.sub(r"(?<!\w)-(?=\d|\.)", "−", expr)
        return expr

    s = re.sub(r"\$([^$]+)\$", repl_math, s)
    # Remove backticks around code identifiers in prose
    s = s.replace("`", "")
    return s


def add_formatted_runs(p, text: str, font_name="Times New Roman", font_size=11, base_color=RGBColor(20, 20, 20)):
    """Parse **bold**, *italic*, and numbered citations [1] / [1–3] / [1,2] into native Word runs."""
    text = clean_latex_to_unicode(text)
    # Tokenize **bold**, *italic*, and numeric citation brackets [1], [1–3], [1,4,5]
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|\[[0-9,\u2013\- ]+\])")
    for part in pattern.split(text):
        if not part:
            continue
        bold = False
        italic = False
        superscript = False
        if part.startswith("**") and part.endswith("**"):
            bold = True
            content = part[2:-2]
        elif part.startswith("*") and part.endswith("*"):
            italic = True
            content = part[1:-1]
        elif part.startswith("[") and part.endswith("]") and re.match(r"^\[[0-9,\u2013\- ]+\]$", part):
            superscript = True
            content = part[1:-1]
        else:
            content = part
        run = p.add_run(content)
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.color.rgb = base_color
        run.bold = bold
        run.italic = italic
        run.font.superscript = superscript


def set_cell_border(cell, **kwargs):
    """Set OOXML borders on a table cell (top, bottom, left, right)."""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "left", "bottom", "right"):
        if edge in kwargs:
            edge_data = kwargs[edge]
            tag = f"w:{edge}"
            element = tcBorders.find(qn(tag))
            if element is None:
                element = OxmlElement(tag)
                tcBorders.append(element)
            for key in ("val", "sz", "space", "color"):
                if key in edge_data:
                    element.set(qn(f"w:{key}"), str(edge_data[key]))


def add_three_line_table(doc, headers, rows, caption_text, footnote_text=None):
    """Add an academic Nature Portfolio three-line table."""
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(10)
    cap.paragraph_format.space_after = Pt(4)
    cap.paragraph_format.line_spacing = 1.15
    cap.paragraph_format.keep_with_next = True
    add_formatted_runs(cap, f"**{caption_text}**", font_size=10.5)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = True

    # Clear all default borders
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)

    # Header row
    hdr_cells = tbl.rows[0].cells
    for j, htxt in enumerate(headers):
        c = hdr_cells[j]
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        add_formatted_runs(p, f"**{htxt}**", font_size=9.5)
        set_cell_border(c, top={"val": "single", "sz": "12", "color": "000000"},
                        bottom={"val": "single", "sz": "6", "color": "000000"})

    # Data rows
    for i, rvals in enumerate(rows):
        rcells = tbl.rows[i + 1].cells
        is_last = (i == len(rows) - 1)
        for j, val in enumerate(rvals):
            c = rcells[j]
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            add_formatted_runs(p, val, font_size=9.5)
            if is_last:
                set_cell_border(c, bottom={"val": "single", "sz": "12", "color": "000000"})

    if footnote_text:
        fn = doc.add_paragraph()
        fn.paragraph_format.space_before = Pt(3)
        fn.paragraph_format.space_after = Pt(10)
        fn.paragraph_format.line_spacing = 1.15
        add_formatted_runs(fn, footnote_text, font_size=9.0, base_color=RGBColor(70, 70, 70))


def add_page_number_footer(section, running_head: str):
    # Header
    hdr = section.header
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = hp.add_run(running_head)
    r.font.name = "Times New Roman"
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(100, 100, 100)
    # Footer with PAGE field
    ftr = section.footer
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run("Page ")
    r1.font.name = "Times New Roman"; r1.font.size = Pt(9)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    fp._p.append(fld)


def setup_doc(running_head: str) -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)
    sec.different_first_page_header_footer = True
    add_page_number_footer(sec, running_head)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    return doc


def parse_manuscript_sections(md_text: str):
    lines = md_text.splitlines()
    title = ""
    sections = {}
    cur_sec = None
    buf = []
    for line in lines:
        if line.startswith("# ") and not title:
            title = line[2:].strip()
            continue
        if line.startswith("## "):
            if cur_sec is not None:
                sections[cur_sec] = "\n".join(buf).strip()
            cur_sec = line[3:].strip()
            buf = []
        else:
            if cur_sec is not None:
                buf.append(line)
    if cur_sec is not None:
        sections[cur_sec] = "\n".join(buf).strip()
    return title, sections


def render_markdown_block(doc, md_block: str):
    """Render paragraphs, ### subheadings, and numbered/bulleted lists into Word."""
    lines = md_block.splitlines()
    para_buf = []

    def flush_para():
        if not para_buf:
            return
        txt = " ".join(x.strip() for x in para_buf).strip()
        para_buf.clear()
        if not txt or txt == "---":
            return
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(6)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_formatted_runs(p, txt, font_size=11)

    for line in lines:
        s = line.strip()
        if not s or s == "---":
            flush_para()
            continue
        if s.startswith("### "):
            flush_para()
            h = doc.add_paragraph()
            h.paragraph_format.space_before = Pt(10)
            h.paragraph_format.space_after = Pt(4)
            h.paragraph_format.keep_with_next = True
            add_formatted_runs(h, f"**{s[4:].strip()}**", font_size=11.5, base_color=RGBColor(25, 55, 95))
            continue
        if re.match(r"^(\d+\.|\-)\s+", s):
            flush_para()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.18)
            p.paragraph_format.line_spacing = 1.4
            p.paragraph_format.space_after = Pt(4)
            add_formatted_runs(p, s, font_size=10.5)
            continue
        para_buf.append(s)
    flush_para()


def add_section_heading(doc, title: str):
    h = doc.add_paragraph()
    h.paragraph_format.space_before = Pt(14)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True
    r = h.add_run(title)
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.bold = True
    r.font.color.rgb = RGBColor(20, 45, 85)


def build_main_manuscript():
    md_text = MD_PATH.read_text(encoding="utf-8")
    title, secs = parse_manuscript_sections(md_text)

    doc = setup_doc("Levodopa cortical gait dynamics in Parkinson's disease")

    # ---------------- TITLE PAGE ----------------
    tp = doc.add_paragraph()
    tp.paragraph_format.space_before = Pt(24)
    tp.paragraph_format.space_after = Pt(12)
    tp.paragraph_format.line_spacing = 1.25
    r = tp.add_run(title)
    r.font.name = "Times New Roman"
    r.font.size = Pt(16)
    r.bold = True
    r.font.color.rgb = RGBColor(15, 35, 70)

    meta_lines = [
        "**Article Type:** Original Research Article (Target Journal: *npj Parkinson's Disease*)",
        "**Running Title:** Levodopa cortical gait dynamics in Parkinson's disease",
        "**Authors:** [Author 1¹, Author 2¹, ..., Corresponding Author¹*]",
        "**Affiliations:** ¹[Department of Neurosurgery / Neurology, Hospital Name, City, Country]",
        "**Correspondence:** [*Name, Email Address, Postal Address*]",
        "**Keywords:** Parkinson's disease; levodopa; mobile fNIRS; 180° turning; dual-task walking; multimodal 3T MRI; DTI; resting-state fMRI",
        "**Manuscript Summary:** 37 PD patients (296 fNIRS sessions, 37/37 MDS-UPDRS-III, 35 synchronized gait/turning, 34 3D T1w, 18 60-dir DTI, 18 rs-fMRI BOLD); 7 Main Figures (+ Graphical Abstract); 2 Tables; 5 Supplementary Figures.",
    ]
    for ml in meta_lines:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_after = Pt(4)
        add_formatted_runs(p, ml, font_size=10.5)

    doc.add_page_break()

    # ---------------- ABSTRACT ----------------
    add_section_heading(doc, "Abstract")
    render_markdown_block(doc, secs["Abstract"])

    # ---------------- INTRODUCTION ----------------
    add_section_heading(doc, "Introduction")
    render_markdown_block(doc, secs["Introduction"])

    # ---------------- RESULTS ----------------
    add_section_heading(doc, "Results")
    render_markdown_block(doc, secs["Results"])

    # ---------------- DISCUSSION ----------------
    add_section_heading(doc, "Discussion")
    render_markdown_block(doc, secs["Discussion"])

    # ---------------- METHODS ----------------
    add_section_heading(doc, "Methods")
    render_markdown_block(doc, secs["Methods"])

    # ---------------- STATEMENTS (npj Portfolio Mandatory Sections) ----------------
    add_section_heading(doc, "Data and Code Availability")
    render_markdown_block(doc, secs["Data and Code Availability"])

    for sec_title, placeholder in [
        ("Acknowledgements", "[Insert funding grants, clinical staff, and patient acknowledgements here.]"),
        ("Author Contributions", "[Insert CRediT author contribution statement here.]"),
        ("Competing Interests", "The authors declare no competing financial or non-financial interests."),
    ]:
        add_section_heading(doc, sec_title)
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.4
        add_formatted_runs(p, placeholder, font_size=10.5, base_color=RGBColor(70, 70, 70))

    # ---------------- REFERENCES (Nature Portfolio Numbered Style) ----------------
    add_section_heading(doc, "References")
    if "References" in secs:
        for rline in secs["References"].splitlines():
            s = rline.strip()
            if not s:
                continue
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.30)
            p.paragraph_format.first_line_indent = Inches(-0.30)
            p.paragraph_format.line_spacing = 1.25
            p.paragraph_format.space_after = Pt(3.5)
            add_formatted_runs(p, s, font_size=9.5)

    # ---------------- TABLES (Academic 3-Line Format) ----------------
    doc.add_page_break()
    add_section_heading(doc, "Tables")

    t1_headers = ["Macro-ROI", "n", "MNE TDDR+CBSI t", "MNE p", "MNE BH-FDR q"]
    t1_rows = [
        ["**Motor**", "37", "**2.85**", "**0.0072**", "**0.0271**"],
        ["**Parietal**", "37", "**2.60**", "**0.0136**", "**0.0271**"],
        ["**PFC**", "37", "**2.34**", "**0.0249**", "**0.0331**"],
        ["**Occipital (Control)**", "36", "−0.03", "0.9738", "0.9738"],
    ]
    add_three_line_table(
        doc, t1_headers, t1_rows,
        "Table 1 | Primary 3-way interaction (Medication × Posture × Task) using MNE-Python TDDR+CBSI (cohort N = 37; Occipital n = 36).",
        "*Note: Exact within-subject paired contrast t-tests (10–100 s task window, HbO) with Benjamini–Hochberg FDR correction across the 4 macro-ROIs. Bold values indicate q < 0.05.*",
    )

    t2_headers = ["Endpoint", "OFF Medication", "ON Medication", "Mean % / Δ Change", "p (% / Paired)", "Wilcoxon p*"]
    t2_rows = [
        ["MDS-UPDRS-III Total Score (N = 37)", "44.7 ± 12.8", "25.9 ± 8.5", "−42.0%", "1.3 × 10⁻¹⁷", "1.1 × 10⁻⁷"],
        ["Straight-Walk Lap Duration (n = 35)", "15.9 ± 9.9 s", "11.2 ± 4.1 s", "−19.8%", "2.5 × 10⁻⁵", "2.0 × 10⁻⁵"],
        ["180° Turn Duration (n = 35)", "6.0 ± 9.3 s", "3.4 ± 1.7 s", "−23.9%", "4.4 × 10⁻⁶", "2.3 × 10⁻⁵"],
        ["Full Walk–Turn Cycle Duration (n = 35)", "21.8 ± 17.5 s", "14.6 ± 5.4 s", "−21.6%", "5.1 × 10⁻⁶", "2.3 × 10⁻⁶"],
        ["Prolonged Turns > 5 s (n = 35)", "33.9%", "11.1%", "−22.8 percentage points", "1.9 × 10⁻⁴", "2.6 × 10⁻⁴"],
        ["Freezing-Like Turns > 2×ON (n = 35)", "21.4%", "2.8%", "−18.7 percentage points", "3.1 × 10⁻⁴", "2.2 × 10⁻⁴"],
        ["Dual-Task Turning Fatigue (DT − ST, n = 33)", "—", "—", "+6.62%", "0.0325", "0.0123"],
    ]
    add_three_line_table(
        doc, t2_headers, t2_rows,
        "Table 2 | Synchronized overground walking/180° turning dynamics (n = 35) and complete MDS-UPDRS-III (N = 37).",
        "*Note: For walk, turn, and cycle durations, parametric p and Wilcoxon p reflect one-sample t-tests and Wilcoxon signed-rank tests on individual percentage changes against zero (paired raw-duration Wilcoxon p = 6.3×10⁻⁶, 2.0×10⁻⁵, 1.4×10⁻⁵). Unrounded full-cycle OFF mean = 21.848 s, displayed as 21.8 s.*",
    )

    # ---------------- MAIN FIGURES 1–7 (Full 300 DPI Embedded + Legends) ----------------
    legends_raw = [ln.strip()[2:].strip() for ln in secs["Figure Legends"].splitlines() if ln.strip().startswith("- ")]
    fig_files = [
        FIG_DIR / "Fig1_Study_Design_Multimodal_Workflow.png",
        FIG_DIR / "Fig2_MNE_Activation.png",
        FIG_DIR / "Fig2_180deg_Turning_GLM.png",
        FIG_DIR / "Fig3_Gait_Behavior_BrainCoupling.png",
        FIG_DIR / "Fig4_Connectivity_BOLD_Concordance.png",
        FIG_DIR / "Fig5_Multimodal_MRI_Clinical_Triangulation.png",
        FIG_DIR / "Fig7_Mechanistic_Neural_Efficiency_Model.png",
    ]
    assert len(legends_raw) == 7, f"Expected 7 legends, got {len(legends_raw)}"

    for fpath, leg in zip(fig_files, legends_raw):
        doc.add_page_break()
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(6)
        p_img.paragraph_format.space_after = Pt(8)
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(str(fpath), width=Inches(6.3))

        p_leg = doc.add_paragraph()
        p_leg.paragraph_format.line_spacing = 1.35
        p_leg.paragraph_format.space_after = Pt(6)
        p_leg.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_formatted_runs(p_leg, leg, font_size=10.0)

    doc.save(str(OUT_MAIN))
    return doc


def build_supplementary_docx():
    doc = setup_doc("Supplementary Information — Levodopa cortical gait dynamics in PD")

    tp = doc.add_paragraph()
    tp.paragraph_format.space_before = Pt(12)
    tp.paragraph_format.space_after = Pt(6)
    r = tp.add_run("Supplementary Information")
    r.font.name = "Times New Roman"; r.font.size = Pt(16); r.bold = True; r.font.color.rgb = RGBColor(15, 35, 70)

    sub = doc.add_paragraph()
    sub.paragraph_format.space_after = Pt(14)
    add_formatted_runs(
        sub,
        "**Levodopa modulates cortical gait, 180° turning, and network dynamics in Parkinson's disease**",
        font_size=11.5,
    )

    supp_figs = [
        (QC_DIR / "qc_fig1_34_t1_mni_montage.png",
         "**Supplementary Figure S1 | De-identified 34-subject 3D T1w-to-MNI152NLin2009bAsym nonlinear registration QC montage.** Axial slices across all 34 participants (PD01–PD37 research IDs only) with valid 3D T1w MRI showing MNI template contour alignment (mean NCC = 0.794; 33/34 ≥ 0.70)."),
        (QC_DIR / "qc_fig2_18_dti_fa_hcp_montage.png",
         "**Supplementary Figure S2 | De-identified 18-subject motion-/b-vector-corrected 60-direction DTI FA (fa_mc_in_hcp.nii.gz) and HCP842 tract overlay QC montage.** Motion- and b-vector-corrected native FA maps warped to MNI/HCP842 space across all 18 protocol-homogeneous 60-direction DTI acquisitions (b = 1000 s/mm²; OLS tensor fit)."),
        (FIG_DIR / "FigS3_DTI_Sitting_fNIRS_Coupling.png",
         "**Supplementary Figure S3 | Sitting-state 60-direction DTI × fNIRS structure–function coupling (n = 18).** (**a**) Cortico-striatal tract FA tracks sitting ON-state motor task activation (ρ = +0.678, p = 0.0020, within-family BH-FDR q = 0.0195, pooled 40-test q = 0.056; bootstrap 95% CI [0.29, 0.90]; global-affine-scale-adjusted ρ = +0.616, p = 0.0085; also shown in Main Fig. 6c). (**b**) Cortico-thalamic tract FA tracks sitting motor task activation (ρ = +0.662, p = 0.0028, FDR q = 0.0195). (**c**) Cortico-striatal MD tracks blunted sitting-rest coherence desynchronization (ρ = +0.569, p = 0.0138, FDR q = 0.0483). (**d**) Corpus callosum MD inversely tracks sitting-rest homotopic PFC_R–PFC_L connectivity (r = −0.498, p = 0.0354; affine-scale-adjusted ρ = −0.597, p = 0.0114)."),
        (FIG_DIR / "FigS4_3D_Cortical_Projection_MNI.png",
         "**Supplementary Figure S4 | MNI152 3D cortical surface Gaussian spatial interpolation (σ = 14 mm) of mobile fNIRS activation.** Left lateral, dorsal (neurological L | R), and right lateral views reconstructed via Gaussian spatial interpolation from hardware-verified MNI optode coordinates (Config B: S1 in right hemisphere) for visualization rather than an optical forward model. (**a**) Medication × Posture × Task three-way interaction under TDDR+CBSI (cohort N = 37; Brodmann BA1–4 q = 0.0176, BA6/8 q = 0.0384, BA45–47 q = 0.0384). (**b**) Turning versus straight walking across all four conditions (TDDR-GLM). Gold stars mark 24 of 47 channels with channel-wise BH-FDR q < 0.05."),
        (FIG_DIR / "FigS5_47ch_1081Edge_BOLD_Concordance.png",
         "**Supplementary Figure S5 | Individualized 47-channel (1,081-edge) motion-corrected 3T rs-fMRI BOLD vs. time-axis-TDDR sitting-rest fNIRS group topology concordance (n = 18).** (**a**) Group-mean 47×47 6-DOF motion-corrected 3T rs-fMRI BOLD connectivity matrix extracted via verified ANTs inverse warps. (**b**) Group-mean 47×47 sitting-rest fNIRS HbO connectivity matrix (fixed time-axis TDDR; colorbar clipped 0–1.2 with extend arrows). (**c**) Cross-modal group-level spatial concordance across all 1,081 edges (r = 0.6240, ρ = 0.5412, 10,000-permutation Mantel p = 0.00010, seed = 20261226; archived matrices in tables/matrices/)."),
    ]

    for idx_f, (fpath, leg) in enumerate(supp_figs):
        if idx_f > 0:
            doc.add_page_break()
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(4)
        p_img.paragraph_format.space_after = Pt(6)
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(str(fpath), width=Inches(6.3))

        p_leg = doc.add_paragraph()
        p_leg.paragraph_format.line_spacing = 1.35
        p_leg.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_formatted_runs(p_leg, leg, font_size=10.0)

    doc.add_page_break()
    add_section_heading(doc, "Supplementary Tables Index (CSV Files in Release Package)")
    st_items = [
        "**Supplementary Table S1:** Full 47-channel corrected optode coordinates, verified MNI coordinates, and Talairach/Brodmann probabilistic assignments (tables/roi_channels_v2.csv, verified_mni_coords_47ch_ConfigB.csv, channel_brodmann_mapping_47ch.csv).",
        "**Supplementary Table S2:** Pipeline, window, Brodmann 6-ROI, and cohort sensitivity analyses (tables/stats_within_subject_v2.csv, step1_brodmann_6roi_stats_tddr_cbsi.csv).",
        "**Supplementary Table S3:** 18-subject rs-fMRI BOLD QC audit, exact 5,040-permutation 7-ROI and 10,000-permutation 47-channel Mantel tests, and exploratory subcortical-cortical correlations (qc/bold_qc_audit.csv, tables/mantel_permutation_bold_fnirs.csv, stats_bold_multimodal.csv).",
        "**Supplementary Table S4:** 34-subject × 47-channel individualized MRI scalp-to-cortex distance (SCD) and SCD-adjusted partial correlation sensitivity tests (tables/step2_individualized_scd_34x47.csv, step2_scd_adjusted_partial_stats.csv).",
    ]
    for it in st_items:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_after = Pt(5)
        add_formatted_runs(p, it, font_size=10.0)

    doc.save(str(OUT_SUPP))
    return doc


def audit_docx_cleanliness(path: Path):
    d = Document(str(path))
    bad = []
    for idx, p in enumerate(d.paragraphs):
        t = p.text
        if "$" in t or "**" in t or "\\rho" in t or "\\beta" in t or "\\text" in t or "\\sigma" in t or "\\partial" in t or "\\log" in t:
            bad.append((idx, t[:100]))
    for ti, tbl in enumerate(d.tables):
        for r in tbl.rows:
            for c in r.cells:
                t = c.text
                if "$" in t or "**" in t or "\\" in t:
                    bad.append((f"T{ti}", t[:100]))
    print(f"Audit {path.name}: paragraphs={len(d.paragraphs)}, tables={len(d.tables)}, inline_shapes={len(d.inline_shapes)}, raw_markup_leaks={len(bad)}")
    if bad:
        print("  LEAKS:", bad[:5])


if __name__ == "__main__":
    build_main_manuscript()
    build_supplementary_docx()
    audit_docx_cleanliness(OUT_MAIN)
    audit_docx_cleanliness(OUT_SUPP)

    # Refresh SHA256_MANIFEST.csv
    rows = []
    for root, dirs, files in os.walk(PKG):
        dirs[:] = [name for name in dirs if name not in {".git", "__pycache__"}]
        for fn in sorted(files):
            if fn in {".git", "SHA256_MANIFEST.csv"}:
                continue
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, PKG).replace("\\", "/")
            h = hashlib.sha256()
            with open(fp, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            rows.append({"relative_path": rel, "size_bytes": os.path.getsize(fp), "sha256": h.hexdigest()})
    pd.DataFrame(rows).sort_values("relative_path").to_csv(PKG / "SHA256_MANIFEST.csv", index=False)
    print(f"SHA256_MANIFEST refreshed ({len(rows)} files).")
