from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    make_response
)

from flask_wtf.csrf import CSRFProtect, CSRFError
from io import BytesIO
from xml.sax.saxutils import escape
import json
from datetime import date, timedelta
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pathlib import Path
import os
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    KeepTogether
)

from config import Config

from database.db import (
    initialize_database,
    save_scan,
    get_scan_history,
    get_scan_by_id,
    get_total_scans,
    get_risk_statistics,
    get_scan_type_statistics,
    delete_all_scans,
    delete_scan,
    get_daily_scan_trend,
    get_monthly_scan_trend,
    get_ml_statistics,
    get_ml_comparison_statistics
)

from detection.unified_detector import analyze_content
from detection.qr_detector import detect_qr_code
from detection.shortened_url_scanner import analyze_shortened_url
from intelligence.risk_engine import calculate_risk
from intelligence.explanation_engine import generate_explanation


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)
app.config.from_object(Config)

# Enable CSRF protection
csrf = CSRFProtect(app)

# Initialize database
initialize_database()


SCAN_TYPES = {
    "url": "URL Scanner",
    "phishing": "Phishing Detector",
    "job": "Job Scam Detector",
    "shopping": "Shopping Scam Detector",
    "message": "Message Scam Detector",
    "qr": "QR Code Threat Detector",
    "shortened_url": "Shortened URL Analyzer"
}


# --------------------------------------------------
# PDF REPORT HELPERS
# --------------------------------------------------

REPORT_FONT_NAME = "Helvetica"
REPORT_FONT_BOLD_NAME = "Helvetica-Bold"
_REPORT_FONTS_REGISTERED = False


def register_report_fonts():
    """Register a TrueType font containing the Indian rupee glyph."""
    global REPORT_FONT_NAME, REPORT_FONT_BOLD_NAME, _REPORT_FONTS_REGISTERED

    if _REPORT_FONTS_REGISTERED:
        return REPORT_FONT_NAME, REPORT_FONT_BOLD_NAME

    _REPORT_FONTS_REGISTERED = True
    project_root = Path(__file__).resolve().parent
    windows_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"

    search_dirs = [
        project_root / "static" / "fonts",
        project_root / "fonts",
        project_root / "assets" / "fonts",
        windows_fonts,
        Path("/usr/share/fonts/truetype/noto"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/usr/local/share/fonts"),
    ]

    regular_names = [
        "NotoSans-Regular.ttf", "DejaVuSans.ttf", "arial.ttf",
        "Arial.ttf", "Nirmala.ttf", "NirmalaUI.ttf", "segoeui.ttf",
        "LiberationSans-Regular.ttf",
    ]
    bold_names = [
        "NotoSans-Bold.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf",
        "Arial-Bold.ttf", "NirmalaB.ttf", "NirmalaUI-Bold.ttf",
        "segoeuib.ttf", "LiberationSans-Bold.ttf",
    ]

    def find_rupee_font(filenames):
        for folder in search_dirs:
            for filename in filenames:
                candidate = folder / filename
                if not candidate.is_file():
                    continue
                try:
                    probe = TTFont("LinkShieldFontProbe", str(candidate))
                    if 0x20B9 in probe.face.charToGlyph:
                        return candidate
                except Exception:
                    continue
        return None

    regular_path = find_rupee_font(regular_names)
    if regular_path is None:
        return REPORT_FONT_NAME, REPORT_FONT_BOLD_NAME

    bold_path = find_rupee_font(bold_names) or regular_path

    try:
        pdfmetrics.registerFont(TTFont("LinkShieldUnicode", str(regular_path)))
        pdfmetrics.registerFont(TTFont("LinkShieldUnicode-Bold", str(bold_path)))
        pdfmetrics.registerFontFamily(
            "LinkShieldUnicode",
            normal="LinkShieldUnicode",
            bold="LinkShieldUnicode-Bold",
            italic="LinkShieldUnicode",
            boldItalic="LinkShieldUnicode-Bold",
        )
        REPORT_FONT_NAME = "LinkShieldUnicode"
        REPORT_FONT_BOLD_NAME = "LinkShieldUnicode-Bold"
    except Exception:
        REPORT_FONT_NAME = "Helvetica"
        REPORT_FONT_BOLD_NAME = "Helvetica-Bold"

    return REPORT_FONT_NAME, REPORT_FONT_BOLD_NAME


def get_report_styles():

    regular_font, bold_font = register_report_fonts()
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontName=bold_font,
        fontSize=22,
        leading=26,
        textColor=colors.HexColor("#172554"),
        alignment=TA_CENTER,
        spaceAfter=3
    ))

    styles.add(ParagraphStyle(
        name="ReportSubtitle",
        parent=styles["Normal"],
        fontName=regular_font,
        fontSize=9,
        leading=11,
        textColor=colors.HexColor("#64748b"),
        alignment=TA_CENTER,
        spaceAfter=5
    ))

    styles.add(ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading2"],
        fontName=bold_font,
        fontSize=10.5,
        leading=13,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=6,
        spaceAfter=4,
        borderColor=colors.HexColor("#dbe4f0"),
        borderWidth=0,
        borderPadding=0
    ))

    styles.add(ParagraphStyle(
        name="ReportBody",
        parent=styles["BodyText"],
        fontName=regular_font,
        fontSize=8.8,
        leading=11.5,
        textColor=colors.HexColor("#334155"),
        spaceAfter=2,
        wordWrap="CJK"
    ))

    styles.add(ParagraphStyle(
        name="ReportSmall",
        parent=styles["BodyText"],
        fontName=regular_font,
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=3
    ))

    styles.add(ParagraphStyle(
        name="ReportWhite",
        parent=styles["Normal"],
        fontName=bold_font,
        fontSize=12,
        leading=17,
        textColor=colors.white,
        alignment=TA_CENTER
    ))

    styles.add(ParagraphStyle(
        name="ReportFinding",
        parent=styles["BodyText"],
        fontName=regular_font,
        fontSize=8.7,
        leading=11,
        leftIndent=10,
        firstLineIndent=-8,
        textColor=colors.HexColor("#334155"),
        spaceAfter=3
    ))

    return styles


def safe_paragraph(value):

    if value is None:
        value = "N/A"

    text_value = str(value)
    regular_font, _ = register_report_fonts()

    # Helvetica lacks the rupee glyph. Use a readable fallback if no
    # Unicode font containing ₹ is available on this computer.
    if regular_font == "Helvetica":
        text_value = text_value.replace("₹", "INR ")

    return escape(text_value).replace("\\n", "<br/>")


def draw_report_footer(canvas, document):

    canvas.saveState()

    width, height = A4

    canvas.setStrokeColor(colors.HexColor("#dbe4f0"))

    canvas.line(
        20 * mm,
        17 * mm,
        width - 20 * mm,
        17 * mm
    )

    regular_font, _ = register_report_fonts()
    canvas.setFont(regular_font, 8)
    canvas.setFillColor(colors.HexColor("#64748b"))

    canvas.drawString(
        20 * mm,
        11 * mm,
        "LinkShield | Security Analysis Report"
    )

    canvas.drawRightString(
        width - 20 * mm,
        11 * mm,
        f"Page {document.page}"
    )

    canvas.restoreState()


# --------------------------------------------------
# CREATE PDF REPORT
# --------------------------------------------------

def create_pdf_report(record, reasons):

    # Convert database row into a normal dictionary.
    # Supports dictionary and sqlite3.Row records.
    record = dict(record)

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=10 * mm,
        bottomMargin=14 * mm,
        title=f"LinkShield Scan Report {record['id']}",
        author="LinkShield"
    )

    styles = get_report_styles()
    story = []

    scan_type_key = str(record.get("scan_type") or "").lower()

    # Identify plain-text QR scans using the saved database record.
    risk_level = str(record.get("risk_level") or "Unknown").strip()

    is_unverified_qr = (
        scan_type_key == "qr"
        and risk_level.lower() == "unverified content"
    )

    risk_colors = {
        "high": colors.HexColor("#dc3545"),
        "medium": colors.HexColor("#e99a23"),
        "low": colors.HexColor("#16a36a"),
        "unverified content": colors.HexColor("#d97706")
    }

    risk_color = risk_colors.get(
        risk_level.lower(),
        colors.HexColor("#64748b")
    )

    scan_type = SCAN_TYPES.get(
        scan_type_key,
        str(scan_type_key).title() or "Unknown"
    )

    # Keep ML-related findings consistent with the saved ML status.
    ml_status = str(
        record.get("ml_status") or "unavailable"
    ).lower()

    reasons = list(reasons or [])

    if scan_type_key == "message" and ml_status != "available":
        reasons = [
            reason for reason in reasons
            if not str(reason).strip().lower().startswith(
                "experimental ml model prediction:"
            )
        ]

    # Remove domain-only findings only for URL Scanner reports.
    # Phishing findings such as "URL contains multiple subdomains."
    # must remain visible even when the phishing scan has no domain field.
    domain_value = str(record.get("domain") or "").strip()

    if scan_type_key == "url" and (
        not domain_value
        or domain_value.lower() in {"n/a", "none", "unknown"}
    ):
        reasons = [
            reason for reason in reasons
            if "domain" not in str(reason).lower()
        ]

    # REPORT HEADER
    story.append(
        Paragraph("LINKSHIELD", styles["ReportTitle"])
    )

    story.append(
        Paragraph(
            "SECURITY ANALYSIS REPORT",
            styles["ReportSubtitle"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Report ID:</b> LS-{int(record['id']):05d}",
            styles["ReportBody"]
        )
    )

    story.append(Spacer(1, 8))

    # RISK SUMMARY
    if is_unverified_qr:
        score_display = "NOT SCORED"
        level_display = "UNVERIFIED CONTENT"
    else:
        score_display = (
            f"{int(record.get('risk_score') or 0)}/100"
        )
        level_display = str(
            record.get("risk_level") or "Unknown"
        ).upper()

    risk_table = Table(
        [[
            Paragraph(
                f"RISK SCORE<br/><font size='19'>"
                f"{escape(score_display)}</font>",
                styles["ReportWhite"]
            ),
            Paragraph(
                f"RISK LEVEL<br/><font size='15'>"
                f"{escape(level_display)}</font>",
                styles["ReportWhite"]
            )
        ]],
        colWidths=[82 * mm, 82 * mm],
        rowHeights=[20 * mm]
    )

    risk_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#243b63")),
        ("BACKGROUND", (1, 0), (1, 0), risk_color),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.white),
        ("ROUNDEDCORNERS", [6, 6, 6, 6]),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2)
    ]))

    story.append(risk_table)
    story.append(Spacer(1, 3 * mm))

    # VISUAL ASSESSMENT SNAPSHOT
    # This visualizes the stored score; it does not imply that every
    # possible security check was performed.
    if not is_unverified_qr:
        try:
            visual_score = max(
                0,
                min(100, int(record.get("risk_score") or 0))
            )
        except (TypeError, ValueError):
            visual_score = 0

        finding_count = len([
            item for item in reasons
            if str(item).strip()
        ])

        snapshot_data = [[
            Paragraph(
                f"<b>{visual_score}/100</b><br/><font size='7'>Risk score</font>",
                styles["ReportBody"]
            ),
            Paragraph(
                f"<b>{finding_count}</b><br/><font size='7'>Recorded findings</font>",
                styles["ReportBody"]
            ),
            Paragraph(
                f"<b>{escape(scan_type)}</b><br/><font size='7'>Analysis type</font>",
                styles["ReportBody"]
            )
        ]]

        snapshot_table = Table(
            snapshot_data,
            colWidths=[54.7 * mm, 54.7 * mm, 54.6 * mm]
        )
        snapshot_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#dbe4f0")),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dbe4f0")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7)
        ]))
        story.append(snapshot_table)
        story.append(Spacer(1, 2 * mm))

        # Score-position bar: filled portion equals the stored score.
        bar_total_width = 164 * mm
        filled_width = bar_total_width * visual_score / 100
        remaining_width = bar_total_width - filled_width
        # ReportLab tables require positive column widths.
        minimum_width = 0.5 * mm
        if filled_width < minimum_width:
            filled_width = minimum_width
            remaining_width = bar_total_width - filled_width
        elif remaining_width < minimum_width:
            remaining_width = minimum_width
            filled_width = bar_total_width - remaining_width

        score_bar = Table(
            [["", ""]],
            colWidths=[filled_width, remaining_width],
            rowHeights=[3 * mm]
        )
        score_bar.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), risk_color),
            ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#e2e8f0")),
            ("BOX", (0, 0), (-1, -1), 0, colors.white),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0)
        ]))
        story.append(score_bar)
        story.append(Spacer(1, 1 * mm))
        story.append(Paragraph(
            "Score position within the 0–100 scale. This is the system's "
            "stored rule-based score, not a probability that a threat is real.",
            styles["ReportSmall"]
        ))

    section_number = 1

    # SCAN INFORMATION
    story.append(
        Paragraph(
            f"{section_number}. Scan Information",
            styles["SectionHeading"]
        )
    )

    section_number += 1

    information = [
        ["Field", "Details"],
        ["Scan ID", str(record.get("id", "N/A"))],
        ["Scan Type", scan_type],
        ["Domain", domain_value or "N/A"],
        ["Scanned At", str(record.get("scanned_at") or "N/A")]
    ]

    if is_unverified_qr:
        information.append(
            ["Verification Status", "Unverified text content"]
        )

    information_table = Table(
        [
            [
                Paragraph(
                    safe_paragraph(row[0]),
                    styles["ReportBody"]
                ),
                Paragraph(
                    safe_paragraph(row[1]),
                    styles["ReportBody"]
                )
            ]
            for row in information
        ],
        colWidths=[43 * mm, 121 * mm],
        repeatRows=1
    )

    information_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef8")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dbe4f0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4)
    ]))

    story.append(information_table)

    # DOMAIN INTELLIGENCE
    raw_domain_intelligence = record.get("domain_intelligence")

    try:
        domain_intelligence = (
            json.loads(raw_domain_intelligence)
            if isinstance(raw_domain_intelligence, str)
            else raw_domain_intelligence
        )

        if not isinstance(domain_intelligence, dict):
            domain_intelligence = None

    except (ValueError, TypeError):
        domain_intelligence = None

    if scan_type_key == "url" and domain_intelligence:

        dns = domain_intelligence.get("dns") or {}
        ssl = domain_intelligence.get("ssl") or {}
        rdap = domain_intelligence.get("rdap") or {}

        story.append(
            Paragraph(
                f"{section_number}. Domain Intelligence",
                styles["SectionHeading"]
            )
        )
        section_number += 1

        domain_information = [
            ["Technical Check", "Result"],
            [
                "DNS Status",
                "Resolved" if dns.get("resolved") else "Not Resolved"
            ],
            [
                "IP Addresses",
                ", ".join(dns.get("ips") or []) or "Not available"
            ],
            [
                "SSL Availability",
                "Available" if ssl.get("available") else "Unavailable"
            ],
            [
                "SSL Certificate",
                "Valid" if ssl.get("valid")
                else "Invalid" if ssl.get("available")
                else "Not Verified"
            ],
            [
                "Certificate Issuer",
                ssl.get("issuer") or "Not available"
            ],
            [
                "Certificate Expiry",
                ssl.get("expires_at") or "Not available"
            ],
            [
                "SSL Days Remaining",
                str(ssl.get("days_remaining"))
                if ssl.get("days_remaining") is not None
                else "Not available"
            ],
            [
                "RDAP Status",
                "Available" if rdap.get("available") else "Unavailable"
            ],
            [
                "Registration Status",
                "Found" if rdap.get("registered") else "Not Found"
            ],
            [
                "Registration Date",
                rdap.get("registration_date") or "Not available"
            ],
            [
                "Domain Age",
                (
                    f"{rdap.get('domain_age_days')} days"
                    if rdap.get("domain_age_days") is not None
                    else "Not available"
                )
            ],
            [
                "RDAP Server",
                rdap.get("rdap_server") or "Not available"
            ]
        ]

        domain_table = Table(
            [
                [
                    Paragraph(safe_paragraph(row[0]), styles["ReportBody"]),
                    Paragraph(safe_paragraph(row[1]), styles["ReportBody"])
                ]
                for row in domain_information
            ],
            colWidths=[48 * mm, 116 * mm],
            repeatRows=1
        )

        domain_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef8")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dbe4f0")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4)
        ]))

        story.append(domain_table)
        story.append(Spacer(1, 1.5 * mm))

        indicators = domain_intelligence.get("indicators") or []
        errors = domain_intelligence.get("errors") or []

        if indicators:
            story.append(
                Paragraph("<b>Additional Indicators</b>", styles["ReportBody"])
            )

            for indicator in indicators:
                story.append(
                    Paragraph(
                        f"&#8226; {safe_paragraph(indicator)}",
                        styles["ReportFinding"]
                    )
                )

        if errors:
            story.append(
                Paragraph("<b>Analysis Notes</b>", styles["ReportBody"])
            )

            for error in errors:
                story.append(
                    Paragraph(
                        f"&#8226; {safe_paragraph(error)}",
                        styles["ReportFinding"]
                    )
                )

        story.append(
            Paragraph(
                "Domain Intelligence provides technical observations only. "
                "DNS resolution, SSL validity and domain registration do not "
                "independently establish whether a website is safe.",
                styles["ReportSmall"]
            )
        )

        story.append(Spacer(1, 1.5 * mm))

    story.append(Spacer(1, 1.5 * mm))

    # ANALYZED CONTENT
    story.append(
        Paragraph(
            f"{section_number}. Analyzed Content",
            styles["SectionHeading"]
        )
    )

    section_number += 1

    content_table = Table(
        [[
            Paragraph(
                safe_paragraph(record.get("input_value")),
                styles["ReportBody"]
            )
        ]],
        colWidths=[164 * mm]
    )

    content_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5)
    ]))

    story.append(content_table)
    story.append(Spacer(1, 1 * mm))

    # SHORTENED URL REDIRECT EXPANSION DETAILS
    if scan_type_key == "shortened_url":

        story.append(
            Paragraph(
                f"{section_number}. Redirect Expansion Details",
                styles["SectionHeading"]
            )
        )

        section_number += 1

        destination_url = record.get("destination_url") or "Not established"
        expansion_status = record.get("expansion_status") or "Unknown"
        raw_chain = record.get("redirect_chain") or "[]"

        try:
            redirect_chain = (
                json.loads(raw_chain)
                if isinstance(raw_chain, str)
                else raw_chain
            )
            if not isinstance(redirect_chain, list):
                redirect_chain = []
        except (ValueError, TypeError):
            redirect_chain = []

        # A chain contains URL entries, including the original URL.
        # Redirect steps are the transitions between consecutive URLs.
        urls_observed = len(redirect_chain)
        redirect_steps = max(urls_observed - 1, 0)

        redirect_information = [
            ["Expansion Field", "Result"],
            ["Expansion Status", expansion_status],
            ["Final Destination URL", destination_url],
            ["URLs Observed", str(urls_observed)],
            ["Redirect Steps", str(redirect_steps)]
        ]

        redirect_table = Table(
            [
                [
                    Paragraph(safe_paragraph(row[0]), styles["ReportBody"]),
                    Paragraph(safe_paragraph(row[1]), styles["ReportBody"])
                ]
                for row in redirect_information
            ],
            colWidths=[48 * mm, 116 * mm],
            repeatRows=1
        )

        redirect_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef8")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dbe4f0")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4)
        ]))

        story.append(redirect_table)
        story.append(
            Paragraph("<b>Redirect Chain</b>", styles["ReportBody"])
        )

        if redirect_chain:
            for index, redirect_url in enumerate(redirect_chain, start=1):
                story.append(
                    Paragraph(
                        f"{index}. {safe_paragraph(redirect_url)}",
                        styles["ReportFinding"]
                    )
                )
        else:
            story.append(
                Paragraph(
                    "No redirect chain was recorded.",
                    styles["ReportSmall"]
                )
            )

        story.append(
            Paragraph(
                "Redirect information records the destinations observed "
                "during analysis. A successful expansion does not establish "
                "that the final website is safe.",
                styles["ReportSmall"]
            )
        )

    # MACHINE LEARNING ANALYSIS — message scans only.
    if scan_type_key == "message":

        story.append(
            Paragraph(
                f"{section_number}. Machine Learning Analysis",
                styles["SectionHeading"]
            )
        )

        section_number += 1

        ml_status = record.get("ml_status") or "unavailable"

        if ml_status == "available":

            ml_prediction = record.get("ml_prediction") or "Unknown"

            scam_probability = record.get("ml_scam_probability")
            legitimate_probability = record.get(
                "ml_legitimate_probability"
            )

            scam_probability = (
                float(scam_probability)
                if scam_probability is not None else 0.0
            )

            legitimate_probability = (
                float(legitimate_probability)
                if legitimate_probability is not None else 0.0
            )

            ml_information = [
                ["ML Field", "Result"],
                ["Model Status", "Available"],
                ["ML Prediction", ml_prediction],
                ["Scam Probability", f"{scam_probability:.2f}%"],
                ["Legitimate Probability", f"{legitimate_probability:.2f}%"],
                ["Algorithm", "TF-IDF + Logistic Regression"]
            ]

        else:

            ml_information = [
                ["ML Field", "Result"],
                ["Model Status", "Unavailable"],
                ["ML Prediction", "Not available"],
                ["Scam Probability", "N/A"],
                ["Legitimate Probability", "N/A"],
                ["Algorithm", "TF-IDF + Logistic Regression"]
            ]

        ml_table = Table(
            [
                [
                    Paragraph(
                        safe_paragraph(row[0]),
                        styles["ReportBody"]
                    ),
                    Paragraph(
                        safe_paragraph(row[1]),
                        styles["ReportBody"]
                    )
                ]
                for row in ml_information
            ],
            colWidths=[60 * mm, 104 * mm],
            repeatRows=1
        )

        ml_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef8")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dbe4f0")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3)
        ]))

        story.append(ml_table)

        if ml_status == "available":
            ml_note = (
                "ML probabilities are experimental model outputs and are "
                "separate from the rule-based risk score. They do not "
                "guarantee that a message is fraudulent or legitimate."
            )
        else:
            ml_note = (
                "A machine learning prediction was not available for this "
                "scan. The results shown in this report are based on "
                "rule-based analysis only."
            )

        story.append(
            Paragraph(
                safe_paragraph(ml_note),
                styles["ReportSmall"]
            )
        )

    # DETECTION FINDINGS
    story.append(
        Paragraph(
            f"{section_number}. Detection Findings",
            styles["SectionHeading"]
        )
    )

    section_number += 1

    # For shortened URL scans, remove any separately generated redirect
    # count and derive the displayed count from the saved redirect chain.
    if scan_type_key == "shortened_url":
        reasons = [
            reason for reason in reasons
            if not str(reason).strip().lower().startswith(
                ("redirects inspected:", "redirect steps:", "urls observed:")
            )
        ]

        raw_chain = record.get("redirect_chain") or "[]"
        try:
            saved_chain = (
                json.loads(raw_chain)
                if isinstance(raw_chain, str)
                else raw_chain
            )
            if not isinstance(saved_chain, list):
                saved_chain = []
        except (ValueError, TypeError):
            saved_chain = []

        observed_count = len(saved_chain)
        step_count = max(observed_count - 1, 0)

        reasons.append(
            f"Redirect steps: {step_count} across "
            f"{observed_count} observed URL entries."
        )

    if reasons:

        for index, reason in enumerate(reasons, start=1):
            story.append(
                Paragraph(
                    f"<b>{index}.</b> {safe_paragraph(reason)}",
                    styles["ReportFinding"]
                )
            )

    else:

        story.append(
            Paragraph(
                "No additional warning signs were recorded.",
                styles["ReportBody"]
            )
        )

    # SECURITY INDICATOR BREAKDOWN
    story.append(
        Paragraph(
            f"{section_number}. Security Indicator Breakdown",
            styles["SectionHeading"]
        )
    )
    section_number += 1

    positive_markers = (
        "no major suspicious",
        "no suspicious url",
        "no suspicious patterns",
        "no major warning",
        "no warning signs"
    )
    warning_markers = (
    "suspicious", "phishing", "malicious", "scam", "fraud",
    "credential theft", "does not use https", "multiple hyphens",
    "suspicious keywords", "unsafe", "subdomain",
    "ip address", "embedded username", "embedded password",
    "impersonation", "brand"
    )

    positive_indicators = []
    warning_indicators = []
    other_observations = []

    for item in reasons:
        item_text = str(item).strip()
        item_lower = item_text.lower()

        if any(marker in item_lower for marker in positive_markers):
            positive_indicators.append(item_text)
        elif any(marker in item_lower for marker in warning_markers):
            warning_indicators.append(item_text)
        else:
            other_observations.append(item_text)

    def append_indicator_group(label, items, empty_message):
        story.append(
            Paragraph(f"<b>{escape(label)}</b>", styles["ReportBody"])
        )
        if items:
            for item in items:
                story.append(
                    Paragraph(
                        f"&#8226; {safe_paragraph(item)}",
                        styles["ReportFinding"]
                    )
                )
        else:
            story.append(
                Paragraph(empty_message, styles["ReportSmall"])
            )

    append_indicator_group(
        "Positive rule observations",
        positive_indicators,
        "No explicit positive indicator was recorded by the current rules."
    )
    append_indicator_group(
        "Indicators requiring attention",
        warning_indicators,
        "No explicit warning indicator was recorded in the stored findings."
    )
    append_indicator_group(
        "Other recorded observations",
        other_observations,
        "No additional observations were recorded."
    )

    story.append(
        Paragraph(
            "<b>Not verified by this automated report</b>",
            styles["ReportBody"]
        )
    )
    story.append(
        Paragraph(
            "The scan does not independently establish the identity or "
            "trustworthiness of the website, sender, organisation or offer. "
            "It also cannot guarantee that content or site behaviour will "
            "remain unchanged after the scan.",
            styles["ReportSmall"]
        )
    )

    # ANALYSIS EXPLANATION
    story.append(
        Paragraph(
            f"{section_number}. Analysis Explanation",
            styles["SectionHeading"]
        )
    )

    section_number += 1

    if is_unverified_qr:

        analysis_summary = (
            "This QR code contains plain text rather than an HTTP or HTTPS "
            "URL. No numerical URL risk score was calculated. The text has "
            "not been verified as safe, so users should review it carefully "
            "before acting on it."
        )

    else:

        result = {
            "valid": True,
            "risk_score": record.get("risk_score", 0),
            "risk_level": record.get("risk_level", "Unknown"),
            "reasons": reasons
        }

        explanation = generate_explanation(result)

        analysis_summary = explanation.get(
            "summary",
            "Automated analysis was completed."
        )

    story.append(
        Paragraph(
            safe_paragraph(analysis_summary),
            styles["ReportBody"]
        )
    )

    # SAFETY RECOMMENDATIONS
    recommendation = record.get("recommendation") or (
        "Verify the source independently and avoid sharing "
        "sensitive information with untrusted parties."
    )

    if is_unverified_qr:
        recommendation = (
            "This QR code contains plain text, not a web URL. Its safety "
            "has not been verified. Review the content carefully. Never "
            "share passwords, OTPs, PINs or confidential information."
        )

    recommendation_heading = Paragraph(
        f"{section_number}. Safety Recommendations",
        styles["SectionHeading"]
    )
    recommendation_body = Paragraph(
        safe_paragraph(recommendation),
        styles["ReportBody"]
    )

    # Keep the heading with its recommendation to avoid an orphan heading
    # at the bottom of a page.
    story.append(
        KeepTogether([
            recommendation_heading,
            recommendation_body
        ])
    )

    # RISK SCORE GUIDE
    story.append(Spacer(1, 2))

    story.append(
        Paragraph(
            "Risk Score Guide",
            styles["SectionHeading"]
        )
    )

    if is_unverified_qr:

        story.append(
            Paragraph(
                "Not applicable. This QR code contains plain text, "
                "so no numerical URL risk classification was calculated.",
                styles["ReportBody"]
            )
        )

    else:

        risk_score = max(
            0,
            min(100, int(record.get("risk_score") or 0))
        )

        risk_guide_items = [
            ("LOW RISK", "0–29", "low"),
            ("MEDIUM RISK", "30–59", "medium"),
            ("HIGH RISK", "60–100", "high")
        ]

        risk_guide_table = Table(
            [[
                Paragraph(
                    f"<b>{label}</b><br/>{score_range}",
                    styles["ReportBody"]
                )
                for label, score_range, _ in risk_guide_items
            ]],
            colWidths=[164 * mm / 3] * 3,
            rowHeights=[8 * mm]
        )

        active_band = (
            "low" if risk_score < 30
            else "medium" if risk_score < 60
            else "high"
        )

        guide_colors = {
            "low": colors.HexColor("#e8f7ef"),
            "medium": colors.HexColor("#fff4df"),
            "high": colors.HexColor("#fdebed")
        }

        guide_styles = [
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dbe4f0")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4)
        ]

        for index, (_, _, band) in enumerate(risk_guide_items):

            background = (
                guide_colors[band]
                if band == active_band
                else colors.HexColor("#f8fafc")
            )

            guide_styles.append(
                ("BACKGROUND", (index, 0), (index, 0), background)
            )

        risk_guide_table.setStyle(
            TableStyle(guide_styles)
        )

        story.append(risk_guide_table)

    story.append(Spacer(1, 1.5 * mm))

    # DISCLAIMER
    if is_unverified_qr:

        disclaimer_message = (
            "This QR code contains plain text that has not been verified "
            "as safe. No URL risk score was calculated. Automated analysis "
            "cannot establish whether arbitrary text is trustworthy. "
            "Do not share passwords, OTPs, PINs or confidential information "
            "based on unverified content."
        )

    elif scan_type_key == "message":

        if record.get("ml_status") == "available":

            disclaimer_message = (
                "This report combines rule-based indicators with an "
                "experimental machine learning prediction for message "
                "analysis. The ML output is separate from the rule-based "
                "risk score and is not a guarantee that the content is "
                "fraudulent or legitimate. Verify important information "
                "through trusted official sources."
            )

        else:

            disclaimer_message = (
                "This report presents rule-based indicators for the "
                "submitted message. A machine learning result was not "
                "available for this scan. Automated analysis cannot "
                "guarantee that content is safe or fraudulent. Verify "
                "important information through trusted official sources."
            )

    else:

        disclaimer_message = (
            f"This report presents automated rule-based indicators for "
            f"{scan_type.lower()} analysis. It supports careful review "
            f"but does not guarantee that the analyzed content, website "
            f"or offer is safe or fraudulent. Verify important information "
            f"through trusted official sources."
        )

    disclaimer_heading = Paragraph(
        "Disclaimer",
        styles["SectionHeading"]
    )

    disclaimer_text = Paragraph(
        safe_paragraph(disclaimer_message),
        styles["ReportSmall"]
    )

    story.append(
        KeepTogether([
            Spacer(1, 1),
            disclaimer_heading,
            disclaimer_text
        ])
    )

    document.build(
        story,
        onFirstPage=draw_report_footer,
        onLaterPages=draw_report_footer
    )

    buffer.seek(0)

    return buffer.getvalue()



# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():

    return render_template(
        "index.html",
        scan_types=SCAN_TYPES
    )


# --------------------------------------------------
# CONTENT SCANNING
# --------------------------------------------------

@app.route("/scan", methods=["POST"])
def scan():

    scan_type = request.form.get("scan_type", "").strip()
    content = request.form.get("content", "").strip()

    if scan_type not in SCAN_TYPES or scan_type == "qr":
        flash("Please select a valid scan type.", "error")
        return redirect(url_for("home"))

    if not content:
        flash("Please enter content to analyze.", "error")
        return redirect(url_for("home"))

    if len(content) > 20000:
        flash("Content must not exceed 20,000 characters.", "error")
        return redirect(url_for("home"))

    result = analyze_content(scan_type, content)

    if not result or not result.get("valid", True):
        flash("Unable to analyze the submitted content.", "error")
        return redirect(url_for("home"))

    risk = calculate_risk(result)

    result["risk_score"] = risk["score"]
    result["risk_level"] = risk["level"]
    result["recommendation"] = risk["recommendation"]
    result["scan_type"] = scan_type

    explanation = generate_explanation(result)

    scan_id = save_scan(
        result,
        scan_type,
        content
    )

    return render_template(
        "result.html",
        result=result,
        explanation=explanation,
        scan_id=scan_id,
        scan_type_name=SCAN_TYPES[scan_type]
    )



@app.route("/scan-qr", methods=["POST"])
def scan_qr():

    uploaded_file = request.files.get("qr_image")

    if uploaded_file is None or not uploaded_file.filename:
        flash("Please choose a QR code image to upload.", "error")
        return redirect(url_for("home"))

    allowed_extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    file_extension = Path(uploaded_file.filename).suffix.lower()

    if file_extension not in allowed_extensions:
        flash(
            "Unsupported image format. Upload a PNG, JPG, JPEG, WEBP or BMP image.",
            "error"
        )
        return redirect(url_for("home"))

    # Read at most 5 MB + 1 byte.
    image_bytes = uploaded_file.stream.read(5 * 1024 * 1024 + 1)

    if not image_bytes:
        flash("The uploaded image is empty.", "error")
        return redirect(url_for("home"))

    if len(image_bytes) > 5 * 1024 * 1024:
        flash("QR image must not exceed 5 MB.", "error")
        return redirect(url_for("home"))

    # Decode and analyze locally. Never open the decoded URL.
    result = detect_qr_code(image_bytes)

    if not result or not result.get("valid", False):
        reasons = result.get("reasons", [])
        message = (
            reasons[0]
            if reasons
            else "Unable to analyze this QR code image."
        )
        flash(message, "error")
        return redirect(url_for("home"))

    decoded_content = str(
        result.get("decoded_content", "")
    ).strip()

    if not decoded_content:
        flash(
            "The QR code did not contain readable content.",
            "error"
        )
        return redirect(url_for("home"))

    # --------------------------------------------------
    # HANDLE UNVERIFIED PLAIN TEXT
    # --------------------------------------------------

    if result.get("qr_is_unverified_text", False):

        result["risk_score"] = 0
        result["risk_level"] = "Unverified Content"

        result["recommendation"] = (
            "This QR code contains plain text, not a web URL. "
            "Its safety has not been verified. Review the content "
            "carefully. Never share passwords, OTPs, PINs or "
            "confidential information."
        )

        explanation = (
            "This QR code contains plain text. No URL risk score "
            "was calculated because the content is not a web address. "
            "The text has not been verified as safe."
        )

    # --------------------------------------------------
    # HANDLE URL QR CODES
    # --------------------------------------------------

    else:

        risk = calculate_risk(result)

        result["risk_score"] = risk["score"]
        result["risk_level"] = risk["level"]
        result["recommendation"] = risk["recommendation"]

        explanation = generate_explanation(result)

    result["scan_type"] = "qr"

    # Save decoded content only. Do not save uploaded image bytes.
    scan_id = save_scan(
        result,
        "qr",
        decoded_content
    )

    return render_template(
        "result.html",
        result=result,
        explanation=explanation,
        scan_id=scan_id,
        scan_type_name=SCAN_TYPES["qr"]
    )

# --------------------------------------------------
# SHORTENED URL ANALYSIS
# --------------------------------------------------

@app.route("/scan-shortened-url", methods=["POST"])
def scan_shortened_url():

    content = request.form.get("content", "").strip()

    if not content:
        flash("Please enter a shortened URL.", "error")
        return redirect(url_for("home"))

    if len(content) > 2048:
        flash("URL must not exceed 2048 characters.", "error")
        return redirect(url_for("home"))

    # Expand the shortened URL and analyze its destination.
    result = analyze_shortened_url(content)

    if not result or not result.get("valid", False):
        reasons = result.get("reasons", []) if isinstance(result, dict) else []

        message = (
            reasons[0]
            if reasons
            else "Unable to analyze the shortened URL."
        )

        flash(message, "error")
        return redirect(url_for("home"))

    result["scan_type"] = "shortened_url"

    # Preserve the risk score calculated by the shortened URL scanner.
    explanation = generate_explanation(result)

    # Save the original submitted URL in the existing scan history.
    scan_id = save_scan(
        result,
        "shortened_url",
        content
    )

    return render_template(
        "result.html",
        result=result,
        explanation=explanation,
        scan_id=scan_id,
        scan_type_name=SCAN_TYPES["shortened_url"]
    )


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

@app.route("/dashboard")
def dashboard():

    total_scans = get_total_scans()

    statistics = get_risk_statistics()
    category_statistics = get_scan_type_statistics()

    # MACHINE LEARNING ANALYTICS
    ml_statistics = get_ml_statistics()

    # RULE-BASED VS ML COMPARISON
    comparison_statistics = get_ml_comparison_statistics()

    # RISK COUNTS
    high_count = (
        statistics.get("High Risk", 0)
        + statistics.get("High", 0)
    )

    medium_count = (
        statistics.get("Medium Risk", 0)
        + statistics.get("Medium", 0)
    )

    low_count = (
        statistics.get("Low Risk", 0)
        + statistics.get("Low", 0)
    )

    # Plain-text QR scans are intentionally kept separate from Low Risk.
    unverified_count = statistics.get("Unverified Content", 0)

    # RISK PERCENTAGES
    if total_scans > 0:

        high_percent = (high_count / total_scans) * 100
        medium_percent = (medium_count / total_scans) * 100
        low_percent = (low_count / total_scans) * 100
        unverified_percent = (unverified_count / total_scans) * 100

    else:

        high_percent = 0
        medium_percent = 0
        low_percent = 0
        unverified_percent = 0

    # ----------------------------------------------
    # WEEKLY ANALYTICS - LAST 7 DAYS
    # ----------------------------------------------

    daily_data = get_daily_scan_trend(7)

    daily_labels = []
    daily_values = []

    for i in range(6, -1, -1):

        current_day = date.today() - timedelta(days=i)

        day_key = current_day.strftime("%Y-%m-%d")

        daily_labels.append(
            current_day.strftime("%d %b")
        )

        daily_values.append(
            daily_data.get(day_key, 0)
        )

    # ----------------------------------------------
    # MONTHLY ANALYTICS - LAST 6 MONTHS
    # ----------------------------------------------

    monthly_data = get_monthly_scan_trend(6)

    monthly_labels = []
    monthly_values = []

    today = date.today()

    for i in range(5, -1, -1):

        month_index = today.year * 12 + today.month - 1 - i

        year = month_index // 12
        month = month_index % 12 + 1

        month_key = f"{year}-{month:02d}"

        monthly_labels.append(
            date(year, month, 1).strftime("%b %Y")
        )

        monthly_values.append(
            monthly_data.get(month_key, 0)
        )

    # ----------------------------------------------
    # RECENT SCANS
    # ----------------------------------------------

    recent_scans = get_scan_history(5)

    # ----------------------------------------------
    # RENDER DASHBOARD
    # ----------------------------------------------

    return render_template(
        "dashboard.html",

        total_scans=total_scans,

        high_count=high_count,
        medium_count=medium_count,
        low_count=low_count,
        unverified_count=unverified_count,

        high_percent=high_percent,
        medium_percent=medium_percent,
        low_percent=low_percent,
        unverified_percent=unverified_percent,

        statistics=statistics,
        category_statistics=category_statistics,

        daily_labels=daily_labels,
        daily_values=daily_values,

        monthly_labels=monthly_labels,
        monthly_values=monthly_values,

        recent_scans=recent_scans,

        ml_statistics=ml_statistics,

        comparison_statistics=comparison_statistics
    )


# --------------------------------------------------
# DELETE INDIVIDUAL SCAN
# --------------------------------------------------

@app.route("/delete-scan/<int:scan_id>", methods=["POST"])
def delete_individual_scan(scan_id):

    deleted = delete_scan(scan_id)

    if deleted:
        flash(
            f"Scan #{scan_id} deleted successfully.",
            "success"
        )
    else:
        flash(
            f"Scan #{scan_id} was not found.",
            "error"
        )

    return redirect(url_for("dashboard"))


# --------------------------------------------------
# SCAN HISTORY
# --------------------------------------------------

@app.route("/history")
def history():

    records = get_scan_history(100)

    return render_template(
        "history.html",
        records=records
    )


# --------------------------------------------------
# INDIVIDUAL SCAN DETAILS
# --------------------------------------------------

@app.route("/scan/<int:scan_id>")
def scan_details(scan_id):

    record = get_scan_by_id(scan_id)

    if not record:
        flash("Scan record not found.", "error")
        return redirect(url_for("history"))

    try:
        reasons = json.loads(record["reasons"] or "[]")

        if not isinstance(reasons, list):
            reasons = []

    except (ValueError, TypeError):
        reasons = []

    record["reasons"] = reasons

    # Parse the saved shortened-URL redirect chain for the details template.
    # The template expects a list, not the raw JSON string stored in SQLite.
    raw_redirect_chain = record.get("redirect_chain") or "[]"

    try:
        redirect_chain = (
            json.loads(raw_redirect_chain)
            if isinstance(raw_redirect_chain, str)
            else raw_redirect_chain
        )

        if not isinstance(redirect_chain, list):
            redirect_chain = []

        # Keep only non-empty string entries to make template rendering safe
        # and predictable for older or malformed database records.
        redirect_chain = [
            str(item).strip()
            for item in redirect_chain
            if isinstance(item, str) and item.strip()
        ]

    except (ValueError, TypeError, json.JSONDecodeError):
        redirect_chain = []

    record["redirect_chain"] = redirect_chain
        # Parse saved Domain Intelligence JSON.
    raw_domain_intelligence = record.get("domain_intelligence")

    try:
        domain_intelligence = (
            json.loads(raw_domain_intelligence)
            if isinstance(raw_domain_intelligence, str)
            else raw_domain_intelligence
        )

        if not isinstance(domain_intelligence, dict):
            domain_intelligence = None

    except (ValueError, TypeError):
        domain_intelligence = None

    record["domain_intelligence"] = domain_intelligence
    record["urls_observed"] = len(redirect_chain)
    record["redirect_steps"] = max(len(redirect_chain) - 1, 0)

    # Keep the Scan Details wording consistent with the PDF report.
    if str(record.get("scan_type") or "").lower() == "shortened_url":
        normalized_reasons = []

        for reason in reasons:
            reason_text = str(reason).strip()
            reason_lower = reason_text.lower()

            if reason_lower.startswith((
                "redirects inspected:",
                "redirect steps:",
                "urls observed:"
            )):
                continue

            normalized_reasons.append(reason_text)

        normalized_reasons.append(
            f"Redirect steps: {record['redirect_steps']} across "
            f"{record['urls_observed']} observed URL entries."
        )

        reasons = normalized_reasons
        record["reasons"] = reasons

    result = {
        "valid": True,
        "risk_score": record["risk_score"],
        "risk_level": record["risk_level"],
        "reasons": reasons,
        "recommendation": record["recommendation"],
        "domain": record["domain"]
    }

    explanation = generate_explanation(result)

    return render_template(
        "scan_details.html",
        record=record,
        explanation=explanation
    )


# --------------------------------------------------
# CLEAR SCAN HISTORY
# --------------------------------------------------

@app.route("/clear-history", methods=["POST"])
def clear_history():

    delete_all_scans()

    flash("Scan history cleared successfully.", "success")

    return redirect(url_for("history"))


# --------------------------------------------------
# DOWNLOAD PDF REPORT
# --------------------------------------------------

@app.route("/report/<int:scan_id>")
def download_report(scan_id):

    record = get_scan_by_id(scan_id)

    if not record:
        flash("Scan record not found.", "error")
        return redirect(url_for("history"))

    try:
        reasons = json.loads(record["reasons"] or "[]")

        if not isinstance(reasons, list):
            reasons = []

    except (ValueError, TypeError):
        reasons = []

    try:

        pdf_content = create_pdf_report(
            record,
            reasons
        )

    except Exception:

        app.logger.exception(
            "Unable to generate PDF report for scan %s",
            scan_id
        )

        flash("Unable to generate the PDF report.", "error")

        return redirect(
            url_for("scan_details", scan_id=scan_id)
        )

    response = make_response(pdf_content)

    response.headers["Content-Type"] = "application/pdf"

    response.headers["Content-Disposition"] = (
        f"attachment; filename=LinkShield_Report_{scan_id}.pdf"
    )

    response.headers["Content-Length"] = len(pdf_content)
    response.headers["X-Content-Type-Options"] = "nosniff"

    return response


# --------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------

@app.route("/about")
def about():

    return render_template("about.html")


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/health")
def health():

    return {
        "status": "LinkShield is running",
        "database": "connected"
    }


# --------------------------------------------------
# CSRF ERROR HANDLER
# --------------------------------------------------

@app.errorhandler(CSRFError)
def handle_csrf_error(error):

    return (
        "Security validation failed. "
        "Please refresh the page and try again.",
        400
    )


# --------------------------------------------------
# 404 ERROR PAGE
# --------------------------------------------------

@app.errorhandler(404)
def page_not_found(error):

    return render_template("404.html"), 404


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        debug=app.config["DEBUG"]
    )
