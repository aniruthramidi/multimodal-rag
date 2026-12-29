#!/usr/bin/env python3
"""Generate data/sample_docs/annual_report.pdf — a small annual report with
prose, a revenue table and an architecture-diagram image, so every modality
of the pipeline has something real to retrieve."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "sample_docs" / "annual_report.pdf"
DIAGRAM = ROOT / "data" / "sample_docs" / "_architecture_diagram.png"


def make_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    boxes = [
        (0.3, "Mobile / Web\nClient"),
        (2.7, "API Gateway\n(auth + rate limit)"),
        (5.1, "Tracking\nService"),
        (7.5, "PostgreSQL\n+ Redis Cache"),
    ]
    for x, label in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.4), 2.0, 1.4,
                boxstyle="round,pad=0.08",
                facecolor="#0b2a3c", edgecolor="#00b4d8", linewidth=1.6,
            )
        )
        ax.text(x + 1.0, 2.1, label, ha="center", va="center",
                color="white", fontsize=9, weight="bold")
    for x in (2.3, 4.7, 7.1):
        ax.add_patch(
            FancyArrowPatch((x, 2.1), (x + 0.4, 2.1),
                            arrowstyle="->", mutation_scale=16, color="#00b4d8")
        )
    ax.text(5, 3.5, "Dacovo System Architecture", ha="center",
            fontsize=13, weight="bold", color="#0b2a3c")
    fig.tight_layout()
    fig.savefig(DIAGRAM, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return DIAGRAM


def make_pdf() -> Path:
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Dacovo Annual Report 2026", styles["Title"]),
        Spacer(1, 0.4 * cm),
        Paragraph("1. Authentication Flow", styles["Heading1"]),
        Paragraph(
            "Users sign in with a one-time password sent to their phone. The "
            "client requests an OTP, the API gateway verifies the code, and "
            "the tracking service issues a short-lived access token plus a "
            "refresh token. Every later request carries the access token; "
            "the gateway rejects expired tokens and asks the client to "
            "refresh. Parcel OTPs from couriers are stored separately in an "
            "encrypted vault and are never used for login.",
            styles["BodyText"],
        ),
        Spacer(1, 0.4 * cm),
        Paragraph("2. System Architecture", styles["Heading1"]),
        Paragraph(
            "The platform is split into a client, an API gateway, a tracking "
            "service and the data layer, as shown in the diagram below.",
            styles["BodyText"],
        ),
        Spacer(1, 0.3 * cm),
        Image(str(make_diagram()), width=16 * cm, height=6.4 * cm),
        Paragraph(
            "Figure 1: Architecture diagram — client talks to the API gateway, "
            "which routes to the tracking service backed by PostgreSQL and a "
            "Redis cache.",
            styles["BodyText"],
        ),
        Spacer(1, 0.4 * cm),
        Paragraph("3. Quarterly Revenue", styles["Heading1"]),
        Paragraph(
            "Revenue grew every quarter as courier partnerships expanded "
            "across India. The detailed numbers are in the table below.",
            styles["BodyText"],
        ),
        Spacer(1, 0.3 * cm),
    ]
    data = [
        ["Quarter", "Revenue (USD millions)", "Active Users", "Growth %"],
        ["Q1", "1.2", "42000", "8"],
        ["Q2", "1.9", "61000", "14"],
        ["Q3", "3.1", "98000", "22"],
        ["Q4", "4.8", "150000", "31"],
    ]
    table = Table(data, colWidths=[3 * cm, 5 * cm, 4 * cm, 3 * cm])
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#0b2a3c")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b2a3c")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story += [
        table,
        Spacer(1, 0.4 * cm),
        Paragraph("4. Key Findings", styles["Heading1"]),
        Paragraph(
            "Key findings for 2026: revenue reached 4.8 million USD in Q4, "
            "active users grew to 150000, the scam detector blocked "
            "fraudulent delivery messages, and Gmail auto-import became the "
            "most used way to add parcels. The architecture diagram in "
            "section 2 shows how the gateway protects the tracking service, "
            "and the revenue table in section 3 shows growth accelerating "
            "each quarter.",
            styles["BodyText"],
        ),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(OUT), pagesize=A4).build(story)
    return OUT


if __name__ == "__main__":
    print(make_pdf())
