from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analytics.performance import PerformanceSummarizer
from analytics.seat_monitor import format_duration_hms
from config import Config, get_config
from utils.logger import get_logger

logger = get_logger(__name__)

_C = get_config().dashboard
_PRIMARY, _ACCENT, _SUCCESS, _DANGER = (
    _C.primary_color,
    _C.accent_color,
    _C.success_color,
    _C.danger_color,
)


@dataclass
class ReportSummary:
    generated_at: datetime
    period_label: str
    denominator_mode: str
    total_seats: int
    active_seats: int
    avg_utilization_pct: float
    avg_score: float
    total_on_seat_hours: float
    total_away_hours: float
    seats_meeting_target: int
    total_alerts: int
    top_seat: str

    def as_rows(self) -> List[Tuple[str, str]]:
        return [
            ("Scope / Period", self.period_label),
            ("Denominator mode", "Full shift target" if self.denominator_mode == "shift" else "Observed window"),
            ("Monitored seats", f"{self.active_seats} active / {self.total_seats} configured"),
            ("Average seat utilization", f"{self.avg_utilization_pct:.1f}%"),
            ("Average performance score", f"{self.avg_score:.1f} / 100"),
            ("Total on-seat time", f"{self.total_on_seat_hours:.2f} hrs"),
            ("Total away time", f"{self.total_away_hours:.2f} hrs"),
            ("Seats meeting target", f"{self.seats_meeting_target} / {self.total_seats}"),
            ("Top performer / seat", self.top_seat),
            ("Alerts logged", str(self.total_alerts)),
            ("Generated", f"{self.generated_at:%Y-%m-%d %H:%M:%S}"),
        ]


class ReportGenerator:
    """Builds multi-criteria Excel, PDF, and CSV seat-monitoring performance reports."""

    def __init__(
        self,
        db: Any,
        config: Optional[Config] = None,
        run_session_id: Optional[str] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        denominator_mode: Optional[str] = None,
    ) -> None:
        self.db = db
        self.config = config or get_config()
        self.run_session_id = run_session_id
        self.start_date = start_date
        self.end_date = end_date
        self.denominator_mode = (
            denominator_mode or self.config.seat_monitoring.denominator_mode
        )
        self.summarizer = PerformanceSummarizer(self.config)
        self._data = self._gather()

    def _gather(self) -> Dict[str, Any]:
        if self.run_session_id:
            perf = self.summarizer.summarize_run_session(
                self.db,
                self.run_session_id,
                denominator_mode=self.denominator_mode,
            )
            intervals = self.db.get_seat_sessions(
                run_session_id=self.run_session_id, limit=5000
            )
            hourly = []
            daily_series = []
        else:
            today = datetime.now().date()
            s_date = self.start_date or today
            e_date = self.end_date or today
            perf = self.summarizer.summarize_date_range(
                self.db,
                start_date=s_date,
                end_date=e_date,
                denominator_mode=self.denominator_mode,
            )
            intervals = self.db.get_seat_sessions(
                since=datetime.combine(s_date, datetime.min.time()),
                until=datetime.combine(e_date, datetime.max.time()),
                limit=5000,
            )
            hourly = perf.get("hourly_matrix", [])
            daily_series = perf.get("daily_series", [])

        alerts = self.db.get_alerts(limit=1000)
        records = perf.get("records", [])
        tk = perf.get("team_kpis", {})

        scorecard_df = pd.DataFrame(
            [
                {
                    "Seat": r.seat_name,
                    "Employee ID": r.employee_code or "—",
                    "Employee Name": r.employee_name,
                    "Department": r.department,
                    "On-Seat Time": format_duration_hms(r.on_seat_seconds),
                    "On-Seat (min)": round(r.on_seat_seconds / 60.0, 1),
                    "Away Time": format_duration_hms(r.away_seconds),
                    "Away (min)": round(r.away_seconds / 60.0, 1),
                    "Utilization %": r.utilization_pct,
                    "Breaks": r.break_count,
                    "Longest Stretch (min)": round(r.longest_stretch_seconds / 60.0, 1),
                    "Longest Away (min)": round(r.longest_away_seconds / 60.0, 1),
                    "Late (min)": r.late_minutes,
                    "Early Exit (min)": r.early_exit_minutes,
                    "Consistency %": r.consistency_pct,
                    "Score: Utilization": r.score_utilization,
                    "Score: Breaks": r.score_break_compliance,
                    "Score: Focus": r.score_focus_continuity,
                    "Score: Adherence": (
                        r.score_shift_adherence
                        if r.score_shift_adherence is not None
                        else "N/A"
                    ),
                    "Composite Score": r.composite_score,
                    "Band": r.performance_band,
                }
                for r in records
            ]
        )

        intervals_df = pd.DataFrame(
            [
                {
                    "Run Session": iv.run_session_id,
                    "Seat": iv.seat_name,
                    "Employee ID": iv.employee_code or "—",
                    "Employee Name": iv.employee_name,
                    "State": iv.state,
                    "Start Time": iv.start_time,
                    "End Time": iv.end_time,
                    "Duration (s)": round(float(iv.duration_seconds or 0.0), 1),
                }
                for iv in intervals
            ]
        )

        hourly_df = pd.DataFrame(hourly)
        daily_df = pd.DataFrame(daily_series)
        alerts_df = pd.DataFrame(
            [
                {
                    "Type": a.alert_type,
                    "Severity": a.severity,
                    "Message": a.message,
                    "Timestamp": a.timestamp,
                }
                for a in alerts
            ]
        )

        summary = ReportSummary(
            generated_at=datetime.now(),
            period_label=perf.get("period_label", "Report"),
            denominator_mode=self.denominator_mode,
            total_seats=int(tk.get("total_seats", 0)),
            active_seats=int(tk.get("active_seats", 0)),
            avg_utilization_pct=float(tk.get("avg_utilization_pct", 0.0)),
            avg_score=float(tk.get("avg_score", 0.0)),
            total_on_seat_hours=float(tk.get("total_on_seat_hours", 0.0)),
            total_away_hours=float(tk.get("total_away_hours", 0.0)),
            seats_meeting_target=int(tk.get("seats_meeting_target", 0)),
            total_alerts=len(alerts),
            top_seat=str(tk.get("top_seat", "—")),
        )

        return {
            "summary": summary,
            "scorecard": scorecard_df,
            "intervals": intervals_df,
            "hourly": hourly_df,
            "daily": daily_df,
            "alerts": alerts_df,
            "records": records,
        }

    @property
    def summary(self) -> ReportSummary:
        return self._data["summary"]

    def build_csv(self, dataset: str = "scorecard") -> bytes:
        df: pd.DataFrame = self._data.get(dataset, pd.DataFrame())
        return df.to_csv(index=False).encode("utf-8")

    def build_excel(self, path: Optional[Path] = None) -> bytes:
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter

        buffer = io.BytesIO()
        summary_df = pd.DataFrame(self.summary.as_rows(), columns=["Metric", "Value"])
        sheets = {
            "Summary": summary_df,
            "Employee Scorecard": self._data["scorecard"],
            "Hourly Matrix": self._data["hourly"],
            "Daily History": self._data["daily"],
            "Seat Intervals": self._data["intervals"],
            "Alerts": self._data["alerts"],
        }

        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            for name, df in sheets.items():
                (df if not df.empty else pd.DataFrame({"(no data)": []})).to_excel(
                    writer, sheet_name=name, index=False
                )

            header_fill = PatternFill("solid", fgColor=_PRIMARY.lstrip("#"))
            header_font = Font(bold=True, color="FFFFFF")
            for name in sheets:
                ws = writer.sheets[name]
                for cell in ws[1]:
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = Alignment(horizontal="center")
                for col_idx, col in enumerate(ws.columns, start=1):
                    width = max(
                        (len(str(c.value)) for c in col if c.value is not None), default=10
                    )
                    ws.column_dimensions[get_column_letter(col_idx)].width = min(42, width + 3)
                ws.freeze_panes = "A2"

        data = buffer.getvalue()
        if path is not None:
            Path(path).write_bytes(data)
        return data

    def _chart_png(self, kind: str) -> Optional[bytes]:
        fig, ax = plt.subplots(figsize=(6.4, 2.7), dpi=130)
        fig.patch.set_facecolor("white")
        ok = True

        if kind == "seat_split":
            df = self._data["scorecard"]
            if df.empty:
                ok = False
            else:
                top = df.head(15)
                labels = [str(x)[:16] for x in top["Employee Name"]]
                ax.bar(labels, top["On-Seat (min)"], label="On-Seat (min)", color=_SUCCESS)
                ax.bar(
                    labels,
                    top["Away (min)"],
                    bottom=top["On-Seat (min)"],
                    label="Away (min)",
                    color=_DANGER,
                )
                ax.set_title("On-Seat vs Away Time by Employee / Seat")
                ax.set_ylabel("Minutes")
                ax.legend(fontsize=7)
                ax.tick_params(axis="x", labelsize=6, rotation=25)
        elif kind == "scores":
            df = self._data["scorecard"]
            if df.empty:
                ok = False
            else:
                top = df.head(15)
                labels = [str(x)[:16] for x in top["Employee Name"]]
                ax.bar(labels, top["Composite Score"], color=_PRIMARY)
                ax.axhline(85, color=_SUCCESS, linestyle="--", linewidth=1, label="Target (85)")
                ax.set_ylim(0, 105)
                ax.set_title("Composite Performance Score Ranking")
                ax.set_ylabel("Score (0-100)")
                ax.legend(fontsize=7)
                ax.tick_params(axis="x", labelsize=6, rotation=25)
        elif kind == "hourly":
            df = self._data["hourly"]
            if df.empty:
                ok = False
            else:
                grp = df.groupby("hour_label", as_index=False)["on_seat_minutes"].mean()
                ax.plot(grp["hour_label"], grp["on_seat_minutes"], color=_ACCENT, linewidth=2, marker="o")
                ax.set_title("Average On-Seat Minutes by Hour")
                ax.set_ylabel("Minutes / Seat")
                ax.tick_params(axis="x", labelsize=6, rotation=30)
        else:
            ok = False

        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        if not ok:
            plt.close(fig)
            return None
        out = io.BytesIO()
        fig.savefig(out, format="png", facecolor="white")
        plt.close(fig)
        return out.getvalue()

    def build_pdf(self, path: Optional[Path] = None) -> bytes:
        from fpdf import FPDF

        pdf = FPDF(orientation="P", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        primary = _hex_rgb(_PRIMARY)
        pdf.set_fill_color(*primary)
        pdf.rect(0, 0, 210, 24, style="F")
        pdf.set_xy(10, 7)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, _pdf_safe("Employee Seat Monitor - Performance Report"), ln=1)
        pdf.set_text_color(30, 30, 30)
        pdf.ln(10)

        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Executive Summary", ln=1)
        pdf.set_font("Helvetica", "", 10)
        for label, value in self.summary.as_rows():
            pdf.set_fill_color(240, 241, 245)
            pdf.cell(68, 7, _pdf_safe(f"  {label}"), border=0, fill=True)
            pdf.cell(0, 7, _pdf_safe(f"  {value}"), border=0, ln=1)
        pdf.ln(4)

        df = self._data["scorecard"]
        if not df.empty:
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 8, "Employee Seat Scorecard", ln=1)
            pdf.set_font("Helvetica", "B", 8)
            cols = [
                ("Employee / Seat", 44),
                ("Seat", 24),
                ("On-Seat", 24),
                ("Away", 22),
                ("Util %", 18),
                ("Breaks", 16),
                ("Score", 18),
                ("Band", 24),
            ]
            pdf.set_fill_color(230, 233, 245)
            for title, w in cols:
                pdf.cell(w, 7, _pdf_safe(title), border=1, fill=True)
            pdf.ln()

            pdf.set_font("Helvetica", "", 8)
            for _, row in df.head(25).iterrows():
                vals = [
                    str(row["Employee Name"])[:22],
                    str(row["Seat"])[:12],
                    str(row["On-Seat Time"]),
                    str(row["Away Time"]),
                    f"{row['Utilization %']:.1f}%",
                    str(row["Breaks"]),
                    f"{row['Composite Score']:.1f}",
                    str(row["Band"]),
                ]
                for (_, w), v in zip(cols, vals):
                    pdf.cell(w, 6, _pdf_safe(v), border=1)
                pdf.ln()
            pdf.ln(4)

        for kind, title in (
            ("seat_split", "On-Seat vs Away Time"),
            ("scores", "Composite Performance Scores"),
            ("hourly", "Hourly Seat Occupancy"),
        ):
            png = self._chart_png(kind)
            if png is None:
                continue
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 7, _pdf_safe(title), ln=1)
            pdf.image(io.BytesIO(png), w=182)
            pdf.ln(3)

        pdf.set_y(-12)
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(150, 150, 150)
        pdf.cell(
            0,
            6,
            _pdf_safe(f"Generated by Employee Seat Monitor · {datetime.now():%Y-%m-%d %H:%M}"),
            align="C",
        )

        data = bytes(pdf.output())
        if path is not None:
            Path(path).write_bytes(data)
        return data

    def generate(self, fmt: str = "pdf", title: Optional[str] = None) -> Path:
        fmt = fmt.lower()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = self.config.paths.reports
        out_dir.mkdir(parents=True, exist_ok=True)

        if fmt == "excel":
            path = out_dir / f"seat_performance_{stamp}.xlsx"
            self.build_excel(path)
        elif fmt == "pdf":
            path = out_dir / f"seat_performance_{stamp}.pdf"
            self.build_pdf(path)
        elif fmt == "csv":
            path = out_dir / f"seat_scorecard_{stamp}.csv"
            path.write_bytes(self.build_csv("scorecard"))
        else:
            raise ValueError(f"Unsupported report format: {fmt}")

        if self.db is not None and hasattr(self.db, "add_report"):
            self.db.add_report(
                title or f"Seat Performance Report ({self.summary.period_label})",
                fmt,
                str(path),
            )
        logger.info("Generated %s report: %s", fmt, path)
        return path


def _hex_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


_UNICODE_MAP = {
    "—": "-",
    "–": "-",
    "→": "->",
    "·": "-",
    "…": "...",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
}


def _pdf_safe(text: str) -> str:
    for uni, repl in _UNICODE_MAP.items():
        text = text.replace(uni, repl)
    return text.encode("latin-1", "replace").decode("latin-1")
