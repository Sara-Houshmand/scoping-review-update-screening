"""
Scoping Review Screener.

PyQt5 application loading the model exported by
04_train_final_model.py (app/model/). Upload an Excel or CSV file with Title and Abstract
columns; every record gets Included / Manual Screening Required / Excluded from the model's
logit (paper Section 2.8), and the results can be saved back to Excel.

    python app/screening_app.py
"""
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent))   # project root: config.py and the screening package

import config as C  # noqa: E402
from screening.data import clean_text, combine, find_column, read_table, save_excel  # noqa: E402
from screening.metrics import EXCLUDED, INCLUDED, MANUAL, dispositions  # noqa: E402
from screening.models import build_model  # noqa: E402
from transformers import AutoTokenizer, BertConfig  # noqa: E402

from PyQt5.QtCore import QSize, Qt  # noqa: E402
from PyQt5.QtGui import QIcon  # noqa: E402
from PyQt5.QtWidgets import (  # noqa: E402
    QApplication, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel, QMainWindow, QMessageBox,
    QProgressDialog, QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

MODEL_DIR = APP_DIR / "model"


class Screener:
    """Loads the exported model once and scores title + abstract texts."""

    def __init__(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        if not (model_dir / "model.pth").exists():
            raise FileNotFoundError(f"No trained model in {model_dir}. Run 04_train_final_model.py first.")
        self.cfg = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"))
        self.model = build_model(self.cfg["arch"], bert_config=BertConfig.from_pretrained(str(model_dir / "bert")),
                                 dropout=self.cfg["dropout"])
        state = torch.load(model_dir / "model.pth", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def score(self, texts, progress=None, batch_size=8):
        """Logit per text; progress(n_done) returning False cancels (returns None)."""
        logits = []
        for start in range(0, len(texts), batch_size):
            enc = self.tokenizer(texts[start:start + batch_size], padding="max_length", truncation=True,
                                 max_length=self.cfg["max_len"], return_tensors="pt")
            out = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
            logits.extend(out.float().cpu().tolist())
            if progress is not None and not progress(len(logits)):
                return None
        return np.array(logits)


def screen(df, screener, progress=None):
    """Adds Logit, Probability and Label columns; None if cancelled."""
    titles = df[find_column(df, "Title")].map(clean_text)
    try:
        abstracts = df[find_column(df, "Abstract")].map(lambda v: clean_text(v, C.ABSTRACT_PLACEHOLDERS))
    except KeyError:
        abstracts = titles.map(lambda _: "")
    logits = screener.score([combine(t, a) for t, a in zip(titles, abstracts)], progress)
    if logits is None:
        return None
    out = df.copy()
    out["Logit"] = logits.round(4)
    out["Probability"] = (1.0 / (1.0 + np.exp(-logits))).round(4)
    out["Label"] = dispositions(logits, screener.cfg["include_logit"], screener.cfg["exclude_logit"])
    return out


LABEL_COLORS = {
    INCLUDED: ("#0b2e1a", "#2ecc71"),               # bg, border
    MANUAL: ("#2b2208", "#f1c40f"),
    EXCLUDED: ("#2a0f12", "#e74c3c"),
}

APP_QSS = """
QMainWindow { background: #121417; }
QFrame#Header {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #0f172a, stop:1 #111827);
    border-bottom: 1px solid #2a2f3a;
}
QLabel#Title { color: #ffffff; font-size: 16px; font-weight: 700; }
QLabel#Subtitle { color: #cbd5e1; font-size: 11px; }

QFrame#Card {
    background: #171a21;
    border: 1px solid #2a2f3a;
    border-radius: 14px;
}

QPushButton {
    background: #1f2937;
    color: #ffffff;
    border: 1px solid #2a2f3a;
    border-radius: 12px;
    padding: 12px 14px;
    font-size: 14px;
    font-weight: 600;
    text-align: left;
}
QPushButton:hover { background: #253244; }
QPushButton:pressed { background: #1b2431; }
QPushButton:disabled { color: #6b7280; }

QTableWidget {
    background: #171a21;
    color: #e5e7eb;
    border: 1px solid #2a2f3a;
    border-radius: 14px;
    gridline-color: #2a2f3a;
    font-size: 13px;
}
QHeaderView::section {
    background: #111827;
    color: #cbd5e1;
    padding: 8px;
    border: none;
    border-bottom: 1px solid #2a2f3a;
}
QScrollBar:vertical { background: #111827; width: 12px; margin: 0px; }
QScrollBar::handle:vertical { background: #2a2f3a; min-height: 30px; border-radius: 6px; }
QScrollBar::handle:vertical:hover { background: #3a4252; }
"""


class MainWindow(QMainWindow):
    def __init__(self, screener=None, load_error=None):
        super().__init__()
        self.setWindowTitle("Scoping Review Screener")
        self.resize(1100, 700)
        self.setStyleSheet(APP_QSS)
        self.screener = screener
        self.current_df = None
        self._build_ui()
        if load_error:
            self.btn_upload.setEnabled(False)
            self.stats_text.setText(f"Model not loaded:\n{load_error}")

    def _build_ui(self):
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(12)

        # ===== Header =====
        header = QFrame()
        header.setObjectName("Header")
        header.setFixedHeight(64)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(12, 8, 12, 8)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("Scoping Review Screener")
        title.setObjectName("Title")
        subtitle = QLabel("Upload Excel/CSV (Title, Abstract) → Run model → Save results")
        subtitle.setObjectName("Subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header_layout.addLayout(title_box)
        header_layout.addStretch(1)
        root_layout.addWidget(header)

        # ===== Main splitter =====
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left panel (actions + stats)
        left = QFrame()
        left.setObjectName("Card")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(14, 14, 14, 14)
        left_layout.setSpacing(10)
        self.btn_upload = self._btn("Upload file", "upload_icon.png", self.on_file_upload)
        self.btn_save = self._btn("Save Results", "save_icon.png", self.save_results)
        self.btn_save.setEnabled(False)
        left_layout.addWidget(self.btn_upload)
        left_layout.addWidget(self.btn_save)

        stats = QFrame()
        stats.setObjectName("Card")
        stats_layout = QVBoxLayout(stats)
        stats_layout.setContentsMargins(14, 14, 14, 14)
        stats_layout.setSpacing(6)
        stats_title = QLabel("Quick Stats")
        stats_title.setStyleSheet("color:#ffffff; font-weight:700; font-size:14px;")
        self.stats_text = QLabel("No file loaded.")
        self.stats_text.setStyleSheet("color:#cbd5e1;")
        self.stats_text.setWordWrap(True)
        stats_layout.addWidget(stats_title)
        stats_layout.addWidget(self.stats_text)
        left_layout.addWidget(stats)
        left_layout.addStretch(1)

        # Right panel (table)
        right = QFrame()
        right.setObjectName("Card")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(14, 14, 14, 14)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Title", "Probability", "Label"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        right_layout.addWidget(self.table)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        left.setMinimumWidth(320)
        root_layout.addWidget(splitter)
        self.setCentralWidget(root)

    def _btn(self, text, icon_name, callback):
        b = QPushButton(text)
        b.setIcon(QIcon(str(APP_DIR / icon_name)))
        b.setIconSize(QSize(22, 22))
        b.setMinimumHeight(48)
        b.clicked.connect(callback)
        return b

    def on_file_upload(self):
        filepath, _ = QFileDialog.getOpenFileName(self, "Upload file", "", "Excel or CSV (*.xlsx *.xls *.csv)")
        if not filepath:
            return
        try:
            df = read_table(filepath)
            find_column(df, "Title")
        except Exception as exc:
            QMessageBox.warning(self, "Cannot read file", str(exc))
            return

        progress = QProgressDialog("Evaluating articles…", "Cancel", 0, len(df), self)
        progress.setWindowTitle("Please wait")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setStyleSheet("""
            QProgressDialog { background:#171a21; color:#ffffff; }
            QLabel { color:#ffffff; font-size:13px; }
            QPushButton { padding:8px 12px; border-radius:10px; }
        """)
        progress.show()

        def report(n_done):
            progress.setValue(n_done)
            QApplication.processEvents()
            return not progress.wasCanceled()

        result = screen(df, self.screener, report)
        progress.close()
        if result is None or len(result) == 0:
            return
        self.current_df = result
        self.btn_save.setEnabled(True)
        self._populate_table(result)
        self._update_stats(result)

    def _populate_table(self, df):
        titles = df[find_column(df, "Title")]
        self.table.setRowCount(0)
        self.table.setRowCount(len(df))
        for r, (title, prob, label) in enumerate(zip(titles, df["Probability"], df["Label"])):
            item_title = QTableWidgetItem(str(title))
            item_title.setToolTip(str(title))
            self.table.setItem(r, 0, item_title)
            item_prob = QTableWidgetItem(f"{prob:.3f}")
            item_prob.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(r, 1, item_prob)
            bg, border = LABEL_COLORS.get(str(label), ("#1f2937", "#64748b"))
            self.table.setItem(r, 2, QTableWidgetItem(""))
            self.table.setCellWidget(r, 2, self._label_chip(str(label), bg, border))
        self.table.resizeRowsToContents()

    def _label_chip(self, text, bg, border):
        w = QLabel(text)
        w.setAlignment(Qt.AlignCenter)
        w.setStyleSheet(f"""
            QLabel {{
                background: {bg};
                border: 1px solid {border};
                color: #ffffff;
                border-radius: 10px;
                padding: 6px 10px;
                font-weight: 700;
                min-width: 200px;
            }}
        """)
        return w

    def _update_stats(self, df):
        counts = df["Label"].value_counts().to_dict()
        self.stats_text.setText(
            f"Total: {len(df)}\n"
            f"Included: {counts.get(INCLUDED, 0)}\n"
            f"Manual Screening Required: {counts.get(MANUAL, 0)}\n"
            f"Excluded: {counts.get(EXCLUDED, 0)}\n\n"
            f"Model: {self.screener.cfg.get('stage', '')}\n"
            f"Trained on: {self.screener.cfg.get('trained_on', '')}"
        )

    def save_results(self):
        if self.current_df is None:
            QMessageBox.warning(self, "Warning", "No data to save. Upload and evaluate first.")
            return
        filepath, _ = QFileDialog.getSaveFileName(self, "Save Excel file", "", "Excel files (*.xlsx)")
        if not filepath:
            return
        if not filepath.endswith(".xlsx"):
            filepath += ".xlsx"
        save_excel(self.current_df, filepath)
        QMessageBox.information(self, "Saved", f"Results were saved to:\n{filepath}")


def main():
    app = QApplication(sys.argv)
    try:
        screener, error = Screener(), None
    except Exception as exc:
        traceback.print_exc()
        screener, error = None, str(exc)
    try:
        w = MainWindow(screener, error)
        w.show()
        sys.exit(app.exec_())
    except Exception:
        err = traceback.format_exc()
        print(err)
        msg = QMessageBox()
        msg.setIcon(QMessageBox.Critical)
        msg.setWindowTitle("App crashed")
        msg.setText("An exception occurred. See details below:")
        msg.setDetailedText(err)
        msg.exec_()


if __name__ == "__main__":
    main()
