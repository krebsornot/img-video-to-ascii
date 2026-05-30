import sys
import json
import time
import difflib
import traceback
import re
import os
import py_compile
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFileDialog, QMessageBox,
    QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QTextEdit,
    QListWidget, QTreeWidget, QTreeWidgetItem,
    QSplitter, QComboBox, QFrame, QLineEdit, QPlainTextEdit,
    QGridLayout
)

APP_NAME = "NumaForge Claude"
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CONFIG_PATH = DATA_DIR / "config.json"
ALLOWED_EXTENSIONS = {".py", ".js", ".ts", ".json", ".gd", ".cs", ".txt", ".md", ".shader", ".cfg"}
EXCLUDED_DIRS = {".git", "node_modules", "Library", ".import", "bin", "obj", "__pycache__", ".godot", ".vs", ".idea"}
DEFAULT_SYSTEM_RULES = "Du bist ein lokaler Coding-Assistent fuer Games. Antworte ehrlich, erfinde nichts, liefere klare technische Hilfe, bevorzuge vollstaendige brauchbare Ergebnisse, und markiere Unsicherheit deutlich. Wenn ich eine Datei neu schreiben lassen will, gib die komplette Datei in genau einem Codeblock zurueck und keinen Fliesstext ausserhalb davon."


def ensure_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_config():
    ensure_data_dir()
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "api_key": "",
        "model": "claude-sonnet-4-6",
        "temperature": 0.2,
        "max_tokens": 1800,
        "project_path": "",
        "system_rules": DEFAULT_SYSTEM_RULES,
        "histories": {}
    }


def save_config(cfg):
    ensure_data_dir()
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


class ClaudeWorker(QThread):
    chunk = Signal(str)
    finished_ok = Signal(int, int, float)
    failed = Signal(str)

    def __init__(self, api_key, model, max_tokens, temperature, system, user_text):
        super().__init__()
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.system = system
        self.user_text = user_text

    def run(self):
        start = time.time()
        try:
            from anthropic import Anthropic
            client = Anthropic(api_key=self.api_key)
            with client.messages.stream(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=self.system,
                messages=[{"role": "user", "content": self.user_text}],
            ) as stream:
                for text in stream.text_stream:
                    self.chunk.emit(text)
                final = stream.get_final_message()
            usage = getattr(final, "usage", None)
            input_tokens = getattr(usage, "input_tokens", 0) or 0
            output_tokens = getattr(usage, "output_tokens", 0) or 0
            self.finished_ok.emit(input_tokens, output_tokens, time.time() - start)
        except Exception as e:
            self.failed.emit(str(e) + "\n" + traceback.format_exc())


class MetricCard(QFrame):
    def __init__(self, label, value="0"):
        super().__init__()
        self.setObjectName("MetricCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)
        self.label = QLabel(label)
        self.label.setObjectName("MetricLabel")
        self.value = QLabel(value)
        self.value.setObjectName("MetricValue")
        layout.addWidget(self.label)
        layout.addWidget(self.value)

    def set_value(self, value):
        self.value.setText(str(value))


class SectionCard(QFrame):
    def __init__(self, title):
        super().__init__()
        self.setObjectName("SectionCard")
        self.outer = QVBoxLayout(self)
        self.outer.setContentsMargins(14, 14, 14, 14)
        self.outer.setSpacing(10)
        self.title = QLabel(title)
        self.title.setObjectName("SectionTitle")
        self.outer.addWidget(self.title)


class QStackedContainer(QFrame):
    def __init__(self):
        super().__init__()
        self.pages = []
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)

    def add_widget(self, widget):
        widget.setVisible(len(self.pages) == 0)
        self.pages.append(widget)
        self.layout_.addWidget(widget)

    def setCurrentIndex(self, index):
        for i, page in enumerate(self.pages):
            page.setVisible(i == index)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.cfg = load_config()
        self.project_path = Path(self.cfg.get("project_path", "")) if self.cfg.get("project_path") else None
        self.selected_files = []
        self.current_response = ""
        self.worker = None
        self.setWindowTitle(APP_NAME)
        self.resize(1600, 980)
        self.setMinimumSize(1280, 800)
        self.build_ui()
        self.apply_styles()
        self.load_settings_into_ui()
        if self.project_path and self.project_path.exists():
            self.load_project(self.project_path)

    def build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        shell = QHBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        shell.addWidget(splitter)

        self.sidebar = self.build_sidebar()
        self.center = self.build_center()
        self.inspector = self.build_inspector()

        splitter.addWidget(self.sidebar)
        splitter.addWidget(self.center)
        splitter.addWidget(self.inspector)
        splitter.setSizes([320, 920, 360])
        splitter.setChildrenCollapsible(False)

    def build_sidebar(self):
        side = QFrame()
        side.setObjectName("Sidebar")
        layout = QVBoxLayout(side)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        brand = QFrame()
        brand_layout = QHBoxLayout(brand)
        brand_layout.setContentsMargins(4, 2, 4, 8)
        brand_layout.setSpacing(12)
        mark = QFrame()
        mark.setObjectName("BrandMark")
        mark.setFixedSize(38, 38)
        text_box = QVBoxLayout()
        text_box.setContentsMargins(0, 0, 0, 0)
        text_box.setSpacing(2)
        title = QLabel("NumaForge Claude")
        title.setObjectName("BrandTitle")
        subtitle = QLabel("Operational workspace")
        subtitle.setObjectName("BrandSubtitle")
        text_box.addWidget(title)
        text_box.addWidget(subtitle)
        brand_layout.addWidget(mark)
        brand_layout.addLayout(text_box)
        layout.addWidget(brand)

        self.project_card = SectionCard("Projekt")
        self.project_label = QLabel("Kein Projekt geladen")
        self.project_label.setWordWrap(True)
        self.project_label.setObjectName("MutedText")
        self.project_card.outer.addWidget(self.project_label)
        btn_row = QHBoxLayout()
        self.open_btn = QPushButton("Projekt öffnen")
        self.open_btn.clicked.connect(self.pick_project)
        self.settings_btn = QPushButton("Settings")
        self.settings_btn.clicked.connect(lambda: self._jump_to_page(4))
        btn_row.addWidget(self.open_btn)
        btn_row.addWidget(self.settings_btn)
        self.project_card.outer.addLayout(btn_row)
        layout.addWidget(self.project_card)

        nav_card = SectionCard("Navigation")
        self.nav_list = QListWidget()
        self.nav_list.addItems(["Chat", "Dateien", "Verlauf", "Projektinfo", "Settings"])
        self.nav_list.setCurrentRow(0)
        self.nav_list.currentRowChanged.connect(self.on_nav_changed)
        nav_card.outer.addWidget(self.nav_list)
        layout.addWidget(nav_card)

        ext_card = SectionCard("Erlaubte Typen")
        self.ext_input = QLineEdit(", ".join(sorted(ALLOWED_EXTENSIONS)))
        self.ext_input.editingFinished.connect(self.reload_current_project)
        self.ext_input.setPlaceholderText(".py, .gd, .cs ...")
        ext_card.outer.addWidget(self.ext_input)
        layout.addWidget(ext_card)
        layout.addStretch(1)
        return side

    def build_center(self):
        center = QFrame()
        center.setObjectName("Center")
        layout = QVBoxLayout(center)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)

        header = QFrame()
        header.setObjectName("Topbar")
        h = QHBoxLayout(header)
        h.setContentsMargins(16, 14, 16, 14)
        h.setSpacing(14)
        left = QVBoxLayout()
        left.setSpacing(3)
        head_title = QLabel("Operational workspace")
        head_title.setObjectName("TopbarTitle")
        head_sub = QLabel("Safe file editing, rollback protection and visible project context.")
        head_sub.setObjectName("MutedText")
        left.addWidget(head_title)
        left.addWidget(head_sub)
        h.addLayout(left)
        h.addStretch(1)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Chat", "Analyse", "Bugfix", "Refactor", "Neue Datei", "Datei umschreiben"])
        self.model_combo = QComboBox()
        self.model_combo.addItems(["claude-sonnet-4-6", "claude-opus-4-7", "claude-haiku-4-5"])
        self.apply_btn = QPushButton("Apply Diff")
        self.apply_btn.clicked.connect(self.apply_diff_to_selected)
        self.send_btn = QPushButton("Senden")
        self.send_btn.setObjectName("PrimaryButton")
        self.send_btn.clicked.connect(self.send_prompt)
        for widget in [self.mode_combo, self.model_combo, self.apply_btn, self.send_btn]:
            h.addWidget(widget)
        layout.addWidget(header)

        self.stack = QStackedContainer()
        layout.addWidget(self.stack, 1)

        self.chat_page = self.build_chat_page()
        self.files_page = self.build_files_page()
        self.history_page = self.build_history_page()
        self.project_page = self.build_project_page()
        self.settings_page = self.build_settings_page()

        self.stack.add_widget(self.chat_page)
        self.stack.add_widget(self.files_page)
        self.stack.add_widget(self.history_page)
        self.stack.add_widget(self.project_page)
        self.stack.add_widget(self.settings_page)
        self.stack.setCurrentIndex(0)
        return center

    def build_chat_page(self):
        page = QFrame()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        self.chat_output = QPlainTextEdit()
        self.chat_output.setReadOnly(True)
        self.chat_output.setPlaceholderText("Claude-Ausgabe erscheint hier...")
        layout.addWidget(self.chat_output, 1)
        self.chat_output.appendPlainText("┌─ Claude Session ─────────────────────────────────────────\n│ NumaForge Claude ist bereit. Öffne ein Projekt, wähle Dateien und sende einen Prompt.\n└──────────────────────────────────────────────────────────")
        composer = QFrame()
        composer.setObjectName("Composer")
        c = QVBoxLayout(composer)
        c.setContentsMargins(14, 14, 14, 14)
        c.setSpacing(12)
        self.prompt_input = QTextEdit()
        self.prompt_input.setPlaceholderText("Beschreibe deinen Bug, ein Feature oder was Claude mit deinen Dateien tun soll...")
        self.prompt_input.setFixedHeight(120)
        c.addWidget(self.prompt_input)
        bottom = QHBoxLayout()
        self.context_hint = QLabel("Bis zu 8 ausgewählte Dateien gehen in den Kontext.")
        self.context_hint.setObjectName("MutedText")
        bottom.addWidget(self.context_hint)
        bottom.addStretch(1)
        self.add_files_btn = QPushButton("Dateien aktualisieren")
        self.add_files_btn.clicked.connect(self.refresh_preview_only)
        bottom.addWidget(self.add_files_btn)
        c.addLayout(bottom)
        layout.addWidget(composer)
        return page

    def build_files_page(self):
        page = QFrame()
        body = QHBoxLayout(page)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(14)
        self.file_tree = QTreeWidget()
        self.file_tree.setHeaderHidden(True)
        self.file_tree.setSelectionMode(QTreeWidget.ExtendedSelection)
        self.file_tree.itemSelectionChanged.connect(self.on_file_selection_changed)
        body.addWidget(self.file_tree, 4)
        right = QVBoxLayout()
        self.file_list_box = QPlainTextEdit()
        self.file_list_box.setReadOnly(True)
        self.file_list_box.setPlaceholderText("Ausgewählte Dateien")
        self.file_list_box.setFixedHeight(170)
        self.preview_box = QPlainTextEdit()
        self.preview_box.setReadOnly(True)
        self.preview_box.setPlaceholderText("Code-Vorschau der ersten ausgewählten Datei")
        right.addWidget(self.file_list_box)
        right.addWidget(self.preview_box, 1)
        body.addLayout(right, 5)
        return page

    def build_history_page(self):
        page = QFrame()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        self.history_box = QPlainTextEdit()
        self.history_box.setReadOnly(True)
        layout.addWidget(self.history_box)
        return page

    def build_project_page(self):
        page = QFrame()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        self.project_info_box = QPlainTextEdit()
        self.project_info_box.setReadOnly(True)
        self.project_info_box.setPlainText("Projektinformationen erscheinen hier.")
        layout.addWidget(self.project_info_box)
        return page

    def build_settings_page(self):
        page = QFrame()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        self.api_input = QLineEdit()
        self.api_input.setEchoMode(QLineEdit.Password)
        self.api_status = QLabel("Noch nicht getestet")
        self.api_status.setObjectName("MutedText")
        self.temp_input = QLineEdit()
        self.max_tokens_input = QLineEdit()
        self.rules_box = QPlainTextEdit()
        self.rules_box.setFixedHeight(220)
        api_card = SectionCard("API Key")
        api_card.outer.addWidget(self.api_input)
        row = QHBoxLayout()
        test_btn = QPushButton("API Key testen")
        test_btn.clicked.connect(self.test_api_key)
        row.addWidget(test_btn)
        row.addWidget(self.api_status)
        row.addStretch(1)
        api_card.outer.addLayout(row)
        layout.addWidget(api_card)
        for label, widget in [("Temperature", self.temp_input), ("Max Tokens", self.max_tokens_input)]:
            card = SectionCard(label)
            card.outer.addWidget(widget)
            layout.addWidget(card)
        rules_card = SectionCard("System Rules")
        rules_card.outer.addWidget(self.rules_box)
        layout.addWidget(rules_card, 1)
        save = QPushButton("Settings speichern")
        save.setObjectName("PrimaryButton")
        save.clicked.connect(self.save_settings)
        layout.addWidget(save, 0, alignment=Qt.AlignRight)
        return page

    def build_inspector(self):
        panel = QFrame()
        panel.setObjectName("Inspector")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)
        metrics_card = SectionCard("Kontext")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        self.metric_files = MetricCard("Dateien", "0")
        self.metric_tokens = MetricCard("Tokens", "0")
        self.metric_cost = MetricCard("Kosten", "$0.0000")
        self.metric_duration = MetricCard("Dauer", "0.00s")
        cards = [self.metric_files, self.metric_tokens, self.metric_cost, self.metric_duration]
        positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
        for card, pos in zip(cards, positions):
            grid.addWidget(card, *pos)
        metrics_card.outer.addLayout(grid)
        layout.addWidget(metrics_card)
        files_card = SectionCard("Ausgewählte Dateien")
        self.context_files_box = QPlainTextEdit()
        self.context_files_box.setReadOnly(True)
        self.context_files_box.setFixedHeight(170)
        files_card.outer.addWidget(self.context_files_box)
        layout.addWidget(files_card)
        diff_card = SectionCard("Diff / Preview")
        self.diff_box = QPlainTextEdit()
        self.diff_box.setReadOnly(True)
        diff_card.outer.addWidget(self.diff_box)
        layout.addWidget(diff_card, 1)
        return panel

    def apply_styles(self):
        self.setStyleSheet('''
            * { font-family: "Segoe UI"; font-size: 13px; }
            QMainWindow, QWidget { background: #090b0f; color: #ebe7da; }
            QSplitter::handle { background: rgba(255,255,255,0.06); width: 1px; }
            #Sidebar, #Inspector, #Center { background: #090b0f; }
            #Topbar, #Composer, QPlainTextEdit, QTextEdit, QLineEdit, QComboBox, QListWidget, QTreeWidget, #SectionCard, #MetricCard {
                background: #10141a;
                color: #ebe7da;
                border: 1px solid rgba(255,184,77,0.12);
                border-radius: 10px;
            }
            #SectionCard, #MetricCard { background: #10141a; }
            #BrandMark {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #ffc04d, stop:1 #5ad1c8);
                border-radius: 4px;
                border: 1px solid rgba(255,240,214,0.28);
            }
            #BrandTitle { font-size: 16px; font-weight: 700; color: #5ad1c8; letter-spacing: 0.03em; }
            #BrandSubtitle { color: #ffcc6b; font-weight: 600; }
            #MutedText, #MetricLabel { color: #8f98a3; }
            #TopbarTitle { font-size: 17px; font-weight: 700; color: #ffcc6b; letter-spacing: 0.05em; }
            #SectionTitle { color: #5ad1c8; font-size: 11px; text-transform: uppercase; letter-spacing: 0.16em; }
            #MetricValue { font-size: 16px; font-weight: 700; color: #fff1cf; }
            QPlainTextEdit, QTextEdit {
                padding: 10px;
                selection-background-color: #29404c;
                background: #0d1117;
                border-radius: 6px;
            }
            QTextEdit { min-height: 80px; }
            QLineEdit, QComboBox {
                padding: 10px 12px;
                background: #121821;
                border-radius: 6px;
            }
            QListWidget, QTreeWidget {
                padding: 8px;
                background: #0e1319;
                outline: none;
                border-radius: 8px;
            }
            QListWidget::item, QTreeWidget::item {
                padding: 8px 10px;
                border-radius: 4px;
                margin: 2px 0;
                border: 1px solid transparent;
            }
            QListWidget::item:selected, QTreeWidget::item:selected {
                background: #1a2129;
                color: #fff3d7;
                border: 1px solid rgba(90,209,200,0.28);
            }
            QListWidget::item:hover, QTreeWidget::item:hover {
                background: #141b24;
                border: 1px solid rgba(255,192,77,0.12);
            }
            QPushButton {
                background: #161c24;
                border: 1px solid rgba(255,184,77,0.18);
                border-radius: 5px;
                padding: 10px 14px;
                color: #ebe7da;
                font-weight: 600;
            }
            QPushButton:hover {
                background: #1a222c;
                border: 1px solid rgba(90,209,200,0.24);
            }
            QPushButton#PrimaryButton {
                background: #ffbf47;
                color: #15100a;
                border: 1px solid rgba(255,241,207,0.25);
                font-weight: 700;
            }
            QPushButton#PrimaryButton:hover { background: #ffd27a; }
            QScrollBar:vertical { background: transparent; width: 10px; margin: 4px; }
            QScrollBar::handle:vertical {
                background: rgba(255,184,77,0.24);
                border-radius: 5px;
                min-height: 40px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        ''')

    def sanitize_api_key(self, key):
        if key is None:
            return ""
        return key.replace("\u200b", "").replace("\u200e", "").replace("\u200f", "").strip().strip('"').strip("'")

    def looks_like_anthropic_key(self, key):
        return bool(re.match(r"^sk-ant(?:-api\d{2})?-", key or ""))

    def load_settings_into_ui(self):
        self.api_input.setText(self.cfg.get("api_key", ""))
        self.model_combo.setCurrentText(self.cfg.get("model", "claude-sonnet-4-6"))
        self.temp_input.setText(str(self.cfg.get("temperature", 0.2)))
        self.max_tokens_input.setText(str(self.cfg.get("max_tokens", 1800)))
        self.rules_box.setPlainText(self.cfg.get("system_rules", DEFAULT_SYSTEM_RULES))
        self.refresh_history_view()

    def reload_current_project(self):
        if self.project_path and self.project_path.exists():
            self.load_project(self.project_path)

    def test_api_key(self):
        key = self.sanitize_api_key(self.api_input.text())
        self.api_input.setText(key)
        if not key:
            self.api_status.setText("Kein Key eingetragen")
            QMessageBox.warning(self, APP_NAME, "Bitte zuerst einen API Key einfügen.")
            return
        if not self.looks_like_anthropic_key(key):
            self.api_status.setText("Format wirkt ungewöhnlich")
            QMessageBox.warning(self, APP_NAME, "Der Key sieht nicht wie ein Anthropic-Key aus. Prüfe, ob du wirklich einen API-Key aus der Anthropic Console kopiert hast.")
            return
        try:
            from anthropic import Anthropic
            client = Anthropic(api_key=key)
            client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=8,
                messages=[{"role": "user", "content": "hi"}],
            )
            self.api_status.setText("Key funktioniert")
            QMessageBox.information(self, APP_NAME, "API-Key-Test erfolgreich.")
        except Exception as e:
            self.api_status.setText("Test fehlgeschlagen")
            QMessageBox.critical(self, APP_NAME, "API-Key-Test fehlgeschlagen.\n\n" + str(e) + "\n\nPrüfe besonders: falscher Key, falscher Anbieter, unsichtbare Zeichen oder Konflikte mit alten Umgebungsvariablen.")

    def save_settings(self, show_message=True):
        clean_key = self.sanitize_api_key(self.api_input.text())
        self.api_input.setText(clean_key)
        self.cfg["api_key"] = clean_key
        self.cfg["model"] = self.model_combo.currentText().strip()
        try:
            self.cfg["temperature"] = float(self.temp_input.text().strip())
        except Exception:
            self.cfg["temperature"] = 0.2
        try:
            self.cfg["max_tokens"] = int(self.max_tokens_input.text().strip())
        except Exception:
            self.cfg["max_tokens"] = 1800
        self.cfg["system_rules"] = self.rules_box.toPlainText().strip()
        save_config(self.cfg)
        if show_message:
            QMessageBox.information(self, APP_NAME, "Settings gespeichert.")

    def _jump_to_page(self, idx):
        self.nav_list.blockSignals(True)
        self.nav_list.setCurrentRow(idx)
        self.nav_list.blockSignals(False)
        self.stack.setCurrentIndex(idx)

    def on_nav_changed(self, idx):
        self.stack.setCurrentIndex(idx if idx >= 0 else 0)

    def pick_project(self):
        folder = QFileDialog.getExistingDirectory(self, "Projektordner wählen")
        if folder:
            self.load_project(Path(folder))

    def load_project(self, path: Path):
        self.project_path = path
        self.cfg["project_path"] = str(path)
        save_config(self.cfg)
        self.file_tree.clear()
        self.selected_files = []

        root = QTreeWidgetItem([path.name])
        root.setData(0, Qt.UserRole, str(path))
        self.file_tree.addTopLevelItem(root)
        root.setExpanded(True)

        count = 0
        if path.is_file():
            if path.suffix.lower() in self.allowed_extensions():
                count = 1
            else:
                QMessageBox.warning(self, APP_NAME, "Die gewählte Datei entspricht nicht den erlaubten Typen.")
        else:
            count = self.insert_tree(root, path)
            self.expand_all_with_limit(root, 2)

        self.project_label.setText(f"{path}\n{count} indexierte Dateien")
        self.project_info_box.setPlainText(f"Projektpfad: {path}\n\nZusammenfassung:\n{self.get_project_summary()}")
        self.refresh_preview_only()

    def expand_all_with_limit(self, item, depth):
        if depth <= 0:
            return
        item.setExpanded(True)
        for i in range(item.childCount()):
            self.expand_all_with_limit(item.child(i), depth - 1)

    def insert_tree(self, parent_item, path: Path):
        count = 0
        allowed = self.allowed_extensions()
        try:
            entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except Exception:
            return 0
        for item in entries:
            if item.is_dir():
                if item.name in EXCLUDED_DIRS:
                    continue
                child = QTreeWidgetItem([item.name])
                child.setData(0, Qt.UserRole, str(item))
                parent_item.addChild(child)
                nested = self.insert_tree(child, item)
                count += nested
                if nested == 0:
                    parent_item.removeChild(child)
            elif item.suffix.lower() in allowed:
                child = QTreeWidgetItem([item.name])
                child.setData(0, Qt.UserRole, str(item))
                parent_item.addChild(child)
                count += 1
        return count

    def allowed_extensions(self):
        raw = self.ext_input.text().strip()
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        return {p if p.startswith(".") else f".{p}" for p in parts} or ALLOWED_EXTENSIONS

    def on_file_selection_changed(self):
        files = []
        for item in self.file_tree.selectedItems():
            path = Path(item.data(0, Qt.UserRole))
            if path.is_file():
                files.append(path)
        self.selected_files = files
        self.refresh_preview_only()

    def refresh_preview_only(self):
        self.file_list_box.clear()
        self.preview_box.clear()
        self.context_files_box.clear()
        for path in self.selected_files:
            self.file_list_box.appendPlainText(str(path))
            self.context_files_box.appendPlainText(str(path))
        if self.selected_files:
            try:
                text = self.selected_files[0].read_text(encoding="utf-8", errors="ignore")[:18000]
                self.preview_box.setPlainText(text)
            except Exception as e:
                self.preview_box.setPlainText(f"Lesefehler: {e}")
        self.metric_files.set_value(len(self.selected_files))

    def build_context(self):
        chunks = []
        total_chars = 0
        for path in self.selected_files[:8]:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
                clipped = text[:20000]
                chunks.append(f"FILE: {path}\n```\n{clipped}\n```")
                total_chars += len(clipped)
            except Exception as e:
                chunks.append(f"FILE: {path}\n[READ ERROR: {e}]")
        return "\n\n".join(chunks), total_chars

    def build_messages(self, prompt, file_context):
        mode = self.mode_combo.currentText().strip()
        system = self.cfg.get("system_rules", DEFAULT_SYSTEM_RULES)
        summary = self.get_project_summary()
        user = f"Modus: {mode}\n\nProjektzusammenfassung:\n{summary}\n\nDateikontext:\n{file_context}\n\nBenutzeranfrage:\n{prompt}"
        return system, user

    def get_project_summary(self):
        key = str(self.project_path) if self.project_path else "global"
        data = self.cfg.setdefault("histories", {}).get(key, {})
        return data.get("summary", "Noch keine Zusammenfassung vorhanden.")

    def append_history(self, role, content):
        key = str(self.project_path) if self.project_path else "global"
        histories = self.cfg.setdefault("histories", {})
        entry = histories.setdefault(key, {"messages": [], "summary": "Noch keine Zusammenfassung vorhanden."})
        entry["messages"].append({"role": role, "content": content, "timestamp": time.time()})
        entry["messages"] = entry["messages"][-60:]
        save_config(self.cfg)
        self.refresh_history_view()

    def refresh_history_view(self):
        self.history_box.clear()
        key = str(self.project_path) if self.project_path else "global"
        data = self.cfg.get("histories", {}).get(key, {})
        for msg in data.get("messages", []):
            stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(msg.get("timestamp", time.time())))
            self.history_box.appendPlainText(f"[{stamp}] {msg.get('role', '?').upper()}\n{msg.get('content', '')}\n")

    def send_prompt(self):
        prompt = self.prompt_input.toPlainText().strip()
        clean_key = self.sanitize_api_key(self.api_input.text())
        self.api_input.setText(clean_key)
        if not prompt:
            QMessageBox.warning(self, APP_NAME, "Bitte eine Anfrage eingeben.")
            return
        if not clean_key:
            QMessageBox.warning(self, APP_NAME, "Bitte zuerst den API Key in Settings eintragen.")
            return
        self.save_settings(show_message=False)
        context, chars = self.build_context()
        system, user = self.build_messages(prompt, context)
        self.current_response = ""
        self.chat_output.appendPlainText(f"\n┌─ USER ───────────────────────────────────────────────────\n│ {prompt}\n└──────────────────────────────────────────────────────────")
        self.append_history("user", prompt)
        approx_tokens = int(chars / 4) if chars else 0
        self.metric_tokens.set_value(approx_tokens)
        self.context_hint.setText(f"{len(self.selected_files)} Datei(en) ausgewählt, ca. {approx_tokens} Tokens Kontext.")
        self.metric_cost.set_value("$0.0000")
        self.metric_duration.set_value("läuft...")
        self.send_btn.setEnabled(False)
        self.chat_output.appendPlainText("\n┌─ CLAUDE ─────────────────────────────────────────────────")
        self.worker = ClaudeWorker(
            api_key=clean_key,
            model=self.model_combo.currentText().strip(),
            max_tokens=int(self.cfg.get("max_tokens", 1800)),
            temperature=float(self.cfg.get("temperature", 0.2)),
            system=system,
            user_text=user,
        )
        self.worker.chunk.connect(self.on_stream_chunk)
        self.worker.finished_ok.connect(self.on_stream_finished)
        self.worker.failed.connect(self.on_stream_failed)
        self.worker.start()

    def on_stream_chunk(self, text):
        self.current_response += text
        cursor = self.chat_output.textCursor()
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(text)
        self.chat_output.setTextCursor(cursor)
        self.chat_output.ensureCursorVisible()

    def on_stream_finished(self, input_tokens, output_tokens, duration):
        self.send_btn.setEnabled(True)
        self.chat_output.appendPlainText("\n└──────────────────────────────────────────────────────────")
        self.append_history("assistant", self.current_response)
        self.metric_tokens.set_value(f"{input_tokens} / {output_tokens}")
        self.metric_cost.set_value(f"${self.estimate_cost(input_tokens, output_tokens, self.model_combo.currentText()):.4f}")
        self.metric_duration.set_value(f"{duration:.2f}s")
        self.extract_diff_preview()

    def on_stream_failed(self, error):
        self.send_btn.setEnabled(True)
        self.chat_output.appendPlainText(f"\n[ERROR]\n{error}\n└──────────────────────────────────────────────────────────")
        self.metric_duration.set_value("Fehler")

    def estimate_cost(self, input_tokens, output_tokens, model):
        pricing = {
            "claude-haiku-4-5": (0.80, 4.00),
            "claude-sonnet-4-6": (3.00, 15.00),
            "claude-opus-4-7": (15.00, 75.00),
        }
        inp, out = pricing.get(model, (3.00, 15.00))
        return (input_tokens / 1_000_000) * inp + (output_tokens / 1_000_000) * out

    def extract_code_block(self, text):
        if "```" not in text:
            return None
        parts = text.split("```")
        if len(parts) < 3:
            return None
        block = parts[1]
        lines = block.splitlines()
        if lines and lines[0].strip() and len(lines[0].strip()) < 20 and " " not in lines[0].strip():
            lines = lines[1:]
        return "\n".join(lines).strip()

    def extract_diff_preview(self):
        if not self.selected_files or not self.current_response.strip():
            return
        target = self.selected_files[0]
        try:
            old = target.read_text(encoding="utf-8", errors="ignore").splitlines(keepends=True)
        except Exception as e:
            self.diff_box.setPlainText(f"Fehler beim Lesen der Datei: {e}")
            return
        new_text = self.extract_code_block(self.current_response) or self.current_response
        new = new_text.splitlines(keepends=True)
        diff = "".join(difflib.unified_diff(old, new, fromfile=str(target), tofile=f"{target}.claude", n=3))
        self.diff_box.setPlainText(diff[:60000])

    def validate_python_content(self, text, target: Path):
        fd, temp_path = tempfile.mkstemp(suffix=target.suffix or ".py")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                tmp.write(text)
            py_compile.compile(temp_path, doraise=True)
            return True, None
        except py_compile.PyCompileError as e:
            return False, str(e)
        except Exception as e:
            return False, str(e)
        finally:
            try:
                os.remove(temp_path)
            except Exception:
                pass

    def apply_diff_to_selected(self):
        if not self.selected_files:
            QMessageBox.warning(self, APP_NAME, "Bitte mindestens eine Datei auswählen.")
            return
        if not self.current_response.strip():
            QMessageBox.warning(self, APP_NAME, "Noch keine Claude-Antwort vorhanden.")
            return
        target = self.selected_files[0]
        new_text = self.extract_code_block(self.current_response) or self.current_response
        if len(new_text.strip()) < 40:
            QMessageBox.warning(self, APP_NAME, "Die Antwort ist zu kurz für ein sicheres Überschreiben der Datei.")
            return
        reply = QMessageBox.question(self, APP_NAME, f"Backup erstellen und Datei ersetzen?\n\n{target}")
        if reply != QMessageBox.Yes:
            return
        try:
            original_text = target.read_text(encoding="utf-8", errors="ignore")
            backup = target.with_suffix(target.suffix + f".bak_{int(time.time())}")
            backup.write_text(original_text, encoding="utf-8")

            fd, temp_path = tempfile.mkstemp(dir=str(target.parent), suffix=target.suffix or ".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                tmp.write(new_text)

            os.replace(temp_path, target)

            if target.suffix.lower() == ".py":
                ok, error = self.validate_python_content(target.read_text(encoding="utf-8", errors="ignore"), target)
                if not ok:
                    target.write_text(original_text, encoding="utf-8")
                    QMessageBox.critical(self, APP_NAME, f"Python-Syntaxprüfung fehlgeschlagen. Datei wurde automatisch zurückgerollt.\n\n{error}")
                    return

            QMessageBox.information(self, APP_NAME, f"Datei sicher aktualisiert. Backup: {backup.name}")
            self.refresh_preview_only()
        except Exception as e:
            QMessageBox.critical(self, APP_NAME, f"Fehler beim Anwenden: {e}")


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
