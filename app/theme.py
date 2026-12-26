"""Colour palette and Qt style sheet for the workstation."""

C = {
    "bg": "#0f0e0c",          # window
    "panel": "#191815",       # sidebars
    "card": "#201e1a",        # cards
    "card2": "#2a2722",       # raised elements
    "border": "#3b372f",
    "text": "#f6f2ea",
    "muted": "#b3ab9b",
    "faint": "#a59c8b",
    "accent": "#f5b93e",      # amber
    "accent2": "#6cc5e8",     # sky
    "tumor": "#ff5f45",       # coral
    "core": "#ffe08a",        # amber
    "edge": "#ffe45c",
    "ok": "#7ccf8a",
    "warn": "#f5b93e",
    "bad": "#fb8a7a",
    "viewer": "#080706",
}

QSS = """
* {{ font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial; font-size: 10pt; color: {text}; }}
QMainWindow, QWidget#root {{ background: {bg}; }}
QWidget#sidebar, QWidget#dashboard {{ background: {panel}; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QFrame#card {{ background: {card}; border: 1px solid {border}; border-radius: 10px; }}
QFrame#header {{ background: {panel}; border-bottom: 1px solid {border}; }}
QFrame#toolbar {{ background: {panel}; border-bottom: 1px solid {border}; }}
QLabel#h1 {{ font-size: 13pt; font-weight: 600; }}
QLabel#h2 {{ font-size: 8pt; font-weight: 700; color: {muted}; letter-spacing: 1.2px; }}
QLabel#muted {{ color: {muted}; }}
QLabel#faint {{ color: {faint}; font-size: 9pt; }}
QLabel#big {{ font-size: 30pt; font-weight: 700; color: {tumor}; }}
QLabel#value {{ font-size: 15pt; font-weight: 600; }}
QLabel#badge {{ background: #3a1c16; color: {bad}; border: 1px solid #6e372c; border-radius: 9px;
               padding: 2px 9px; font-size: 8pt; font-weight: 700; }}
QLabel#chip {{ background: {card2}; border: 1px solid {border}; border-radius: 9px; padding: 3px 10px; }}
QLabel#chipAccent {{ background: #352a12; color: {accent}; border: 1px solid #6e5620; border-radius: 9px;
                    padding: 3px 10px; font-weight: 600; }}
QLineEdit, QComboBox, QSpinBox {{ background: {card2}; border: 1px solid {border}; border-radius: 6px; padding: 5px 8px; }}
QLineEdit:focus, QComboBox:focus {{ border: 1px solid {accent}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {card2}; border: 1px solid {border}; selection-background-color: #6e5620; }}
QPushButton {{ background: {card2}; border: 1px solid {border}; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover {{ border-color: {accent}; }}
QPushButton:pressed {{ background: {border}; }}
QPushButton:disabled {{ color: {faint}; border-color: {card2}; }}
QPushButton#primary {{ background: {accent}; border: none; color: #231800; font-weight: 700; font-size: 10.5pt;
                      padding: 11px 20px; border-radius: 8px; }}
QPushButton#primary:hover {{ background: #ffce66; }}
QPushButton#primary:disabled {{ background: {card2}; color: {faint}; }}
QPushButton#secondary {{ font-weight: 600; font-size: 10.5pt; padding: 11px 18px; border-radius: 8px; }}
QPushButton#step {{ background: transparent; border: 1px solid transparent; border-radius: 19px; padding: 0; }}
QPushButton#step:hover:enabled {{ background: {card2}; }}
QPushButton#step:checked {{ background: #352a12; border: 1px solid #6e5620; }}
QPushButton#step:focus, QPushButton:focus {{ border: 1px solid {accent}; }}
QFrame#footer {{ background: {panel}; border-top: 1px solid {border}; }}
QFrame#strip {{ background: {card}; border: 1px solid {border}; border-radius: 9px; }}
QFrame#panel {{ background: {panel}; border: 1px solid {border}; border-radius: 10px; }}
QFrame#rule {{ background: {border}; border: none; max-height: 1px; min-height: 1px; }}
QLabel#title {{ font-size: 46pt; font-weight: 800; letter-spacing: -2px; }}
QLabel#h0 {{ font-size: 15pt; font-weight: 700; }}
QLabel#lead {{ font-size: 13pt; color: #d8d1c3; }}
QLabel#notice {{ background: #2f2412; border: 1px solid #6b5420; border-radius: 8px; padding: 10px 12px; color: {warn}; }}
QPushButton#danger {{ color: {bad}; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 4px 8px; color: {muted}; }}
QToolButton:hover {{ background: {card2}; color: {text}; }}
QToolButton:checked {{ background: #352a12; color: {accent}; border: 1px solid #6e5620; }}
QSlider::groove:horizontal {{ height: 4px; background: {border}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {text}; width: 12px; height: 12px; margin: -5px 0; border-radius: 6px; }}
QPlainTextEdit {{ background: {viewer}; border: 1px solid {border}; border-radius: 6px;
                 font-family: Consolas, "JetBrains Mono", monospace; font-size: 8.5pt; color: #b3bccb; }}
QListWidget {{ background: transparent; border: none; }}
QListWidget::item {{ padding: 6px 4px; border-radius: 6px; }}
QListWidget::item:hover {{ background: {card2}; }}
QListWidget::item:selected {{ background: #352a12; color: {accent}; }}
QProgressBar {{ background: {card2}; border: none; border-radius: 3px; height: 6px; text-align: center; }}
QProgressBar::chunk {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #f5b93e, stop:1 #f5b93e); border-radius: 3px; }}
QStatusBar {{ background: {panel}; border-top: 1px solid {border}; color: {muted}; }}
QStatusBar QLabel {{ color: {muted}; font-family: Consolas, monospace; font-size: 9pt; }}
QSplitter::handle {{ background: {border}; }}
QToolTip {{ background: {card2}; color: {text}; border: 1px solid {border}; padding: 6px; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: {border}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border-radius: 4px; border: 1px solid {border}; background: {card2}; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; }}
QDialog {{ background: {panel}; }}
QMenu {{ background: {card2}; border: 1px solid {border}; }}
QMenu::item:selected {{ background: #6e5620; }}
""".format(**C)
