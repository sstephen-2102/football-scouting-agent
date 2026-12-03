"""Shared look for the Streamlit app, matching the static web lab (service/static/app.css).

Palette, sidebar, serif headings, cards and note boxes use the same tokens as app.css.
Streamlit's own widgets are restyled through CSS; no page needs its own styling.
"""

import streamlit as st

_CSS = """
<style>
:root {
  --ink: #14211c; --muted: #5c6b64; --paper: #f3eee4; --panel: #fffdf8;
  --line: #d7cfc0; --sidebar: #10241e; --sidebar-ink: #e6efe8; --accent: #c4a35a;
  --warn-bg: #f6ead2; --warn-line: #e4d3a4; --error-bg: #f6ddd3; --error-line: #e8b8a4;
  --ok-bg: #e7f2ea; --ok-line: #b7d4c0; --radius: 12px;
}
h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .brand h1 {
  font-family: Palatino, "Palatino Linotype", Georgia, serif !important;
  color: var(--ink);
}
h1 { font-size: 1.85rem !important; }
[data-testid="stMainBlockContainer"] { max-width: 980px; padding-top: 1.5rem; }
[data-testid="stAppDeployButton"], .stDeployButton { display: none !important; }

/* Sidebar: dark green, grouped nav, gold active link */
section[data-testid="stSidebar"] { background: var(--sidebar); }
section[data-testid="stSidebar"] * { color: var(--sidebar-ink); }
/* Brand first, then the grouped nav (Streamlit puts sidebar content after the nav by default). */
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { display: flex; flex-direction: column; }
/* Keep the brand block and nav groups at their natural height so they cannot overlap. */
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] > * { flex-shrink: 0 !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] > div:has(.brand) { order: -1; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 0 !important; min-height: 0 !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] { gap: 0 !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"],
section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] *,
section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] p,
section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] span {
  font-size: 0.68rem !important; text-transform: uppercase !important; letter-spacing: 0.12em !important;
  color: #8aa396 !important; font-weight: 600 !important;
}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] { border-radius: 8px; }
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover { background: #1c3a31; }
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] {
  background: #1c3a31;
}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] * {
  color: var(--accent) !important;
}
.brand { padding: 0.6rem 0.4rem 1rem; }
.brand h1 { font-size: 1.35rem !important; margin: 0 0 0.2rem !important; }
.brand p { margin: 0; color: #9bb5a8 !important; font-size: 0.82rem; }

/* Cards: metrics and bordered containers */
[data-testid="stMetric"] {
  background: var(--panel); border: 1px solid var(--line);
  border-radius: var(--radius); padding: 0.9rem 1rem;
}
[data-testid="stMetricLabel"] p { color: var(--muted); text-transform: uppercase;
  letter-spacing: 0.06em; font-size: 0.75rem; }
[data-testid="stMetricValue"] { font-weight: 650; }

/* Alerts: notes, ready, not-ready (same colours as the web lab) */
[data-testid="stAlert"] { border-radius: var(--radius); border: 1px solid var(--line); }
[data-testid="stAlert"] [data-testid="stAlertContainer"] { background: transparent !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] li, [data-testid="stAlert"] strong { color: var(--ink) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) { background: var(--warn-bg); border-color: var(--warn-line); }
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] [data-testid="stMarkdownContainer"] p {
  font-size: 0.68rem !important; text-transform: uppercase; letter-spacing: 0.12em;
  color: #8aa396 !important; font-weight: 600 !important; margin: 0;
}
/* Links keep normal case; the group headers above are the only uppercase text. */
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] p {
  text-transform: none !important; letter-spacing: normal !important; font-size: 1rem !important;
  font-weight: 400 !important; color: var(--sidebar-ink) !important; margin: 0;
}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] p {
  color: var(--accent) !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) { background: var(--warn-bg); border-color: var(--warn-line); }
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) { background: var(--ok-bg); border-color: var(--ok-line); }
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) { background: var(--error-bg); border-color: var(--error-line); }
</style>
"""


def apply_theme() -> None:
    """Inject the shared CSS and the sidebar brand. Call once per run, before navigation."""
    st.markdown(_CSS, unsafe_allow_html=True)
    st.sidebar.markdown(
        '<div class="brand"><h1>Football Scouting Agent</h1>'
        "<p>AAI-501 sporting-director lab</p></div>",
        unsafe_allow_html=True,
    )
