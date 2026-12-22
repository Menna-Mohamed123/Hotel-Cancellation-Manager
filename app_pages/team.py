"""Show the five BookSight team members."""
import base64
from html import escape

import streamlit as st

from src.config import ROOT, TEAM


def photo_markup(index, name):
    """Use a local team photo when present; otherwise show initials."""
    team_dir = ROOT / "assets" / "team"
    image_path = next(
        (team_dir / f"member_{index}{extension}" for extension in [".png", ".jpg", ".jpeg", ".webp"]
         if (team_dir / f"member_{index}{extension}").is_file()),
        None,
    )
    if image_path:
        mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}[image_path.suffix.lower()]
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return f'<img class="team-photo" src="data:{mime};base64,{encoded}" alt="{escape(name)}">'
    parts = name.split()
    initials = "".join(part[0] for part in parts if part)[:2].upper()
    return f'<div class="team-initials" aria-label="{escape(name)}">{escape(initials)}</div>'


members = []
for index, name in enumerate(TEAM, start=1):
    members.append(
        f'<div class="team-member">{photo_markup(index, name)}'
        f'<div class="team-name">{escape(name)}</div></div>'
    )

st.markdown(
    '<section class="team-hero"><h1>The Team Behind BookSight</h1>'
    f'<div class="team-grid">{"".join(members)}</div></section>',
    unsafe_allow_html=True,
)
