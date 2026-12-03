from base64 import b64encode
from pathlib import Path

import streamlit as st


ASSETS = Path(__file__).resolve().parents[1] / "assets"


@st.cache_data
def inline_asset(path, mime_type):
    return f"data:{mime_type};base64,{b64encode(path.read_bytes()).decode('ascii')}"


with st.sidebar:
    pause = st.checkbox("Pause background video")

poster = inline_asset(ASSETS / "iowa-basins.jpg", "image/jpeg")
motion = ""
if not pause:
    video = inline_asset(ASSETS / "iowa-basins.mp4", "video/mp4")
    motion = (
        '<video class="research-hero-video" autoplay muted loop playsinline '
        f'aria-hidden="true" tabindex="-1" poster="{poster}" src="{video}"></video>'
    )

st.html(f"""
<style>
.research-hero {{
    position: relative;
    isolation: isolate;
    overflow: hidden;
    display: grid;
    align-items: center;
    min-height: clamp(28rem, 62vh, 43rem);
    border-radius: 1.1rem;
    background: #071d29 url("{poster}") center / cover;
    color: #fff;
}}
.research-hero-video, .research-hero::after {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
}}
.research-hero-video {{ object-fit: cover; object-position: center; z-index: 0; pointer-events: none; }}
.research-hero::after {{
    content: "";
    z-index: 1;
    background: linear-gradient(90deg, rgba(5, 20, 29, .96) 0%, rgba(5, 20, 29, .81) 49%, rgba(5, 20, 29, .20) 100%);
}}
.research-hero-copy {{ z-index: 2; padding: clamp(1.35rem, 5vw, 4.25rem); max-width: 43rem; }}
.research-hero-copy .course {{
    color: #a9e8dc;
    font-weight: 650;
    letter-spacing: .13em;
    font-size: .77rem;
    margin-bottom: 1.2rem;
}}
.research-hero-copy h1 {{
    color: #fff;
    font-size: clamp(2.15rem, 5.6vw, 4.6rem);
    line-height: 1.02;
    letter-spacing: -.045em;
    margin: 0 0 1.25rem;
    padding: 0;
}}
.research-hero-copy p {{
    color: #e1eff1;
    font-size: clamp(1rem, 1.55vw, 1.27rem);
    line-height: 1.55;
    max-width: 34rem;
    margin: 0;
}}
@media (prefers-reduced-motion: reduce) {{ .research-hero-video {{ display: none; }} }}
@media (max-width: 650px) {{
    .research-hero::after {{ background: rgba(5, 20, 29, .74); }}
    .research-hero-video {{ object-position: 69% center; }}
    .research-hero {{ background-position: 69% center; }}
}}
</style>
<section class="research-hero" aria-labelledby="research-title">
    {motion}
    <div class="research-hero-copy">
        <div class="course">ABE 5160 COURSE PROJECT</div>
        <h1 id="research-title">Understanding nitrate in Iowa streams</h1>
        <p>How much do upstream manure application and annual rainfall improve
        machine learning estimates of stream nitrate concentrations?</p>
    </div>
</section>
""")
st.caption("Background animation uses the study’s upstream basin outlines. The motion is illustrative.")

st.subheader("Research purpose")
st.write(
    "This project links USGS nitrate and discharge records to land use, soil organic matter, "
    "manure application and precipitation in the Iowa portions of upstream drainage areas. "
    "It compares model performance across daily, weekly, monthly and seasonal summaries "
    "to see which predictors improve estimates of flow-weighted nitrate concentrations."
)
st.write(
    "Held-out basin groups and years test how well the models generalize. "
    "The annual rainfall analysis uses completed-year totals and describes retrospective performance."
)
left, right = st.columns(2)
left.page_link("pages/nitrate_dashboard.py", label="Explore the nitrate dashboard")
right.page_link("pages/2_Precipitation_ML.py", label="Explore precipitation results")
