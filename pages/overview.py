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
.stMain:has(.research-hero) {{ isolation: isolate; }}
.stMain:has(.research-hero) .stMainBlockContainer {{
    padding-top: 0;
    padding-bottom: clamp(2rem, 6vw, 5rem);
}}
.research-hero {{
    display: grid;
    align-items: center;
    min-height: clamp(27rem, 68svh, 50rem);
    color: #fff;
}}
.research-hero-video, .research-hero::before, .research-hero::after {{
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
}}
.research-hero::before {{
    content: "";
    z-index: -3;
    background: #12292d url("{poster}") center / cover;
}}
.research-hero-video {{ object-fit: cover; object-position: center; z-index: -2; }}
.research-hero::after {{
    content: "";
    z-index: -1;
    background: linear-gradient(90deg, rgba(9, 24, 28, .87) 0%, rgba(9, 24, 28, .72) 43%, rgba(9, 24, 28, .08) 87%);
}}
.research-hero-copy {{ padding: 4.25rem 0 1.6rem; max-width: 43rem; }}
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
.st-key-research_details {{
    background: rgba(13, 29, 30, .88);
    border: 1px solid rgba(233, 244, 226, .28);
    color: #f3f7ed;
    border-radius: 1rem;
    padding: clamp(1.05rem, 3vw, 2.2rem);
}}
.st-key-research_details :is(h2, p, a) {{ color: #f3f7ed; }}
.st-key-research_details a:hover {{ background: rgba(255, 255, 255, .12); }}
@media (prefers-reduced-motion: reduce) {{ .research-hero-video {{ display: none; }} }}
@media (max-width: 650px) {{
    .research-hero::after {{ background: linear-gradient(90deg, rgba(9, 24, 28, .8), rgba(9, 24, 28, .46)); }}
    .research-hero-video {{ object-position: 75% center; }}
    .research-hero::before {{ background-position: 75% center; }}
}}
</style>
<section class="research-hero" aria-labelledby="research-title">
    {motion}
    <div class="research-hero-copy">
        <div class="course">ABE 5160 COURSE PROJECT</div>
        <h1 id="research-title">Understanding nitrate in Iowa streams</h1>
        <p>Does adding annual rainfall alongside soil organic matter, cropped area
        and manured area improve estimates of stream nitrate concentrations?</p>
    </div>
</section>
""")
with st.container(key="research_details"):
    st.subheader("Research purpose")
    st.write(
        "This project links USGS nitrate and discharge records to land use, soil organic matter, "
        "manure application and precipitation in the Iowa portions of upstream drainage areas. "
        "The rainfall model uses upstream annual precipitation as a fourth predictor alongside "
        "soil organic matter, percent cropped area and percent manured area. "
        "Models estimate flow-weighted nitrate concentrations at daily, weekly, monthly and seasonal timescales."
    )
    st.write(
        "Held-out basin groups and years test how well the models generalize. "
        "The annual rainfall analysis uses completed-year totals and describes retrospective performance."
    )
    left, right = st.columns(2)
    left.page_link("pages/nitrate_dashboard.py", label="Explore the nitrate dashboard")
    right.page_link("pages/2_Precipitation_ML.py", label="Explore precipitation results")
