import os
import time
import streamlit as st
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from ddgs import DDGS
from pydantic import BaseModel, Field

# -----------------------------------------------------------------------------
# 1. PAGE CONFIG & MODERN CUSTOM UI
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Helium Research Studio",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Clean background & typography polish */
    .stApp {
        background: linear-gradient(180deg, #0b1020 0%, #0f172a 100%);
        color: #e2e8f0;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(129, 140, 248, 0.12));
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 18px;
        padding: 1.8rem 2rem;
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.35rem;
    }
    .hero-subtitle {
        color: #cbd5e1;
        font-size: 1.02rem;
        margin: 0;
    }
    .report-container {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 16px;
        padding: 1.8rem 2.2rem;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.28);
        margin-top: 1rem;
    }
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        padding: 0.6rem 1.2rem;
    }
    .pill {
        display: inline-block;
        background: rgba(56, 189, 248, 0.15);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    /* Style the Research Topic text area & inputs for dark theme visibility */
    .stTextArea textarea, .stTextInput input {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border: 1px solid rgba(56, 189, 248, 0.45) !important;
        border-radius: 10px !important;
        caret-color: #38bdf8 !important;
    }
    .stTextArea textarea::placeholder, .stTextInput input::placeholder {
        color: #94a3b8 !important;
        opacity: 1 !important;
    }
    .stTextArea label, .stTextInput label {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 2. FREE DUCKDUCKGO SEARCH TOOL (USING ddgs)
# -----------------------------------------------------------------------------
class DuckDuckGoSearchInput(BaseModel):
    query: str = Field(..., description="The search query to look up on the web.")


class DuckDuckGoSearchTool(BaseTool):
    name: str = "DuckDuckGo Web Search"
    description: str = (
        "Search the web for up-to-date facts, statistics, news, and sources. "
        "Returns titles, URLs, and short snippets."
    )
    args_schema: type[BaseModel] = DuckDuckGoSearchInput

    def _run(self, query: str) -> str:
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=6))
            if not results:
                return f"No results found for query: {query}"

            formatted = []
            for idx, r in enumerate(results, 1):
                title = r.get("title", "No title")
                href = r.get("href", "")
                body = r.get("body", "")
                formatted.append(
                    f"[{idx}] **{title}**\nURL: {href}\nSummary: {body}"
                )
            return "\n\n".join(formatted)
        except Exception as e:
            return f"Search error occurred: {str(e)}"


# -----------------------------------------------------------------------------
# 3. GEMINI MODEL FALLBACK CONFIGURATION
# -----------------------------------------------------------------------------
FALLBACK_MODELS = [
    "gemini/gemini-3.8-flash",       # Recommended default free-tier model
    "gemini/gemini-4-hydrogen",      # Free-tier Gemini 4 model
    "gemini/gemini-3.5-flash-lite",  # Fast lightweight free-tier backup
    "gemini/gemini-3.1-flash-lite",  # Extra lightweight backup
]


def get_api_key() -> str:
    """Reads GEMINI_API_KEY from Streamlit Secrets, environment, or sidebar."""
    if "GEMINI_API_KEY" in st.secrets:
        return st.secrets["GEMINI_API_KEY"]
    return os.getenv("GEMINI_API_KEY", "")


def is_rate_limit_or_capacity_error(err: Exception) -> bool:
    """Detects quota, rate-limit, or overload errors so we can switch models."""
    msg = str(err).lower()
    keywords = [
        "429",
        "quota",
        "rate limit",
        "rate_limit",
        "resource_exhausted",
        "overloaded",
        "503",
        "capacity",
        "too many requests",
    ]
    return any(k in msg for k in keywords)


def run_research_with_fallback(
    topic: str,
    depth: str,
    api_key: str,
    status_box,
) -> tuple[str, str]:
    """Runs the single-agent CrewAI workflow with automatic Gemini fallback."""
    search_tool = DuckDuckGoSearchTool()
    last_error = None

    for i, model_id in enumerate(FALLBACK_MODELS):
        try:
            status_box.write(f"🤖 Trying model **`{model_id}`**...")

            # Leave temperature unset to use Gemini's recommended default
            llm = LLM(
                model=model_id,
                api_key=api_key,
            )

            researcher_agent = Agent(
                role="Senior AI Research Analyst",
                goal=(
                    f"Conduct accurate, up-to-date web research on '{topic}' "
                    f"and write a well-structured {depth} Markdown report."
                ),
                backstory=(
                    "You are a meticulous research analyst who always verifies "
                    "information using web search before writing. You organize "
                    "complex topics clearly, cite real URLs from your search "
                    "results, and never fabricate facts or links."
                ),
                tools=[search_tool],
                llm=llm,
                verbose=False,
                allow_delegation=False,
                max_iter=6,
            )

            depth_instructions = {
                "Quick Brief (1-page)": (
                    "Keep it crisp (~500 words) with an Executive Summary, "
                    "3–5 Key Takeaways, and Sources."
                ),
                "Standard Report": (
                    "Write a comprehensive report (~1,000 words) with an Executive Summary, "
                    "Background & Context, Key Findings (with subheadings), Opportunities & "
                    "Challenges, Conclusion, and clickable Sources."
                ),
                "Deep Dive Analysis": (
                    "Write an in-depth analytical report (~1,600+ words) with an Executive "
                    "Summary, Detailed Analysis, Comparison/Timeline Table where helpful, "
                    "Strategic Implications, Future Outlook, and clickable Sources."
                ),
            }

            research_task = Task(
                description=(
                    f"Research the topic: **{topic}**.\n\n"
                    "1. Use the DuckDuckGo Web Search tool multiple times with different "
                    "focused queries to gather current facts and credible sources.\n"
                    "2. Synthesize the findings into a polished Markdown report.\n"
                    f"3. {depth_instructions[depth]}\n"
                    "4. Include a **Sources** section at the end with the exact URLs you found."
                ),
                expected_output=(
                    "A clean, publication-ready Markdown research report with headings, "
                    "bullet points, clear insights, and a verified Sources list."
                ),
                agent=researcher_agent,
            )

            crew = Crew(
                agents=[researcher_agent],
                tasks=[research_task],
                process=Process.sequential,
                verbose=False,
            )

            result = crew.kickoff()
            report_text = str(result.raw if hasattr(result, "raw") else result)
            return report_text, model_id

        except Exception as e:
            last_error = e
            if is_rate_limit_or_capacity_error(e) and i < len(FALLBACK_MODELS) - 1:
                next_model = FALLBACK_MODELS[i + 1]
                status_box.warning(
                    f"⚠️ `{model_id}` hit a free-tier limit or high traffic. "
                    f"Switching automatically to `{next_model}`..."
                )
                time.sleep(1.5)
                continue
            else:
                raise e

    raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")


# -----------------------------------------------------------------------------
# 4. SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    existing_key = get_api_key()
    if existing_key:
        st.success("✅ Gemini API Key loaded securely")
        api_key_input = existing_key
    else:
        api_key_input = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="AIza...",
            help="Get a free key from Google AI Studio (aistudio.google.com).",
        )

    st.divider()

    report_depth = st.selectbox(
        "Report Depth",
        ["Quick Brief (1-page)", "Standard Report", "Deep Dive Analysis"],
        index=1,
    )

    st.markdown("### 🔄 Model Fallback Order")
    st.caption("Automatically switches if free limits are hit:")
    for idx, m in enumerate(FALLBACK_MODELS, 1):
        st.markdown(f"`{idx}. {m}`")

    st.divider()
    st.markdown(
        "<small>Powered by **CrewAI** · **Gemini** · **DuckDuckGo (`ddgs`)**</small>",
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# 5. MAIN UI
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Helium Research Studio</div>
        <p class="hero-subtitle">
            Enter any topic and your single CrewAI research agent will search the web for free
            and write a structured, source-backed report.
        </p>
        <div style="margin-top: 0.9rem;">
            <span class="pill">CrewAI Single Agent</span>
            <span class="pill">Gemini Helium + Auto-Fallback</span>
            <span class="pill">Free DuckDuckGo Search</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Example topic chips for great UX
st.caption("Quick ideas:")
cols = st.columns(3)
examples = [
    "Future of AI Agents in 2026",
    "Renewable Energy Trends in South Asia",
    "Quantum Computing Breakthroughs 2026",
]
if "topic_input" not in st.session_state:
    st.session_state.topic_input = ""

for col, example in zip(cols, examples):
    if col.button(example, use_container_width=True):
        st.session_state.topic_input = example

topic = st.text_area(
    "Research Topic",
    value=st.session_state.topic_input,
    placeholder="e.g., Impact of autonomous AI agents on software engineering careers in 2026",
    height=90,
)

generate_btn = st.button("🚀 Generate Research Report", type="primary", use_container_width=True)

# -----------------------------------------------------------------------------
# 6. EXECUTION & OUTPUT DISPLAY
# -----------------------------------------------------------------------------
if generate_btn:
    if not api_key_input:
        st.error("Please enter your **Gemini API Key** in the sidebar (or set it in Streamlit Secrets).")
    elif not topic.strip():
        st.warning("Please enter a research topic first.")
    else:
        with st.status("🔎 Running AI Research Agent...", expanded=True) as status:
            try:
                report, used_model = run_research_with_fallback(
                    topic=topic.strip(),
                    depth=report_depth,
                    api_key=api_key_input.strip(),
                    status_box=status,
                )
                st.session_state["last_report"] = report
                st.session_state["last_topic"] = topic.strip()
                st.session_state["used_model"] = used_model
                status.update(
                    label=f"✅ Report ready (generated using `{used_model}`)",
                    state="complete",
                    expanded=False,
                )
            except Exception as err:
                status.update(label="❌ Research failed", state="error", expanded=True)
                st.error(f"An error occurred: {err}")

if "last_report" in st.session_state:
    st.markdown("---")
    meta_col1, meta_col2, meta_col3 = st.columns([2, 1, 1])
    with meta_col1:
        st.markdown(f"**Topic:** {st.session_state['last_topic']}")
    with meta_col2:
        st.markdown(f"**Model:** `{st.session_state['used_model']}`")
    with meta_col3:
        filename = (
            st.session_state["last_topic"][:35]
            .lower()
            .replace(" ", "_")
            .replace("/", "_")
            + "_report.md"
        )
        st.download_button(
            label="📥 Download (.md)",
            data=st.session_state["last_report"],
            file_name=filename,
            mime="text/markdown",
            use_container_width=True,
        )

    st.markdown('<div class="report-container">', unsafe_allow_html=True)
    st.markdown(st.session_state["last_report"])
    st.markdown("</div>", unsafe_allow_html=True)
