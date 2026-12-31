import streamlit as st
import os
import json
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from rag_copilot import MaharashtraFiscalCopilot

# Set page layout and metadata
st.set_page_config(
    page_title="MahaGov Policy Copilot & Simulator",
    page_icon="📊",
    layout="wide"
)

# Custom styling for professional dashboard appearance
st.markdown("""
<style>
.main-header {
    font-size: 2.3rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 0.5rem;
}
.sub-header {
    font-size: 1.1rem;
    color: #475569;
    margin-bottom: 1.5rem;
}
.stButton>button {
    border-radius: 6px;
}
.card {
    padding: 1rem;
    border-radius: 8px;
    border: 1px solid #E2E8F0;
    background-color: #F8FAFC;
    margin-bottom: 1rem;
}
.alert-banner {
    padding: 1rem;
    border-radius: 8px;
    background-color: #FEF2F2;
    border: 1px solid #FEE2E2;
    color: #991B1B;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

# --- 1. API Key Setup and Model Caching ---
api_key = os.environ.get("GOOGLE_API_KEY", "")

if not api_key:
    st.sidebar.warning("⚠️ No GOOGLE_API_KEY found in environment secrets.")
    api_key = st.sidebar.text_input("Provide your Gemini API Key manually:", type="password")

@st.cache_resource
def load_copilot(key):
    if not key:
        return None
    try:
        return MaharashtraFiscalCopilot(index_dir="faiss_index", api_key=key, model_name="gemini-3.5-flash-lite")
    except Exception as e:
        st.sidebar.error(f"Initialization error: {e}")
        return None

copilot = load_copilot(api_key)

# --- 2. Load Local Datasets ---
@st.cache_data
def load_static_data():
    with open("atsa_forecasts.json", "r") as f:
        atsa = json.load(f)
    with open("ba_multipliers.json", "r") as f:
        ba = json.load(f)
    peers = pd.read_csv("peer_states_rbi.csv")
    return atsa, ba, peers

atsa_data, ba_data, peers_df = load_static_data()
baseline_26 = ba_data["baseline_2026_27"]
multipliers = ba_data["multipliers"]

# --- 3. Session State Initialization ---
if "persona" not in st.session_state:
    st.session_state.persona = "Citizen"
if "step" not in st.session_state:
    st.session_state.step = 0
if "policy_pro_badge" not in st.session_state:
    st.session_state.policy_pro_badge = False
if "preset_applied" not in st.session_state:
    st.session_state.preset_applied = False

# --- Title Section ---
st.markdown('<div class="main-header">📊 Maharashtra Fiscal Policy Dashboard & AI Copilot</div>', unsafe_allow_html=True)

# --- 4. Choose Your Lens Persona Selector ---
st.write("### 👥 Step 0: Choose Your Lens Persona")
col_p1, col_p2, col_p3 = st.columns(3)
with col_p1:
    if st.button("🏡 Citizen (ELI15 & Everyday Analogy)", use_container_width=True):
        st.session_state.persona = "Citizen"
with col_p2:
    if st.button("📊 Analyst (FRBM & Econometric Rigor)", use_container_width=True):
        st.session_state.persona = "Analyst"
with col_p3:
    if st.button("💼 Investor (SOTR Buoyancy & DISCOM Risks)", use_container_width=True):
        st.session_state.persona = "Investor"

st.info(f"**Current Active Perspective:** {st.session_state.persona} Mode")

# --- Step Navigation ---
st.write("--- ")
step_cols = st.columns(5)
steps_list = [
    "Introduction",
    "1. Fiscal Snapshot",
    "2. 2030 Crystal Ball",
    "3. FM Simulator",
    "4. AI Policy Copilot"
]
for i, s_name in enumerate(steps_list):
    with step_cols[i]:
        if st.button(f"{s_name}", key=f"step_btn_{i}", use_container_width=True):
            st.session_state.step = i

st.write("--- ")

# --- 5. Guided Dashboard Logic ---
current_step = st.session_state.step

# STEP 0: Introduction
if current_step == 0:
    st.write("### Welcome to the Maharashtra Fiscal Stability Project!")
    st.markdown("""
    This interactive dashboard enables policymakers, analysts, and citizens to explore the complex trade-offs 
    governing Maharashtra's finances up to the fiscal horizon of 2030.
    
    **How to Navigate:**
    - Choose your persona above to instantly customize the language, analogies, and complexity level across the app.
    - Work through the 4 progressive analytical steps using the navigation panel.
    """)

# STEP 1: Fiscal Pulse Snapshot
elif current_step == 1:
    st.write("### 🩺 Step 1: Fiscal Pulse Snapshot (FY 2026-27 BE)")
    
    # Dynamic description based on persona
    if st.session_state.persona == "Citizen":
        st.write("**Household Budget View:** Imagine scaling the state's budget down to a monthly family size of **₹76,900**. Out of this, you spend **₹65,660** on basic bills and running expenses, while taking on **₹110,200** in total mortgage debt to maintain the home.")
    elif st.session_state.persona == "Analyst":
        st.write("**Analysis:** Maharashtra's budgeted revenue receipts stand at ₹4.15 Lakh Cr against ₹6.56 Lakh Cr revenue expenditure, presenting a structurally widening revenue deficit. Debt-to-GSDP is estimated at 20.37% (BE).")
    else:
        st.write("**Investor Outline:** SOTR stands at ₹4.15 Lakh Cr. Major risk factors focus on the balance between subsidy burdens and capital outlays needed to support the state's $1 Trillion GSDP goal.")

    # Visualizations
    col_fig1, col_fig2 = st.columns(2)
    with col_fig1:
        st.write("**Welfare Subsidies vs Capital Outlay (₹ Cr)**")
        fig_bar = px.bar(
            x=["Ladaki Bahin", "Farm Debt Waiver", "Power Subsidy", "Capital Outlay"],
            y=[baseline_26["ladaki_bahin_cr"], baseline_26["farm_debt_waiver_cr"], baseline_26["power_subsidy_cr"], baseline_26["capital_outlay_cr"]],
            labels={"x": "Program / Budget Item", "y": "Amount (₹ Cr)"},
            color_discrete_sequence=["#3B82F6"]
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        
    with col_fig2:
        st.write("**Budget Allocation Components**")
        labels_pie = ["Revenue Expenditure", "Capital Outlay"]
        values_pie = [656651.0, baseline_26["capital_outlay_cr"]]
        fig_pie = go.Figure(data=[go.Pie(labels=labels_pie, values=values_pie, hole=.3)])
        st.plotly_chart(fig_pie, use_container_width=True)

    # Interactive Mythbuster Quiz
    st.write("### 🧠 Budget Mythbuster Quiz")
    q1 = st.radio("1. True or False: Revenue Subsidies generate higher long-term GDP growth than Infrastructure spending.", ["Select...", "True", "False"])
    if q1 == "False":
        st.success("Correct! Infrastructure has a 2.15x multiplier, whereas subsidies yield a 0.52x multiplier.")
        st.session_state.policy_pro_badge = True
        st.balloons()

# STEP 2: 2030 Crystal Ball & Peer Benchmarking
elif current_step == 2:
    st.write("### 🔮 Step 2: 2030 Crystal Ball & Peer Benchmarking")
    
    scenario_choice = st.selectbox(
        "Select Debt Scenario to Visualize:",
        ["baseline_frbm", "high_subsidy_slippage", "capex_consolidation"]
    )

    # Debt to GSDP projection chart
    fig_proj = go.Figure()
    years = atsa_data["forecast_years"]
    forecasts = atsa_data["debt_to_gsdp_scenarios"][scenario_choice]
    
    fig_proj.add_trace(go.Scatter(
        x=years,
        y=forecasts,
        mode='lines+markers',
        name='Projected Debt %',
        line=dict(color='#2563EB', width=3)
    ))
    # Red dashed limit line at 20%
    fig_proj.add_shape(
        type="line", x0=years[0], y0=20.0, x1=years[-1], y1=20.0,
        line=dict(color="red", width=2, dash="dash")
    )
    fig_proj.update_layout(title="Projected Debt-to-GSDP (%) toward 2031 (FRBM Limit is 20%)", yaxis_range=[15, 23])
    st.plotly_chart(fig_proj, use_container_width=True)

    # Peer Comparison Toggle
    show_peers = st.toggle("Compare with Peer States (RBI Master Data)")
    if show_peers:
        st.write("### Peer States Historical GSDP Comparison")
        fig_peers = px.line(
            peers_df,
            x="fiscal_year",
            y="gsdp_nominal_cr",
            color="state",
            title="GSDP Trends across Peer States"
        )
        st.plotly_chart(fig_peers, use_container_width=True)

# STEP 3: You Are the Finance Minister
elif current_step == 3:
    st.write("### 🛠️ Step 3: 'You Are the Finance Minister' Budget Simulator")
    
    # Preset integration if Quiz completed
    if st.session_state.policy_pro_badge:
        st.success("🏅 Policy Pro Preset unlocked! Click below to apply a fiscally prudent setup.")
        if st.button("Apply Fiscal Discipline Preset"):
            st.session_state.preset_applied = True

    # Sliders starting values
    val_lb = 15000.0 if st.session_state.preset_applied else baseline_26["ladaki_bahin_cr"]
    val_fd = 10000.0 if st.session_state.preset_applied else baseline_26["farm_debt_waiver_cr"]
    val_ps = 15000.0 if st.session_state.preset_applied else baseline_26["power_subsidy_cr"]
    val_co = 130000.0 if st.session_state.preset_applied else baseline_26["capital_outlay_cr"]

    lb_slider = st.slider("Ladaki Bahin Yojana (₹ Cr)", 0.0, 50000.0, val_lb)
    fd_slider = st.slider("Farm Debt Waiver (₹ Cr)", 0.0, 50000.0, val_fd)
    ps_slider = st.slider("Power Subsidy (₹ Cr)", 0.0, 30000.0, val_ps)
    co_slider = st.slider("Capital Outlay Capex (₹ Cr)", 50000.0, 200000.0, val_co)

    # Live mathematical computations
    total_subsidies = lb_slider + fd_slider + ps_slider
    base_subsidies = baseline_26["ladaki_bahin_cr"] + baseline_26["farm_debt_waiver_cr"] + baseline_26["power_subsidy_cr"]
    delta_subsidies = total_subsidies - base_subsidies
    delta_capex = co_slider - baseline_26["capital_outlay_cr"]
    
    # Growth / Deficit updates using multipliers
    simulated_gsdp_gain = (delta_capex * multipliers["capex_multiplier"]) + (delta_subsidies * multipliers["subsidy_multiplier"])
    simulated_gsdp_2030 = baseline_26["gsdp_nominal_cr"] + simulated_gsdp_gain
    
    # Dummy Fiscal Deficit estimation
    simulated_fd = baseline_26["fiscal_deficit_cr"] + delta_subsidies + delta_capex
    fd_pct = (simulated_fd / simulated_gsdp_2030) * 100

    st.metric("Simulated 2030 GSDP (₹ Cr)", f"{simulated_gsdp_2030:,.2f}", delta=f"{simulated_gsdp_gain:,.2f} Cr")
    st.metric("Fiscal Deficit % of GSDP", f"{fd_pct:.2f}%")

    if fd_pct > 3.0:
        st.markdown('<div class="alert-banner">🚨 FISCAL RED ALERT: Fiscal Deficit exceeds the 3.0% FRBM limit!</div>', unsafe_allow_html=True)

    # OLS Math Explander
    with st.expander("🔍 Show Your Math: OLS Multiplier Derivation"):
        st.write(f"We obtained the OLS Capex multiplier coefficient of **{multipliers['capex_multiplier']}x** and the Subsidy multiplier coefficient of **{multipliers['subsidy_multiplier']}x** from the Log-Log historical public finance data regression model (R-squared: {multipliers['model_r_squared']}).")

    # Policy Memo generation trigger via Copilot
    if copilot and st.button("📝 Generate Executive Policy Memo"):
        memo_input = {
            "Ladaki Bahin": lb_slider, 
            "Farm Debt Waiver": fd_slider, 
            "Power Subsidy": ps_slider, 
            "Capital Outlay": co_slider,
            "Resulting Fiscal Deficit %": f"{fd_pct:.2f}%"
        }
        with st.spinner("Generating Memo with Gemini..."):
            memo_result = copilot.generate_policy_memo(memo_input)
            st.text_area("Generated Executive Policy Memo:", memo_result, height=200)

# STEP 4: AI Policy Copilot
elif current_step == 4:
    st.write("### 🤖 Step 4: Hybrid RAG Policy Copilot & Fact-Checker")
    
    # Predefined headline fact checks
    debate_col1, debate_col2 = st.columns(2)
    with debate_col1:
        if st.button("Check: Is Ladaki Bahin scheme causing a debt trap?"):
            st.session_state.headline_input = "Is Maharashtra's ₹35,000 crore farm debt waiver and ₹26,500 crore Ladaki Bahin scheme pushing the state into a debt trap?"
    
    custom_headline = st.text_input("Or enter your own political headline to fact-check/neutralize:", key="headline_query")
    
    active_query = st.session_state.get("headline_input", "") if not custom_headline else custom_headline
    
    if copilot and active_query:
        with st.spinner("Neutralizing headline..."):
            verdict, sources = copilot.neutralize_headline(active_query)
            
            c_v1, c_v2, c_v3 = st.columns(3)
            with c_v1:
                st.info("**Welfare Defense**")
                st.write(verdict["welfare_argument"])
            with c_v2:
                st.warning("**Fiscal Prudence Defense**")
                st.write(verdict["fiscal_prudence_argument"])
            with c_v3:
                st.success("**What the Numbers Say (Verified Facts)**")
                st.write(verdict["what_the_numbers_say"])

    # Standard Conversational Chatbot Q&A
    st.write("--- ")
    st.write("**Ask the Copilot any custom query below:**")
    user_prompt = st.text_input("Ask a question (e.g. 'How can we reach the $1 Trillion GDP target?'):")
    if copilot and user_prompt:
        with st.spinner("Consulting financial documents..."):
            response, retrieved_meta = copilot.ask_copilot(user_prompt, persona=st.session_state.persona)
            st.write("**Copilot Response:**")
            st.markdown(response)
            
            with st.expander("📚 View Retrieved Citations"):
                for chunk in retrieved_meta:
                    st.write(f"- **Source:** {chunk['doc_name']} (Page {chunk['page_num']}) | Similarity Score: {chunk['score']}")

# --- 6. Sandbox Experimentation Mode ---
st.write("--- ")
with st.expander("🔧 Bonus: Assumptions Sandbox Experimentation Mode"):
    exchange_rate = st.slider("INR/USD Exchange Rate (₹/$)", 80.0, 95.0, 85.0)
    target_in_cr = (1000000000000 * exchange_rate) / 10000000
    st.write(f"To hit a **$1 Trillion GSDP**, Maharashtra needs to reach a GSDP of **₹{target_in_cr:,.2f} Cr**.")
