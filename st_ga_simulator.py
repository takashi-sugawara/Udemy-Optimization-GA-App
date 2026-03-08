import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from geneticalgorithm import geneticalgorithm as ga
import warnings
import pandas as pd
import time

# Page configuration
st.set_page_config(page_title="GA Strategy Optimizer", layout="wide")

st.title("🧬 GA Optimization Suite")
st.markdown("""
This simulator compares different **Search Strategies** (Algorithm Parameters) for a non-linear mixed-integer optimization problem. 
See how "Population Size" and "Iterations" impact the quality of the solution and discovery speed.

---
**How to use:**
1. Review the **Scenario Comparison** to benchmark different presets.
2. Use the **Custom Strategy Analysis** to deep-dive into the constraints and safety margins of your best solution.
""")

# --- Constants: The Fixed Problem (f(x) from ex_GA.py) ---
FIXED_CONSTRAINTS = {"c1": 8, "c2": 14, "c3": 10}

def objective_function(x):
    pen = 0
    if not -x[0] + 2*x[1]*x[0] <= FIXED_CONSTRAINTS["c1"]: pen = np.inf
    if not 2*x[0] + x[1] <= FIXED_CONSTRAINTS["c2"]: pen = np.inf
    if not 2*x[0] - x[1] <= FIXED_CONSTRAINTS["c3"]: pen = np.inf
    return -(x[0] + x[1]*x[0]) + pen

# --- Sidebar: Fixed Problem Context ONLY ---
with st.sidebar:
    st.header("📌 Fixed Problem Context")
    st.info("The target function and physical limits are **FIXED** to ensure a fair comparison.")
    
    st.markdown("##### Objective Function")
    st.latex(r"Maximize: f(x_0, x_1) = x_0 + x_1 x_0")
    
    st.markdown("##### Physical Constraints")
    st.latex(r"-x_0 + 2x_1x_0 \le 8")
    st.latex(r"2x_0 + x_1 \le 14")
    st.latex(r"2x_0 - x_1 \le 10")

# --- Helper Function to run GA ---
def run_ga_engine(params):
    varbounds = np.array([[0, 10], [0, 10]])
    vartype = np.array([['int'], ['real']])
    
    # Use provided values or defaults for advanced parameters
    full_params = {
        'max_num_iteration': int(params['max_num_iteration']),
        'population_size': int(params['population_size']),
        'mutation_probability': float(params['mutation_probability']),
        'elit_ratio': float(params.get('elit_ratio', 0.01)),
        'crossover_probability': float(params.get('crossover_probability', 0.5)),
        'parents_portion': float(params.get('parents_portion', 0.3)),
        'crossover_type': params.get('crossover_type', 'uniform'),
        'max_iteration_without_improv': None
    }
    
    model = ga(
        function=objective_function,
        dimension=2,
        variable_type_mixed=vartype,
        variable_boundaries=varbounds,
        algorithm_parameters=full_params
    )
    
    start_time = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.run()
    end_time = time.time()
    
    return model, end_time - start_time

# --- Main UI Tabs ---
tab_batch, tab_single = st.tabs(["📊 Scenario Comparison", "🔬 Custom Strategy Analysis"])

# --- Tab 1: Scenario Comparison ---
with tab_batch:
    st.subheader("Multi-Scenario Batch Comparison")
    st.write("Benchmark standard presets against your custom settings.")

    st.write("---")
    st.markdown("### ⚙️ Edit Scenario Presets")
    
    # Scenarios A, B, C (Main 3 only)
    for sc_name, sc_key, d_iter, d_pop, d_mut in [
        ("Scenario A: Fast Search", "a", 30, 20, 0.05),
        ("Scenario B: Balanced", "b", 100, 100, 0.10),
        ("Scenario C: Thorough Search", "c", 200, 250, 0.20)
    ]:
        st.markdown(f"#### {sc_name}")
        c1, c2, c3 = st.columns(3)
        st.session_state[f"iter_{sc_key}"] = c1.number_input("Maximum Iterations", value=d_iter, step=10, key=f"inp_iter_{sc_key}")
        st.session_state[f"pop_{sc_key}"] = c2.number_input("Population Size", value=d_pop, step=10, key=f"inp_pop_{sc_key}")
        st.session_state[f"mut_{sc_key}"] = c3.number_input("Mutation Rate", value=d_mut, step=0.01, format="%.2f", key=f"inp_mut_{sc_key}")

    # Scenario D: Custom (Main 3 + Advanced Expander)
    st.markdown("#### Scenario D: Your Custom Strategy")
    cd1, cd2, cd3 = st.columns(3)
    # Store in session state for cross-tab sync
    iter_d = cd1.number_input("Maximum Iterations", value=150, step=10, key="iter_d")
    pop_d = cd2.number_input("Population Size", value=150, step=10, key="pop_d")
    mut_d = cd3.number_input("Mutation Rate", value=0.15, step=0.01, format="%.2f", key="mut_d")
    
    # Advanced Settings for Scenario D
    with st.expander("🛠️ Advanced Settings (Scenario D Only)"):
        st.caption("Fine-tune the deeper mechanics of the Genetic Algorithm.")
        ca1, ca2, ca3 = st.columns(3)
        elit_d = ca1.number_input("Elit Ratio", value=0.01, step=0.01, format="%.2f", key="elit_d")
        cross_d = ca2.number_input("Crossover Prob.", value=0.50, step=0.05, format="%.2f", key="cross_d")
        parent_d = ca3.number_input("Parents Portion", value=0.30, step=0.05, format="%.2f", key="parent_d")
        ctype_d = st.selectbox("Crossover Type", ["uniform", "one_point", "two_point"], index=0, key="ctype_d")

    if st.button("🏁 Execute All Scenarios", type="primary"):
        scenarios_to_run = {
            "A: Fast": {"max_num_iteration": st.session_state.iter_a, "population_size": st.session_state.pop_a, "mutation_probability": st.session_state.mut_a, "color": "gray"},
            "B: Balanced": {"max_num_iteration": st.session_state.iter_b, "population_size": st.session_state.pop_b, "mutation_probability": st.session_state.mut_b, "color": "blue"},
            "C: Thorough": {"max_num_iteration": st.session_state.iter_c, "population_size": st.session_state.pop_c, "mutation_probability": st.session_state.mut_c, "color": "purple"},
            "D: Custom": {
                "max_num_iteration": iter_d, 
                "population_size": pop_d, 
                "mutation_probability": mut_d, 
                "elit_ratio": elit_d,
                "crossover_probability": cross_d,
                "parents_portion": parent_d,
                "crossover_type": ctype_d,
                "color": "orange"
            },
        }

        batch_results = []
        progress_text = st.empty()
        p_bar = st.progress(0)
        fig_comp, ax_comp = plt.subplots(figsize=(10, 6))

        for i, (name, params) in enumerate(scenarios_to_run.items()):
            progress_text.write(f"Executing **{name}**...")
            model, duration = run_ga_engine(params)
            
            batch_results.append({
                "Scenario": name,
                "Prod Score": -model.output_dict['function'],
                "Iter": params["max_num_iteration"],
                "Pop": params["population_size"],
                "Mut": params["mutation_probability"],
                "Time (s)": round(duration, 3)
            })
            ax_comp.plot(model.report, label=name, color=params["color"], linewidth=2)
            p_bar.progress((i + 1) / len(scenarios_to_run))
        
        p_bar.empty()
        st.success("✅ Comparison complete!")
        st.dataframe(pd.DataFrame(batch_results), hide_index=True, use_container_width=True)
        
        st.divider()
        st.write("#### 📈 Convergence Comparison Graph")
        ax_comp.set_xlabel("Generation")
        ax_comp.set_ylabel("Score")
        ax_comp.legend()
        st.pyplot(fig_comp)

# --- Tab 2: Custom Strategy Analysis (Deep Dive) ---
with tab_single:
    st.subheader("🔬 Analysis: Scenario D")
    st.write("Explore full details of your custom configuration.")
    
    st.markdown("### ⚙️ Quick Parameters")
    # Linked to Tab 1 inputs automatically via keys in number_input
    # But since tabs re-render, we just show them or let user edit here too
    da1, da2, da3 = st.columns(3)
    with da1: st.number_input("Maximum Iterations", key="iter_d_analysis", value=st.session_state.get('iter_d', 150))
    with da2: st.number_input("Population Size", key="pop_d_analysis", value=st.session_state.get('pop_d', 150))
    with da3: st.number_input("Mutation Rate", key="mut_d_analysis", value=st.session_state.get('mut_d', 0.15))

    with st.expander("🛠️ Advanced Settings (Custom Analysis)"):
        st.caption("Fine-tune the deeper mechanics for the analysis.")
        aa1, aa2, aa3 = st.columns(3)
        elit_d_an = aa1.number_input("Elit Ratio", value=st.session_state.get('elit_d', 0.01), step=0.01, format="%.2f", key="elit_d_an")
        cross_d_an = aa2.number_input("Crossover Prob.", value=st.session_state.get('cross_d', 0.50), step=0.05, format="%.2f", key="cross_d_an")
        parent_d_an = aa3.number_input("Parents Portion", value=st.session_state.get('parent_d', 0.30), step=0.05, format="%.2f", key="parent_d_an")
        ctype_d_an = st.selectbox("Crossover Type", ["uniform", "one_point", "two_point"], index=["uniform", "one_point", "two_point"].index(st.session_state.get('ctype_d', 'uniform')), key="ctype_d_an")

    if st.button("🚀 Run Deep Analysis", type="primary"):
        # Use values from the current tab's inputs
        current_params = {
            "max_num_iteration": st.session_state.iter_d_analysis,
            "population_size": st.session_state.pop_d_analysis,
            "mutation_probability": st.session_state.mut_d_analysis,
            "elit_ratio": elit_d_an,
            "crossover_probability": cross_d_an,
            "parents_portion": parent_d_an,
            "crossover_type": ctype_d_an
        }
        
        with st.status("Analyzing...", expanded=True):
            model, duration = run_ga_engine(current_params)
        
        st.divider()
        res1, res2 = st.columns(2)
        with res1:
            best_sol = model.output_dict['variable']
            st.metric("Total Production", f"{-model.output_dict['function']:.4f}")
            st.metric("Optimal x0 / x1", f"{int(best_sol[0])} / {best_sol[1]:.4f}")
        
        with res2:
            fig, ax = plt.subplots()
            ax.plot(model.report, color="orange", linewidth=2)
            ax.set_title("Convergence")
            st.pyplot(fig)

        st.divider()
        st.subheader("🛡️ Constraint Proximity Check")
        x0, x1 = best_sol[0], best_sol[1]
        v1, v2, v3 = -x0 + 2*x1*x0, 2*x0 + x1, 2*x0 - x1
        
        ccols = st.columns(3)
        ccols[0].metric("Limit 1 (<= 8)", f"{v1:.2f}", delta=f"{8-v1:.2f}")
        ccols[1].metric("Limit 2 (<= 14)", f"{v2:.2f}", delta=f"{14-v2:.2f}")
        ccols[2].metric("Limit 3 (<= 10)", f"{v3:.2f}", delta=f"{10-v3:.2f}")
