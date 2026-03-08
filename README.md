# 🧬 GA Optimization & Strategy Simulator

A professional Streamlit-based simulator for exploring **Genetic Algorithm (GA)** behaviors through a non-linear mixed-integer optimization problem.

## 🚀 Overview

This application visualizes how different algorithm parameters (Population Size, Iterations, Mutation Rate, etc.) impact the search for the global optimum. It treats a fixed production optimization problem as a simulation environment, allowing users to benchmark standard strategies against their own custom-tuned configurations.

## ✨ Key Features

- **📊 Scenario Comparison**: Benchmark four different strategies (Fast, Balanced, Thorough, and your Custom set) side-by-side.
- **🔬 Deep Analysis**: Perform a detailed verification of your custom strategy, including a "Constraint Proximity Check" to see how close the solution is to physical limits.
- **🛠️ Advanced Tuning**: Fine-tune deeper GA mechanics like Elit Ratio, Crossover Probability, and Crossover Type.
- **📈 Interactive Visualization**: Real-time convergence graphs and performance metrics.

## 📌 The Problem (Fixed)

The simulator solves a production optimization problem where:
- **Objective**: Maximize total production $f(x_0, x_1) = x_0 + x_1 x_0$
- **Variables**: $x_0$ (Integer: Number of lines), $x_1$ (Real: Operating speed)
- **Constraints**: 
    1. $-x_0 + 2x_1x_0 \le 8$
    2. $2x_0 + x_1 \le 14$
    3. $2x_0 - x_1 \le 10$

## 📦 Installation & Local Run

If you want to run this simulator locally:

1. **Clone the repository**:
   ```bash
   git clone <your-repository-url>
   cd <repository-folder>
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the app**:
   ```bash
   streamlit run st_ga_simulator.py
   ```

## 🛠️ Technologies Used

- [Streamlit](https://streamlit.io/) - Web interface
- [geneticalgorithm](https://pypi.org/project/geneticalgorithm/) - Optimization engine
- [Matplotlib](https://matplotlib.org/) - Plotting
- [Pandas](https://pandas.pydata.org/) - Data management
- [NumPy](https://numpy.org/) - Numerical calculations

## 🎓 Background
This project is an advanced visualization of an optimization exercise from a Udemy course on industrial optimization. It transforms a static script into an interactive simulation tool for better conceptual understanding and paramater sensitivity analysis.
