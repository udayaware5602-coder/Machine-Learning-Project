
# Reinforcement Learning for Optimizing Engineering Designs

Welcome to my Reinforcement Learning repository! 🚀

This repository contains **Experiment 08**: applying Reinforcement Learning (Q-Learning) to optimize engineering designs and to guide a robot through a grid world. It is designed for students, beginners, and anyone interested in understanding RL concepts through hands-on practice.

## 📌 Repository Contents

* 📓 Jupyter Notebook (`Implementation_Reinforced Learning for optimizing engineering designs.ipynb`)
* ⚡ Energy Consumption Optimization (Q-Learning)
* 🤖 Robot Navigation in a Grid World (Q-Learning)
* 📈 Robot Path Visualization
* 💾 Saved Models (`energy_optimization.pkl`, `robot_navigation.pkl`)
* 📝 Interpretation of Q-Tables and Learned Policies

## 🛠️ Technologies Used

* Python
* NumPy
* Matplotlib
* Pickle
* Jupyter Notebook

## 📂 Repository Structure

```
Reinforcement-Learning/
│
├── Implementation_Reinforced Learning for optimizing engineering designs.ipynb
├── energy_optimization.pkl
├── robot_navigation.pkl
└── README.md
```

## 📖 Topics Covered

### Reinforcement Learning Basics

* Agent, Environment, State, Action, Reward
* Q-Table and Q-Learning Update Rule
* Epsilon-Greedy Exploration
* Learning Rate (alpha) and Discount Factor (gamma)
* Optimal Policy

### 1. Energy Consumption Optimization

* **States:** Low, Medium, High machine load
* **Actions:** Reduce power, Maintain power, Increase power
* **Goal:** Learn the best operating mode to minimize energy consumption while maintaining performance
* **Training:** 1000 episodes (alpha = 0.1, gamma = 0.9, epsilon = 0.2)

### 2. Robot Navigation (Grid World)

* **Grid:** 5x5, start at (0,0), goal at (4,4)
* **Actions:** Right, Left, Down, Up
* **Reward:** +100 for reaching the goal, -1 for every other step
* **Goal:** Learn the shortest path to the goal
* **Training:** 300 episodes (alpha = 0.1, gamma = 0.9, epsilon = 0.2)

## 🎯 Objectives

* Understand Reinforcement Learning from the basics.
* Apply Q-Learning to real engineering problems.
* Optimize energy consumption using learned policies.
* Train a robot to find efficient paths.
* Maintain a well-organized learning repository.

## 💻 Getting Started

### Clone the Repository

```
git clone https://github.com/your-username/Reinforcement-Learning.git
```

### Navigate to the Repository

```
cd Reinforcement-Learning
```

### Install Dependencies

```
pip install numpy matplotlib jupyter
```

### Run the Notebook

```
jupyter notebook
```

Open the notebook and run all cells from top to bottom.

## 📊 Results

* The energy agent learns a Q-table and a best policy for each load level.
* The robot reaches the goal using the learned policy, shown as an animated grid.
* Both models are saved as pickle files for reuse.

## 📚 Learning Resources

* NumPy
* Matplotlib
* Sutton & Barto, *Reinforcement Learning: An Introduction*
* Kaggle

## 🤝 Contributions

Suggestions and contributions are always welcome. Feel free to fork the repository and create a pull request.

## ⭐ Support

If you find this repository helpful, please consider giving it a ⭐ on GitHub.

## 👨‍💻 Author

**Aware Uday Navnath**

Happy Learning! 🚀📊🤖
