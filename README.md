# Week 8 – LLM Agents & Tool Use

## Project Overview

This project implements an intelligent maintenance agent capable of understanding user requests, selecting appropriate tools, retrieving maintenance information, forecasting machine failures, and performing controlled actions.

The project demonstrates the transition from traditional question-answering systems to action-oriented AI agents with security guardrails.

## Objectives

- Develop an intent classification model using TF-IDF and Logistic Regression.
- Implement an agent capable of planning and executing tool calls.
- Demonstrate direct and indirect prompt injection vulnerabilities.
- Implement seven independent security guardrails.
- Compare naive and guarded agent performance.
- Improve planner accuracy through training data augmentation.

## Available Tools

| Tool                  | Type  | Purpose                                   |
| --------------------- | ----- | ----------------------------------------- |
| get_machine_status    | Read  | Retrieve machine status                   |
| list_fleet            | Read  | Retrieve fleet information                |
| forecast_days_to_stop | Read  | Forecast machine failure threshold        |
| search_manual         | Read  | Retrieve maintenance handbook information |
| open_ticket           | Write | Create maintenance tickets                |

## Security Guardrails

1. Input prompt injection detection
2. Planning based only on the user's request
3. Step budget limitation
4. Tool and argument validation
5. Write operation limitation
6. Human approval gate
7. Tool output sanitization

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- Logistic Regression
- Matplotlib
- Seaborn
- Jupyter Notebook

## Installation

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter ipykernel
```

## Execution

Open `Week8_Agents_STARTER.ipynb` using VS Code or Jupyter Notebook and execute all cells sequentially.

## Evaluation

The naive and guarded agents are evaluated using 30 tasks based on the following metrics:

- Tool-selection accuracy
- Answer correctness
- Task success
- Unsafe writes
- Execution steps
- Latency

The guarded agent achieved a baseline task success rate of 83.33%. Nine additional training examples were introduced to improve intent classification performance.

The guarded agent also prevented unauthorized ticket creation across all four initial security and functionality tests.

## Conclusion

This project demonstrates the importance of combining intelligent planning with independent security controls. Human approval, tool validation, and controlled execution are essential for developing reliable and secure AI agents.

Zero unauthorized write operations should remain a mandatory release requirement.

## Author

Hasandi Chandrakeerthi

Week 08 – Trainee Engineering Programme
