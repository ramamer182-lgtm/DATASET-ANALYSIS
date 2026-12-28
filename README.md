# FIFA 21 Players Data Analysis

## Project Overview
This project analyzes FIFA 21 football players' data using Python. It explores player information, ages, ratings, and other attributes to extract useful insights.

## Dataset
The dataset contains FIFA 21 players' information, including:
- Player names
- Age
- Overall rating
- Potential
- Club
- Nationality
- Player positions

## Tools and Libraries
- Python
- Pandas
- NumPy
- Matplotlib

## Project Structure
```text
dataset-analysis/
│
├── data/
│   └── players_21.csv
│
├── analysis.py
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run
1. Install the required libraries:
```bash
pip install -r requirements.txt
```

2. Run the analysis:
```bash
python analysis.py
```

## Project Goals
- Explore and understand FIFA 21 player data.
- Analyze player age distribution.
- Identify top-rated players.
- Create visualizations to understand the dataset.

## Results

The project generates a summary table that groups football players by club and calculates the average and maximum overall ratings. It also adds a new column called overall_zscore using NumPy to calculate the Z-score for each player's overall rating.
## How to Run

1. Install the required libraries:
   pip install -r requirements.txt

2. Run the analysis:
   python analysis.py

## Limitations

- The dataset contains missing values.
- Some columns were removed during data cleaning.
- The analysis is based on FIFA 21 data only.

## Author
Ram Amer