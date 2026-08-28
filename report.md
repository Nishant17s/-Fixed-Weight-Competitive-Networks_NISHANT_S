# Innovative Assignment - I Report

## 1. Title Page

**Department:** Computer Science Engineering - Artificial Intelligence and Machine Learning  
**Course:** 21ML53T - Deep Learning Essentials  
**Course Code:** 21ML53T  
**Student:** Nishant S  
**Batch:** 3  
**Topic:** Fixed-Weight Competitive Networks

## 2. Problem Statement
A manufacturing plant collects vibration and temperature readings from machines to identify operating conditions. A fixed-weight competitive network classifies an incoming sensor pattern into the most similar predefined condition.

## 3. Objective
To implement fixed-weight competitive selection and identify the winning neuron and corresponding machine condition.

## 4. Concept Used
The network uses fixed prototype vectors. After min-max normalization, Euclidean distance measures similarity. The neuron with the minimum distance wins; no weight update occurs.

## 5. Methodology / Working Steps
Data is loaded from the CSV file, feature limits are calculated, sensor values are normalized, and three fixed prototype neurons represent Normal, Warning, and Critical conditions. Distances are calculated for each observation and the closest prototype is selected.

## 6. Implementation
The implementation uses Python and matplotlib. The source file is `src/competitive_network.py`, the input data is `dataset/machine_sensor_data.csv`, and the companion analysis notebook is `notebooks/SOM_Analysis.ipynb`. Execute `python src/competitive_network.py` from the repository root.

## 7. Results & Output
Running the program produces `results/predictions.csv` and `results/competitive_map.png`; `screenshots/output.png` preserves the output visualization for demonstration. The demonstration input is vibration 3.1 mm/s and temperature 66 C. The terminal output records all prototype distances and the winning neuron.

## 8. Analysis
The distance comparison makes the classification decision transparent. Prototype placement controls the boundaries between operating conditions. Fixed weights make inference simple and fast, but the prototypes must be chosen from domain knowledge or a previous design process. A point close to a boundary should be flagged for additional inspection because its winning distance may not be strongly separated from the second-best distance.

## 9. Conclusion
The project demonstrates how a fixed-weight competitive network classifies sensor patterns through similarity-based winner selection. It is explainable and suitable for a small predefined set of machine conditions.

## 10. References
- Goodfellow, Bengio, and Courville, *Deep Learning*, MIT Press, 2016.
- Haykin, *Neural Networks and Learning Machines*, Pearson, 2009.
- Matplotlib documentation, https://matplotlib.org/stable/
