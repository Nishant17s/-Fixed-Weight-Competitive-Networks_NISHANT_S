# Fixed-Weight Competitive Network

**Student:** Nishant S  
**Batch:** 3  
**Course:** 21ML53T - Deep Learning Essentials  
**Assignment:** Innovative Assignment - I  
**Topic:** Fixed-Weight Competitive Networks

## Problem Statement
A manufacturing plant collects vibration and temperature readings from machines to identify different operating conditions. A fixed-weight competitive network classifies each incoming sensor pattern into the most similar predefined condition.

## Objective
Implement the competitive selection process, determine the winning neuron for a sensor pattern, and map that neuron to a machine condition.

## Concept Used
Each condition is represented by a fixed prototype weight vector. Sensor readings are min-max normalized. Every neuron computes Euclidean distance from the input vector, and the neuron with the smallest distance wins:

`d(x, w_j) = sqrt(sum((x_i - w_ji)^2))`

No weights are updated during prediction; this is why the network is fixed-weight.

## Methodology / Working Steps
1. Load vibration and temperature observations from `dataset/machine_sensor_data.csv`.
2. Find feature limits and normalize both sensor features to the range 0 to 1.
3. Define three fixed prototype neurons: Normal, Warning, and Critical.
4. Calculate the Euclidean distance from the new input to every prototype.
5. Select the smallest distance as the winning neuron.
6. Compare predictions with the known sample conditions and save the outputs.

## Implementation
- Python 3.13+
- matplotlib
- Source: `src/competitive_network.py`
- Dataset: `dataset/machine_sensor_data.csv`
- Notebook: `notebooks/SOM_Analysis.ipynb`

Run from the project root:

```powershell
python -m pip install -r requirements.txt
python src/competitive_network.py
```

## Results & Output
The program evaluates all sample records, prints the training-set accuracy and distances for a new observation, and creates:

- `results/predictions.csv` - per-record predicted condition and winning distance
- `results/competitive_map.png` - sensor-space visualization and new prediction
- `screenshots/output.png` - captured project output visualization

The selected demonstration input is vibration `3.1 mm/s` and temperature `66 C`.

## Analysis
The winning neuron is the prototype geometrically closest to the normalized sensor vector. Normal machines occupy the lower vibration-temperature region, Warning machines occupy the middle region, and Critical machines occupy the upper region. A new point near the boundary can have similar distances to two neurons, so the distance values should be reported rather than only the label. Because the prototypes are fixed, the method is easy to explain and fast to execute, but its quality depends on how well the predefined prototypes represent real operating conditions.

## Conclusion
The experiment demonstrates fixed-weight competitive selection: normalize the sensor pattern, compute similarity to each predefined neuron, and assign the condition of the closest neuron. The result is interpretable and requires no backpropagation or weight-update step.

## References
1. Ian Goodfellow, Yoshua Bengio, and Aaron Courville, *Deep Learning*, MIT Press, 2016.
2. Simon Haykin, *Neural Networks and Learning Machines*, 3rd ed., Pearson, 2009.
3. Matplotlib documentation: https://matplotlib.org/stable/

## Academic Authenticity
This repository contains the dataset, source code, generated results, and explanation needed for demonstration and viva discussion. The student should make meaningful Git commits during development and be able to explain the normalization, distance calculation, winner selection, and limitations during the viva.
