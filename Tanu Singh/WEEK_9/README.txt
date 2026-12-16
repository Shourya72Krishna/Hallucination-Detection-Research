
WEEK 9 REPRODUCIBILITY PACKAGE

Models:
1. Qwen2.5-1.5B
2. Llama-3.2-3B

Dataset: 13,762 examples
Layers: 0, 4, 8, 12, 16, 20, 24, 28
Seeds: 42, 43, 44, 45, 46

FOLDER STRUCTURE:
01_Notebooks: Week 9 notebook (to be added)
02_Activations: Pooled hidden-state activations
03_Manifests: Dataset and activation metadata
04_Results: Probe, generalisation, length-control and drift results
05_Documentation: Research paper and documentation

IMPORTANT:
The notebook and standalone reproducibility PDF are not included yet.
The original extraction shard files are also excluded from this compact package.
The original dataset and model access may be required to rerun experiments.

Week 9 logistic regression used fixed C=0.01.
Week 8 vs Week 9 drift comparison should be interpreted with this
protocol difference in mind.
