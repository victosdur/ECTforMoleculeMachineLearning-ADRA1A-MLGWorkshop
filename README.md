# ECTforMoleculeMachineLearning-ADRA1A-MLGWorkshop
This repository contains data and experiments associated to the paper Toscano.Duran, V., and  Rieck, B. (2025). "A topological Molecular Representation for Molecular Learning Based on the Euler Characteristic Transform". Available in [MLG workshop website](https://mlg-europe.github.io/2025/#accepted). A extended and updated version can be found in a preprint version of [ArXiV](https://arxiv.org/abs/2507.03474), that has been accepted for CIABiomed 2025.

In this work, we propose using the Euler Characteristic Transform as a geometrical-topological representation of molecules, which is computed directly over molecular graphs derived from handcrafted atomic features, to predict $K_i$, a key molecular property, as well as perform a comparison between our approach and traditional methods on a regression task using a single benchmark dataset: the ADRA1A dataset. By using this topological representation, as well as combining it with traditional molecular representations, we aim to enhance predictive performance and provide new insights into the role of molecular shape in molecular machine learning. Our experiments shows that our ECT-based approach exhibites competitive predictive performance. In addition, our experiments show that the combination of our ECT-based approach with existing methods, more specifically with the AVALON fingerprint, leads to further enhance performance, thus highlighting the complementary value of multiscale topological and shape information. Ultimately, our work contributes to the growing body of evidence suggesting that incorporating molecular shape at a fundamental level can lead to more robust and informative models, opening up new avenues for the design of better molecular machine learning and more effective therapies.


## Usage

1) Clone this repository:

```bash
git clone https://github.com/victosdur/ECTforMoleculeLearningTask.git
```

2) Create a virtual environment (it has been developed specifically using Python3.10.11):

```bash
virtualenv -p python env
```

3) Activate the virtual environment:

```bash
env\Scripts\activate
```

4) Install the neccesary dependencies:

#### Option 1

```bash
pip install rdkit pandas matplotlib torch torch_geometric tqdm networkx seaborn xgboost scikit-learn questionary
```

To install the "dect" library:

```bash
pip install git+https://github.com/aidos-lab/dect.git #  require an up-to-date installation of PyTorch, either with (pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126) or without (pip install torch) CUDA support: 
```

Remember to install ipykernel to use the kernel of the created virtual environment:

```bash
pip install ipykernel
```

#### Option 2

If you want to have exactly the same dependencies and the versions which have been used for the experiments, you can installed it using:

```bash
pip install requeriments.txt
```

## Repository structure

- data/: This folder contains the data used in the experiments. It contains the dataset raw files in sdf format in the "datasetRaw" folfer, the dataset in CSV format in the "datasetCSV" folder keeping just the molecules which are unique, consisting in the smile of the molecule and the target value ($K_i$). Finally the "features" folder, which contains the different representations used and compared in the experiments in pickle format. 

- results/: This folder contains the results in format csv for each method. Then, it is used in the ComparisonMethods.ipynb

- figures/: This folder contains the figures generated in the experiments, as well as the figures generated in the "FiguresIllustration.ipynb" for the paper.

- requirements.txt: This file contains all the dependencies of the project.

- utils.py: This file contains some functions used in the python scripts for the experiments.

- experiments.py: This file runs the experiments. Please run it with the following command (remember to activate the virtual environment you have created):

```bash
python experiments.py
```

Results are saved in the folder "results"

- comparison.py: This file generates a boxplot comparison between the different methods from the results obtained according the running of the previous script ("experiments.py" file). You can run it:

```bash
python comparison.py
```

- FiguresIllustration.ipynb: This notebooks contains the code for generate some figures that serves as illustration in the paper.

## Citation and reference

If you want to use our code or data for your experiments, please cite our extended and updated paper:

V. Toscano-Duran, F. Rottach, and B. Rieck, “Molecular machine learning using euler characteristic transforms,” arXiv preprint arXiv:2507.03474, Jul. 2025. DOI: 10.48550/arXiv.2507.03474.

For further information, please contact us at: vtoscano@us.es, bastian.grossenbacher@unifr.ch and florian.rottach@boehringer-ingelheim.com
