We'll show how to install pytomo and dsmpy using the conda package manager.<br>

1. First, if you don't already have conda installed, install it by following the instructions [here] (https://www.anaconda.com/products/individual)

2. You'll need conda-build to build dsmpy. From the terminal (shell):
```bash
conda install conda-build
```

3. Clone the dsmpy and pytomo github directory to your local machine. From the terminal:
```bash
git clone git@github.com:afeborgeaud/dsmpy.git
git clone git@github.com:afeborgeaud/pytomo.git
```
This should create two directories: ```dsmpy``` and ```pytomo```

4. Navigate to the ```dsmpy``` directory, and use the ```environment.yml``` yaml file to create a conda environment for dsmpy
```bash
cd dsmpy
conda env create -f environment.yml
```

5. Build and install dsmpy in development mode
```bash
conda develop -n dsm -b .
```

6. Navigate to the ```pytomo``` directory, and install pytomo in development mode:
```bash
cd ../pytomo
conda develop -n dsm .
```

7. From the pydsm folder, run the unit tests to check that the installation was successful:
```bash
cd ../pydsm
conda activate dsm
pytest
```



