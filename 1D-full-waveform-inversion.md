In this short tutorial, we'll show how to use dsmpy and pytomo to perform iterative inversion of seismic waveforms, also called full-waveform inversion (FWI), to infer the 1-D (transversely isotropic) seismic structure of the Earth's lowermost mantle. For reference, here are the documentations:
- [dsmpy documentation](https://afeborgeaud.github.io/dsmpy/)
- [pytomo documentation](https://afeborgeaud.github.io/pytomo/)

## Prepare dataset
### Assemble SAC files
You first have to assemble the data you want to use for inversion as SAC files. The directory structure does not matter, as you'll provide to dsmpy a path to all sac files using wildcards. For instance, ```/root_dir/event_*/*T``` for the following file structure:
```
/root_dir/
   event_1/
      A.T
      B.T
   event_2/
      C.T
      D.T
```

### Compute and select time windows for specific phases
This step is optional, since time window computation and selection will also be performed at each iteration during the inversion. However, it gives an overview of your dataset, and removes data that are clearly problematic and records for which the seismic phase of interest do not exist (e.g., records are distance > ~100 degree if the phase is ScS), which will save computation time.<br><br>

First, we import all the needed packages:
```python
from dsmpy.dataset import Dataset
from dsmpy.seismicmodel import SeismicModel
from dsmpy.component import Component
from dsmpy.windowmaker import WindowMaker
from pytomo.preproc.dataselection import compute_misfits
from mpi4py import MPI
import matplotlib.pyplot as plt
import glob
```
```dsmpy``` is our package for computation of seismic synthetic waveforms in 1-D Earth models, ```pytomo``` is our package for analysis of seismic waveforms. ```mpi4py``` is a package for parallel computation using MPI in Python.<br> 

Next, we read the sac files into a ```Dataset``` object. This reads only the metadata from sac files. The data can also be read by setting ```headonly=False``` in ```dataset_from_sac()```, but here we only need the metadata to compute the time windows.
```python
sac_files = list(
    glob.iglob('/root_dir/event_*/*[RT]'))
dataset = Dataset.dataset_from_sac(sac_files)
```

Next, we compute time windows from 20 s before to 40 s after the ScS phase for the PREM model, and R and T components:
```python
windows = WindowMaker.windows_from_dataset(
    dataset, 'prem', ['ScS'], [Component.T, Component.R],
    t_before=20, t_after=40)
model = SeismicModel.prem()
```

Next, we'll build two datasets containing data filtered between 0.01 to 0.04 Hz, and 0.01 to 0.08 Hz. The method ```dataset_from_sac_process()``` performs three steps: reading data, filtering, and cutting data into time windows.
```python
freqs = [0.01, 0.01]
freqs2 = [0.04, 0.08]
datasets = [
    Dataset.dataset_from_sac_process(
        sac_files, windows, freq, freq2)
    for freq, freq2 in zip(freqs, freqs2)
]
```

Next, we call ```compute_misfits()```, which returns a dictionary with misfits for each time window, and time windows that have been shifted to maximize the cross-correlation between data and synthetics.
```python
misfits, windows_shift = compute_misfits(
    datasets, freqs, freqs2, model, windows, mode=0)
```
The structure of the ```misfits``` dictionary is as follows:
```python
{
   'frequency': [(int, int)],
   'misfit': [
      {'variance': ndarray,
       'corr': ndarray,
       'ratio': .ndarray}
   ]
}
```

Finally, we select the shifted time windows based on the misfits values. The ```if MPI.COMM_WORLD.Get_rank() == 0``` clause is to perform the computation only on process 0. We will run the entire script in parallel using ```mpirun -n n_cores python script.py```, where ```n_cores``` is the number of CPU cores. However, ```misfits``` and ```windows_shift``` are defined only on process 0.
We then save the selected shifted time windows to the disk using ```WindowMaker.save()```. The saved time windows can then be read using ```WindowMaker.load()```.
```python
if MPI.COMM_WORLD.Get_rank() == 0:
    selected_windows = dict()
    for ifreq in range(len(freqs)):
        windows_tmp = []
        for window, variance, corr, ratio in zip(
            windows_shift[ifreq], misfits['misfit'][ifreq]['variance'],
            misfits['misfit'][ifreq]['corr'],
            misfits['misfit'][ifreq]['ratio'],
        ):
            if (
                variance < 2.5
                and corr > 0
                and 0.4 < ratio < 2.5
            ):
                windows_tmp.append(window)

        print(f'{len(windows)} windows\n'
              f'{len(windows_tmp)} windows after selection')
    key = f'{freqs[ifreq]}_{freqs2[ifreq]}'
    selected_windows[key] = windows_tmp

    WindowMaker.save('windows.pkl', windows)
    WindowMaker.save('selected_shift_windows.pkl', selected_windows)
```

The code cells above should be assembled into a python script, which we'll call ```make_windows.py```. To run it on 4 CPU cores, use:
```bash
conda activate dsm
mpirun -n 4 python make_windows.py
```

## Perform inversion

```python
types = [ParameterType.VSH, ParameterType.VSV]
radii = [3480. + 20 * i for i in range(21)]
model_params = ModelParameters(
    types=types,
    radii=radii,
    mesh_type='boxcar')
model_ref = SeismicModel.prem().boxcar_mesh(model_params)
```

```python
t_before = 20.
t_after = 40.
sampling_hz = 20
mode = 2
freq = 0.01
freq2 = 0.04
phases = ['ScS']
```

```python
dataset, output = get_dataset(
    get_model_syntest1_prem_vshvsv(), tlen=1638.4, nspc=256,
    sampling_hz=sampling_hz,
    mode=mode, add_noise=False, noise_normalized_std=1.)
```

```python
windows = WindowMaker.windows_from_dataset(
    dataset, 'prem', phases, [Component.T],
    t_before=t_before, t_after=t_after)
```

```python
fwi = FWI(
    model_ref, model_params, dataset, windows, 2, mode)

model_1 = fwi.step(model_ref, 0.01, 0.04, n_pca_components=[8])
model_2 = fwi.step(model_1, 0.01, 0.04, n_pca_components=[8])
model_3 = fwi.step(model_2, 0.01, 0.08, n_pca_components=[8, 12, 16])
model_4 = fwi.step(model_3, 0.01, 0.08, n_pca_components=[8, 12, 16])
model_5 = fwi.step(model_4, 0.01, 0.08, n_pca_components=[12, 16, 20, 24])
```

```python
if MPI.COMM_WORLD.Get_rank() == 0:
    # save FWI result to object
    fname = 'fwiresult_' + get_temporary_str() + '.pkl'
    fwi.results.save(fname)

    # plot models
    fig, ax = plt.subplots(1)
    model_ref.plot(types=types, ax=ax, label='prem')
    get_model_syntest1_prem_vshvsv().plot(
        types=types, ax=ax, label='target')
    model_1.plot(types=types, ax=ax, label='it1')
    model_2.plot(types=types, ax=ax, label='it2')
    model_3.plot(types=types, ax=ax, label='it3')
    model_4.plot(types=types, ax=ax, label='it4')
    ax.set_ylim([3480, 4000])
    ax.set_xlim([6.5, 8])
    ax.legend()
    plt.show()
```