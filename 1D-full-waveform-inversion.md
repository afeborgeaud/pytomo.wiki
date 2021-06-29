In this short tutorial, we'll show how to use dsmpy and pytomo to perform iterative inversion of seismic waveforms, also called full-waveform inversion (FWI), to infer the 1-D (transversely isotropic) seismic structure of the Earth's lowermost mantle.

## Prepare dataset
### Assemble SAC files
You first have to assemble the data you want to use for inversion as SAC files. The directory structure does not matter, as you'll provide to dsmpy a path to all sac files using wildcards. For instance, ```root_dir/event_*/*T``` for the following file structure:
```
root_dir/
   event_1/
      A.T
      B.T
   event_2/
      C.T
      D.T
```

### Compute and select time windows for specific phases
This step is optional, since time window computation and selection will also be performed at each iteration during the inversion. However, it gives an overview of your dataset, and removes data that are clearly problematic and records for which the seismic phase of interest do not exist (e.g., records are distance > ~100 degree if the phase is ScS), which will save computation time.
```python
import glob
from mpi4py import MPI
from dsmpy.dataset import Dataset
from dsmpy.seismicmodel import SeismicModel
from dsmpy.component import Component
from dsmpy.windowmaker import WindowMaker
from pytomo.preproc.dataselection import compute_misfits
import matplotlib.pyplot as plt
```

```python
sac_files = list(
    glob.iglob('/work/anselme/central_pac/DATA/DATA/tmp/20*/*T'))
dataset = Dataset.dataset_from_sac(sac_files)
```

```python
windows = WindowMaker.windows_from_dataset(
    dataset, 'prem', ['ScS'], [Component.T],
    t_before=20, t_after=40)
model = SeismicModel.prem()
```

```python
freqs = [0.01, 0.01]
freqs2 = [0.04, 0.08]
datasets = [
    Dataset.dataset_from_sac_process(
        sac_files, windows, freq, freq2)
    for freq, freq2 in zip(freqs, freqs2)
]
```

```python
misfits, windows_shift = compute_misfits(
    datasets, freqs, freqs2, model, windows, mode=0)
```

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