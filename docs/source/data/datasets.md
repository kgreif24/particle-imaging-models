# Supported detectors

Each reader is a registered dataset class; you select one in a config with `type` under `data.train`, `data.val` and `data.test`.

| Dataset `type` | Detector | Source |
|---|---|---|
| `PILArNetH5Dataset` | LArTPC, PILArNet-M simulation | HDF5 shards |
| `TPCpp10MDataset` | sPHENIX TPC, TPCpp-10M simulation | the release's `.npz` files |
| `WANDRingSitesDataset` | water Cherenkov, WAND SK-like simulation | HDF5 shards of PMT hits and truth |
| `NEXTH5Dataset` | high-pressure xenon TPC, NEXT-AISS simulation | the release's HDF5 files |
| `ColliderMLTrackerDataset`, `ColliderMLTrackerIterableDataset` | collider silicon tracker, ColliderML (Open Data Detector) simulation | Parquet shards of tracker hits and truth particles |
| `DefaultDataset` | any | one directory of `.npy` files per event |
| `ConcatDataset` | — | several datasets as one |

## Download

`pimm datasets list` prints the datasets you can download, and `pimm datasets download <name>` fetches one from the Hugging Face Hub; `--split` restricts the download to some splits. The command asks how many download workers to use. Files go to `--output-dir`, else to `$PIMM_DATA_ROOT/<name>`, else to `~/.cache/pimm/datasets/<name>`; when you choose a folder of your own, the command offers to add `PIMM_DATA_ROOT` to your shell configuration.

| Name | Source | License | Size | Download | After the download |
|---|---|---|---|---|---|
| `pilarnet-m` | [DeepLearnPhysics/PILArNet-M](https://huggingface.co/datasets/DeepLearnPhysics/PILArNet-M) | Apache 2.0 | 168 GB, test split 7 GB | `pimm datasets download pilarnet-m` | — |
| `pilarnet-m-mini` | [DeepLearnPhysics/PILArNet-M-mini](https://huggingface.co/datasets/DeepLearnPhysics/PILArNet-M-mini), 120 events of PILArNet-M | Apache 2.0 | 16 MB | `pimm datasets download pilarnet-m-mini` | — |
| `tpcpp-10m` | [DeepLearnPhysics/tpcpp-10m](https://huggingface.co/datasets/DeepLearnPhysics/tpcpp-10m), mirror of [Zenodo 16970029](https://doi.org/10.5281/zenodo.16970029) | CC BY 4.0 | 119 GB, labeled splits 1 GB | `pimm datasets download tpcpp-10m` | for `unlabeled`, write the shards uncompressed (139 GB more); the command offers to run it |
| `wand-sk-like` | [DeepLearnPhysics/wand-sk-like](https://huggingface.co/datasets/DeepLearnPhysics/wand-sk-like) | CC BY 4.0 | 328 GB, train 306 GB | `pimm datasets download wand-sk-like` | — |
| `next-aiss` | [DeepLearnPhysics/next-aiss](https://huggingface.co/datasets/DeepLearnPhysics/next-aiss), mirror of [Zenodo 18927784](https://doi.org/10.5281/zenodo.18927784) | CC BY 4.0 | 16 GB in 20 tar parts | `pimm datasets download next-aiss` | extract the parts; the command offers to do it and keeps the `.tar` files |

A dataset class looks for its files in the config's `data_root` (the recipes use `data/<name>`), then in `$PIMM_DATA_ROOT/<name>`, then in `~/.cache/pimm/datasets/<name>`. To add a dataset, you add an entry to `CATALOG` in `pimm/datasets/catalog.py` and call `resolve_data_root` once in its class.

## PILArNet-M

pimm reads PILArNet-M at revision `v3_extra`, which adds momentum vectors, particle lineage and interaction-vertex tables to the earlier revisions. For an older local copy, you set `revision` to `v2` or `v3`; `v1` is rejected. `DeepLearnPhysics/PILArNet-M-mini` is a 120-event sample in the `v3` layout, so you read it with `revision="v3"`.

| Option | Default | Effect |
|---|---|---|
| `split` | `"train"` | split directory, or a list of them |
| `min_points` | `0` | events with fewer points are skipped; the pretraining recipes set `1024` |
| `max_len` | `-1` | cap on the number of events |
| `energy_threshold` | `0.13` | points at or below this energy are dropped |
| `remove_low_energy_scatters` | `False` | the low-energy-deposit cluster is dropped |
| `overlay_n_events` | `1` | number of events overlaid into one point cloud |

## TPCpp-10M

`TPCpp10MDataset` reads TPCpp-10M, simulated proton-proton collisions in an sPHENIX-like Time Projection Chamber ([Li et al., 2025](https://doi.org/10.5281/zenodo.16970029), CC BY 4.0), from the files of the original release. The labeled splits are read from their `.npz` files as they are. The unlabeled shards are compressed, so before pretraining you write their points uncompressed once, which lets the dataset memory-map them (`pimm datasets download` offers to run this):

```bash
uv run python -m pimm.datasets.preprocessing.tpcpp10m data/tpcpp-10m --workers 8   # about 139 GB more
```

This writes `unlabeled/spacepoints_NNN.data.npy` next to each `spacepoints_NNN.npz`; an interrupted run can be restarted. Reading the `unlabeled` split without these files raises an error naming the command.

The splits are the release's: `train`, `validation` and `test` hold 70,000, 13,000 and 7,000 labeled events, and `unlabeled` holds 10,000,000. Items have the keys of `PILArNetH5Dataset` with `revision="v2"`: `segment_pid` holds the particle class (0 other, 1 pion, 2 kaon, 3 proton, 4 electron; 5 for unlabeled events), `instance_particle` the track, and `segment_motif` is 4 for noise points and 1 otherwise. The options are `min_points`, `max_points`, `max_len`, `subset_seed`, `loop` and the event overlay, as in `PILArNetH5Dataset`.

## WAND SK-like

`WANDRingSitesDataset` reads WAND SK-like, simulated events in a Super-Kamiokande-like water Cherenkov detector, released with Panda V2 (CC BY 4.0). An event is the set of photomultiplier tubes (PMTs) that recorded light. The dataset sums each PMT's charge, keeps its earliest time, and merges the hit PMTs in each voxel of a lattice (`grid_size`, on coordinates divided by `coord_scale` metres) into one site. Each particle that lit at least `min_ring_hits` PMTs is a ring, an instance with its particle type, momentum, direction and vertex; rings overlap, so a site belongs to every ring that put charge on it.

`split` is `"train"`, `"val"` or `"test"`. The training events are read from the packed copy in `train/config_01_packed/`. By default, `"train"` holds the events with more than 1,024 hit PMTs, in the order the pretraining drew them, and `all_train_events=True` reads every training event, as the fine-tuning recipes do. For `"val"` and `"test"`, `config` picks one of two event sets: `"config_01"`, from the same simulation as the training events, or `"multi_primary"`, the fine-tuning validation and test sets.

| Option | Default | Effect |
|---|---|---|
| `config` | `"config_01"` | event set of `val` and `test` |
| `max_len` | `-1` | the first events are kept |
| `max_rings` | `32` | ring slots per event |
| `min_ring_hits` | `3` | PMTs a particle must light to be a ring |
| `coord_scale` | `18.1` | metres per coordinate unit |
| `grid_size` | `0.03` | site voxel, in coordinate units |
| `overlay_prob` | `0.0` | probability of mixing a second event in |
| `random_rotation`, `random_flip` | `None`, `0.0` | training augmentation, applied before the sites are built |

`WANDProbeDataset` reads the single-particle events in `probes/`, on which the kinematics recipe probes the vertex, direction and momentum of electrons and muons.

## NEXT-AISS

`NEXTH5Dataset` reads NEXT-AISS, simulated 0νββ signal and ²¹⁴Bi background events in high-pressure xenon gas ([Mistry and the NEXT Collaboration, 2026](https://doi.org/10.5281/zenodo.18927784), CC BY 4.0), from the HDF5 files of the extracted tar parts. Each event carries its hits, `coord` in millimetres and `energy` in MeV, and `event_label`. The total energy of every event lies in the Qββ window, so the two classes differ only in topology. `configs` names the sources and their labels:

```python
configs = [dict(name="Bi", label=0, pattern="Bi_part_*"), dict(name="0nubb", label=1, pattern="0nubb_part_*")]
```

The release has no splits. `holdout_events_per_config` reserves events of each source at random for `split="val"`, `split="train"` holds the rest, and `subset=(seed, start, stop)` keeps the slice `[start, stop)` of a seeded permutation of those. The Panda V2 recipes hold out 5,000 events of each source, keep the events with at least 512 hits (`min_points=512`), pretrain on `subset=(0, 0, 1000000)` and test on every other training event, `subset=(0, 1000000, None)`.

| Option | Default | Effect |
|---|---|---|
| `holdout_events_per_config` | `0` | events of each source reserved for `val` |
| `holdout_seed` | `0` | seed of the holdout draw |
| `min_points` | `0` | events with fewer hits are skipped |
| `subset` | `None` | slice of a seeded permutation |
| `event_filter` | `None` | transforms that drop events, e.g. `NEXTTopologyCut`, NEXT's fiducial and single-track selection |
| `max_per_source` | `-1` | the first events of each source are kept |
| `preload` | `False` | every selected event's hits are read into memory once, so loader workers open no files |
| `index_cache_dir` | `None` | folder of the event index, which the first build writes; else `$PIMM_NEXT_INDEX_CACHE`, else `~/.cache/pimm/next_event_index` |

## ColliderML

The two readers take the tracker hits and truth particles of [ColliderML Release 1](https://huggingface.co/datasets/CERN/ColliderML-Release-1) from the directory layout the `colliderml` package downloads into. They look for `CERN__ColliderML-Release-1` under the config's `data_root`, then under `$COLLIDERML_DATA_DIR`.

A shard holds 1000 events (100 with pileup, about 7000 in `pileup_only_pu0`) in one row group, so events are read a shard at a time. `ColliderMLTrackerIterableDataset` streams shards through a shuffle buffer and is the reader for training; `ColliderMLTrackerDataset` keeps a few shards in memory, gives every index the same random crop on each access, and is the reader for validation. The release has a single split, so choose disjoint `shards` ranges for the two.

An event has `coord` (N, 3) in mm, `time`, `layer`, `surface` (the sensor within its layer), `instance_particle` (the row of each hit's particle) and the particle table `particle_momentum`, `particle_vertex`, `particle_charge`, `particle_pdg`, `particle_primary`. These transforms prepare it for a model:

| Transform | Effect |
|---|---|
| `PhiWedgeCrop` | keeps the hits in a random azimuthal wedge and the particles with hits on `min_layers` layers inside it and `min_pt`; rotates the wedge onto the +x axis |
| `ParticleTrackParams` | builds `particle` (P, 6): q/pT, η, φ and the compressed production vertex |
| `ParticleSpecies` | optional: adds the class label `particle_species` (P,), the position of \|pdg\| in `pdg_codes` or one further class for the rest |
| `Standardize` | shifts and scales the columns of one key |
| `PairedNoise` | optional: draws one noise vector per row of a key and matches noise to rows by optimal transport, for flow models that start each element from its own noise vector |
| `SensorSurfaces` | optional: lists the tracker sensors the wedge can see as `sensor` (M, 15), flat rectangles in the coordinates of the standardised hits, and the row of each hit's sensor as `hit_sensor`; for models that take the detector geometry as an input |

| Option | Default | Effect |
|---|---|---|
| `configs` | `("ttbar_pu0",)` | samples to read |
| `shards` | `(0, 1)` | range of shard numbers, per sample |
| `samples_per_event` | `1` | samples drawn from each decoded event |
| `min_points` | `1` | redraw or skip samples with fewer hits after the transforms; the validation reader replaces an event that stays below it by the next one |
| `max_events_per_shard` | `None` | stream: use at most this many events, drawn anew, each time a shard is read, so that samples with larger shards do not dominate; validation reader: keep only the first this many events of each shard |
| `interleave` | `False` | validation reader: take the events round-robin over the shards, so that any leading part of the set mixes all samples equally |
| `samples_per_epoch` | events × `samples_per_event` | epoch length of the stream |

The recipe `colliderml/pretrain/setflow-v1m1-ttbar-pu0-wedge16` trains `SetFlow-v1m1` on these wedges with unordered hits. Two variants change how a noisy hit learns which hit to become: `-hilbert` orders the hits along a Hilbert curve and tells every hit its position on it, and `-paired` uses `PairedNoise`. Besides `SetFlowEvaluator`, the recipe runs `PanopticProbeEvaluator`, which trains linear probes on the frozen hit features of `SetFlow.encode` (all hits as context, no particles) to separate the hits of the target particles (things) from the rest (stuff) and to group them into tracks, and logs `val/panoptic_probe/*` (ARI, PQ, track PQ/RQ/SQ, thing F1).

ColliderML ships no geometry file. `python -m pimm.datasets.preprocessing.colliderml_surfaces $COLLIDERML_DATA_DIR` fits one rectangle per sensor to the hits of a few shards (they lie on the sensor planes to float precision) and writes `derived/odd_tracker_surfaces.npz`, which `SensorSurfaces` reads. The recipe `colliderml/pretrain/setflow-v1m2-ttbar-pu0-wedge16-sensors` trains `SetFlow-v1m2` with these sensors as an input: the model pulls each generated hit onto one of the sensors it is given, and its `val/*` metrics also report how far generated hits are from the sensors.

The recipe `colliderml/pretrain/setflow-v1m3-pu0-wedge16-sensors-pid` trains on all seven pileup-0 samples in equal parts, for four GPUs and logged to Weights & Biases. Its model, `SetFlow-v1m3`, is `SetFlow-v1m2` with a second head on the particle tokens that classifies the species (e, μ, π, K, p, other) of every particle generated from the hits; the species is an output only and not part of the particle vector. Its `SetFlowEvaluator` adds three groups of `val/*` metrics:

| Keys | Content |
|---|---|
| `recon_mae_<column>`, `recon_med_<column>` | mean and median absolute error of q/pT, η, φ and the compressed vertex of the particles generated from the hits, matched to the true ones on q/pT, η, φ |
| `recon_row_mae_<column>`, `recon_row_med_<column>`, `recon_row_match` | only with `model.particle_order="pt"`, which tells every particle token its position in the pT order of its wedge: the same errors without the matching (generated particle k against the true particle whose rank it was given), and the fraction of generated particles that the matching pairs with that true particle |
| `recon_pid_acc`, `recon_pid_macro_recall`, `recon_pid_auc_<species>` | species the model assigns to the generated particles against that of the matched true ones: accuracy, recall averaged over the species, and the ROC AUC of each species' probability against the rest |
| `pid_acc`, `pid_macro_recall`, `pid_auc_<species>` | the same for the true particles (`SetFlow-v1m3.classify`): identification alone, without having to find the track first. The true track parameters are an input and correlate with the species, so this is an upper reference for `recon_pid_*` |
| `sim_fd`, `sim_kd`, `uncond_fd`, `uncond_kd`, `features/<task>_w1_<feature>` | Fréchet and kernel distance between summary features of generated hit sets (radial and longitudinal quantiles, angular spreads, nearest-neighbour distance, fractions of aligned hit pairs; `pimm/engines/metrics/hit_sets.py`) and those of true hit sets of other validation samples, and the distance of each feature alone |
| `loss_species`, `loss_recon_vertex`, `recon_mae_vertex` | validation cross-entropy of the species head; the particle flow loss and the mean absolute error of the three vertex columns alone (`particle_groups`). The vertex is part of the particle vector, so the flow generates it like q/pT, η and φ |

Every group has `ref_*` counterparts, computed between the truth of different samples: what a model that ignores its context scores (`ref_mae_*`), or what a perfect generator scores at this sample size (`ref_fd`, `ref_kd`). `ref_pid_acc` is the share of the most common species.

All metrics are written to `train.log`. The `log_keys` argument of `SetFlowEvaluator` and of `PanopticProbeEvaluator` chooses the ones that also go to TensorBoard and Weights & Biases; the recipe sends 19 (`val_log_keys`, `probe_log_keys`).

## Your own format

For `DefaultDataset` and for writing a reader, see [Bring your own data](your-data.md).
