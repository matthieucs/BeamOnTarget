# Impact records and transparent recording planes

BeamOnTarget can write, for the particles that end on an object, one row per
particle: where it hit the object, in which direction, in which charge state,
with which energy. With the GPU EM engine it can also make an object
*transparent*: particles go through it without stopping or depositing power,
and each crossing is written down. That gives beam "snapshots" at chosen
planes (for example the neutraliser exit, the RID exit or the calorimeter
entrance).

## Config keys

Per geometry folder (`GEOMETRY_FOLDERS[<folder>]`, applied to every object of
the folder):

| Key | Default | Meaning |
|---|---|---|
| `save_impact_data` | `false` | Write `impact_data_<object>.csv`: the particles that end on the object. |
| `max_impact_records` | `null` | Most rows per object (a uniform random sample of them). `null`: all rows on the CPU engines; on the GPU EM engine 1,000,000 (`em_gpu.DEFAULT_GPU_RECORD_CAP`), so that memory stays bounded. Also caps the crossing files. |
| `save_paths_of_hits` | `false` | GPU EM engine: after the run, replay the particles that ended on the object and write their full paths (below). |
| `max_path_records` | `null` | Most paths per object (a uniform random sample of the particles that ended on it). `null`: 1,000 (`em_gpu.DEFAULT_PATH_RECORDS`). |
| `is_diagnostic` | `false` | With `ENABLE_DIAGNOSTIC_SURFACES` (below) and the GPU EM engine: the folder's objects are pass-through recording surfaces. Otherwise it only makes the object fainter in the setup plot, as before. |

Global:

| Key | Default | Meaning |
|---|---|---|
| `ENABLE_DIAGNOSTIC_SURFACES` | `false` | Turns on pass-through for folders with `is_diagnostic: true`. Both must be set, so existing configs that already had `is_diagnostic: true` for the plot do not change. |
| `TRACKING_MODE` / `EM_GPU_ENGINE` | | Pass-through and fast impact records need `"em_track_then_bvh"` with `"EM_GPU_ENGINE": true`. |

Example: record the calorimeter impacts, and put a transparent plane at the RID
exit (a folder `RID_EXIT_PLANE` holding a thin mesh, e.g. a rectangle of two
triangles, across the beam):

```json
"ENABLE_DIAGNOSTIC_SURFACES": true,
"TRACKING_MODE": "em_track_then_bvh",
"EM_GPU_ENGINE": true,
"GEOMETRY_FOLDERS": {
    "CAL": {"save_details": true, "save_impact_data": true, "max_impact_records": 200000,
            "is_diagnostic": false, "show_in_plot": true},
    "RID_EXIT_PLANE": {"save_details": false, "save_impact_data": false, "max_impact_records": 500000,
                       "is_diagnostic": true, "show_in_plot": true}
}
```

## Output files

Both go to the run's output folder (`DETAILED_OUTPUT_DIR/<beam config>/`).

**`impact_data_<object>.csv`** (objects with `save_impact_data`): four
comment lines (`#`, total impacts, rows stored, fraction stored), then

| Column | Unit | Meaning |
|---|---|---|
| `source_index` | | Beamlet (source) index |
| `mass_kg` | kg | Particle mass |
| `charge_state` | | -1 (H-), 0 (H0), +1 (H+), during the last step |
| `pos_x`, `pos_y`, `pos_z` | m | Impact point |
| `dir_x`, `dir_y`, `dir_z` | | Unit direction of the velocity at the end of the last step |
| `kinetic_energy_eV` | eV | Kinetic energy at the impact |
| `current_A` | A | Current carried by the macro-particle |
| `particle_id` | | GPU EM engine only: the particle's index in the run |

Read with pandas: `pd.read_csv(path, comment="#")`.

**`crossing_data_<object>.csv`** (pass-through objects, GPU EM engine only):
the same comment lines (crossings instead of impacts), then `object_name`
followed by the same columns as above, one row per crossing. A particle that
crosses a closed surface, or the same plane twice, has several rows. The
object still appears in the summary and the ParaView files, with zero power.

**Matching a particle across files (GPU EM engine).** Each particle has one
random sampling key, and every object keeps the rows with the smallest keys.
So the sample is uniform on each object, and the same particles are kept
everywhere, as far as the caps allow: with equal caps, the particles kept on
the object with the most impacts or crossings in total are also kept on every
other object they reach. Join on
`particle_id` to follow a calorimeter impact back to its crossings of the
planes upstream, e.g.

```python
import pandas as pd
cal = pd.read_csv("impact_data_CAL_exit_top.csv", comment="#")
rid = pd.read_csv("crossing_data_RID_exit_plane.csv", comment="#")
m = cal.merge(rid, on="particle_id", suffixes=("_cal", "_rid"))
```

**Full paths of hits** (`save_paths_of_hits`, GPU EM engine only), in the
run's trajectory folder (`TRAJECTORY_EXPORT_DIR`, default `TRAJECTORIES/`):

- `paths_<object>.vtp`: one polyline per particle, from its start on the
  source plane to its impact on the object, one point per step. Point arrays
  as in `trajectories.vtp`: `ParticleID`, `SourceIndex`, `ChargeState`,
  `KineticEnergy_eV`, `StepIndex`. Open it in ParaView and colour by
  `ChargeState` to see where each particle was neutralised or stripped.
- `paths_index_<object>.csv`: one row per path: `particle_id`, `source_index`,
  `end_object`, `end_charge_state`, `end_kinetic_energy_eV`, `end_x/y/z`,
  `n_points`.

How it works: no path is stored during the run, which would be impossible for
10^8 particles. During the run the object's impacts are recorded, as for
`save_impact_data`, which gives the particle ids. Afterwards, only those
particles are traced again on the GPU with a third kernel variant, which
writes every step. A particle's random numbers depend only on the run seed
and its id, so the replayed particle follows exactly the same path. The log
prints the largest distance between a replayed path's end and the recorded
impact point (0 in the tests). Pass-through objects are crossed in the replay
too. Device memory for the replay is bounded: paths are replayed in groups
that fit in 256 MB (`PATH_BUFFER_BYTES`). Each path takes
`(EM_MAX_STEPS + 2) x 36` bytes.

## Engines

| Engine | Impact records | Pass-through objects |
|---|---|---|
| Ray (CPU) | yes | no (they absorb) |
| Ray (GPU, `GPU_RAY_TRACING`) | runs the CPU ray engine instead | no (they absorb) |
| Standard EM (CPU) | yes | no (they absorb) |
| Fast EM (`EM_FAST_ENGINE`) | runs the standard EM engine instead | no (they absorb) |
| GPU EM (`EM_GPU_ENGINE`) | yes, on the GPU | yes |

Full paths of hits (`save_paths_of_hits`): GPU EM engine only. The other
engines print a `WARNING` and write no paths. For them, use
`TRAJECTORY_EXPORT_ENABLED`.

When pass-through is configured for an engine that cannot do it, the log has a
`WARNING` and the objects absorb particles as before.

## GPU EM engine: how and limits

- With no object recording (no `save_impact_data`, no pass-through) the
  original kernel runs, unchanged. A second kernel variant, built only when
  needed, does the recording. Turning on impact records does not change the
  traced particles or the deposited power.
- Rows go to a device buffer of fixed size (`RECORD_BUFFER_MIN` to
  `RECORD_BUFFER_MAX` records, 96 bytes each). Only rows whose particle key
  is below the object's current threshold are written, so after the first
  launches almost nothing is written. If a launch overflows the buffer, the
  buffer grows and that launch is traced again, with the same random streams,
  for its rows only (its power is not added twice).
- Positions are on the step's straight chord, found by the single-precision
  mesh query (micrometre-level error at 20 m coordinates). Direction and
  energy come from the velocity at the end of that step, as in the CPU
  engines. Over one step the direction can be off from the true local
  direction by up to the step's deflection (`EM_MAX_DEFLECTION_PER_STEP_DEG`
  bounds it).
- After crossing a pass-through face, the step's mesh query restarts 10 µm
  further on (`CROSS_ADVANCE_M`). A crossing within 30 µm of the previous one
  is the same crossing (`CROSS_DUPLICATE_M`); this avoids counting a crossing
  twice when it falls on a step boundary or on an edge shared by two triangles.
  At most 32 crossings per step are followed.
- Trajectory export (`TRAJECTORY_EXPORT_ENABLED`) is traced by the standard
  engine, for which pass-through objects are opaque: exported tracks stop at
  them.
